"""Reference implementation of Karpathy's llama2.c (run.c) in numpy.

Golden model for the FPGA LLM accelerator. Three pieces:

* load_checkpoint(): the llama2.c "legacy" .bin format (export.py version 0):
      int32 x7 header  dim, hidden_dim, n_layers, n_heads, n_kv_heads,
                       vocab_size (negative => separate classifier), seq_len
      float32 weights  token_embedding (V, dim), rms_att (L, dim),
                       wq (L, dim, dim), wk (L, kv_dim, dim), wv (L, kv_dim, dim),
                       wo (L, dim, dim), rms_ffn (L, dim), w1 (L, hidden, dim),
                       w2 (L, dim, hidden), w3 (L, hidden, dim), rms_final (dim,),
                       2 * seq_len * head_size/2 unused floats (old RoPE tables),
                       [wcls (V, dim) only if vocab_size < 0]
  Matrices are (out, in) row-major: y = W @ x.
* Tokenizer: llama2.c tokenizer.bin (int32 max_token_length, then per token
  float32 score, int32 len, bytes). encode()/decode() are line-by-line ports
  of run.c's encode()/decode() (BPE by highest merge score, byte fallback).
* Transformer.forward(): float32 forward pass identical to run.c forward()
  (RMSNorm eps 1e-5, RoPE on adjacent pairs (i, i+1) with
  freq = 10000^(-(i % head_size)/head_size), GQA head sharing h // kv_mul,
  SwiGLU w2(silu(w1 x) * w3 x), shared or separate classifier), processing a
  block of T tokens at once against a KV cache (T=1 is exactly run.c's step).

Quantized variants (QuantConfig) swap the matmul weights for quant.QTensor and
model the FPGA datapath: int8 per-token activations before every matmul,
int8 x {int8, int4, ternary} weights with exact integer accumulation, optional
int8 KV cache and integer attention. See quant.py for the arithmetic contract.

CLI (greedy generation, like `./run model.bin -z tok.bin -t 0 -i "..."`):
    llm/.venv/bin/python llm/models/llama2c.py stories15M -i "Once upon a time"
    llm/.venv/bin/python llm/models/llama2c.py stories15M --quant w8-kv8-ia --tokens
(--quant takes a variant name from eval_ppl.VARIANTS; --tokens also prints ids.)
"""
import argparse
import os
import re
import struct
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant import (ACT_QMAX, QTensor, WeightQuant, linear, quantize_act,  # noqa: E402
                   quantize_weight)

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
MODELS = {  # name -> (checkpoint, tokenizer)
    "stories260K": ("tinyllamas/stories260K/stories260K.bin", "tinyllamas/stories260K/tok512.bin"),
    "stories15M": ("tinyllamas/stories15M.bin", "llama2c_tokenizer/tokenizer.bin"),
    "stories42M": ("tinyllamas/stories42M.bin", "llama2c_tokenizer/tokenizer.bin"),
    "stories110M": ("tinyllamas/stories110M.bin", "llama2c_tokenizer/tokenizer.bin"),
}
BOS, EOS = 1, 2
LAYER_MATS = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")
ATTN_CHUNK = 1 << 24      # max score elements per attention chunk (memory bound only)


# ---------------------------------------------------------------------------
# checkpoint

@dataclass(frozen=True)
class Config:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int
    shared_classifier: bool

    @property
    def head_size(self):
        return self.dim // self.n_heads

    @property
    def kv_dim(self):
        return self.dim * self.n_kv_heads // self.n_heads

    @property
    def kv_mul(self):
        return self.n_heads // self.n_kv_heads


def load_checkpoint(path):
    """Read a llama2.c legacy .bin -> (Config, dict of float32 arrays)."""
    with open(path, "rb") as f:
        hdr = struct.unpack("7i", f.read(28))
        data = np.frombuffer(f.read(), dtype=np.float32)
    dim, hidden, n_layers, n_heads, n_kv, vocab, seq_len = hdr
    cfg = Config(dim, hidden, n_layers, n_heads, n_kv, abs(vocab), seq_len, vocab > 0)
    hs, kv_dim, V, L = cfg.head_size, cfg.kv_dim, cfg.vocab_size, n_layers
    shapes = [("tok_embeddings", (V, dim)), ("rms_att", (L, dim)),
              ("wq", (L, dim, dim)), ("wk", (L, kv_dim, dim)), ("wv", (L, kv_dim, dim)),
              ("wo", (L, dim, dim)), ("rms_ffn", (L, dim)),
              ("w1", (L, hidden, dim)), ("w2", (L, dim, hidden)), ("w3", (L, hidden, dim)),
              ("rms_final", (dim,)), ("_freq_cis", (seq_len * hs,))]
    if not cfg.shared_classifier:
        shapes.append(("wcls", (V, dim)))
    w, off = {}, 0
    for name, shape in shapes:
        n = int(np.prod(shape))
        w[name] = data[off:off + n].reshape(shape).copy()
        off += n
    assert off == data.size, f"{path}: {data.size - off} trailing floats"
    del w["_freq_cis"]
    if cfg.shared_classifier:
        w["wcls"] = w["tok_embeddings"]
    return cfg, w


# ---------------------------------------------------------------------------
# tokenizer (port of run.c)

class Tokenizer:
    """llama2.c tokenizer.bin; encode/decode replicate run.c exactly."""

    def __init__(self, path, vocab_size):
        self.vocab, self.scores = [], []
        with open(path, "rb") as f:
            self.max_token_length, = struct.unpack("i", f.read(4))
            for _ in range(vocab_size):
                score, n = struct.unpack("fi", f.read(8))
                self.scores.append(score)
                self.vocab.append(f.read(n))
        self.lookup = {}
        for i, piece in enumerate(self.vocab):
            self.lookup.setdefault(piece, i)
        assert len(self.lookup) == vocab_size, "duplicate pieces: run.c bsearch is ambiguous"

    def encode(self, text, bos=True, eos=False):
        """run.c encode(): BOS, dummy-prefix ' ', UTF-8 codepoints with byte
        fallback (+3), then repeatedly merge the highest-scoring adjacent pair
        (leftmost on ties)."""
        b = text.encode("utf-8") if isinstance(text, str) else bytes(text)
        tokens = [BOS] if bos else []
        if b:
            tokens.append(self.lookup[b" "])
        buf = b""
        for i, c in enumerate(b):
            if (c & 0xC0) != 0x80:          # not a continuation byte: new codepoint
                buf = b""
            buf += bytes([c])
            nxt = b[i + 1] if i + 1 < len(b) else 0
            if (nxt & 0xC0) == 0x80 and len(buf) < 4:
                continue
            tid = self.lookup.get(buf)
            if tid is not None:
                tokens.append(tid)
            else:
                tokens.extend(byte + 3 for byte in buf)   # byte fallback
            buf = b""
        vocab, scores, lookup = self.vocab, self.scores, self.lookup
        while True:
            best_score, best_id, best_idx = -1e10, -1, -1
            for i in range(len(tokens) - 1):
                tid = lookup.get(vocab[tokens[i]] + vocab[tokens[i + 1]])
                if tid is not None and scores[tid] > best_score:
                    best_score, best_id, best_idx = scores[tid], tid, i
            if best_idx == -1:
                break
            tokens[best_idx] = best_id
            del tokens[best_idx + 1]
        if eos:
            tokens.append(EOS)
        return tokens

    def decode_piece(self, prev_token, token):
        """run.c decode(): strip the leading space after BOS, map <0xHH> to a byte."""
        piece = self.vocab[token]
        if prev_token == BOS and piece.startswith(b" "):
            piece = piece[1:]
        m = re.fullmatch(rb"<0x([0-9A-Fa-f]{2})>", piece)
        return bytes([int(m.group(1), 16)]) if m else piece

    def decode(self, tokens):
        """Text run.c prints for this token sequence (tokens[0] is the first
        fed token, normally BOS); applies safe_printf's byte filter."""
        out = b""
        for prev, tok in zip(tokens, tokens[1:]):
            piece = self.decode_piece(prev, tok)
            if len(piece) == 1 and not (0x20 <= piece[0] <= 0x7E or 0x09 <= piece[0] <= 0x0D):
                continue                     # safe_printf skips unprintable single bytes
            out += piece
        return out.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# quantization config

@dataclass(frozen=True)
class QuantConfig:
    """Which parts of the model run quantized.

    layers:    WeightQuant for wq/wk/wv/wo/w1/w2/w3 (None = float32)
    cls:       WeightQuant for the classifier; with shared weights this is also
               the token-embedding table (a lookup returns the dequantized row)
    act_bits:  8 = int8 dynamic per-token activations before every matmul
    kv_bits:   8 = KV cache stored int8 with one scale per (position, kv head)
    attn_int8: integer attention: q int8 per head, q.k as int8 x int8, and
               (softmax * v_scale) re-quantized to int8 per row for att @ V
    """
    layers: WeightQuant | None = None
    cls: WeightQuant | None = None
    act_bits: int | None = None
    kv_bits: int | None = None
    attn_int8: bool = False

    def describe(self):
        parts = [f"layers={self.layers.label if self.layers else 'fp32'}",
                 f"cls={self.cls.label if self.cls else 'fp32'}",
                 f"act={'int8' if self.act_bits else 'fp32'}",
                 f"kv={'int8' if self.kv_bits else 'fp32'}"]
        if self.attn_int8:
            parts.append("attn=int8")
        return " ".join(parts)


# ---------------------------------------------------------------------------
# model

class KVCache:
    """K/V history for B sequences. With kv_bits=8 the cache holds int8 values
    (as exact float32 integers) plus one float32 scale per (position, kv head)."""

    def __init__(self, cfg, max_len, batch=1, kv_bits=None):
        shape = (cfg.n_layers, batch, max_len, cfg.n_kv_heads, cfg.head_size)
        self.kv_bits = kv_bits
        self.k = np.zeros(shape, np.float32)
        self.v = np.zeros(shape, np.float32)
        if kv_bits:
            assert kv_bits == 8
            self.ks = np.zeros(shape[:-1] + (1,), np.float32)
            self.vs = np.zeros(shape[:-1] + (1,), np.float32)

    def store(self, layer, pos0, k, v):
        """k, v: (B, T, n_kv, head_size) for positions pos0..pos0+T-1."""
        sl = slice(pos0, pos0 + k.shape[1])
        if self.kv_bits:
            self.k[layer, :, sl], self.ks[layer, :, sl] = quantize_act(k)
            self.v[layer, :, sl], self.vs[layer, :, sl] = quantize_act(v)
        else:
            self.k[layer, :, sl], self.v[layer, :, sl] = k, v

    def dequant(self, layer, n, heads=slice(None)):
        """Float K, V for positions 0..n-1 (and the given kv heads): (B, n, heads, hs)."""
        k, v = self.k[layer, :, :n, heads], self.v[layer, :, :n, heads]
        if self.kv_bits:
            k, v = k * self.ks[layer, :, :n, heads], v * self.vs[layer, :, :n, heads]
        return k, v


def rmsnorm(x, w, eps=1e-5):
    """run.c rmsnorm: w * (x / sqrt(mean(x^2) + eps)), float32."""
    ss = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps)
    return w * ((np.float32(1.0) / np.sqrt(ss)) * x)


def rope_tables(head_size, positions):
    """cos/sin (T, head_size/2) exactly as run.c computes them in float32."""
    head_dim = np.arange(0, head_size, 2, dtype=np.float32)
    freq = np.float32(1.0) / np.power(np.float32(10000.0), head_dim / np.float32(head_size))
    val = positions.astype(np.float32)[:, None] * freq[None, :]
    return np.cos(val), np.sin(val)


def apply_rope(x, cos, sin):
    """Rotate adjacent pairs (x[2i], x[2i+1]) of each head; x: (B, T, H, hs)."""
    x0, x1 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    out = np.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def _int_bmm(a, b, amax, bmax):
    """Exact batched a @ b for integer-valued float32 stacks (..., M, K) @ (..., K, N)."""
    chunk = max(1, ((1 << 24) - 1) // (amax * bmax))
    k = a.shape[-1]
    if k <= chunk:
        return a @ b
    acc = np.zeros(a.shape[:-1] + b.shape[-1:], np.float64)
    for k0 in range(0, k, chunk):
        acc += a[..., k0:k0 + chunk] @ b[..., k0:k0 + chunk, :]
    return acc.astype(np.float32)


def causal_attention(q, cache, layer, S, mask, attn_int8=False):
    """Causal multi-head attention of q (B, T, H, hs) over cache positions 0..S-1.

    GQA: query head h uses kv head h // (H // n_kv). mask (T, S) is True where
    a key is in the future. attn_int8 selects the integer attention variant:
    q int8 per (token, head), scores = s_q * s_k * (q_int . k_int) / sqrt(hs),
    softmax in float32, then p * s_v re-quantized to int8 per row so that
    att @ V is int8 x int8 as well (needs an int8 KV cache)."""
    B, T, H, hs = q.shape
    Hkv = cache.k.shape[3]
    m = H // Hkv
    # group query heads by their kv head: (B, Hkv, m*T, hs); head h = g*m + j
    qg = q.reshape(B, T, Hkv, m, hs).transpose(0, 2, 3, 1, 4).reshape(B, Hkv, m * T, hs)
    # bound the (B, g, m*T, S) score temporaries by chunking over kv heads
    step = max(1, ATTN_CHUNK // max(1, B * m * T * S))
    out = np.concatenate([_attend(qg[:, g:g + step], cache, layer, S, mask, attn_int8, g)
                          for g in range(0, Hkv, step)], axis=1)       # (B, Hkv, m*T, hs)
    out = out.reshape(B, Hkv, m, T, hs).transpose(0, 3, 1, 2, 4)
    return out.reshape(B, T, H * hs).astype(np.float32)


def _attend(qg, cache, layer, S, mask, attn_int8, g0):
    """Attention for kv heads g0..g0+g-1; qg: (B, g, m*T, hs) -> (B, g, m*T, hs)."""
    B, G, mT, hs = qg.shape
    T = mask.shape[0]
    m = mT // T
    kv = slice(g0, g0 + G)
    if attn_int8:
        kq = cache.k[layer, :, :S, kv].transpose(0, 2, 3, 1)    # (B, g, hs, S) int8
        ks = cache.ks[layer, :, :S, kv].transpose(0, 2, 3, 1)   # (B, g, 1, S)
        qq, sq = quantize_act(qg)                               # per (head, token)
        inv_sqrt = np.float32(1.0) / np.float32(np.sqrt(np.float32(hs)))
        scores = _int_bmm(qq, kq, ACT_QMAX, ACT_QMAX) * sq * ks * inv_sqrt
    else:
        kf, vf = cache.dequant(layer, S, kv)
        scores = (qg @ kf.transpose(0, 2, 3, 1)) / np.float32(np.sqrt(np.float32(hs)))
    scores = scores.reshape(B, G, m, T, S)
    scores = np.where(mask, np.float32(-np.inf), scores)
    p = softmax(scores).reshape(B, G, m * T, S)
    if attn_int8:
        vq = cache.v[layer, :, :S, kv].transpose(0, 2, 1, 3)    # (B, g, S, hs) int8
        vs = cache.vs[layer, :, :S, kv].transpose(0, 2, 3, 1)   # (B, g, 1, S)
        pq, sp = quantize_act(p * vs)                           # fold v scale, int8 row
        return _int_bmm(pq, vq, ACT_QMAX, ACT_QMAX) * sp
    return p @ vf.transpose(0, 2, 1, 3)                         # (B, g, m*T, hs)


class Transformer:
    """llama2.c Llama-2 architecture; weights float32 arrays or QTensors."""

    def __init__(self, cfg, weights, qc=QuantConfig(), name=""):
        self.cfg, self.w, self.qc, self.name = cfg, weights, qc, name
        self._qcache = {}      # (matrix name, WeightQuant) -> quantized, shared by variants
        self._hessians = None  # GPTQ calibration statistics (gptq.collect_hessians)
        self.capture = None    # optional hook(name, layer, x) on every matmul input

    @classmethod
    def load(cls, name_or_path):
        path = os.path.join(CACHE, MODELS[name_or_path][0]) if name_or_path in MODELS else name_or_path
        cfg, w = load_checkpoint(path)
        return cls(cfg, w, name=os.path.basename(path))

    def quantized(self, qc: QuantConfig):
        """New Transformer whose matmul weights follow qc (float master weights kept)."""
        def q(name, wq):
            if (name, wq) not in self._qcache:
                m = self.w[name]
                if wq.clip == "gptq":
                    import gptq
                    if self._hessians is None:
                        calib = gptq.calibration_windows(self.cfg.vocab_size)
                        self._hessians = gptq.collect_hessians(self, calib)
                    H = lambda l: self._hessians[gptq.INPUT_OF[name], l]  # noqa: E731
                    fn = lambda mat, l: gptq.gptq_quantize(mat, H(l), wq)  # noqa: E731
                else:
                    fn = lambda mat, l: quantize_weight(mat, wq)  # noqa: E731
                self._qcache[name, wq] = (fn(m, None) if m.ndim == 2 else
                                          [fn(m[l], l) for l in range(len(m))])
            return self._qcache[name, wq]

        w = dict(self.w)
        if qc.layers is not None:
            for m in LAYER_MATS:
                w[m] = q(m, qc.layers)
        if qc.cls is not None:
            w["wcls"] = q("wcls", qc.cls)
            # shared weights: the embedding lookup reads the same stored table
            w["tok_embeddings"] = (w["wcls"] if self.cfg.shared_classifier
                                   else q("tok_embeddings", qc.cls))
        return Transformer(self.cfg, w, qc, self.name)

    def new_cache(self, max_len=None, batch=1):
        return KVCache(self.cfg, max_len or self.cfg.seq_len, batch, self.qc.kv_bits)

    def embed(self, tokens):
        t = self.w["tok_embeddings"]
        return t.dequant(rows=tokens) if isinstance(t, QTensor) else t[tokens]

    def forward(self, tokens, cache, pos0=0):
        """tokens: (B, T) ints at positions pos0..pos0+T-1 -> logits (B, T, V) float32.

        Appends this block's K/V to `cache`; T=1 reproduces one run.c forward()."""
        cfg, qc = self.cfg, self.qc
        tokens = np.asarray(tokens)
        B, T = tokens.shape
        H, Hkv, hs = cfg.n_heads, cfg.n_kv_heads, cfg.head_size
        act = qc.act_bits
        x = self.embed(tokens).astype(np.float32)                    # (B, T, dim)
        cos, sin = rope_tables(hs, np.arange(pos0, pos0 + T))
        S = pos0 + T
        # causal mask: query at absolute position pos0+t sees keys 0..pos0+t
        mask = np.arange(S)[None, :] > (pos0 + np.arange(T))[:, None]   # (T, S)

        def mm(x, name, l=None):
            """linear() with the optional capture hook (GPTQ calibration)."""
            if self.capture is not None:
                self.capture(name, l, x)
            return linear(x, self.w[name] if l is None else self.w[name][l], act)

        for l in range(cfg.n_layers):
            xb = rmsnorm(x, self.w["rms_att"][l])
            q = mm(xb, "wq", l).reshape(B, T, H, hs)       # wk, wv (and w3) share the
            k = linear(xb, self.w["wk"][l], act).reshape(B, T, Hkv, hs)   # input captured once
            v = linear(xb, self.w["wv"][l], act).reshape(B, T, Hkv, hs)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            cache.store(l, pos0, k, v)
            att = causal_attention(q, cache, l, S, mask, qc.attn_int8)  # (B, T, dim)
            x = x + mm(att, "wo", l)
            xb = rmsnorm(x, self.w["rms_ffn"][l])
            h1 = mm(xb, "w1", l)
            h3 = linear(xb, self.w["w3"][l], act)
            with np.errstate(over="ignore"):
                h = h1 * (np.float32(1.0) / (np.float32(1.0) + np.exp(-h1))) * h3
            x = x + mm(h, "w2", l)
        x = rmsnorm(x, self.w["rms_final"])
        return mm(x, "wcls")

    def logits_for(self, tokens):
        """Logits for a whole sequence or batch of sequences (B, T) in one pass."""
        tokens = np.atleast_2d(np.asarray(tokens))
        cache = self.new_cache(max_len=tokens.shape[1], batch=tokens.shape[0])
        return self.forward(tokens, cache, 0)


def generate(model, prompt_tokens, steps, stop_at_bos=True):
    """run.c generate() at temperature 0: one token per forward() call.

    Returns the token sequence starting with prompt_tokens[0]: positions
    0..steps-1 are fed, so the result has at most steps+1 tokens. With
    stop_at_bos the loop ends when BOS is produced (run.c behaviour); the
    BOS is not included."""
    cache = model.new_cache(max_len=steps)
    seq = [prompt_tokens[0]]
    for pos in range(steps):
        logits = model.forward(np.array([[seq[-1]]]), cache, pos)[0, 0]
        nxt = prompt_tokens[pos + 1] if pos < len(prompt_tokens) - 1 else int(np.argmax(logits))
        if nxt == BOS and stop_at_bos:
            break
        seq.append(nxt)
    return seq


def load(name):
    """(Transformer, Tokenizer) for a model in MODELS."""
    ckpt, tok = MODELS[name]
    model = Transformer.load(name)
    return model, Tokenizer(os.path.join(CACHE, tok), model.cfg.vocab_size)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", help=f"one of {list(MODELS)} or a .bin path")
    ap.add_argument("-z", "--tokenizer", help="tokenizer.bin (default: the model's)")
    ap.add_argument("-i", "--prompt", default="Once upon a time")
    ap.add_argument("-n", "--steps", type=int, default=256)
    ap.add_argument("-q", "--quant", default="fp32", help="variant name from eval_ppl.VARIANTS")
    ap.add_argument("--tokens", action="store_true", help="also print the token ids")
    args = ap.parse_args()
    if args.model in MODELS and not args.tokenizer:
        model, tok = load(args.model)
    else:
        model = Transformer.load(args.model)
        tok = Tokenizer(args.tokenizer, model.cfg.vocab_size)
    if args.quant != "fp32":
        from eval_ppl import VARIANTS
        model = model.quantized(VARIANTS[args.quant][0])
    steps = min(args.steps, model.cfg.seq_len)
    seq = generate(model, tok.encode(args.prompt, bos=True), steps)
    if args.tokens:
        print(seq)
    print(tok.decode(seq))


if __name__ == "__main__":
    main()
