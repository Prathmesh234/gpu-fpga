"""Numpy reference for the 1bitLLM BitNet b1.58 reproductions (large / xl / 3B).

Golden model for running BitNet on the FPGA. Written from the repo's
modeling_bitnet.py + utils_quant.py (read, not executed). Architecture is
Llama with BitLinear layers and two extra "subln" RMSNorms per layer:

    x = embed[tokens]                               (no scaling)
    for each layer:
        h = RMSNorm(x)                              input_layernorm
        q, k, v = BitLinear(h)                      q/k/v_proj (MHA, no bias)
        q, k = RoPE(q), RoPE(k)                     HF rotate_half, theta 10000
        a = softmax(q k^T / sqrt(hd) + causal) v    softmax in float32
        a = RMSNorm(a)                              self_attn.inner_attn_ln (subln, width hidden)
        x = x + BitLinear(a)                        o_proj
        h = RMSNorm(x)                              post_attention_layernorm
        g = silu(BitLinear(h)) * BitLinear(h)       gate_proj, up_proj
        g = RMSNorm(g)                              mlp.ffn_layernorm (subln, width intermediate)
        x = x + BitLinear(g)                        down_proj
    logits = RMSNorm(x) @ embed^T                   norm; lm_head tied, full precision

    RMSNorm(x) = w * x / sqrt(mean(x^2) + 1e-5)

BitLinear (utils_quant.py), weight_bits=1 ("1.58"), input_bits=8:
    s_w = 1 / max(mean|W|, 1e-5)            one scale per weight tensor
    q_w = clip(round(W * s_w), -1, 1)       ternary
    s_x = 127 / max(max|x|, 1e-5)           per token (last dim)
    q_x = clip(round(x * s_x), -128, 127)
    y   = (q_x @ q_w^T) / (s_x * s_w)       = acc * mean|W| * max|x|/127
which is exactly quant.qlinear with a per-tensor ternary QTensor, so the
integer accumulation here is bit-exact int32 (float32 BLAS is exact because
|acc| <= 127 * K < 2^24). The checkpoint stores fp32 *master* weights; the
ternary values are derived at load time, as the model does every forward.
The authors' own eval runs in fp16 (weights rounded to fp16 before
quantization, fp16 matmuls); `master_dtype="float16"` reproduces the fp16
rounding of the master weights, the arithmetic here stays exact.

CLI:
    llm/.venv/bin/python llm/models/bitnet.py large --stats --generate "The capital of France is"
    llm/.venv/bin/python llm/models/bitnet.py large --ppl tinystories wikitext2 --max-seqs 8
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llama2c  # noqa: E402
from llama2c import KVCache, causal_attention, rmsnorm  # noqa: E402
from quant import QTensor, WeightQuant, linear, quantize_weight  # noqa: E402

CACHE = llama2c.CACHE
REPOS = {"large": "bitnet_b1_58-large", "xl": "bitnet_b1_58-xl", "3B": "bitnet_b1_58-3B"}
PROJ = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
        "o": "self_attn.o_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj",
        "down": "mlp.down_proj"}
NORMS = {"input": "input_layernorm", "inner": "self_attn.inner_attn_ln",
         "post": "post_attention_layernorm", "ffn": "mlp.ffn_layernorm"}
BOS, EOS = 1, 2


@dataclass(frozen=True)
class BitnetConfig:
    hidden: int
    intermediate: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    max_pos: int
    rms_eps: float
    rope_theta: float

    @property
    def head_size(self):
        return self.hidden // self.n_heads

    @classmethod
    def from_json(cls, path):
        c = json.load(open(path))
        assert c["hidden_act"] == "silu" and c["weight_bits"] == 1 and c["input_bits"] == 8
        assert c.get("rope_scaling") is None and c["tie_word_embeddings"]
        return cls(c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"],
                   c["num_attention_heads"], c["num_key_value_heads"], c["vocab_size"],
                   c["max_position_embeddings"], c["rms_norm_eps"], c["rope_theta"])


def ternary_absmean(w, compact=False):
    """utils_quant.weight_quant as a per-tensor ternary QTensor.

    s = 1 / clamp(mean|W|, 1e-5) in float32 (the mean is taken in float64 and
    rounded once); q = clip(round(W * s), -1, 1); dequant scale = 1/s.
    compact stores q as int8 (1 B/weight) instead of BLAS-ready float32."""
    w = np.asarray(w, dtype=np.float32)
    m = np.float32(np.mean(np.abs(w), dtype=np.float64))
    s = np.float32(1.0) / np.maximum(m, np.float32(1e-5))
    q = np.clip(np.rint(w * s), -1, 1).astype(np.int8 if compact else np.float32)
    return QTensor(q=q, scale=np.full((1, 1), np.float32(1.0) / s, np.float32),
                   kind="ternary", group=w.shape[1])


class _Tensors:
    """Read tensors from a (possibly sharded) safetensors checkpoint as numpy."""

    def __init__(self, d):
        from safetensors import safe_open
        idx = os.path.join(d, "model.safetensors.index.json")
        files = (sorted(set(json.load(open(idx))["weight_map"].values()))
                 if os.path.exists(idx) else ["model.safetensors"])
        self.handles = [safe_open(os.path.join(d, f), framework="np") for f in files]
        self.where = {k: h for h in self.handles for k in h.keys()}

    def __call__(self, name):
        return self.where[name].get_tensor(name)


class Bitnet:
    """BitNet b1.58 forward pass; matmuls through quant.linear (exact int8 x ternary)."""

    def __init__(self, which="large", master_dtype="float32", lm_head: WeightQuant | None = None,
                 kv_bits=None, attn_int8=False, compact=None, quant_embed=False):
        d = which if os.path.isdir(which) else os.path.join(CACHE, REPOS[which])
        self.cfg = cfg = BitnetConfig.from_json(os.path.join(d, "config.json"))
        compact = True if compact is None else compact   # int8 storage, fp32 per matmul
        self.name, self.kv_bits, self.attn_int8 = os.path.basename(d), kv_bits, attn_int8
        t = _Tensors(d)
        to_master = (lambda a: a.astype(np.float16).astype(np.float32)) \
            if master_dtype == "float16" else (lambda a: a.astype(np.float32))
        self.embed = to_master(t("model.embed_tokens.weight"))          # (V, hidden)
        self.final_norm = to_master(t("model.norm.weight"))
        # lm_head is a plain nn.Linear tied to the embedding (full precision).
        # lm_head=WeightQuant(...) quantizes the classifier only; the embedding
        # lookup stays an fp32 row (what llm/ref/compile_bitnet.py streams).
        # quant_embed=True also reads the lookup from the quantized table.
        self.lm_head = self.embed if lm_head is None else quantize_weight(self.embed, lm_head)
        self.quant_embed = quant_embed and lm_head is not None
        self.act_bits_head = None if lm_head is None else 8
        self.layers = []
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            layer = {k: ternary_absmean(to_master(t(p + v + ".weight")), compact)
                     for k, v in PROJ.items()}
            layer.update({k: to_master(t(p + v + ".weight")) for k, v in NORMS.items()})
            inv_freq = t(p + "self_attn.rotary_emb.inv_freq").astype(np.float32)
            assert i == 0 or np.array_equal(inv_freq, self.inv_freq)
            self.inv_freq = inv_freq
            self.layers.append(layer)
        # RoPE: rotary_emb.inv_freq is a persistent buffer, so from_pretrained uses
        # the stored values, which are 1/theta^(2j/hd) rounded to fp16 (rel. error
        # up to 4e-4). The model was trained with them; the board's RoPE table
        # must use these, not freshly computed frequencies.
        hd = cfg.head_size
        exact = 1.0 / cfg.rope_theta ** (np.arange(0, hd, 2) / hd)
        self.inv_freq_rel_err = float(np.max(np.abs(self.inv_freq - exact) / exact))

    def ternary_stats(self):
        """Zero fraction and absmean-scale range per projection type, and the
        zero fraction over all ternary weights (for zero-skipping estimates)."""
        out, zeros, total = {}, 0, 0
        for k in PROJ:
            z = [float(np.mean(L[k].q == 0)) for L in self.layers]
            s = [float(L[k].scale[0, 0]) for L in self.layers]
            out[k] = dict(zero_frac=round(float(np.mean(z)), 4),
                          scale_range=(round(min(s), 5), round(max(s), 5)))
            zeros += sum(int(np.sum(L[k].q == 0)) for L in self.layers)
            total += sum(L[k].q.size for L in self.layers)
        out["all"] = round(zeros / total, 4)
        return out

    def new_cache(self, max_len, batch=1):
        return KVCache(self.cfg, max_len, batch, self.kv_bits)

    def rope(self, x, positions):
        """HF apply_rotary_pos_emb: x*cos + rotate_half(x)*sin, x: (B, T, H, hd)."""
        freqs = positions.astype(np.float32)[:, None] * self.inv_freq[None, :]   # (T, hd/2)
        emb = np.concatenate([freqs, freqs], axis=-1)
        cos, sin = np.cos(emb)[None, :, None, :], np.sin(emb)[None, :, None, :]
        half = x.shape[-1] // 2
        rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
        return x * cos + rot * sin

    def forward(self, tokens, cache, pos0=0):
        """tokens (B, T) at positions pos0.. -> logits (B, T, V) float32."""
        cfg = self.cfg
        tokens = np.asarray(tokens)
        B, T = tokens.shape
        H, hd, eps = cfg.n_heads, cfg.head_size, cfg.rms_eps
        x = self.lm_head.dequant(rows=tokens) if self.quant_embed else self.embed[tokens]
        pos = np.arange(pos0, pos0 + T)
        S = pos0 + T
        mask = np.arange(S)[None, :] > pos[:, None]
        for i, L in enumerate(self.layers):
            h = rmsnorm(x, L["input"], eps)
            q = linear(h, L["q"], 8).reshape(B, T, H, hd)
            k = linear(h, L["k"], 8).reshape(B, T, cfg.n_kv_heads, hd)
            v = linear(h, L["v"], 8).reshape(B, T, cfg.n_kv_heads, hd)
            q, k = self.rope(q, pos), self.rope(k, pos)
            cache.store(i, pos0, k, v)
            a = causal_attention(q, cache, i, S, mask, self.attn_int8)
            a = rmsnorm(a, L["inner"], eps)
            x = x + linear(a, L["o"], 8)
            h = rmsnorm(x, L["post"], eps)
            g = linear(h, L["gate"], 8)
            with np.errstate(over="ignore"):
                g = g * (np.float32(1.0) / (np.float32(1.0) + np.exp(-g))) * linear(h, L["up"], 8)
            g = rmsnorm(g, L["ffn"], eps)
            x = x + linear(g, L["down"], 8)
        x = rmsnorm(x, self.final_norm, eps)
        return linear(x, self.lm_head, self.act_bits_head)

    def logits_for(self, tokens):
        tokens = np.atleast_2d(np.asarray(tokens))
        return self.forward(tokens, self.new_cache(tokens.shape[1], tokens.shape[0]), 0)

    def generate(self, prompt_tokens, steps):
        """Greedy decoding, one token per forward (as the FPGA would run it)."""
        cache = self.new_cache(len(prompt_tokens) + steps)
        logits = self.forward(np.array([prompt_tokens]), cache, 0)[0, -1]
        out = list(prompt_tokens)
        for _ in range(steps):
            nxt = int(np.argmax(logits))
            out.append(nxt)
            if nxt == EOS:
                break
            logits = self.forward(np.array([[nxt]]), cache, len(out) - 1)[0, 0]
        return out


# ---------------------------------------------------------------------------
# data + perplexity (the authors' eval_utils.get_test_dataset packing)

def sp_tokenizer():
    import sentencepiece as spm
    return spm.SentencePieceProcessor(
        model_file=os.path.join(CACHE, REPOS["large"], "tokenizer.model"))


def pack_lines(lines, sp, seqlen, max_docs=None):
    """eval_utils.get_test_dataset: tokenize each non-empty line (no BOS) + EOS,
    greedily pack into docs [BOS, ...] of at most seqlen tokens, skip lines
    longer than seqlen. max_docs stops early (identical first docs)."""
    data, doc = [], [BOS]
    for line in lines:
        if line == "":
            continue
        sen = sp.encode(line) + [EOS]
        if len(sen) > seqlen:
            continue
        if len(doc) + len(sen) > seqlen:
            data.append(doc)
            if max_docs and len(data) == max_docs:
                return data
            doc = [BOS]
        doc.extend(sen)
    if 1 < len(doc) <= seqlen:
        data.append(doc)
    return data[:max_docs] if max_docs else data


def wikitext2_lines():
    import pyarrow.parquet as pq
    path = os.path.join(CACHE, "wikitext", "wikitext-2-raw-v1", "test-00000-of-00001.parquet")
    text = pq.read_table(path).column("text").to_pylist()
    return "".join(text).split("\n")          # exactly as eval_utils does


def c4_lines():
    import gzip
    path = os.path.join(CACHE, "c4", "c4-validation.00000-of-00008.json.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def ppl_docs(model, docs, label=""):
    """exp(sum CE / count) over docs, each predicting doc[1:] from doc[:-1]."""
    nll, count, t0 = 0.0, 0, time.time()
    for i, doc in enumerate(docs):
        lg = model.logits_for([doc[:-1]])[0]
        m = lg.max(-1, keepdims=True)
        lp = lg - m - np.log(np.exp(lg - m).sum(-1, keepdims=True))
        nll -= float(lp[np.arange(len(doc) - 1), doc[1:]].astype(np.float64).sum())
        count += len(doc) - 1
        print(f"  [{label}] {i + 1}/{len(docs)} docs, {count} tokens, ppl {math.exp(nll / count):.4f}"
              f" ({time.time() - t0:.0f} s)", file=sys.stderr, end="\r")
    print(file=sys.stderr)
    return math.exp(nll / count), count


def tinystories_windows(n_windows=40, window=256, bos=False):
    """Windows of the same TinyStories token stream eval_ppl.py uses (llama2
    tokenizer = this model's tokenizer.model, so ids < 32000 coincide).

    The windows start mid-story without BOS, which the llama2.c models are
    trained for (random chunks) but the 1bitLLM models are not: they use BOS at
    position 0 as an attention sink and lose badly without it (3B much more than
    large). bos=True prepends BOS to each window (one extra predicted token)."""
    import eval_ppl
    assert n_windows * window + 1 <= 160 * 256 + 1
    _, tok = llama2c.load("stories15M")
    s = eval_ppl.token_stream(tok, 160 * 256 + 1, "tok32000")   # shared cache file
    pre = [BOS] if bos else []
    return [pre + s[i * window:i * window + window + 1].tolist() for i in range(n_windows)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", nargs="?", default="large", help=f"{list(REPOS)} or a directory")
    ap.add_argument("--generate", metavar="PROMPT")
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--ppl", nargs="*", choices=["tinystories", "wikitext2", "c4"], default=[])
    ap.add_argument("--seqlen", type=int, default=2048, help="packing length (wikitext2/c4)")
    ap.add_argument("--max-seqs", type=int, default=None, help="evaluate only the first N docs")
    ap.add_argument("--ts-windows", type=int, default=40, help="TinyStories 256-token windows")
    ap.add_argument("--ts-bos", action="store_true", help="prepend BOS to each TinyStories window")
    ap.add_argument("--master-dtype", choices=["float32", "float16"], default="float32")
    ap.add_argument("--lm-head", choices=["fp32", "int8", "int4", "int4g64"], default="fp32",
                    help="classifier format (int8/int4 per row, as on the chip; int4g64 groups)")
    ap.add_argument("--kv8", action="store_true", help="int8 KV cache")
    ap.add_argument("--stats", action="store_true", help="print ternary zero fractions / scales")
    ap.add_argument("--json", help="append results to this JSON-lines file")
    args = ap.parse_args()

    head = {"fp32": None, "int8": WeightQuant("int8"), "int4": WeightQuant("int4"),
            "int4g64": WeightQuant("int4", 64)}[args.lm_head]
    t0 = time.time()
    model = Bitnet(args.model, args.master_dtype, head, kv_bits=8 if args.kv8 else None)
    print(f"loaded {model.name} in {time.time() - t0:.0f} s: {model.cfg}", file=sys.stderr)
    sp = sp_tokenizer()
    if args.stats:
        print(json.dumps(model.ternary_stats(), indent=1))
    if args.generate is not None:
        out = model.generate([BOS] + sp.encode(args.generate), args.steps)
        print(repr(sp.decode(out[1:])))
    results = {}
    for ds in args.ppl:
        if ds == "tinystories":
            docs = tinystories_windows(args.ts_windows, bos=args.ts_bos)
        else:
            lines = wikitext2_lines() if ds == "wikitext2" else c4_lines()
            docs = pack_lines(lines, sp, args.seqlen, args.max_seqs)
        docs = docs[:args.max_seqs] if args.max_seqs else docs
        ppl, n = ppl_docs(model, docs, ds)
        results[ds] = dict(ppl=ppl, tokens=n, docs=len(docs))
        print(f"{model.name} {ds}: ppl {ppl:.4f} over {n} tokens ({len(docs)} docs)"
              f" master={args.master_dtype} lm_head={args.lm_head} kv8={args.kv8}")
    if args.json and results:
        with open(args.json, "a") as f:
            f.write(json.dumps(dict(model=model.name, master=args.master_dtype,
                                    lm_head=args.lm_head, kv8=args.kv8, seqlen=args.seqlen,
                                    max_seqs=args.max_seqs, ts_bos=args.ts_bos,
                                    results=results)) + "\n")


if __name__ == "__main__":
    main()
