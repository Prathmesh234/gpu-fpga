"""Quantization accuracy study for the llama2.c TinyStories models.

    llm/.venv/bin/python llm/models/eval_ppl.py stories15M            # all variants
    llm/.venv/bin/python llm/models/eval_ppl.py stories260K --variants fp32 w8 w4

Data: TinyStories-valid.txt (roneneldan/TinyStories), split on <|endoftext|>,
each story .strip()ed and encoded with BOS (exactly llama2.c's pretokenization),
concatenated. The first entry of the file is a truncated fragment and is
skipped. The fixed slice is the first n_windows*window+1 tokens, cut into
non-overlapping windows; window i feeds tokens [i*W, i*W+W) and predicts
[i*W+1, i*W+W]. Default 160 windows x 256 = 40,960 predicted tokens.

Metrics per variant (all variants run in lockstep on the same windows):
  ppl        exp(mean NLL) over the slice
  top1       fraction of the 40,960 positions where argmax == float argmax
  kl         mean KL(float || variant) in nats/token
  gen_tf     greedy-token agreement over 256 generated tokens: the float model
             generates 256 tokens greedily from BOS (not stopping at BOS);
             fraction of those positions where the variant's argmax, given the
             same (float) prefix, picks the same token
  gen_div    free-running: number of leading generated tokens identical to the
             float model's greedy output (256 = identical throughout)
Results are also written to llm/models/cache/results/<model>.json (new runs
are merged into an existing file); `eval_ppl.py --report` renders all of them.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llama2c  # noqa: E402
from llama2c import BOS, QuantConfig  # noqa: E402
from quant import WeightQuant as W  # noqa: E402

VALID = os.path.join(llama2c.CACHE, "tinystories", "TinyStories-valid.txt")
RESULTS = os.path.join(llama2c.CACHE, "results")

A8 = dict(act_bits=8)
VARIANTS = {   # name -> (QuantConfig, description)
    "fp32": (QuantConfig(), "float32 reference (run.c)"),
    "a8": (QuantConfig(**A8), "fp32 weights, int8 activations"),
    "w8": (QuantConfig(W("int8"), W("int8"), **A8), "int8/row all weights"),
    "w8-kv8": (QuantConfig(W("int8"), W("int8"), kv_bits=8, **A8), "w8 + int8 KV cache"),
    "w8-kv8-ia": (QuantConfig(W("int8"), W("int8"), kv_bits=8, attn_int8=True, **A8),
                  "w8 + int8 KV + integer attention"),
    "w4": (QuantConfig(W("int4"), W("int4"), **A8), "int4/row all weights"),
    "w4m": (QuantConfig(W("int4", clip="mse"), W("int4", clip="mse"), **A8),
            "int4/row all weights, MSE clip"),
    "w4g128": (QuantConfig(W("int4", 128), W("int4", 128), **A8), "int4/g128 all weights"),
    "w4g64": (QuantConfig(W("int4", 64), W("int4", 64), **A8), "int4/g64 all weights"),
    "w4g32": (QuantConfig(W("int4", 32), W("int4", 32), **A8), "int4/g32 all weights"),
    "w4-c8": (QuantConfig(W("int4"), W("int8"), **A8), "int4/row layers, int8/row cls"),
    "w4g64-c8": (QuantConfig(W("int4", 64), W("int8"), **A8), "int4/g64 layers, int8/row cls"),
    "w8-c4": (QuantConfig(W("int8"), W("int4"), **A8), "int8/row layers, int4/row cls"),
    "w8-c4g32": (QuantConfig(W("int8"), W("int4", 32), **A8), "int8/row layers, int4/g32 cls"),
    "w4q-c8": (QuantConfig(W("int4", clip="gptq"), W("int8"), **A8),
               "int4/row GPTQ layers, int8/row cls"),
    "w4g64q-c8": (QuantConfig(W("int4", 64, clip="gptq"), W("int8"), **A8),
                  "int4/g64 GPTQ layers, int8/row cls"),
    "w4g64q-c4g32q": (QuantConfig(W("int4", 64, clip="gptq"), W("int4", 32, clip="gptq"), **A8),
                      "int4/g64 GPTQ layers, int4/g32 GPTQ cls"),
    "w4g64q-c8-kv8-ia": (QuantConfig(W("int4", 64, clip="gptq"), W("int8"), kv_bits=8,
                                     attn_int8=True, **A8),
                         "w4g64q-c8 + int8 KV + integer attention"),
    "t-c8": (QuantConfig(W("ternary", 0), W("int8"), **A8),
             "ternary absmean/tensor layers, int8/row cls"),
    # earlier MSE-clip combos (kept so old result files still render)
    "w4m-c8": (QuantConfig(W("int4", clip="mse"), W("int8"), **A8),
               "int4/row MSE layers, int8/row cls"),
    "w4m-kv8-ia": (QuantConfig(W("int4", clip="mse"), W("int4", clip="mse"), kv_bits=8,
                               attn_int8=True, **A8),
                   "w4m + int8 KV + integer attention"),
}


def load_stories(path=VALID):
    """Validation stories, stripped, in file order (first entry is a fragment: skipped)."""
    with open(path, encoding="utf-8") as f:
        parts = f.read().split("<|endoftext|>")
    return [s.strip() for s in parts[1:] if s.strip()]


def token_stream(tok, n_tokens, tag):
    """First n_tokens of the BOS-delimited validation token stream (cached as .npy)."""
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"valid_tokens_{tag}_{n_tokens}.npy")
    if os.path.exists(path):
        return np.load(path)
    out = []
    for story in load_stories():
        out.extend(tok.encode(story, bos=True))
        if len(out) >= n_tokens:
            break
    arr = np.array(out[:n_tokens], dtype=np.int32)
    np.save(path, arr)
    return arr


def log_softmax(x):
    m = np.max(x, axis=-1, keepdims=True)
    return x - m - np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True))


DEFAULT = [v for v in VARIANTS if v not in ("w4m-c8", "w4m-kv8-ia")]


def evaluate(name, variant_names, n_windows=160, window=256, batch=8, gen_steps=256):
    model, tok = llama2c.load(name)
    cfg = model.cfg
    assert window <= cfg.seq_len and gen_steps <= cfg.seq_len
    tag = "tok512" if cfg.vocab_size == 512 else f"tok{cfg.vocab_size}"
    stream = token_stream(tok, n_windows * window + 1, tag)
    X = np.stack([stream[i * window:i * window + window + 1] for i in range(n_windows)])
    names = ["fp32"] + [v for v in variant_names if v != "fp32"]
    models = {v: (model if v == "fp32" else model.quantized(VARIANTS[v][0])) for v in names}
    st = {v: dict(nll=0.0, n=0, top1=0, kl=0.0, sec=0.0) for v in names}

    for b0 in range(0, n_windows, batch):
        xb = X[b0:b0 + batch]
        inp, tgt = xb[:, :-1], xb[:, 1:]
        ref_lp = ref_arg = None
        for v in names:
            t0 = time.perf_counter()
            lp = log_softmax(models[v].logits_for(inp))
            st[v]["sec"] += time.perf_counter() - t0
            st[v]["nll"] -= float(np.take_along_axis(lp, tgt[..., None], -1).astype(np.float64).sum())
            st[v]["n"] += tgt.size
            arg = np.argmax(lp, axis=-1)
            if v == "fp32":
                ref_lp, ref_arg = lp, arg
            st[v]["top1"] += int(np.sum(arg == ref_arg))
            st[v]["kl"] += float(np.sum(np.exp(ref_lp) * (ref_lp - lp), dtype=np.float64))
        print(f"  [{name}] windows {b0 + len(xb)}/{n_windows}", file=sys.stderr, end="\r")
    print(file=sys.stderr)

    ref_seq = llama2c.generate(model, [BOS], gen_steps, stop_at_bos=False)
    path = os.path.join(RESULTS, f"{name}.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    same = (old.get("n_tokens") == n_windows * window and old.get("window") == window
            and old.get("gen_steps") == gen_steps)
    results = {"model": name, "config": cfg.__dict__, "n_tokens": int(n_windows * window),
               "window": window, "gen_steps": gen_steps,
               "float_greedy_text": tok.decode(ref_seq),
               "variants": dict(old.get("variants", {})) if same else {}}
    for v in names:
        m = models[v]
        seq = ref_seq if v == "fp32" else llama2c.generate(m, [BOS], gen_steps, stop_at_bos=False)
        gen_div = next((i for i in range(gen_steps) if seq[i + 1] != ref_seq[i + 1]), gen_steps)
        tf_arg = np.argmax(m.logits_for([ref_seq[:-1]])[0], axis=-1)
        s = st[v]
        results["variants"][v] = dict(
            desc=VARIANTS[v][1], quant=VARIANTS[v][0].describe(),
            ppl=float(np.exp(s["nll"] / s["n"])), nll=s["nll"] / s["n"],
            top1=s["top1"] / s["n"], kl=s["kl"] / s["n"],
            gen_tf=float(np.mean(tf_arg == np.array(ref_seq[1:]))), gen_div=int(gen_div),
            eval_sec=round(s["sec"], 1),
            gen_text=None if v == "fp32" else tok.decode(seq)[:400])
    order = list(VARIANTS)       # merged with earlier runs, in VARIANTS order
    results["variants"] = dict(sorted(results["variants"].items(),
                                      key=lambda kv: order.index(kv[0]) if kv[0] in order else 99))
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    return results


def table(res):
    ref = res["variants"]["fp32"]["ppl"]
    lines = [f"### {res['model']} ({res['n_tokens']} tokens, window {res['window']})", "",
             "| variant | weights | ppl | Δppl | top-1 agree | KL nats/tok | greedy agree (256) | identical prefix |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for v, r in res["variants"].items():
        lines.append(f"| {v} | {r['desc']} | {r['ppl']:.4f} | {100 * (r['ppl'] / ref - 1):+.2f}% | "
                     f"{100 * r['top1']:.2f}% | {r['kl']:.4f} | {100 * r['gen_tf']:.1f}% | {r['gen_div']} |")
    return "\n".join(lines)


def report(models=tuple(llama2c.MODELS)):
    """Markdown: per-model tables + a cross-model Δppl / top-1 summary from saved JSON."""
    res = {}
    for m in models:
        path = os.path.join(RESULTS, f"{m}.json")
        if os.path.exists(path):
            res[m] = json.load(open(path))
    out = []
    names = [v for v in VARIANTS if any(v in r["variants"] for r in res.values())]
    out.append("| variant | weights | " + " | ".join(f"{m} Δppl / top-1" for m in res) + " |")
    out.append("|---|---|" + "---:|" * len(res))
    for v in names:
        cells = []
        for m, r in res.items():
            x, ref = r["variants"].get(v), r["variants"]["fp32"]["ppl"]
            cells.append("—" if x is None else f"{100 * (x['ppl'] / ref - 1):+.1f}% / {100 * x['top1']:.1f}%")
        out.append(f"| {v} | {VARIANTS[v][1]} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("| model | fp32 ppl |")
    out.append("|---|---:|")
    for m, r in res.items():
        out.append(f"| {m} | {r['variants']['fp32']['ppl']:.4f} |")
    for r in res.values():
        out += ["", table(r)]
    return "\n".join(out)


def main():
    if "--report" in sys.argv:
        print(report())
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("models", nargs="+", choices=list(llama2c.MODELS))
    ap.add_argument("--variants", nargs="+", default=DEFAULT, choices=list(VARIANTS))
    ap.add_argument("--windows", type=int, default=160)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--gen-steps", type=int, default=256)
    args = ap.parse_args()
    for name in args.models:
        t0 = time.time()
        res = evaluate(name, args.variants, args.windows, args.window, args.batch, args.gen_steps)
        print(table(res))
        print(f"\n({time.time() - t0:.0f} s)\n")


if __name__ == "__main__":
    main()
