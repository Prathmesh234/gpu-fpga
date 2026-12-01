"""Vocabulary pruning for the 32000-token TinyStories models.

The classifier/embedding table is 61% of stories15M's weights, but TinyStories
uses a small part of the Llama-2 vocabulary. This keeps the K most frequent
token ids (counted on the first TinyStories train shard, 530k stories, with
the sentencepiece model the checkpoints were trained with) and measures on the
eval_ppl.py validation slice what restricting the classifier rows (and the
tied embedding rows) to those ids costs:

  oov        fraction of validation targets outside the kept set (full valid set)
  ppl_full   ppl over in-vocab targets with the full 32000-way softmax
  ppl_pruned same targets, softmax over the kept ids only (what the board computes)
  top1       pruned argmax == full argmax over the 40,960 positions
Per-row weight scales make pruning commute with quantization: a kept row is
quantized exactly as before.

    .venv/bin/python studies/vocab_prune.py stories15M --variant w4-c8
"""
import argparse
import os

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one

from tllm.models import eval_ppl  # noqa: E402
from tllm.models import llama2c  # noqa: E402
import model_sizes as sizes  # noqa: E402

TRAIN = os.path.join(llama2c.CACHE, "tinystories", "data",
                     "train-00000-of-00004-2d5a1467fff1081b.parquet")
SPM = os.path.join(llama2c.CACHE, "llama2c_tokenizer", "tokenizer.model")
KS = (2048, 3072, 4096, 4500, 5000, 6144, 8192, 12288, 16384, 32000)


def counts(name, texts, sp):
    path = os.path.join(eval_ppl.RESULTS, f"vocab_counts_{name}.npy")
    if os.path.exists(path):
        return np.load(path)
    c = np.zeros(32000, np.int64)
    for i in range(0, len(texts), 4096):
        batch = [t.strip() for t in texts[i:i + 4096] if t.strip()]
        ids = sp.encode(batch)
        c += np.bincount(np.concatenate([[llama2c.BOS] + x for x in ids]), minlength=32000)
    np.save(path, c)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", nargs="?", default="stories15M")
    ap.add_argument("--variant", default="fp32", choices=list(eval_ppl.VARIANTS))
    ap.add_argument("--windows", type=int, default=160)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=SPM)
    train = counts("train0", pq.read_table(TRAIN).column("text").to_pylist(), sp)
    valid = counts("valid", eval_ppl.load_stories(), sp)
    order = np.lexsort((np.arange(32000), -train))           # by train count, then id
    print(f"train shard: {train.sum():,} tokens, {np.count_nonzero(train)} distinct ids; "
          f"valid: {valid.sum():,} tokens, {np.count_nonzero(valid)} distinct ids, "
          f"{np.count_nonzero(valid[train == 0])} never seen in the train shard")

    base, _ = llama2c.load(args.model)
    model = base if args.variant == "fp32" else base.quantized(eval_ppl.VARIANTS[args.variant][0])
    _, tok = llama2c.load(args.model)
    stream = eval_ppl.token_stream(tok, args.windows * 256 + 1, "tok32000")
    X = np.stack([stream[i * 256:i * 256 + 257] for i in range(args.windows)])
    kept = {k: np.sort(order[:k]) for k in KS}
    acc = {k: dict(nll_full=0.0, nll_pr=0.0, n=0, top1=0, tot=0) for k in KS}
    for b0 in range(0, args.windows, 8):
        xb = X[b0:b0 + 8]
        lg = model.logits_for(xb[:, :-1]).astype(np.float64)
        tgt = xb[:, 1:]
        lse_full = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
        lt = np.take_along_axis(lg, tgt[..., None], -1)[..., 0]
        arg_full = lg.argmax(-1)
        for k in KS:
            sub = lg[..., kept[k]]
            lse = np.log(np.exp(sub - sub.max(-1, keepdims=True)).sum(-1)) + sub.max(-1)
            inv = np.isin(tgt, kept[k])
            a = acc[k]
            a["nll_full"] += float(np.sum((lse_full - lt)[inv]))
            a["nll_pr"] += float(np.sum((lse - lt)[inv]))
            a["n"] += int(inv.sum())
            a["top1"] += int(np.sum(kept[k][sub.argmax(-1)] == arg_full))
            a["tot"] += tgt.size
    s = sizes.llama2c_shape(args.model, os.path.join(llama2c.CACHE, llama2c.MODELS[args.model][0]))
    print(f"\n### {args.model} vocabulary pruning ({args.variant}; {X.shape[0] * 256} validation positions)\n")
    combos = {"w8+c8": (sizes.I8, sizes.I8), "w8+c4": (sizes.I8, sizes.I4),   # chip formats:
              "w4+c8": (sizes.I4, sizes.I8)}                                   # per-row scales
    print("| kept ids K | train coverage | valid OOV | ppl full softmax | ppl pruned softmax | "
          "top-1 = full | " + " | ".join(f"{c} MB (fits)" for c in combos) + " |")
    print("|---:|---:|---:|---:|---:|---:|" + "---:|" * len(combos))
    for k in KS:
        a = acc[k]
        cov = train[order[:k]].sum() / train.sum()
        oov = valid[np.setdiff1d(np.arange(32000), kept[k])].sum() / valid.sum()
        sk = sizes.Shape(**{**s.__dict__, "vocab": k})
        fit = [sizes.account(sk, lf, cf) for lf, cf in combos.values()]
        print(f"| {k} | {100 * cov:.4f}% | {100 * oov:.4f}% | {np.exp(a['nll_full'] / a['n']):.4f} | "
              f"{np.exp(a['nll_pr'] / a['n']):.4f} | {100 * a['top1'] / a['tot']:.2f}% | "
              + " | ".join(f"{r['storage'] / 1e6:.2f} ({'yes' if r['fits'] else 'no'})" for r in fit)
              + " |")


if __name__ == "__main__":
    main()
