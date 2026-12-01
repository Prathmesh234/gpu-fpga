"""Check llama2c.py against Karpathy's run.c (built from llm/cache/llama2.c).

    .venv/bin/python studies/verify_llama2c.py [--models stories260K stories15M]

For each model, at temperature 0 from the prompt "Once upon a time":
  1. stock `run -t 0 -n STEPS` text == llama2c.generate() decoded text
  2. runc_dump (run.c forward() + sample_argmax, see runc_dump.c): the fed and
     generated token ids match llama2c.py's step-by-step forward exactly, and
     the logits agree (max |diff| reported), also for the batched forward
  3. tokenizer: run.c encode() of the prompt == Tokenizer.encode(); and
     Tokenizer.encode() == sentencepiece on the first N validation stories
"""
import argparse
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one

from tllm.models import llama2c  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(llama2c.CACHE, "llama2.c")
BUILD = os.path.join(llama2c.CACHE, "build")
SPM = {"stories260K": "tinyllamas/stories260K/tok512.model",
       "stories15M": "llama2c_tokenizer/tokenizer.model",
       "stories42M": "llama2c_tokenizer/tokenizer.model",
       "stories110M": "llama2c_tokenizer/tokenizer.model"}


def build():
    os.makedirs(BUILD, exist_ok=True)
    run_bin, dump_bin = os.path.join(BUILD, "run"), os.path.join(BUILD, "runc_dump")
    subprocess.run(["clang", "-O2", "-o", run_bin, os.path.join(SRC, "run.c"), "-lm"], check=True)
    subprocess.run(["clang", "-O2", "-I", SRC, "-o", dump_bin,
                    os.path.join(HERE, "runc_dump.c"), "-lm"], check=True)
    return run_bin, dump_bin


def read_dump(path, vocab):
    raw = np.fromfile(path, dtype=np.int32)
    n_prompt = raw[0]
    prompt = raw[1:1 + n_prompt].tolist()
    rec = raw[1 + n_prompt:].reshape(-1, 2 + vocab)
    fed, nxt = rec[:, 0].tolist(), rec[:, 1].tolist()
    logits = rec[:, 2:].copy().view(np.float32)
    return prompt, fed, nxt, logits


def check_model(name, run_bin, dump_bin, prompt, steps):
    ckpt, tokp = (os.path.join(llama2c.CACHE, p) for p in llama2c.MODELS[name])
    model, tok = llama2c.load(name)
    V = model.cfg.vocab_size
    ok = True

    # 1. stock run.c text output (stops at BOS like run.c)
    out = subprocess.run([run_bin, ckpt, "-z", tokp, "-t", "0", "-n", str(steps), "-i", prompt],
                         capture_output=True, text=True, check=True).stdout
    c_text = out[:-1] if out.endswith("\n") else out
    seq = llama2c.generate(model, tok.encode(prompt), steps, stop_at_bos=True)
    py_text = tok.decode(seq)
    same_text = c_text == py_text
    ok &= same_text
    print(f"[{name}] run.c text == llama2c.py text over {steps} steps: {same_text}")
    if not same_text:
        print("  run.c :", repr(c_text[:300]))
        print("  python:", repr(py_text[:300]))

    # 2. token ids + logits from run.c's forward()
    dump = os.path.join(BUILD, f"{name}_dump.bin")
    subprocess.run([dump_bin, ckpt, tokp, prompt, str(steps), dump], check=True)
    c_prompt, c_fed, c_next, c_logits = read_dump(dump, V)
    py_prompt = tok.encode(prompt)
    print(f"  prompt tokens run.c {c_prompt} python {py_prompt}: {c_prompt == py_prompt}")
    ok &= c_prompt == py_prompt
    cache = model.new_cache(max_len=steps)
    py_fed, py_next, py_logits, token = [], [], [], c_prompt[0]
    for pos in range(steps):
        lg = model.forward(np.array([[token]]), cache, pos)[0, 0]
        nxt = c_prompt[pos + 1] if pos < len(c_prompt) - 1 else int(np.argmax(lg))
        py_fed.append(token), py_next.append(nxt), py_logits.append(lg)
        token = nxt
    py_logits = np.stack(py_logits)
    match = py_fed == c_fed and py_next == c_next
    first_diff = next((i for i, (a, b) in enumerate(zip(py_next, c_next)) if a != b), None)
    ok &= match
    d_step = float(np.max(np.abs(py_logits - c_logits)))
    batched = model.logits_for([c_fed])[0]
    d_batch = float(np.max(np.abs(batched - c_logits)))
    scale = float(np.max(np.abs(c_logits)))
    print(f"  {steps} greedy tokens identical to run.c: {match}"
          + ("" if match else f" (first difference at position {first_diff})"))
    print(f"  max |logit diff| vs run.c: step-by-step {d_step:.2e}, batched {d_batch:.2e}"
          f" (max |logit| {scale:.1f})")
    ok &= d_step < 1e-3 * scale and d_batch < 1e-3 * scale
    print(f"  generated: {tok.decode([c_fed[0]] + c_next)[:160]!r}...")
    return ok


def check_sentencepiece(name, n_stories):
    """Tokenizer.encode (run.c algorithm) vs sentencepiece on validation stories."""
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=os.path.join(llama2c.CACHE, SPM[name]))
    _, tokp = llama2c.MODELS[name]
    tok = llama2c.Tokenizer(os.path.join(llama2c.CACHE, tokp), sp.vocab_size())
    from tllm.models import eval_ppl
    stories = eval_ppl.load_stories()[:n_stories]
    bad = sum(1 for s in stories if tok.encode(s, bos=True) != [llama2c.BOS] + sp.encode(s))
    print(f"[{name}] tokenizer == sentencepiece on {n_stories} validation stories: "
          f"{n_stories - bad}/{n_stories} identical")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["stories260K", "stories15M"])
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--spm-stories", type=int, default=300)
    args = ap.parse_args()
    run_bin, dump_bin = build()
    ok = True
    for name in args.models:
        ok &= check_model(name, run_bin, dump_bin, args.prompt, args.steps)
    for name in dict.fromkeys(("stories260K" if m == "stories260K" else "stories15M")
                              for m in args.models):
        ok &= check_sentencepiece(name, args.spm_stories)
    print("ALL OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
