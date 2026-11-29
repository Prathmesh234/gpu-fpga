"""Download the models and datasets used by the llm/ host-side studies.

Everything lands under llm/cache/ (gitignored), one directory per source.
Revisions are pinned so the numbers in docs/models/ and docs/ablations/ are reproducible.

    .venv/bin/python tllm/models/fetch.py tinyllamas tokenizer tinystories \
        tinystories-train llama2c-src
    .venv/bin/python tllm/models/fetch.py bitnet-meta bitnet-large wikitext c4
    .venv/bin/python tllm/models/fetch.py bitnet-3b        # 13.3 GB fp32

Targets:
  tinyllamas    karpathy/tinyllamas: stories260K (+tok512), 15M, 42M, 110M (.bin)
  tokenizer     llama2.c 32000-vocab tokenizer.bin (+ tokenizer.model) raw files
  tinystories   roneneldan/TinyStories TinyStories-valid.txt (19 MB)
  bitnet-meta   config/README/code (small files) of the 4 BitNet repos
  bitnet-large  1bitLLM/bitnet_b1_58-large model.safetensors (2.9 GB fp32)
  bitnet-xl     1bitLLM/bitnet_b1_58-xl weights (5.1 GB fp32)
  bitnet-3b     1bitLLM/bitnet_b1_58-3B weights (13.3 GB fp32)
  wikitext      Salesforce/wikitext wikitext-2-raw-v1 test parquet
  c4            allenai/c4 en/c4-validation.00000-of-00008.json.gz (40 MB)
  tinystories-train  first TinyStories train parquet shard (249 MB; GPTQ calibration,
                vocabulary statistics)
  llama2c-src   git clone of karpathy/llama2.c at the pinned commit (for run.c checks)
"""
from tllm import paths
import os
import subprocess
import sys
import urllib.request

from huggingface_hub import hf_hub_download

CACHE = paths.CACHE      # downloads (checkpoints, tokenizers, datasets): tllm/paths.py

# Pinned revisions (HF commit shas / llama2.c git commit) used for the write-up.
TINYLLAMAS_REV = "0bd21da7698eaf29a0d7de3992de8a46ef624add"
TINYSTORIES_REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
LLAMA2C_COMMIT = "350e04fe35433e6d2941dce5a1f53308f87058eb"
BITNET_REVS = {
    "1bitLLM/bitnet_b1_58-large": "85d047191dcb224f0e04f20d26110caaf8dc1a47",
    "1bitLLM/bitnet_b1_58-xl": "f99799ff5b55cc2dce88832644b9ff1c44f6c434",
    "1bitLLM/bitnet_b1_58-3B": "af89e318d78a70802061246bf037199d2fb97020",
    "microsoft/bitnet-b1.58-2B-4T": "04c3b9ad9361b824064a1f25ea60a8be9599b127",
}
WIKITEXT_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
C4_REV = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"

BITNET_META_FILES = [
    "README.md", "config.json", "generation_config.json", "configuration_bitnet.py",
    "modeling_bitnet.py", "utils_quant.py", "eval_ppl.py", "eval_utils.py",
    "eval_task.py", "tokenization_bitnet.py", "tokenizer.model", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "model.safetensors.index.json", "LICENSE",
]


def _local(*parts):
    path = os.path.join(CACHE, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def hf(repo, filename, local_dir, revision, repo_type="model"):
    path = hf_hub_download(repo_id=repo, filename=filename, revision=revision,
                           repo_type=repo_type, local_dir=local_dir)
    print(f"  {repo}:{filename} -> {path} ({os.path.getsize(path)} bytes)")
    return path


def fetch_tinyllamas():
    d = _local("tinyllamas")
    for f in ["stories260K/stories260K.bin", "stories260K/tok512.bin",
              "stories260K/tok512.model", "stories260K/readme.md",
              "stories15M.bin", "stories42M.bin", "stories110M.bin"]:
        hf("karpathy/tinyllamas", f, d, TINYLLAMAS_REV)


def fetch_tokenizer():
    d = _local("llama2c_tokenizer")
    for f in ["tokenizer.bin", "tokenizer.model"]:
        url = f"https://raw.githubusercontent.com/karpathy/llama2.c/{LLAMA2C_COMMIT}/{f}"
        dst = os.path.join(d, f)
        urllib.request.urlretrieve(url, dst)
        print(f"  {url} -> {dst} ({os.path.getsize(dst)} bytes)")


def fetch_tinystories():
    hf("roneneldan/TinyStories", "TinyStories-valid.txt", _local("tinystories"),
       TINYSTORIES_REV, repo_type="dataset")


def fetch_bitnet_meta():
    from huggingface_hub import HfApi
    api = HfApi()
    for repo, rev in BITNET_REVS.items():
        d = _local(repo.split("/")[1])
        present = {s.rfilename for s in api.model_info(repo, revision=rev).siblings}
        for f in BITNET_META_FILES:
            if f in present:
                hf(repo, f, d, rev)


def fetch_bitnet_weights(repo):
    from huggingface_hub import HfApi
    rev = BITNET_REVS[repo]
    d = _local(repo.split("/")[1])
    files = [s.rfilename for s in HfApi().model_info(repo, revision=rev).siblings]
    for f in files:
        if f.endswith(".safetensors"):
            hf(repo, f, d, rev)


def fetch_wikitext():
    hf("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
       _local("wikitext"), WIKITEXT_REV, repo_type="dataset")


def fetch_c4():
    path = hf("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", _local("c4_hf"),
              C4_REV, repo_type="dataset")
    dst = os.path.join(_local("c4"), os.path.basename(path))
    if not os.path.exists(dst):
        os.link(path, dst)


def fetch_llama2c_src():
    d = os.path.join(CACHE, "llama2.c")
    if not os.path.isdir(d):
        subprocess.run(["git", "clone", "-q", "https://github.com/karpathy/llama2.c.git", d], check=True)
    subprocess.run(["git", "-C", d, "checkout", "-q", LLAMA2C_COMMIT], check=True)
    print(f"  {d} @ {LLAMA2C_COMMIT}")


def fetch_tinystories_train():
    hf("roneneldan/TinyStories", "data/train-00000-of-00004-2d5a1467fff1081b.parquet",
       _local("tinystories"), TINYSTORIES_REV, repo_type="dataset")


TARGETS = {
    "tinyllamas": fetch_tinyllamas,
    "tokenizer": fetch_tokenizer,
    "tinystories": fetch_tinystories,
    "bitnet-meta": fetch_bitnet_meta,
    "bitnet-large": lambda: fetch_bitnet_weights("1bitLLM/bitnet_b1_58-large"),
    "bitnet-xl": lambda: fetch_bitnet_weights("1bitLLM/bitnet_b1_58-xl"),
    "bitnet-3b": lambda: fetch_bitnet_weights("1bitLLM/bitnet_b1_58-3B"),
    "wikitext": fetch_wikitext,
    "c4": fetch_c4,
    "tinystories-train": fetch_tinystories_train,
    "llama2c-src": fetch_llama2c_src,
}

if __name__ == "__main__":
    names = sys.argv[1:] or ["tinyllamas", "tokenizer", "tinystories"]
    for name in names:
        if name not in TARGETS:
            sys.exit(f"unknown target {name!r}; choose from {', '.join(TARGETS)}")
    for name in names:
        print(f"[{name}]")
        TARGETS[name]()
