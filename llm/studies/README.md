# studies - ablations behind the design decisions

Offline experiments on the host (no board). Each one has a results page in
`docs/ablations/` with the question, the method, the numbers and the exact
command; this table maps scripts to pages.

| script | question | page |
|--------|----------|------|
| `classifier_quant.py <model>` | which classifier (lm_head) format: absmax / clip search / GPTQ / int8-int4 split - perplexity and argmax agreement, scored exactly as the MXU computes | docs/ablations/classifier.md |
| `draft_models.py` | which host model should draft for the 3B: agreement and simulated tokens per pass | docs/ablations/draft_models.md |
| `draft_replay.py` | the host's drafting replayed against the 3B's real board outputs: weight passes per kmax and drafting policy | docs/ablations/draft_models.md |
| `tree_replay.py` | the same with a tree of drafts per pass (best-first by the draft model's path probability, optionally sharpened; or chain + second choices): weight passes vs the chain | docs/ablations/tree_drafts.md |
| `weight_entropy.py <model>` | could an entropy coder shrink the ternary stream? | docs/ablations/weight_entropy.md |
| `model_sizes.py` | bytes per token, 8 MiB fit and streaming time for every model x format | docs/ablations/model_sizes.md |
| `vocab_prune.py <model>` | how much does pruning the classifier to frequent tokens cost? | docs/ablations/model_sizes.md |
| `verify_llama2c.py` (+ `runc_dump.c`) | does the float reference equal llama2.c's run.c token for token? | docs/models/llama2c.md |
| `python -m tllm.models.eval_ppl` | the llama2.c quantization study (the library lives in the package) | docs/ablations/llama2c_quantization.md |

Studies cache expensive intermediate results in `build/` (hidden states) and
`cache/` (results, quantized classifiers), so reruns are fast.
