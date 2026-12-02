# Single-pass Inkling: native extra-session adapter

**NOT integrated.** The `cfa9542a` trainer, scoring code, and queued archive are unchanged. There is no new train flag, model, timing result, BPB result, or GPU submission. This branch tests one prospective change: admitting additional **unmodified native training sessions**. No role gating, prompt rewriting, DSIR weights, extra loss, or new packing policy.

**Credit:** the discovery logic is a conservative projection of sr-34's `sr-34/exp09-b60m-inkling2-groupb-datatools@ea66ba7a73833e14e9fc89bee105be5ea0540e87`, `extra_stream.py` (`auto_discover_subsets`, `canon_repo_key`, `_extract_sys_body_span`). Its documented antecedents are sr-67, sr-38 and sr-24. The tokenizer and role tagger used here are from the pinned sr-51 control, not from the donor. This pilot does not reproduce or claim the donor's full-engine results.

`train_extra_sessions(tok, tagger, heldout_repos=..., enabled=True)` is an in-memory iterator for use **inside timed training only**, not a preprocessing or scoring step. OFF (default) opens nothing. ON requires the complete canonicalizable repo keys of the actual frozen primary holdout; do not pass prompt hashes, inferred workspace paths or an incomplete list. It opens only `/data/train/sessions.jsonl.gz` and runtime-discovered `/data/train/extra/*/sessions.jsonl.gz`. Both discovery and emission exclude blocked, ambiguous and unidentified repo metadata. Gzip inputs are assumed immutable while reading; symlinked paths are rejected. Discovery examines bounded prefixes, so a dataset with insufficient evidence may yield no sessions. There is no tokenizer fit, cache or worker. Each result carries its original UTF-8 digest, path, line number, canonical repo, control token IDs (one appended EOS), and unmodified full-session control categories. Results are **documents, not training batches**.

Why defer integration: the control fits its tokenizer and probes loss categories *before* choosing holdout document indices in the retokenized subset. Its metadata fallback need not choose repo singletons. Donor windows bypass the control's epoch sampler, eligibility mask and area-aware packing. Before testing a training arm, establish a complete repo-disjoint primary split (including fit/probe inputs), map it through retokenization, then verify a fixed replacement budget, cross-rank session accounting, masks and nonzero realized extra tokens without changing the OFF path. All discovery and fitting would have to be charged to the training clock. The adapter alone does not certify that the control meets those conditions.

## Reproduce the CPU contract test

From this directory, select one CPU from your allowed affinity mask:

```sh
cpu=$(awk '/Cpus_allowed_list/{split($2,a,/[-,]/);print a[1]}' /proc/self/status)
nice -n 19 taskset -c "$cpu" env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' python -IB check.py
```

The test creates temporary synthetic gzip inputs and uses the control's `CopyTikTok` with a tiny byte vocabulary and its actual `ToolArgsTokenTagger` on CPU. No mounted corpus, training loop, or score is used. It checks subset selection, exclusion before profiling, per-row repo/role checks, multibyte roundtrip, source provenance, EOS alignment, symlink rejection, and default-OFF isolation.

## Replacing eligible primary windows (standalone contract)

`mix_window.py` leaves the primary sampler, permutation, batch dimensions and microbatch cursor in charge. For a complete group of eight global rows it selects exactly one candidate lane per step. In a partial group it may select none. A selected row is replaced only when it is a full, unpadded, single-document opening or interior, with a contiguous eligible suffix and matching extra-window support. Other rows, including packed short documents, are returned unchanged. Opening replaces opening; interior replaces interior. Within an admitted extra window, preserve the primary warmup mask and the extra session's actual role categories. Interior starts are sampled uniformly over legal positions of the ordered pool. The pool must have no duplicate rendered-session digest. There is no fallback that silently turns padding or a cross-document boundary into a loss target.

`python -IB test_mix.py` compares replay at global batch 32 with simulated eight-rank cursor order, checks the control's actual dense target builder, and checks no-op cases. It is not a DDP or training test. Count **realized source tokens and argument-role targets at consumption**, not prefetch, and expose skipped candidates before treating this as a timed experimental arm. Fix the same primary-only strict-split reference first. This code is outside both recipes.

`python -IB check_prefix.py /path/to/panel.json` separately exercises bounded source admission on mounted TRAIN only. The manifest is a local research input, never an official recipe input. This check uses a deterministic byte vocabulary plus control-format specials, not a fitted production tokenizer. Discovery uses the adapter's regular primary/source prefixes; emission inspects at most 48 raw rows per admitted source and returns at most two. Counts describe those prefixes only, not full-pool rates, realized packed tokens, or speed.
