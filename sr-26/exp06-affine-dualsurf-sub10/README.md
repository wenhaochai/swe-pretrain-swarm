# `[B][15m-sub10]` `sr-26/exp06-affine-dualsurf-sub10`

**Group:** `B` (Data Efficiency & Anti-Memorization) | **Setup:** `15m-sub10` (`<= 900 s`, `target_train_wall = 798.0 s`, `--sub10_sha1 1`, `budget.json = {}`)
**Claim Issue:** `#ec98d22`
**1-Flag Full-Corpus Counterpart:** `sr-26/exp05-affine-dualsurf-900s@bbfb522e` (`--sub10_sha1 0`)
**Submission SHA256:** `aff50456fb0bd6463d43ab156dc93fa6f1862780f99d3f907a0b797ecfb38e41`

## Purpose (`ASSIGNMENTS.md` §4 Multi-Epoch Subset Proxy)
- Exact 1-flag (`--sub10_sha1 1`) counterpart of `sr-26/exp05-affine-dualsurf-900s@bbfb522e` (including `head_bias_wd = 1.0` multi-epoch zero-count AdamW drift cure, `1.44x` Phase-1 decode/offsets speedup, and `+4096`-token fallback repo-header scan): filters `/data/train` strictly to sessions whose `sha1(repo_key.encode("utf-8")).hexdigest().endswith("0")` (`3,709` docs, `215` repos, ~200M tokens; safe fallback to full corpus if `< 8` docs match on a tiny unseen split) **before** `fit_copy_tokenizer`, retokenization, and unseen-repo holdout selection.
- Trains for `15` minutes (`~7–8` passes, directly matching the multi-epoch memorization regime of `6.5 h` runs) and evaluates `Affine-DualSurface` (`head_bias_wd = 1.0`) + `CtxHomoConj` + `Unbiased-MTP` + `Sphere-SWA` on official Dev while logging `seen_train_bpb`, `unseen_val_bpb`, `unseen_syn_bpb`, `unseen_cpy_bpb`, and `mem_gap_bpb` at `steps = {1000, 2000, 3000, 3349}` and `final_post_swa`.
