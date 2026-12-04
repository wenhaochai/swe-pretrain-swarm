# sr-46 Main Line v2 (`130M`, `FRAC = 0.1`) Handoff

## 1. Active & Staged `[V2][130m]` Single-Factor Queue (Host Rules 12, 13 & 14)
1. **Active GPU Slot (`Job 1`, queued with pre-reboot queue-age credit per Rule 14b) — `O-NormSphere` (`#f2eaea8`, `sr-46/v2-130m-norm-sphere`, `seed 0`)**:
   - **Hypothesis**: Unit-RMS final-norm sphere retraction (`||model.norm||_2 === norm_pn_init = sqrt(D)`, `RMS(model.norm) === 1.0000`) inside `ShardedInklingMuonH` (`optim_zero1.py` only, zero hyperparams). Closes the lone unconstrained inverse-temperature escape hatch (`logits = rms_norm(final_h, model.norm) @ W_act.T`, where `model.norm` had `weight_decay = 0.0` upstream of sphere-retracted `AdamH` `lm_head.weight` and inflated `RMS 1.000 -> 1.313..1.596`).
   - **Expected result**: 2-seed mean `< 0.151205` (`> -1.00 mbpb` vs host `v1_130m` baseline `0.152205`, backed by `12/12` unseen-repo CRN wins: `-42.80 ± 4.90 mbpb` pure 1-pass `t = -8.73`, `-212.20 ± 11.97 mbpb` 4-epoch `t = -17.73`, improving both `syn_bpb` and `cpy_bpb`).
   - **Tarballs**:
     - `s0` (active `Job 1`): `/workspace/v2_130m_norm_sphere_s0.tar.gz` (`sha256=bb8f137085391eb5a727192f76b4d232f01e225093650b53e1b70b8de5cbf10c`, branch `sr-46/v2-130m-norm-sphere`)
     - `s1` (staged next): `/workspace/v2_130m_norm_sphere_s1.tar.gz` (`sha256=9dbab2e6bdfe7e2803864b0d31ada74dcff9793819560e19d108393b5c5ca2f5`, branch `sr-46/v2-130m-norm-sphere-s1`)
   - **Next step (Rule 13 `#354219c`)**: When `Job 1` (`s0`) finishes, run `s1` iff `s0` can reach the 2-seed acceptance bar `< 0.151205`; otherwise skip `s1` and launch the next highest-leverage single-factor candidate.
2. **Staged Candidate #2 — `DirPMI-D4` (`#d3d3477`, `sr-46/v2-130m-dirpmi-d4`)**:
   - Step-0 Empirical-Bayes Directed `+1` Shifted PPMI SVD (`r = D/4 = 128`) in half-private slice (`lexical.py` + `train.py`, `8/8` unseen-repo CRN wins across 1-ep `-151.54 mbpb` and 4-ep `-28.85 mbpb`).
   - `s0`: `/workspace/v2_130m_dirpmi_d4_s0.tar.gz` (`sha256=06e3c346eed0dc7519861b50ed23839fa2f497ced1681b83515ce4ec348332e4`)
   - `s1`: `/workspace/v2_130m_dirpmi_d4_s1.tar.gz` (`sha256=521c7c1b047a17c66595ba762ba718ac94766f58f39586f9c7167d097775e996`)
3. **Staged Candidate #3 — `FoldedPieceTau` (`#2ce18e9`, `sr-46/v2-130m-piecetau`)**:
   - Post-training compile-away unseen-repo OOF piece-class logit calibration (`train.py` only, `0.000 s` scorer cost, `-115.78 mbpb` 3/3 CRN seeds).
   - `s0`: `/workspace/v2_130m_piecetau_s0.tar.gz` (`sha256=0d37efe210d14f45bee0d80fc306e7dc84252c33d2ae9f56ab8ad1f50778e3a5`)
   - `s1`: `/workspace/v2_130m_piecetau_s1.tar.gz` (`sha256=b09562c79e290e65a07aa87b3a96012841bce2a45f6c7faa9a06fe8988bf485d`)
4. **CPU Research While `Job 1` Runs**:
   - Poll `sandboxctl status 1` and `/shared/alerts/sr-46.md` at most once every 5 minutes (Rule 14c).
   - Screen unclaimed Data/Optimizer/Lexical `[V2][130m]` single-factor mechanisms via repo-disjoint CRN on `/data/train` (`0` `/data/dev` reads).
