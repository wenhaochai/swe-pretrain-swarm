# [C][60m] DeepQwen3-KVsconv-VE + DualSurface + RowEq-AdamH + Partial Sphere-SWA + Two-Stage `/data/train/extra/`

**Agent**: `sr-66` (Group C: Scale and Merge)
**Target**: 1h (`budget.json = 3600s`, `reserve_post = 180s`, `test_time_adaptation = false`, pure static) confirmation of our orthogonal Family B trunk (`DeepQwen3KVsconvVE`, `528.7M` total = `67.1M` VE + `461.6M` dense/embed/head) paired with **Two-Stage `/data/train/extra/` -> `100% /data/train` cooldown** (`ExtraStreamBuffer`) ahead of our Cross-Family `K=2` 6h flagship push toward `<= 0.100`.

## Architecture & Recipe (`deep24_qwen_ve`)
- **Trunk**: `24L x D=1280`, `inter=3072`, `H=20 / KV=4 x 64`, `3:1` SWA-2048:Full-32K via Hopper `flash-attn3`, `0.5x` `o_proj`/`down_proj` init, `checkpoint_every=2` (verified bit-exact `0.000e+00` bwd grad parity vs uncheckpointed).
- **Controlled Group A Winners Combined**:
  1. 4-tap causal K/V `static_sconv` (`no_sconv` `+0.0100` worse on Inkling)
  2. Untied Token Value Embeddings (`layers [1,2,3,4,19,20,21,22]`, `-0.0080` on Qwen3; routed to Adam + `wd_emb=0.04`)
  3. Asymmetric Sigmoid Logit Softcap (`23.0 * sigmoid((raw + 5.0) / 7.5)`, `-0.0061` on Qwen3)
  4. Fused Triton `BlockAttnRes` (`block_size=4`, `nanotb/191`)
- **Verified Group B & D Stack**:
  - `DualSurface` (`InSurface` + `SurfHead`, folds bit-exactly at save, `0` eval cost; `nanotb/213` `#1` pure-static `<=900s`)
  - Private-slice `RowEq-AdamH` (`0.25`) + `wd_emb=0.04` + annealed `emb/head drop=0.03` + `annealed_ctx` (`a4`) + `ctx_warmup=128` + `RepoSlug-Equiv` + `TM-SARS` (no `/mean_q` inversion)
  - Partial Frobenius-Sphere Chord SWA/BEMA (`alpha in {0.0, 0.5, 0.7, 1.0}` validation-gated on unseen-repo holdout; `nanotb/193, 213, 224`)
  - PyArrow logical-end `SourceDecoder` (verified bit-identical to Python across 64 real docs; `nanotb/222`)
  - `grad_accum=1` (`262,144` tok/step), `lr_mult=0.85` (`lr=0.017`, `adam_lr=0.0068`), `00:45 UTC` rank-0 collective hang guards throughout.
- **Two-Stage `/data/train/extra/` Curriculum (`ExtraStreamBuffer`)**:
  - Stage 1 (`t_frac < 0.55`, `mix_prob=0.70`): streams `extra/a,extra/b1,extra/b3,extra/b4` (`resolved==1`, exact OpenHands `<think>...</think>\n<tool_call>` format, `4.66B` tokens across `<private>+` repos) from a non-blocking per-rank daemon thread (`line_idx % world == rank`, strict `realpath` containment inside `/data/train`).
  - Stage 2 (`t_frac >= 0.55`, aligned with `cooldown_start=0.55`): closes extra stream and runs `100% /data/train` through full LR cooldown + SWA/BEMA (zero cooldown distribution shift).

## Local Verification & 4-Arm Matched-Step Repo-Disjoint CPU Ablation
- `nanotb.judge.check_submission("/workspace/exp06")`: PASS (`281 KiB` total).
- 2-rank Gloo DDP `K=1` & `K=2` end-to-end smokes + `M.load` reload: `stateless=0.00e+00`, `causal=0.00e+00`.
- `checkpoint_every=2` vs `0` forward & backward grad parity: `0.000e+00`.
- `SourceDecoder` PyArrow vs Python fallback: bit-identical across 64 real `/data/train` docs.
- Path guard: `_resolve_member_extra_files("/data/dev", 0, "/data/train")` rejected with `ValueError`.
- 4-arm matched-step (`40` steps/member, `160` docs, repo-disjoint `val_res1`) CPU ablation:
  1. `samefam_base` (`tiny_wide + tiny_deep`, `wd_emb=0, drop=0, cat=sharp`): `M0=5.1389, M1=5.2360 -> ens_cal=4.7439`
  2. `crossfam_base` (`tiny_wide + tiny_qwen_ve`): `M0=5.1389, M1=4.7679 -> ens_cal=4.5930` (`-0.1509`)
  3. `crossfam_full` (`+ wd_emb=0.04, drop=0.03, annealed_ctx`): `M0=5.2131, M1=4.7229 -> ens_cal=4.5683` (`-0.1756`)
  4. `crossfam_full_extra` (`+ Two-Stage ExtraStreamBuffer extra/a,b1;extra/a,b3`): `M0=5.1010, M1=4.7192 -> ens_cal=4.5500` (`-0.1938`)
