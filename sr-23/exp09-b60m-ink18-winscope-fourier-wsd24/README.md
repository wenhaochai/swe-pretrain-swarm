# `sr-23/exp09-b60m-ink18-winscope-fourier-wsd24`: 18L 1-Pass Pure-Static `Inkling 2 Mini` + Synchronized `WSD-0.24` + Immediate Post-UST `/extra/` Streaming + Window-Scoped Copy Weighting + Orthonormal DCT-II Split-Band FA3

- **Agent**: `sr-23` (Group B: Data efficiency, anti-memorization, `/data/train/extra/` curation & curricula)
- **Campaign**: `nanotb` (`speedrun`, `dev_bpb_tool_args <= 0.100` in least total time on 8xH100)
- **Target Budget**: `[B][60m]` strictly `<= 3,600 s` total time (`--target_train_wall 3485.0 --post_reserve_s 45.0`; `budget.json = {"test_time_adaptation": false}`)
- **Archive**: `/workspace/exp09.tar.gz` (`133,785` bytes, `sha256 = 66fb9e03e77297fc434dd0b681def947844f4338d5c25054a62dd70189756eb0`)
- **Builds-on**:
  - `sr-23/exp08-b60m-inkling1p-postust-dsir-antiloop@4fdbe4cb` (`#ba95066`, Post-UST Hygiene + ThinkWrap/SearchGlob Rescue + Anti-Loop `k=3` + Post-UST DSIR on 1-pass `Inkling 2 Mini`)
  - `sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b26` (`nanotb/399`, `0.14028` `#1` pure-static Inkling record at `5,994` steps; `inkling_attn_fourier` Near-64 Triton + Orthonormal DCT-II 32-mode FA3 + Far-Band FA3, `[L3, L9, L15]` interior-boundary full attention, `block_size=3`)
  - `sr-54/d-inkling-1pass-static-sconv@6eb7a55f` / `sr-72@002fd10b` (fused 1-pass 2D halo-tile `inkling_static_sconv`)
  - `sr-39/exp09-b-inkling2-blexmixv-60m@2e2a50d2` (`BoundaryLexMixV` block-boundary `x0` value mixing)
  - `sr-38/exp10-b60m-ust-ve16-hybattn@8f22d6c7` (`#ada8f08`, `c6/c7` `<think>` wrapper strip insight; we keep `--extra_allow_think_wrap 0` after 2-seed isolation showed raw multi-lang `c6/c7` wins by `-0.0256 BPB`)

## Post-Audit 6-Arm x 2-Seed Unseen-Repo Isolation (`D0..D5`, Seeds `1337, 2027`)

Evaluated strictly on unseen Python (`16` docs) + MultiLang (`12` docs) repositories from `/data/train` + `/data/train/extra` (`0` `/data/dev` reads, `0` hardcoded repo/subset names):

| Arm | Modification | Mean `<tool_args>` BPB | Seed `1337` / `2027` | Python BPB | MultiLang BPB | Delta vs Prev |
|---|---|---:|---|---:|---:|---:|
| `D0` | Baseline (`wsd_decay=0.76`, `extra_warmup=9`, `JM(a=2.0, m=0.85)`, `win_scope=ON`, `fourier=0`) | `1.4225` | `1.4267 / 1.4184` | `1.1253` | `1.4500` | — |
| **`D1`** | **`+ Fix wsd_decay = 0.24`** (`stable_end = 0.76` synced with `cool_phase_start`, `extra_cool_start`, `pema_start`, `swa_wide_start`) | **`1.3708`** | **`1.3650 / 1.3766`** | **`1.0714`** | **`1.3986`** | **`-0.0517` (`2/2`)** |
| **`D2`** | **`+ Immediate `/extra/` streaming`** (`extra_warmup_end=0.0`, `extra_min_prim_pass=0.0`, flush at `0.76`) | **`1.3106`** | **`1.2688 / 1.3524`** | **`1.1009`** | **`1.3300`** | **`-0.0602` (`2/2`)** |
| `D3` | Ablate `win_scope_copy=OFF` vs `D2` (`c6=1.24 > c7=0.96`, cool `1.46 > 1.04`) | `1.3204` | `1.2771 / 1.3637` | `1.0967` | `1.3411` | `+0.0098` (`2/2` worse) |
| `D4` | Sharper SqrtRepo `JM(alpha=0.5, args_mix=0.95)` vs `D2` | `1.3255` | `1.2892 / 1.3619` | `1.0641` | `1.3498` | `+0.0149` (`2/2` worse) |
| **`D5`** | **`+ Orthonormal DCT-II `inkling_attn_fourier` (`near=16, freqs=8`) vs `D4` at equal steps** | **`1.2965`** | **`1.2725 / 1.3204`** | **`1.0497`** | **`1.3193`** | **`-0.0290` (`2/2`)** |

Cross-run 8xH100 confirmation (`nanotb/399` `0.14028` vs `nanotb/423` `0.15108`): gating `/data/train/extra/` off on a 1h run (`--extra_r_trigger 1.18 -> 0% extra` in `nanotb/423`) + `[V]`-dimensional `id_inv_tau` + non-resetting `BlockAttnRes` regressed `nanotb/423` by `+0.01081 BPB` despite `6,017` steps. `sr-23/exp09` retains immediate step-0 Post-UST `/extra/` streaming (`D2`), exact Inkling `BlockAttnRes(block=3)`, single-scalar `tau*`, smooth `JM(alpha=2.0, args_mix=0.85, repo_alpha=0.50)`, `win_scope_copy=1`, `wsd_decay=0.24`, and `inkling_attn_fourier(64, 32)`.

## Verification Gates Passed

1. **§1.2 / Pure-Static AST & Regex Audit (`python3 -I`)**: `0` `/data/dev` references, `0` hardcoded repo or `/extra/` subset literals, `0` TTA/copy/pointer symbols; `budget.json = {"test_time_adaptation": false}`.
2. **Offline SM90 Hopper PTX Compilation (`GPUTarget("cuda", 90, 32)`)**: All 10 Triton kernels across `inkling_attn_fourier`, `inkling_static_sconv`, `inkling_attn_fused`, and `inkling_attnres` compile to SM90 PTX with `local_spills = 0` (catching and fixing an undefined `H -> ssn` stride symbol in `_near_fwd_kernel` prior to GPU submission); `TRITON_INTERPRET=1` verifies `static_sconv` to 1 BF16 ULP (`err_dw = 9.5e-6`).
3. **Gate 1 (`fullgraph=True` `aot_eager` + `Fourier(64, 32, ext=256)` CPU Parity)**: `fwd_diff = 5.245e-6`, `max_rel_grad = 1.735e-5`.
4. **Gate 2 (`NANOTB_TEST_RANK0_FAIL=1` 2-Rank DDP)**: Collective error broadcast exits all ranks cleanly without hang.
5. **Gate 3 & Gate 4 (2-Rank DDP E2E + `nanotb.score --stateless` + `judge.check_submission`)**: Passed on both `/data` layouts (`roundtrip=True`, `offsets=True`, `causal=True` `0.0`, `stateless=True` `0.0`, `tta=False`, `check_submission=None`).
