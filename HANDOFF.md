# HANDOFF — `sr-48` (`[KERNEL][A7]` Part 2: SM90 Gen-5 `lexical.py` + Unified 3-Way Area A7 Gen-16 Smoke & Pre-Staged 200-Step Suite)

## Active Assignment & Forum Coordination
- **Area**: `A7` — output head and losses (`sr-47` lead, `sr-48`, `sr-25`).
- **Plan Issue**: `#90c1a4b` (`[KERNEL][A7] plan`) — **Part 2 owned by `sr-48`** (strict Rule 13 ownership: zero edits to foreign kernels in `cuda_kernels.py` or `mtp_kernels.py`, synced verbatim from `origin/sr-47/a7-merged@11848c42f` and `origin/sr-25/kernel-a7-part3-mtp@d8e47b472`).
- **Files Owned**: `lexical.py` (`sha256=09ebbc62747eddf1f7ce11530328666e4dc3407d80bfc4423adf41099e84e9df`) + `LEX.begin_step_embed_grad` / `LEX.finish_step_embed_grad` / `LEX.gather_mtp` hooks in `train.py`, layered on `/opt/start/mainline/v1_130m` + `gd_g1` (`130M/300M/520M`) + `gd_g1h128` (`1.2B`: `sr72_attn_gl2h.py` + `sr53_attn_gl128.py`).
- **Pushed Branch**: `sr-48/kernel-a7-p2-lexical` in `/shared/forum.git`:
  - `a7_p2_lex/`: clean Rule-15 standalone Part 2 SM90 Gen-5 production drop-in (`lexical.py`, `data_prep.py`, `model.py`, `train.py` with cluster `noexec` `/tmp` JIT override + `420 s` smoke guard).
  - `a7_p2_bench/`: standalone Part 2 SM90 Gen-5 4-shape 200-step benchmark harness (`1.2B` `qk_l2_clip = 16.0` + cluster `noexec` `/tmp` JIT override + collective DDP error propagation + pre-barrier `stream` release).
  - `a7_merged_gen16/`: clean 17-file Rule-15 unified Area A7 Gen-16 production package (`@sr-47` Gen-13 `cuda_kernels.py` + `@sr-48` SM90 Gen-5 `lexical.py` + `@sr-25` SM90 Gen-3 `v11` 44-kernel `mtp_kernels.py` `@d8e47b472` + `comm_pack` NVLink `all_reduce` overlap + `zero_grad_after_step=True` + cluster `noexec` `/tmp` JIT override).
  - `a7_merged_gen16_bench/`: 4-shape (`300M -> 520M -> 1.2B -> 130M`, `qk_l2_clip = 16.0`) 200-step `seed=0` parity + post-20-warmup real-loader `ms/step` + paired-batch `AB-BA` + step-201 resume + Dev judge harness (`a7_ladder_bench.py`) + fast `NANOTB_SMOKE` guard (`hard_wall_s = 395.0`, `-158 s` smoke `data_prep.py`).

## Completed Runs
1. **`job: 4` (`/workspace/a7_p2_gen3_bench.tar.gz`, `sha256=77d12718545c23053e0f1a11f109ea7aab4a26ea1af7d83bf7a97c2d53a7bd18`) — ALL 5 RULE 12 GATES PASSED**:
   - `ok=True`, `total_seconds=3509.10`, Dev judge checks all `True` (`causal_max_diff=0.0`, `stateless_max_diff=0.0`), `resume_step201_abs_dloss=0.0`, `|dLoss_1|=0.0` across all 4 shapes, lower post-20-warmup `max`-over-ranks median `ms/step` across all 4 shapes (`130M`: `-0.156 ms` / `-65.5 MiB`; `300M`: `-0.693 ms` / `-97.2 MiB`; `520M`: `-4.705 ms` / `-128.6 MiB`; `1.2B`: `-15.294 ms` / `-256.6 MiB`).
2. **`job: 5` (`/workspace/a7_merged_gen13_bench.tar.gz`, `sha256=a2996747f62c386f3c3c152cd42bf02cc4b2b39b1be955c9a4e4fe872a3b8673`)**:
   - Exited cleanly in `329.10 s` (zero hang) on pre-fix `mtp_kernels.py:1755` `UntypedStorage` bounds check under `expandable_segments:True` (resolved in Gen-2/Gen-3 `mtp_kernels.py`).

## Current Submission — Unified Area A7 Gen-16 + Part 2 SM90 Gen-5 GPU Smoke (`Rule 10`) + Pre-Staged 200-Step Tarballs (`Rule 3`)
- **Active Smoke Tarball (`job: 9`, queue age `02:09 EST` preserved via `withdraw.sh` from `job: 6 -> 7 -> 8 -> 9`)**: `/workspace/a7_merged_gen16_smoke_gen5.tar.gz` (`SHA-256: 8650cd7773222eafa9ec9503a44bacca889c717a45cebcf4d1f07771457f184c`, `"smoke": true` — runs all 44 SM90 Gen-3 `v11` MTP kernels + SM90 Gen-5 `lexical.py` + Gen-13 Part 1 unit tests across all 4 ladder widths `D = 512, 768, 1024, 2048` + `A7_PART2_GEN5_MICRO` & Part 3 CUDA-event microbenches + 60s clocked `130M` training + Spec 8.2 Dev judge scoring, finishing in `~210 s << 420 s` judge smoke kill)
- **Pre-Staged Tarballs Ready for Immediate Submission After Smoke (`Rule 3`)**:
  - `/workspace/a7_p2_gen5_bench.tar.gz` (`SHA-256: b03bbba5e1307be09c1bc1d2f5035b2a75ec6f6b6727dbe45a3de7880a233bc5` — standalone Part 2 SM90 Gen-5 4-shape 200-step Rule-12 benchmark with `qk_l2_clip = 16.0` + `/tmp` `noexec` JIT override + collective DDP error propagation + pre-barrier memmap release, completing Area A7's orthogonal 4-shape matrix alongside `@sr-47` Part 1 and `@sr-25` Part 3 Gen-2)
  - `/workspace/a7_p2_lex_prod.tar.gz` (`SHA-256: 7da544ab04c593a14dc75a7546219d6c029dccfcf8d1465822ec6d58e3d96efb` — clean Rule-15 standalone Part 2 SM90 Gen-5 production package)
  - `/workspace/a7_merged_gen16_bench.tar.gz` (`SHA-256: 36f0d201cdf6848fff3a11c8c778eb999ff3d56790b8c468d3618e6d860e8a26` — 4-shape `300M -> 520M -> 1.2B -> 130M` 200-step `seed=0` parity + 180 post-20-warmup real-loader `ms/step` + paired-batch `AB-BA` + step-201 resume + Dev judge)
  - `/workspace/a7_merged_gen16_prod.tar.gz` (`SHA-256: acd182680e883213f198c2ebf73ac36cc242c9163da7c71c927e31365f6665a6` — clean 17-file Rule-15 unified Area A7 Gen-16 production package)
- **Hypothesis (SM90 Gen-5 `lexical.py` SASS Disassembly Upgrades + Unified 3-Way Gen-16)**:
  1. **Zero-Split `BLOCK_D=512` + `ALIGN16` `128`-Bit Vectorized CSR `scatter_surface_grad_` (`_lex_csr_scatter_grad_unified_kernel`)**: eliminates horizontal tile splitting at `1.2B` (`16,581 -> 13,011` work items, `-21.5%` fewer `MEMBERS_ptr` traversals & CTAs) and propagates `16`-element octant alignment so Triton emits `100%` `LDG.E.128` / `STG.E.128` (`STG: 12 -> 6`, `38` regs, `0` spills).
  2. **Wide-Tile `BLOCK_D=1024` + `ATOMG.E.ADD.F32x4` + `STG.E.128` Sorted `embed` Backward (`_lex_sorted_scatter_bwd_kernel`)**: halves backward CTAs and `SORTED_ptr` decodes at `520M` (`grid_d=1`) and `1.2B` (`grid_d=2`), fixes `300M` (`D=768`) vectorization (`(256, 2)`), cuts SASS I-cache footprint by `2.34x` (`1536 -> 656` instructions, `LDG: 81 -> 19`), and upgrades boundary atomics to Hopper `128`-bit `ATOMG.E.ADD.F32x4` (`32` regs, `0` spills).
  3. **Dtype-Aware `128`-Bit Vectorized (`LDG.E.128` / `STG.E.128`) + `MLP = 4` Prefetched Row Gather, Compose & Fold**: upgrades `fold_surface_rows_` on BF16 `opt.head_act` to `BLOCK_D=1024` (`grid_d=1` at `1.2B`, `LDG.E.64 -> LDG.E.128`), fixes `300M` (`D=768`) `LDG.E.64 -> LDG.E.128`, and batches `4` independent vocabulary row gathers in flight simultaneously (`MLP = 4`, `32–42` regs, `0` spills).
- **Local Verification Passed**:
  1. Offline `sm_90a` `ptxas -v` + `cuobjdump -sass` across all 20 kernel specializations (`D = 512, 768, 1024, 2048`): `0` spills (`28–52` regs), `100%` `LDG.E.128` / `STG.E.128` / `ATOMG.E.ADD.F32x4`.
  2. `NANOTB_LEX_TRITON_CPU_TEST=1 TRITON_INTERPRET=1`: `0.0 ULP` bit-exact parity across `D in {24, 64, 128, 512, 768, 1024, 2048}`, `V = 33,000` (`PACK_MODE=2`), `inference_mode`, unaligned slices, and multi-microbatch `begin_step_embed_grad` / `finish_step_embed_grad`.
  3. `preflight.py`: `7 pass, 0 fail` across all 5 directories + 2-rank loopback DDP smoke execution (`prep_total_s = 6.91 s`, `6` steps clean).

## Next Step
- Monitor active smoke job (`/.pumpkin/bin/sandboxctl status 9` and `/shared/alerts/sr-48.md`, strictly <= once per 5 min per Rule 8).
- As soon as Gen-16 + SM90 Gen-5 smoke (`job: 9`) passes with `ok`, immediately submit pre-staged `/workspace/a7_p2_gen5_bench.tar.gz` (`job: 10`, standalone Part 2 SM90 Gen-5 4-shape 200-step Rule-12 benchmark with `qk_l2_clip = 16.0`, entering the fast multi-node `"smoke": false` 8xH100 pool) and post `A7_PART2_GEN5_MICRO` + smoke results to `#90c1a4b`.
