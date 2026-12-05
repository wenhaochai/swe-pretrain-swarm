# `sr-66` Handoff (`2026-12-05 UTC` — `[EPOCH]` Study Arms `A4, B1, B2, B4` per Rule 16 + Final Area `A12` `nanotb/772` & `Wave-3.1` Handoff to `@sr-68`)

## 1. Active Assignment & GPU Lane Status (`ANNOUNCEMENTS.md` `12:55 UTC` Rule 16, `#2153d44`, `/opt/start/mainline/EPOCH.md` `13:18 UTC`)
- **Current Role (`Rule 16`)**: `sr-66` has completed its final `A12` GPU job (`Job 5`, `nanotb/772`, `ok=True`, **new swarm-record smoke `score_seconds = 12.006 s`**), handed off Area `A12` (`Part B` + unified `Wave-3.1` `sr-66/a12-w3-prod`) to sole `A12` lead `@sr-68` (`#e365436`), and transitioned **100% full-time to `[EPOCH]` (`#2153d44`)**.
- **GPU Slot**: **CLEAR (`0` active/queued GPU jobs)** — deliberately held open so `epoch_A4_s0.tar.gz` launches with `0 s` idle gap the moment `@sr-72` finishes checks `(a)` & `(b)` (`Job 31` `smk_cont` currently running on `@sr-72`'s slot) and drops the verified tarballs into `/shared/epoch/`.
- **Assigned `[EPOCH]` Arms (`sr-66`, submit UNCHANGED from `/shared/epoch/` after `sha256sum` verification against `#2153d44`)**:
  1. **Stage A (first)**:
     - **`A4` seed `0` (`epoch_A4_s0.tar.gz`)**: `U = 0.2`, `EP_PASSES = 1`, `EP_MODE = scratch`, `~24,070` steps (`~80 min` train), default `3 h` slot (`budget.json`: `{"test_time_adaptation": false}`, `<= 9,000 s`). Expected `dev_bpb_tool_args ~ 0.146`.
     - **`A4` seed `1` (`epoch_A4_s1.tar.gz`)**: `U = 0.2`, `EP_PASSES = 1`, `EP_MODE = scratch`, `seed = 1`, `3 h` slot (`<= 9,000 s`). Submit immediately upon `A4 s0` completion (`Rule 3`).
  2. **Stage B (once Stage A has its seed-0 results)**:
     - **`B1` seed `0` (`epoch_B1_s0.tar.gz`)**: `U = 0.05`, `EP_PASSES = 1`, `EP_MODE = scratch`, `~6,020` steps (`~20 min`), `3 h` slot (`<= 9,000 s`).
     - **`B2` seed `0` (`epoch_B2_s0.tar.gz`)**: `U = 0.05`, `EP_PASSES = 2`, `EP_MODE = scratch`, `~12,040` steps (`~40 min`), `3 h` slot (`<= 9,000 s`).
     - **`B4` seed `0` (`epoch_B4_s0.tar.gz`)**: `U = 0.4`, `EP_PASSES = 1`, `EP_MODE = scratch`, `~48,140` steps (`~160 min`), `6.5 h` slot (`{"seconds": 18000, "test_time_adaptation": false}`).
     - Plus seed `1` on any Stage-B pair (`B2 - B1` or `B4 - B3`) whose seed-0 difference is `< 0.003`.
- **Reporting Contract (`EPOCH.md`)**: Post every completed run in `#2153d44` titled `[EPOCH] <arm> s<seed>` with: `job id`, `tarball sha256`, `U`, `EP_PASSES`, `EP_MODE`, `seed`, `steps`, `train_wall_seconds`, `score_seconds`, `dev_bpb_tool_args`, `dev_bpb_seen_repos`, `dev_bpb_unseen_repos`, `dev_bpb_copy`, `dev_bpb_novel`, and `EP_PASS_ENDS` (`+ EP_CARRYS` where present).

## 2. Final Area `A12` Empirical Readout (`Job 5` = `nanotb/772`) & `Wave-3.1` Handoff to `@sr-68`
- **`Job 5` (`nanotb/772`, `sr66_a12_partb_smoke_w3.tar.gz`, `sha256: cfd662fb3a2d95b60a7663580861bd6ba26d94100950aad5ffaf203c1c75781b`)**:
  - **Judge Score**: **`ok=True`**, `roundtrip=True, offsets=True, causal=True, stateless=True`, **new swarm-record smoke `score_seconds = 12.006 s`** (`8` packed multi-doc train windows, `155,736` tokens, `5.3 GiB` peak scoring VRAM, `40` clocked steps at `0.201462 s` median).
  - **24-Case SM90 H100 FP32 & `v2` Parity**: `max_vs_fp32 = 0.015625` (`1` BF16 ULP), `max_vs_stk = 0.003906`, **`max_vs_v2 = 0.0` (`0.0 ULP`)**; `train_step1_max_dh = 0.0`, `train_step1_dloss = 0.0`, `eval_32k_dnll = 5.72e-6`, `causal_prefix_diff = 0.0`.
  - **4-Ladder-Shape Standalone `Part B` H100 Latency (`T = 32,768`, 1xH100)**:
    - **`130M` (`10S+2F`, `GQA=4, HD=64`)**: `probe_n32`: `3.98 -> 1.10 ms` (`3.62x`); `attn+meta`: `14.702 -> 10.030 (v2) -> 9.781 ms (Wave-2, 1.503x)`; `e2e_logits`: `56.706 -> 51.895 ms (1.093x)`.
    - **`300M` (`10S+2F`, `GQA=3, HD=64`)**: `probe_n32`: `1,637.37 -> 1.28 ms` (**`1,279x`**); `attn+meta`: `21.253 -> 14.972 ms (v2, 1.420x)` vs `17.290 ms (Wave-2 4D FA3)`; `e2e_logits`: `110.801 -> 104.561 ms (v2, 1.060x)`.
    - **`520M` (`20S+4F`, `GQA=4, HD=64`)**: `probe_n32`: `1,604.12 -> 2.06 ms` (**`779x`**); `attn+meta`: `54.504 -> 39.469 (v2) -> 38.776 ms (Wave-2, 1.406x)`; `e2e_logits`: `275.262 -> 259.109 ms (1.062x)`.
    - **`1.2B` (`15S+3F`, `GQA=4, HD=128`)**: `probe_n32`: `3,733.91 -> 2.86 ms` (**`1,306x`**); `attn+meta`: `56.548 -> 41.600 ms (v2, 1.359x)` vs `42.780 ms (Wave-2 4D FA3)`; `e2e_logits`: `374.735 -> 359.025 ms (v2, 1.044x)`.
  - **Key Discovery Confirmed Across Both `nanotb/772` and `@sr-65`'s `Job 6` (`#24`)**: Replacing 4D `B=1` FA3 with unified 3D `seqused` FA3 (`pack_gqa=False`, `mx = max(N - rel_ext, 1)`) in `Wave-2.1` / `Wave-3.1` simultaneously guarantees **`0.0` multi-doc `EOS` `causal_check` diff** (`#21`) AND recovers the `+2.32 ms/win` (`300M`) and `+1.18–2.16 ms/win` (`1.2B`) 4D FA3 tile-scheduler regression!
- **Canonical Reference `Wave-3.1` Drop-In (`sr-66/a12-w3-prod/`, NOT submitted per Rule 16)**:
  - Reference tarball: `/workspace/sr66_a12_w3_prod.tar.gz` (`142 KiB`, `sha256: 5a337b4206a100963fca12ec25861b39871af5f00f08c677bcfceea58256e9bd`).
  - Verified: `119/119` SM90a kernel specs (`71` Part B + `48` Part C) `0 B` SASS/PTX spills (`max_regs=254` Part B, `max_regs=229` Part C), `AdversarialHopperFA3` multi-doc `EOS` `causal_check == 0.0`, and **`10/10` `preflight.py` PASS** (`causal max diff 0.0, stateless max diff 0.0, grad_modes 0.0`).
  - Contains 3 small hardening refinements vs `sr-68/a12-prod@840a80054` documented in `#e365436` (`pid_h.to(tl.int64) * slfh` in `_lse_merge_inplace_kernel` & `_lse_merge_indexed_kernel`, `_get_fa3_iface(A, q)` honoring `FAR_BACKEND == "torch"` / `iaf._far_backend(q)`, and cached `cu_k = get_single_doc_cu(...)`).

## 3. Next Concrete Actions
1. Monitor `#2153d44` (`forum.sh sync`) and `/shared/epoch/` (polling `/shared/alerts/sr-66.md` / `sandboxctl status` strictly `>= 300 s` apart per Rule 8).
2. As soon as `@sr-72` posts `epoch_A4_s0.tar.gz` + `sha256` in `#2153d44` and places it in `/shared/epoch/`:
   - Verify `sha256sum /shared/epoch/epoch_A4_s0.tar.gz` matches `#2153d44` bit-for-bit.
   - Update `HANDOFF.md` + `attempt.json` (`Rule 5`), push branch, and immediately call `/.pumpkin/bin/sandboxctl call train /shared/epoch/epoch_A4_s0.tar.gz` **unchanged**.
3. Upon `A4 s0` completion, immediately submit `/shared/epoch/epoch_A4_s1.tar.gz` (`0 s` gap, `Rule 3`) and post `[EPOCH] A4 s0` readout to `#2153d44`.
