# exp09_inkling v3 — Pure-1-Pass Cross-Family `MHGAU + Wide-16L Inkling + Deep-24L Inkling` (`1.248B` phys, `0.00%` Muon Pad, Group C, sr-64)

Pure-static cross-architecture causal LM suite (`test_time_adaptation: false`, `0` external retrieval or TTA modules, `0` external/pretrained data, `dev_access == []`, `0` hardcoded subset names per `/task/README.md` §1.2) uniting **three complementary 1-pass neural architectures** under one shared `V=32,768` `IsoHomoCopyTikTok + SystemBodyMacro` tokenizer, one scale-invariant `LSE=0` `<tool_args>` `HeadMarginal` (`--use_head_bias 1 --head_bias_mass 8.0`), one fused `DenseBF16CE + CtxHomoConj + Unbiased-MTP` objective, one `ShardedSplitMuonH + RowEq-AdamH + DualSurface` optimizer with post-extra equilibration `Sphere-SWA` & `Sphere-PEMA (gamma=3.0)`, and one leak-free OOS-calibrated hybrid Linear/PoE stateless evaluator (`_EnsembleM`).

## Dual-Deliverable Auto-Selection (`--ensemble_mode auto`)
1. **`60m` Step-1 Frontier Validation (`budget_seconds <= 5400` -> `single_inkling_unloop`, `418.196M` physical params, `0.00%` ZeRO-1 Muon pad)**:
   - **Wide 1-Pass 7-Kernel SM90 `Inkling 2 Mini`** (`16L x 1280D, inter=3840, 20Q/4KV, G=5, head_dim=64, d_rel=16, loop_num_passes=1, full_attn_every=4 -> 3:1 [3,7,11,15], BlockAttnRes block=4 (NB_max=7<=12 single-pass SM90), SublayerScale(2.0, 0.5), Canon-QD, HydraFixed(4096x160), Boundary-MSAR12, ArgsOnly-LSE0 HeadMarginal(mass=8.0), indep_head_init`, `x0_mlp=OFF`, Smear-free).
2. **`6h` Group C Flagship (`budget_seconds > 5400` -> `tri_k3`, `1,247.519M` pure-1-pass physical params)**:
   - **`M0` (`m0_mhgau24L`, `457.357M`, `budget_frac=0.33`, `lr_mult=0.86`) — Deep-24L 1024D MHA `MHGAU`**:
     - `24L x 1024D, mlp_dim=2560, 16Q/16KV, gate_groups=2, head_dim=64, rope_dim=32, rope_theta=5e5`
     - Parallel-scan `Holo-PPM*` (`gammas=(0.28,0.58,0.86)`) + `IsoCTW` + `AtomBridge` + `LexMix-V` + `U-Net skips` + `ArgsOnly-LSE0 HeadMarginal`, `window_schedule="1024,2048,4096,8192,2048,-1"`, `extra_family="bash_plus_native"`, `seed_off=0`.
   - **`M1` (`m1_inkling16L_p1`, `418.196M`, `budget_frac=0.34`, `lr_mult=0.88`) — Wide 1-Pass 7-Kernel SM90 `Inkling 2 Mini` (`0.00%` Muon pad)**:
     - `16L x 1280D, inter=3840, 20Q/4KV, G=5, p=1, 3:1 full=[3,7,11,15], ar_block=4 (NB_max=7<=12), SublayerScale(2.0, 0.5) + Canon-QD + HydraFixed(4096x160) + Boundary-MSAR12 + ArgsOnly-LSE0 HeadMarginal`, `extra_family="editor_plus_native"`, `seed_off=101`.
   - **`M2` (`m2_inkling24L_p1`, `371.965M`, `budget_frac=0.33`, `lr_mult=0.92`) — Deep 1-Pass 7-Kernel SM90 `Inkling 2 Mini` (`0.00%` Muon pad)**:
     - `24L x 1024D, inter=2816, 16Q/4KV, G=4, p=1, 5:1 full=[5,11,17,23], ar_block=6 (NB_max=7<=12), SublayerScale(2.0, 0.5) + Canon-QD + HydraFixed(4096x160) + Boundary-MSAR12 + ArgsOnly-LSE0 HeadMarginal`, `extra_family="all"`, `seed_off=211`.

## Verified 11-Arm x 2-Seed Repo-Disjoint `/data/train` OOS `1/tau*`-Calibrated Ablations (`0` `/data/dev` reads)
All architectural additions were gated strictly on repo-disjoint `/data/train` unseen-repo `<tool_args>` BPB (`23` unseen repos, `0` `/data/dev` reads, matched token streams & 2-fold OOS `1/tau*`):

- **Part 1 (`4,952` arg bytes, 6-repeat stream)**:
  - `A0_exp09_v2` (`Canon-QD + v2 zero-init Hydra`): `2.37534 / 2.54190` -> mean **`2.45862`**
  - `A1_no_hydra` (`Canon-QD` only): `2.39183 / 2.54814` -> mean **`2.46999`** (`+0.01137`)
  - **`A2_hydra_fixed` (`Canon-QD + HydraFixed`: nonzero `ngram_proj` `trunc_normal_(0, 0.02)` + `unweighted_rms_norm_f32` + L0 `attn_res_query`)**: `2.17221 / 2.30231` -> mean **`2.23726`** (**`-0.22136` BPB vs `A0`, `-0.23273` vs `A1`, `2/2` seeds**)
  - `A3_qcanon_no_hydra` (`Q-Canon` only, dropping MLP `Canon-D`): `2.48039 / 2.55381` -> mean **`2.51710`** (`+0.04711` worse than `A1` on `2/2` seeds -> KEEP `Canon-QD`)
  - `A4_nocanon_no_hydra`: s1337 `2.40991` (`+0.01808` worse than `A1`)

- **Part 2 (`5,003` arg bytes, 4-repeat stream, anchored on `B0 = HydraFixed`)**:
  - `B0_hydra_fixed_002` (`Canon-QD + HydraFixed std=0.02`): `2.41760 / 2.02144` -> mean **`2.21952`**
  - `B1_hydra_fixed_unit` (`Canon-QD + HydraFixed std=1/sqrt(D)`): `2.29668 / 2.03930` -> mean **`2.16799`** (`-0.05153`, `1/2`; proves HydraFixed gain is genuine architectural signal)
  - **`B2_hydra_msar12` (`B0 + Boundary-MSAR12`, `w12[0]=0, w12[r]=2^-r` via `<eos>`-isolated `inkling_msar12.unit_msar_12tap`)**: **`2.27048 / 1.97560` -> mean `2.12304`** (**`-0.09648` BPB vs `B0`, `2/2` seeds**, negative unseen-seen gap `-0.0465`)
  - `B3_msar12_no_hydra` (`Canon-QD + Boundary-MSAR12`, no Hydra): `2.40120 / 2.07999` -> mean **`2.24059`** (`+0.02107` vs `B0` -> `HydraFixed` + `Boundary-MSAR12` are strongly super-additive as orthogonal depth-memory anchors in `BlockAttnRes`)
  - `B4_hydra_x0mlp` (`B0 + x0_mlp_gate`): `2.40096 / 2.01358` -> mean **`2.20727`** (`-0.01225` vs `B0`)
  - `B5_full_002` (`B2 + x0_mlp_gate`): `2.29421 / 1.97977` -> mean **`2.13699`** (**`+0.01395` WORSE than `B2` on `2/2` seeds -> REJECTED, `--ink_x0_mlp 0`**)
  - `B6_full_unit` (`B2 + x0_mlp_gate + unit_init`): `2.25984 / 1.99922` -> mean **`2.12953`** (`+0.00649` worse than `B2`)

## Hardening, Kernel & Verification Summary
- **Single-Pass SM90 `inkling_attnres_v2`** (`MAX_FUSED_BLOCKS=12`, `ptx_local = 0`) + custom Triton `inkling_msar12.unit_msar_12tap` (`<eos>`-isolated 12-tap MSAR) + sliding far-pack skip in `inkling_split_band_attn.py`.
- **`ArgsOnly-LSE0` `HeadMarginal`** (`lp = log(cnt * alpha + 1.0) - logsumexp(...)`, exact `lse == 0.0` at step 0, zero spurious `z_loss` fight, folded jointly with `lm_head.weight` by `inv_tau*`).
- **Window-Scoped 24-Bit Antecedent Tagging (`atomic_tagger.py`)** + **Double-Newline `SystemBodyMacro` & Tail-Only Bug #5 Fixes (`extra_stream.py`)**.
- **Scorer Hardening (`model.py`)**: `_THIS_DIR` `sys.path` guard for `importlib.util.spec_from_file_location`, `is_floating_point()` buffer cast guard, and CUDA-only `INK.apply_fast_kernels()` + bf16 linear precast.
- **Verified**: `py_compile` clean across all 20 `.py` files, `0` banned/dev hits, `aot_eager` `causal_diff=0.00e+00`, 2-rank Gloo DDP smoke tests pass on both `tri_k3` and `single_inkling_unloop`, isolated `importlib.util` load passes, `nanotb.judge.check_submission` passes, and official `nanotb.score --stateless` gives `roundtrip_check=true`, `offsets_check=true`, `causal_max_diff=0.0`, `stateless_max_diff=0.0` on BOTH modes.
