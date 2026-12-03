# sr-41 `exp10b` — Unlooped 16L Inkling 2 Mini (`HydraMSConv` + `NgramMem` + Proportional `RepoSqrt ArgsOnly-LSE0` + Delayed/Epoch-Gated `extra/`)

## Summary & Controlled 2-Seed True-CRN Unseen-Repo Ablations (`v10`, `v10b`, `v11`, `v11b`)
Built from scratch on `--data` (`train/sessions.jsonl.gz` + runtime auto-discovered `<data>/extra/`), pure static (`test_time_adaptation=false`).

### Architecture & Kernels
- **Trunk**: Faithful `RelLag` unlooped `Inkling 2 Mini` (`16L x 1p`, `D=1024`, `I=3072`, `H=16/4`, `3:1` block-4-aligned `[L3, L7, L11, L15]` Full-32K : Sliding-1024, `<eos>`-Smear, `SublayerScale(2.0, 0.5)` + `mlp_down_radius_scale=1/sqrt(6)`, `DualSurface` training+eval).
- **Depth Sources**: `HydraMSConv(4,8,12)` + `NgramMemory(2,3)` injected as BlockAttnRes depth sources (`v10b` `2/2` `-0.0546 BPB` vs `exp09`; keeping `<eos>`-Smear `-0.0221` `2/2` and `SublayerScale` `-0.0489` `2/2` confirmed in `v11`).
- **Kernels**: `SplitBand-FA3` (`SPLIT_FAR=True`), repaired reverse-tap `inkling_static_sconv.py` (`torch.empty((N, C))` contiguous stride guard), `inkling_attnres.py` `out.squeeze(0)` (`-2.75 GiB` `select_backward` fix), uncheckpointed `32Kx8` (`loop_ckpt_32k=none`), `ShardedInklingMuonH` + linear WSD `0.78`.

### Group B Data & Readout Upgrades (`v11` + `v11b`)
- **Corpus-Size-Invariant Proportional `RepoSqrt ArgsOnly-LSE0`** (`--head_marginal args_only --head_marginal_repo_weight sqrt_repo --head_marginal_eps 0.20 --head_marginal_lse0 1`):
  - Eliminates the fixed-mass `log(8/N)` unseen-token logit cliff at 8xH100 scale (`bias std 3.87 -> 0.91`, exact `logsumexp=0`).
  - Controlled `v11`: **`2.6068` (`-0.0058` `2/2` vs `g5_exp10`, `-0.0604` vs `exp09`, `bpb_all -0.1729`)**; beat `eps=0.15` (`2.6089`) and `mix85` (`2.6107`).
- **Delayed, Projected-Epoch-Gated All-Family `extra/`** (`--extra_start_frac 0.25 --extra_mid_start 0.56 --extra_cool_start 0.76 --extra_epoch_gate 1 --extra_epoch_floor 0.50`, `groupb_data_engine.py` empty-`finish{}` strip):
  - Controlled `v11b`: delayed light `[0.25..0.76]` (`~10%` extra / `~90%` primary) improved `args` by **`-0.0441` (`2.5627`)** and `bpb_all` **`2/2` (`-0.0226`)** in the `<1`-pass regime, while projected-epoch gating automatically scales up to `36%` for multi-epoch (`2.5h`/`6h`/`sub10`) budgets.
- **Strictly Post-Extra `[0.78..1.00]` `PEMA/Sphere-SWA`**: zero `extra/` distribution contamination, `--emb_drop 0.0`, `target_train_wall=3455s`.
