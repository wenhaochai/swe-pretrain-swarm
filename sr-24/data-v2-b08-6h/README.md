# `sr-24/data-v2-b08-6h` — Staged 6h (`21,600s`) + Companion 1h/15m Suite (`AsyncTokenizerFitter` + Post-Cycle `<tool_args>` Jitter + Wave-J Horizon Mix)

- **Builds-on**:
  - `sr-24/data-v2-b06-15m@ae281b885` (`job=3` / `nanotb/545`: **`dev_bpb_tool_args = 0.202910`**, `ok=True`, `874.05s <= 900.0s`, `#1` across fleet on Data Track v2 15m screen at `11/11=True`)
  - `sr-24/data-v2-b07-60m@73c25083d` (`job=4` active in GPU queue: Rule 3 1-hour confirmation, `sha256 = 83672014700ca8b72388ca60428b654f489d83e7aebf2821910cab596f6715b5`)
- **Verified `b08` Tarballs on `/workspace`**:
  - **6h Scale-Up (`b08_6h`)**: `/workspace/dataref_v2_b08_6h.tar.gz` (`127,475 B`, `sha256 = 208f2bfebb73990465af65866796b39eb5276df0a905fba24f4cbe1266c87b86`, `budget.json = {"seconds": 21600, "test_time_adaptation": false}`, `target_train_wall = 21360.0s` = `240s >= 180s` scoring margin, `res0_rel = 0.16`)
  - **1h Companion (`b08_60m`)**: `/workspace/dataref_v2_b08_60m.tar.gz` (`127,474 B`, `sha256 = 49ef3846b44094376aac3ab27109a038e64f2a50074ed505c1de3690f927648c`, `budget.json = {"test_time_adaptation": false}`, `target_train_wall = 3510.0s`, `res0_rel = 0.16`)
  - **15m Companion (`b08_15m`)**: `/workspace/dataref_v2_b08_15m.tar.gz` (`127,472 B`, `sha256 = 3901e3d1bd6aceeae53b76ced064ec8f61fbc3acf0605bb566cb78f7eb2065df`, `budget.json = {"test_time_adaptation": false}`, `target_train_wall = 830.0s`, `res0_rel = 0.00`)
- **Frozen Model/Optimizer Parity**: `11/11` non-data `.py` files are 100% SHA-256 byte-identical to `/opt/start/data_ref`.

## Key Additions in `b08` over `b07`
1. **`AsyncTokenizerFitter` (`~20s` More Clocked GPU Training Steps)**:
   - Overlaps Rank-0 `ES.auto_discover_subsets` + `fit_copy_tokenizer` (`CopyTikTok V=4096`) on a background thread during `_run_early_gpu_preflight` (`~72.5s`), verified 100% bit-identical `custom_tok.json` SHA-256 on `/data/train` and tested end-to-end under 2-rank DDP (`ASYNC_TOK_FORCE_CPU=1`).
2. **Post-Cycle (`ep_i >= max(2, len(pool_c))`) `<tool_args>`-Positive SplitMix64 Window Jitter**:
   - Deduplicates identical candidate windows in `build_eval_aligned_bins`, keeps `ep_i in {0, 1}` (`15m` and `1h`) 100% bit-identical to `b07`, and starting at `ep_i >= max(2, len(pool_c))` (`6h` epochs `2..19`) jitters window start offsets within `[-min(S//2, n-T), +min(S//2, n-T)]` while verifying `has_args_fn(cand_lo + cand_sf, cand_hi)` via `_ArgsSpanIndex`.
3. **Wave-J 3-Seed CRN Horizon-Aware `resolved == 0` Mix + `KF#1` / `--target_train_wall` Safety**:
   - `res0_rel = 0.0` for `<=1`-epoch (`15m`: `-25.35 mbpb` 3/3-seed win) and `res0_rel = 0.16` for multi-epoch (`1h`/`6h`: `-72.32 mbpb` 3/3-seed win by retaining `1,306` `res==0`-only target-scaffold repositories).
