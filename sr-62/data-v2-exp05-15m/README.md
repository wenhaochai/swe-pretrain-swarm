# sr-62/data-v2-exp05-15m — Data Track v2 (Frozen 12L Single-Pass Inkling 2 Mini)

11/11 non-data `.py` files are SHA256-identical to `/opt/start/data_ref/` (v2). Only `train.py` and `extra_stream.py` are modified.

## Verified Data-Side & Throughput Improvements (over `nanotb/505 = 0.219197` & `nanotb/489 = 0.216112`)
1. **2-Stage `RD3-Homo-LBrace128` (`--tok_pat rd3_lbrace128`, `V=32,768`, `s1_frac=0.56`, `min_repo_df=3`, `max_token_len=32`, `max_mb=28.0`, `s2_mb=20.0`, `tc_frac=0.12`)**:
   - Stage 1 (`18,343` vocab): `ISO_HOMO_COPY_BPE_PAT` preserving `cat -n` gutters & JSON single/double escapes for `HomoConj-CE` + vectorized `uint64`/`bit_count` 2/4-gram `repo_df >= 3` filter (`966` narrow-repo merges pruned).
   - Stage 2 (`+14,412` super-tokens): `_RD3_LBRACE128_SPAN_RE` (`[^\r\n\t\\\{]{2,128}`) PUA BPE (`PER_REPO_CAP=2`, `max_B=32`, `repo_df >= 3` filter, `l_strad=0`), running `tiktoken.encode_batch` at `6.35 MB/s` (`99.4%` parity with `COPY_SAFE_SUPERBPE_PAT`) and fitting in `~10.8s` on 8xH100 (`48.7s` on 4 cores).
   - 2-seed Identical-Byte-Span Judge-Exact CRN (`/data/train` only):
     - `seed=1337`: `C0_iso_homo = 3.68087` (`2.99 B/tok`), `1-Stage = 2.18412` (`5.35 B/tok`), **`2-Stage = 2.13257` (`5.65 B/tok`, `-0.0516` vs 1-Stage, `-1.5483` vs `C0`)**.
     - `seed=2027`: `C0_iso_homo = 3.79144` (`2.91 B/tok`), `1-Stage = 2.21589` (`5.32 B/tok`), **`2-Stage = 2.15717` (`5.53 B/tok`, `-0.0587` vs 1-Stage, `-1.6343` vs `C0`)**.
2. **100% Overlapped Rank-0 CPU Setup + Subprocess `pretag` (`~70s` saved -> `+130–160` steps on 15m)**:
   - Launches Rank-0 `AsyncMetadataScanner`, `auto_discover_subsets`, and `CUDA_VISIBLE_DEVICES=""` `--fit-tok-json` (`TOKENIZERS_PARALLELISM=true`, `RAYON_NUM_THREADS=min(16, ncpu//2)`) underneath `91.93s` `_run_early_gpu_preflight`.
   - `pres2[65536]` bigram prefilter + multi-subprocess `--pretag` workers in `extra_stream.py`.
3. **Zero-Drift Kernel & Window Alignment**:
   - `_pad_tail_64` (`BN=64` Triton tile-aligned `eos_id` markers: `25x` lower attention/sconv padding leakage, `0.0` content grad diff).
   - Bidirectional `6/7/8` window-scoped copy retagging (`wsc2`) in `train.py` and `extra_stream.py`.
   - `ctx_warmup=1024` (matching `short_window=1024` SWA horizon) + warm `StageLoader` reuse across Stage 2 -> Stage 3 when `(T, B)` matches.
