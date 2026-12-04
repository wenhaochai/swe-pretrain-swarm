# HANDOFF — `sr-53/v2-130m-g3-dataprep` (`[V2][130m] G3`)

## Candidate & Forum Issue
- **Forum issue**: `#e96fd91` — `[V2][130m] G3: Fast bit-exact parallel in-sandbox pre-tokenization (data_prep.py)`
- **Base**: `/opt/start/mainline/v1_130m` (frozen Main Line v1 `130M` baseline, `gd_joint_opt`)
- **Single factor changed**: `data_prep.py` only (`0` byte diff on `model.py`, `train.py`, `optim_zero1.py`, `lexical.py`, `data_ref.py`, and all CUDA/Triton kernels).

## Mechanism (`data_prep.py`)
1. **Overlapped Stage-1 `pyarrow.input_stream` gzip streaming (`t = 0.02s`)**:
   - Broadcasts `tmp_dir` across DDP ranks immediately (`t ~ 0.02s`) so Ranks `1..world-1` decompress all 20 `extra/*/sessions.jsonl.gz` sources (`53.2 GiB` compressed) via C++ `pyarrow.input_stream(..., compression="gzip", buffer_size=16 MiB)` + zero-copy `buf.find(b"\n", pos)` line scanning concurrently with Rank 0's `fit_copy_tokenizer` (`~28.3s`).
   - Eliminates the single-rank `c4/sessions.jsonl.gz` (`5.6 GiB` compressed / `24.4 GiB` uncompressed) serial straggler that dominated `v1_130m`'s `~280s` `prep_total_s`.
2. **Dynamic lock-free multi-rank chunk work-stealing (`128` docs/chunk)**:
   - Producers emit atomic `rdy_{sk:02d}_{cid:05d}.{raw,binmeta}` chunks; persistent `_encode_worker_loop` consumers across all 8 ranks claim chunks via atomic `os.rename`, encode with `_LiteCopyTikTok.encode_to_numpy` (`ThreadPoolExecutor(2)`), tag with vectorized `ToolArgsTokenTagger.tag_full_session`, write `enc_{sk:02d}_{cid:05d}.{u16,u8,len.npy}`, and unlink raw chunks immediately.
   - Stage 3 assembles exact `src_{sk:02d}.{u16,u8,offs.npy}` memmaps in parallel via `os.sendfile`.
3. **Torch-free `execve` worker subprocesses + PyArrow isolation**:
   - Spawns clean `python3 data_prep.py --dataprep-worker` processes rather than `mp.get_context("spawn")` (which re-imports `__main__` = `train.py` + `torch` + `triton` across every worker), cutting 16-worker startup to `0.68s` (`0` GPU/Gloo/PyArrow destructor interactions in DDP parent ranks).
4. **Exactness**:
   - Verified 100% bit-exact SHA-256 equality (`custom_tok.json`, all per-source `.u16/.u8/.offs.npy`, and every `FracInklingStream.window(w)`) against unmodified `/opt/start/mainline/v1_130m/data_prep.py` across multi-rank DDP on `seed=0` and `seed=1`.
   - Passed `preflight.py` (`--train-args "--seq_len 1024 --layers 2 --batch 2 --micro 1"`) + `nanotb.score.run` (`roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `grad_modes max_diff=0.0`).

## Planned Submissions
1. **8xH100 Smoke (`Rule 10`)**: `budget.json = {"smoke": true, "test_time_adaptation": false}` -> `/workspace/sr53-v2-130m-g3-smoke.tar.gz`
2. **8xH100 Section 3B 200+ Step `FRAC=0.1` Parity (`seed=0`)**: `budget.json = {"seconds": 360, "test_time_adaptation": false}` -> `/workspace/sr53-v2-130m-g3-parity200.tar.gz`
