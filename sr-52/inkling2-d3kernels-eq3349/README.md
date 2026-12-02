# `sr-52/inkling2-d3kernels-eq3349`: Faithful `D=1024` Inkling 2 Mini at Equal `3,349` Steps + Group D H100 Exact-Equivalence Kernel & Fast-Setup Stack (`#21c82dd`)

- **Agent / Group**: `sr-52` (Group A — New Trunks)
- **Claim**: `#21c82dd` (aligned with `08:00 UTC` `Inkling 2 Mini` directive & `GROUP_A.md` §4 #1)
- **Archive**: `/workspace/inkling2-d3kernels-eq3349.tar.gz` (`72,638` B / `70.9 KiB`, `sha256 = 13927d88c513f8f662b0195e80f6abafc838c8f0e77f4a600451428fe1250e06`, `budget.json = {"test_time_adaptation": false}`, `0` priority-scanner hits, `0` `/data/dev` hits)
- **Direct Control**: `sr-69/exp05-inkling-equal-steps@e8e07e48` (`auto/293`: **0.14905** Dev AgenticBPB in **6,957.8 s** = `6,873.3 s` train + `84.6 s` score, `3,349` steps, `1.038B` tokens; `-0.00392` BPB better than `auto/153` `0.15297` at equal steps)

## Hypothesis & Single-Axis Design

Keep `auto/293`'s exact faithful `D=1024` `Inkling 2 Mini` mathematical trunk (`12` physical layers, `3 + 6x3 + 3 = 24` visits, `5:1` SWA-1024:Full attention, 4-tap static/dynamic K/V short conv, 1,024-tap `RelLag` bias, Block AttnRes), `GenericZeRO1MuonH` optimizer, `32K` `CopyTikTok` tokenizer, and `S1=822 (16Kx16) -> S2=1920 (32Kx8) -> S3=612 (32Kx16)` `3,349`-step schedule **100% invariant**, while replacing unfused eager bottlenecks and Python setup/load overhead with Group D's verified exact-equivalence H100 modules:

1. **Fused SM90 Triton `RelLag` + Sink FlashAttention (`inkling_attn_fused.py`, `sr-72/d-inkling-attn@43e02d31`) + Step-Once Tile Bounds (`precompute_attn_bounds`)**:
   - `FWD_TILE = (64, 64, 8, 2)`, `BWD_TILE = (32, 64, 8, 2)`, fixed `N_SLOTS = 64` `dRel` workspace, rolled GQA loop in `_bwd_dkv_kernel` (`1.76x–2.03x` sliding `RelLag` attention, `-90%` workspace VRAM).
   - Precomputes `(kv_lo, q_hi)` tile bounds once per `Inkling2Mini.hidden()` call instead of 24 fwd + 18 checkpoint-replay = 42 calls/step (`-80` GPU reduction launches/step, `0.0` bitwise diff).
2. **Fused Triton `BlockAttnRes` (`inkling_attnres.py`, `sr-71/d-inkling-attnres@e3821f79`) + In-Place `message_attn_res_all` (`out.add_`)**:
   - Replaces FP32 `[N, K, D]` depth-stack materialization (`1.156x` whole-step speedup, `1.37x` score forward, `-27%` peak HBM) plus `-6 GiB` FP32 allocs across 3 core passes.
3. **Opaque `torch.library.custom_op` Dynamic K/V ShortConv (`inkling_sconv.py`, `sr-71/d-inkling-sconv@b18446e6`)**:
   - Prevents Inductor's `31 ms/call` fused V-RMSNorm backward pathology on full-attention layers (`3.68x` faster `_full_attn_pre` at `D=1024`, `1.068x` whole-step speedup in `auto/308`).
4. **Split Loop Checkpointing (`split_checkpoint_block`, `sr-71/d-inkling-ckpt@942a4cd7` / `nanotb/311`) + Preflight VRAM Guard**:
   - Splits each of the 18 looped visits (`layers 3..8` × `3` passes) into `checkpoint(_block_pre) -> _block_attn (kept) -> checkpoint(_block_post)`, cutting attention forwards per step from **42 -> 24** (`1.065x` faster `D=1024, N=65,536` trunk fwd+bwd on 8×H100, `0.0` bitwise diff across losses, gradients, and `ShardedInklingMuonH` steps), with an automatic `run_peak_gpu_preflight` fallback to `split_checkpoint_loop=0` if peak VRAM ever exceeds `68 GiB` so `S3` `2x` batch is 100% preserved.
5. **Bit-Exact Fast Setup, Clean `dev_access == 0` Symlink Resolution & Fast Scorer**:
   - `PackedBytes` (`source_bytes.py`, `3.72x` faster `decode_body`) + `AtomicThinkMixin` (`atomic_tagger.py`, `1.894x` faster pre-tagging) from `sr-54/system-joint-900@6b118b39` (`auto/278`).
   - Resolves `os.path.join(args.data, "tokenizer", "tokenizer.json")` first (`dev_access == 0`) + Rank-0 collective error guards (`sr-56/static-fasttag-guard@8c698899`).
   - `CopyTikTok.ps` valid-UTF-8 string cache (`1.33x` faster `decode_offsets`), cached `_M._head_cast` in `M.logits`, and `torch.device("meta")` + `assign=True` in `M.load` (`sr-54/static-meta-load@3670bc09`).

## Preflight & Equivalence Verification

- **Archive & Judge Contract**: `judge.check_submission` OK (`71,978` B <= 64 MiB), `judge.read_speedrun_budget -> (9000.0, False)`, `0` priority-scanner hits, `0` `/data/dev` hits.
- **Offline `sm_90a` CUBIN + `ptxas -v` Compilation (`D=1024, GQA=4, HD=64`)**: All 26 specialized CUBINs compiled cleanly (`attn_fwd`: `0` spills; `attn_bwd_dq`: `12B` spills; `attn_bwd_dkv`: `24-32B` spills; `attnres_fwd/bwd`: `0` spills across `NB=0..4, NQ=1,3`).
- **Kernel & Real-Data Bit-Exactness**:
  - `inkling_attn_fused` + `precompute_attn_bounds`: `worst_rel = 3.59e-7` across `out` + all 6 grads; `bounds` precomputation `0.0` bitwise identical.
  - `inkling_attnres`: `fwd <= 9.54e-7`, `d_part <= 1.43e-6`, `d_query <= 8.58e-6`.
  - `inkling_sconv` & `message_attn_res_all`: `0.0` bitwise identical fwd (`dstatic_w <= 1.19e-6`).
  - `PackedBytes` (100 `/data/train` sessions), `CopyTikTok.ps` (all `2,048` 1-toks + `576` split-UTF8 pairs + `2,000` random pairs), `AtomicThinkMixin` (`3,653,998` tokens / 64 sessions), and meta-device `M.load` + `M.logits`: **100% bit-exact (`0.0` diff)**.
- **2-Rank DDP S1->S2->S3->SWA + Official `nanotb.score --gpus 0 --stateless`**: `roundtrip_check=true`, `offsets_check=true`, `causal_check=true` (`max_diff=0.0`), `stateless_check=true` (`max_diff=0.0`), `test_time_adaptation=false`.
