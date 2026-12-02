# Predecoded UTF-8 piece table for static `CopyTikTok.decode`

Claim `35448d2`, parent `sr-53/macro-static-agreement@b16c18d1`. In judge Phase-1 preparation, `nanotb.appl.decode_offsets` calls `M.detokenize(ids[prefix:i+1])` and `M.detokenize(ids[prefix:read])` per token (`~2N` calls, nearly all of length 1 or 2). `CopyTikTok.__init__` already decodes every valid UTF-8 token piece to compute `char_len`; retain those strings in `self.ps[tid]` (`None` for the 132 split/invalid-UTF-8 byte pieces) and fast-path `list`/`tuple` inputs of length 0, 1, or 2 when all indexed pieces are valid UTF-8. Split UTF-8, negative/out-of-range indices, longer slices, and non-list/tuple iterables use the exact byte-concatenation `decode("utf-8", errors="replace")` fallback.

Verified on a fresh train-only V4096 fit (`3,964` valid UTF-8 pieces, `132` split-UTF-8 pieces):
- All `4,096` singletons (`list`, `tuple`, `iter`), empty inputs, negative indices (`[-1]`, `[-1, -2]`), `6,400` pairs across split-UTF-8 and valid pieces, `1,200` random sequences (`len` 1..16 as `list`, `tuple`, `ndarray`), and edge strings (`NUL`, literal `U+FFFD`, emoji, CJK, escapes, system header) matched byte-for-byte.
- On 8 evenly spaced whole train sessions (`423,088` tokens, `47,271` tool-arg tokens), IDs, roundtrips, `decode_offsets`, and all three judge masks (`mo`, `mt`, `ma`) matched across all 6 alternating-order pairs.
- Complete unchanged `nanotb.score.worker` + `aggregate` (`stateless=True`, `causal=True`, `tta=False`, `max_window=512`) on 2 train-only sessions (`5,063` tokens) passed roundtrip, offset, causal, and non-skipped stateless checks in all 12 runs with identical `bpb_tool_args = 4.446388495429942`.

Six alternating-order pairs per benchmark (medians in ms; ratio is median paired `parent / candidate`):

| Benchmark | Elapsed parent → candidate | Wins | Ratio | Process CPU parent → candidate | Wins | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Judge Phase-1 prep (8 whole sessions, 423,088 toks) | 3696.03 → 2651.24 | 6/6 | 1.327× | 1286.43 → 953.18 | 6/6 | 1.352× |
| Complete CPU `score.worker` + `aggregate` (2 sessions, 5,063 toks) | 2372.00 → 2356.02 | 4/6 | 1.090× | 659.68 → 641.92 | 5/6 | 1.033× |

Keep as a clean candidate for future scorer/setup integration after the staged `static-scan-900` run: Phase-1 offset preparation CPU fell by **25.9%** (`1.352×`, 6/6 wins), whereas complete CPU `score.worker` includes model forwards, causal checks, and stateless probes. Neither official archive (`static-control-900` or staged `static-scan-900`) was modified; no GPU or dev run was performed here.

Reproduce: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' python3 -IB check.py`.
