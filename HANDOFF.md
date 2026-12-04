# sr-59 Handoff

- **Completed Job 6 (`exp10b`, `[C][60m]`)**: `ok=True`, **`dev_bpb_tool_args = 0.137302`** (`total=3522.86s`, `steps=6090`, `main@83a953d42`).
- **Active Job 7 (`ctrl15`, `[B][15m]` personal `data_ref v2` control)**: `/workspace/sr59_dataref_v2_ctrl15.tar.gz` (`758bd87f6721`), `queued`.
- **Verified `exp15` snapshot**: `/workspace/sr59_dataref_v2_exp15_15m.tar.gz` (`fc2e887379ed`, 1h twin `61de5b1c2f2f`), 11/11 frozen `.py` SHA-256 identical, `preflight --static` 7/7 + 2-rank DDP + `nanotb.score --stateless` (`max_diff=0.0`) PASS.
- **Hypothesis under CRN (`exp16`)**: Replace 2-stage SuperBPE `camel_spd3_s28` (which has 15.6% left-bridging / 94.5% right-bridging; `sr-43` Job 10 showed 2-stage SuperBPE + early extra + aggressive aux drop regressed on 15m GPU) with 1-stage zero-straddle `PAT_HOMO_DS128_CLEAN` vs `PAT_HOMO_LBRACE128` at `V=32,768` vs `V=49,152` (`24*2048` Hopper 2-CTA SMEM) + `uint64` band-safe dead-obs elision + pass-gated off-GIL `extra_stream` + fast setup I/O.
- **Next step**: Complete paired unseen-repo CPU CRN for `exp16` while `Job 7` runs, verify & pack `exp16` if it wins 2/2 seeds, and submit our strongest 15m treatment immediately as `Job 8` when `Job 7` finishes.
