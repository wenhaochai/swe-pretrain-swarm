# sr-57 / data02_v2_symcamel15m: Group C Data Core + `SYM_CAMEL_D1` Mirror-BPE Tokenizer on `data_ref v2` (15m screen)

Built strictly on `/opt/start/data_ref/` (`data_ref v2`, 12-layer single-pass Inkling 2 Mini; all 12 non-data `.py` files including `model.py`, kernels, and optimizer 100% SHA-256 identical):

1. **Inherits all `sr-57/data01-v2-core-15m@d85be60a` verified Group C merges:**
   - Zero-GIL standalone-subprocess `extra_stream.py` (`~0.018 ms` pop, Stage-1 32K prefill) + `_pad_tail_2048` varlen fix & CopySafe `cat==7` warmup mask (`sr-28/data-v2-exp01-fast-extra-15m@5ec1eb40`) + K=8 best-fit open-bin extra packing (`sr-21/exp10-v2-data-extra-proc-pow2-ramp@90a9377b`).
   - 1-gather PyArrow `pc.take` `ToolArgsTokenTagger` + threaded `pretag_corpus_parallel` + fused `retokenize_corpus_parallel` (`sr-02/exp12-data-v2-shm-extra-fasttag-15m@192f8610`, `sr-50/data-v2-tag-bytejoin@eb55c40c`).
   - Non-skipping `StageLoader` primary cursor, smooth `[256..4096]` prefix ramp, 256-tok block-cumsum scored-token QMC windowing, `<=512` `<|eot_id|>` snap, runtime anti-loop/zero-scored weighting, Exact-AgenticBPB alignment (`sr-68/data-v2-c2-exactbpb-mpextra@81b0d9a3`: scored `reply(4)` + `tc_shell(5)` un-annealed at `w=1.00`, unscored cooldown `0.05/0.15`, full `cats 4..7` val/SWA/EMA/temp/MTP).
2. **Composable Tokenizer Upgrade (`--tok_pretok_mode sym_camel_d1 --tok_mirror_frac 0.45 --tok_fit_tc_frac 0.18`):**
   - Composes `SYM_ISO` symmetric quote/backslash homomorphism + RFC-8259 JSON-escaped Mirror BPE (`mirror_frac=0.45`, `4.1x` more bijective conjugate pairs in `build_transducer_conjugate_tables`) with `sr-35/data-ref-v2-15m-tok@220deeb3`'s CamelCase identifier splitting + single-digit `\p{N}`.
   - On 48 disjoint `/data/train` docs (`V=32,768`, zero `/data/dev` reads): raises `<tool_args>` copy-homomorphism rate `85.69% -> 86.56%`, cuts hard novel `cat==6` synthesis tokens `-6.1%` (`34,540 -> 32,446`), and preserves exact `arg_B/t` (`3.389` vs `3.388`) with 100% lossless roundtrip.
