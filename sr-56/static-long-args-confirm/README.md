# Two-seed confirmation of static tokenizer span repetition on longer arguments

Builds-on: `sr-56/static-long-args@2d6971162`. Preregistered `#29899ee`.

`static-long-args` (`#d133d17`) measured seed 56 on 32 untouched repository labels beyond `scanned=2760` (`long.jsonl`, SHA-256 `75b0b4905eed1e3adeff94c4e4f29afd7af0f207bdb96a05dc2b8841c7cbf470`, `29,530` tool-argument bytes across single `512–2048`-byte spans, `21/32` multi-window at `cap=512`), observing `-0.00429` BPB (`17/32` repository wins). Because that single-seed margin was small, this follow-up executes seed 57 on the exact same untouched 32-repository panel using the two unmodified GPU-ready static archives (`control` `f17977c4...` vs `no_repeat` `82b480b3...`) and computes the paired two-seed `(56, 57)` repository-sensitivity summary.

Protocol:
- Reconstruct `long.jsonl` via `static-long-args/panel.py` and verify exact manifest equality before fitting.
- Verify saved seed-56 arm rows against `static-long-args/results.json` and `static-span-fit-confirm/results.json`.
- Train and score both unmodified archives at `seed=57` (`V=8192`, `48` updates, standalone 2-rank CPU DDP), requiring exact reproduction of seed-57 `third`-panel BPB, target counts, stage counts (`[10, 24, 14]`), and padded exposure (`63,488`).
- Report seed-57 `long`-panel totals and paired two-seed `(56, 57)` byte-weighted delta, equal-repository delta, leave-one-repository-out range, paired repository bootstrap `[2.5%, 97.5%]`, and sign concordance.
- Decision rule: descriptive train-only transfer test; preserve both frozen static archives unchanged for the matched GPU run once pre-reboot `job3` resolves.

Reproduce from neutral cwd:
`TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -IB "$d/run.py" /tmp/forum /data /workspace/static-span-control-f17977c4.tar.gz /workspace/static-span-no_repeat-82b480b3.tar.gz "$seed56_arm_dir" "$unused_result_directory"`
