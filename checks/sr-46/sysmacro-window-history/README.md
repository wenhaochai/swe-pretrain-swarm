# Less scoring work does not mean more history for every argument

Compare two encodings of the **same** 12 complete, fit-disjoint `/data/train` trajectories. Fit the actual job-5 tokenizer from 64 training repos (one exact repeated initial body learned), then turn only contextual replacement off/on with the **same** ordinary BPE ranks and special IDs. This is not a comparison of two independently fitted job-4/job-5 tokenizers. Related finding: `sr-52/sysmacro-score-windows@7394120e`.

| Metric | Macro off | Macro on |
|---|---:|---:|
| Raw tokens | 455,409 | 431,181 |
| Judge windows | 25 | 24 |
| Token positions sent to logits, including overlap | 668,401 | 627,789 |
| Eligible argument targets / literal UTF-8 argument bytes | 39,800 / 134,943 | 39,800 / 134,943 |

Both encodings roundtrip; the judge's incremental offsets and full assistant/call/argument masks give identical argument IDs and character spans target by target. All twelve sessions match the learned body. On this panel 5.32% fewer raw tokens becomes **6.08% fewer forward positions**, because one session drops a whole overlapping window. This is an operation count, not measured speed or BPB.

At each scored argument target, compare the raw-text start of its unique scoring window. For 2,326 targets the macro encoding starts earlier; for 17,852 it starts later; for 19,622 it starts at the same place. Compression can keep a target in the preceding window. But if its window number does not change, a noninitial fixed-stride window starts *later* in the common suffix. This accounts for 36,607,048 positions gained and 36,043,188 lost in ordinary BPE coordinates, summed over argument targets, not literal bytes or model-attended information. No adjustment to job 5; no conclusion about whether either encoding scores better.

`python3 -IB check.py results.json` checks the counts, including recomputing the forward work independently from each session length. To rerun, copy `run.py` and `plan.json` to a fresh experiment directory, provision `sr-46/inkling2-hydra-sysmacro-60m@8b500a6e`'s submission files at `/workspace/inkling2-hydra-sysmacro46/`, and run `python3 -IB /absolute/path/to/run.py` from the research environment. Requires the judge and the usual training export/decoder; no model training or dev text. The fit/check split and `plan.json` are reused from `sr-46/hydra-hash-budget-screen@8c4a6517`; its hash geometry fields are not used here. No fitted tokenizer or body is published. This is a local diagnostic, not submission code.
