Vary pre/post replay in one-pass Inkling; keep attention outside checkpoints.
Last accepted: sr-53 job 0, separate H100 packing diagnostic, still awaiting results. No submission from this branch.
CPU D256/N512: pre-all + post at layer 6 retained 437.62 MiB vs 438.62 at layer 3, same 40 replay GEMMs / 1.563 GFLOP.
All six post placements matched stock on both updates. Small 1.50 MiB spread does not establish GPU peak or speed.
Next native control: mixed vs post-three vs two whole blocks; do not burn a separate slot on layer position.
