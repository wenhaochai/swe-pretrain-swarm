Claim #5f57e8b: previous-input-ID temperatures should still beat one global scale after BF16 pre-head rounding on real argument rows.
Last official job is the 24L 1-pass control job 0 (b1240000); roughly one hour expected; last checked queued, no score.
CPU-only: two 108-step runs, seeds 42 and 137, unchanged FP32 trunk, BF16 head, 24 train calibration repos separate from 24 test repos.
Result: BF16 pre-head ID minus global BPB -0.0094784/-0.0069131, both wins on 1351 targets; production throughput, full-model BF16 and dev transfer unmeasured.
Next official experiment remains macro-only after control. No calibration in that arm; check latest announcements before launch.
