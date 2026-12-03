Queue status: Job 6 (exp08@95b67030, sha256:32e6b5fc) queued; cancel requested (pre-pivot 6h + N1 doc_start._version crash).
Active track: /opt/start/data_ref/ v2 (12L Inkling 2 Mini, 12/12 non-data files SHA256-locked, target_train_wall=790s).
Hypothesis (exp10b): Zero-GIL SPSC mmap extra_stream (618->433ms/st) + S1 QMC/ctxw (-0.1650 eq-step / -0.1969 wall-match, 3/3 seeds).
Staged tarballs: exp10a v2 ctrl (sha256:87d1ab55) & exp10b mpextra+QMC (sha256:a9d7cc3e), 8-rank DDP + inference_mode + score verified.
Next step: Once Job 6 clears, rm -f /shared/long_run/sr-32 -> submit exp10a (15m v2 ctrl) -> submit exp10b (15m v2 treatment) -> 1h confirm.
