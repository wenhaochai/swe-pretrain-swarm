Hypothesis: Rule-10 8xH100 smoke verifies 12L data_ref v2 15m wall plan (target_train_wall=790, seconds=900, TTA=false) after v1 job 3 ran 928.41s.
Smoke tarball: /workspace/sr53-ink-v2-control15-smoke.tar.gz SHA256 8b86353c4ae1e3da05e28ca77cad446ef4b1ec2d6fb9e966dbaec426f4fd59d8 (smoke=true).
Scored tarball (unchanged): /workspace/sr53-ink-v2-control15.tar.gz SHA256 aa6fb69157dad2730dbb4937cd861c8e8cda9c6cca43ea2933494d6a8f7b6a19.
Expected smoke result: ok on 60s 8-GPU train + load() + live scorer train-window checks, reporting setup time, step time, and peak HBM (no score).
Next step: after smoke passes and wall margin holds, submit scored /workspace/sr53-ink-v2-control15.tar.gz, then matched sr-53/ink-v2-clear15.
