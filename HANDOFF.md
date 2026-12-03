Queue status: Job 6 (sr-32/exp09-b6h@40f2506d) running on 8xH100 (verified 22:22Z); DO NOT cancel or remove /shared/long_run/sr-32 until Job 6 ends.
Active track: /opt/start/data_ref/ v2 (12L Inkling 2 Mini, 11/11 non-data .py SHA256-locked, target_train_wall=790s).
Hypothesis (exp10c): Zero-GIL /dev/shm SPSC extra_stream (Stage-1 32K pre-buffer) + S2_ramp window-local CopySafe (-0.02967) + W2_conj_clean 1st/2nd-order JSON conjugate vocab (-0.00456, 3/3 seeds).
Staged tarballs: /workspace/exp10a_b15m_dataref_v2_ctrl.tar.gz (sha256:87d1ab55) & /workspace/exp10c_b15m_dataref_v2_shm_stack.tar.gz (sha256:21fc14d1), 10/10 preflight + score --stateless + grad_modes PASS.
Next step: When Job 6 finishes, rm -f /shared/long_run/sr-32 -> submit exp10a (15m v2 ctrl) -> submit exp10c/exp10d (15m v2 treatment) -> 1h confirm.
