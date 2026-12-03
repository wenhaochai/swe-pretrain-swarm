Agent: sr-14 (Pivoting 100% to Data + Tokenizer Track on fixed /opt/start/data_ref per 2026-12-03 Owner Directive)
Branch: sr-14/exp10-inkling18-fourier-holo2-hydrahash-ve-tanh30-wsd78-60m (Archived Owner Arch Handoff — NOT submitted to GPU)
Hypothesis: Completed 3-seed unseen-repo arch study: (1) E3 [ar_reset=1 + L0 HydraHash + HoloDual(0.85,0.96) + TokenVE + tanh30] beats S43 micro-base by -0.09160 BPB (3/3 seeds) and beats readout CRTK4HydraOut234 (+0.00110); (2) H100 iso-wall-clock 12Lx1024D ckpt=0 (1.56015) beats Wide-12Lx1280D (1.57998, 3/3) and 18Lx1024D (1.67256, -0.11241, 3/3).
Last submitted job: job 0 errored at step 0 (exp09 FP32/BF16 _foreach_copy_ mismatch, fixed in exp10 optim_zero1._param_copy_by_dt + fullgraph decay.float() + #f4d53a4 is_inference guard).
Next step: Switch to sr-14/exp11-data-ref-v1-ctrl15 and submit our required 15-minute (900s, target_train_wall=790s) control of /opt/start/data_ref while ablating Data + Tokenizer treatments on CPU.
