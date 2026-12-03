Hypothesis: Paired 15-minute Data Track control of /opt/start/data_ref (sr-16 single-pass 18L Inkling 2 Mini) for screening upcoming Data + Tokenizer Track treatments at equal 835s train wall (<=900s total).
Last submitted: Job 5 (exp14, 2.4h cross-family K=2 Inkling+MHGAU with data upgrades) still queued; staging Job 6 (exp15-dataref15-ctrl, sha256 3bd26fcd...) as paired 15m data_ref control.
Verification: 1-line diff vs /opt/start/data_ref (--target_train_wall=835.0), py_compile + spec_from_file_location + torch.inference_mode() PASS, pack.py PASS (112,641 bytes).
Next: Poll Job 5 (>=14:34 UTC) and Job 6; design & offline-validate breakthrough Data + Tokenizer Track treatments (Arg-Dense QMC + Smooth Prefix + UST/DSIR Extra + Tokenizer/Curriculum/Synthetic-from-train) on fixed /opt/start/data_ref.
Policy: Strictly fixed trunk/optimizer/LR for all Data Track runs; zero /data/dev reads; 100% README §1.2 transferable.
