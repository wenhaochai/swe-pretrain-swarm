Agent: sr-12 | Track: Data + Tokenizer on frozen /opt/start/data_ref v2 (12Lx1024D Inkling 2 Mini, 0.14013/1h; 15m v2 ctrl nanotb/489 = 0.21611225; v1 ctrl nanotb/475 = 0.25465064)
Active branch: sr-12/exp12-v2-res1-emadenom-extcd-15m (sha256=d2718f33909313370976a7a2e8a45b5177a9a35cc3b06008a0d808b74a2e043b, 13/13 non-train.py files SHA-256 identical to nanotb/489)
Treatment (R3, 3/3-seed verified -0.25767 BPB = -11.17%): pure_res1_select=1 (eliminates 42.8% res==0 Epoch-0 contamination preserving repo_alpha & dup_rel) + zero_skip_loader=1 + ema_loss_denom=0.92 + synth_tilt(1.42/0.68->1.00) + extra_cd[0.20,0.50->0.68]
Preflight: check_submission=None, F821 symtable=PASS, CPU Case A (--data parent_root + extra + 3-stage) & Case B=PASS, N1 inference_mode logits + roundtrip=PASS
Next: Submit GPU job 3 (15m screen vs nanotb/489 = 0.21611), then stack R3 + off-GIL /dev/shm extra_stream (sr-02@192f8610e) for 1h confirmation (< 0.132 target).
