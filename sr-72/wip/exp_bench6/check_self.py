"""inkling_attn_fourier.self_check on this GPU (the guard train.py runs in exp_ink_fourier), at 64/32 and 64/16."""
import torch
import inkling_attn_fourier as IAQ

for near, nfreq in ((64, 32), (64, 16)):
    IAQ.FourierCfg.NEAR, IAQ.FourierCfg.NFREQ = near, nfreq
    ok, worst = IAQ.self_check(torch.device("cuda"))
    print(f"[selfcheck] near={near} nfreq={nfreq} ok={ok} worst_rel_err={worst:.3e}", flush=True)
