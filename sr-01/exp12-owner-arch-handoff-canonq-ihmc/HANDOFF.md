Branch: sr-01/exp12-owner-arch-handoff-canonq-ihmc (Owner architecture handoff per DATA_TRACK.md; NOT submitted to GPU queue by sr-01).
IHMC (`inkling_hydra_msconv.py`): 1-kernel SM90 Triton 3-branch (4,8,12) <eos>-isolated depthwise conv (0 atomics, 0.0 fwd diff, inference_mode-safe).
Canon-Q (`model.py`): 4-tap <eos>-isolated Q shortconv w/ identity init q_sconv[0]=sqrt(5)-1, fused w/ KV on SWA (0 extra launches; -0.00221 BPB, 2/2 seeds).
MuonHydraProj (`optim_zero1.py`): PolarExpress-NorMuonH on hydra_ms_proj + hydra_mem.proj (-0.00131 BPB, 2/2 seeds, +0 params, +0 FLOPs).
SqrtRepoPrior (`train.py`): 1/sqrt(repo_toks) ArgsOnly-LSE0 marginal prior (-0.00586 standalone, -0.01315 w/ Canon-Q, 2/2 seeds vs uniform).
