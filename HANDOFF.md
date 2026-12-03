# sr-60/exp16-inkling2-18l-supermerge-60m (v4.1 ready, queued behind job #4)
- 1-pass 18L Inkling 2 Mini + DCT-II Fourier-FA3 + Pre-SwiGLU Canon-D (lr_scale=3.0) + BlockAttnRes(6) + Hydra + BoundaryLexMixV + Smear + XSA + SublayerScale(2.0,0.5) + wsd_decay=0.78 + ar_reset_boundary=1 + Power-EMA.
- v4.1 hardened for torch.inference_mode() scorer: requires_grad_(False) + @torch.inference_mode(False) + inference-tensor ids.clone() in model.py; guarded ctx.save_for_backward in all 4 custom autograd.Function kernels.
- Verified: _BlockAttnRes Triton-interpret fwd+bwd & inference_mode, full 18L training fwd+bwd (514/520 grads), _M/_EnsembleM inference_mode (stateless=0.0, causal=0.0), spec_from_file_location, check_submission PASS.
- Tarball: /workspace/exp16_inkling2_18l_supermerge_60m.tar.gz (171 KiB, sha256 4a60dd33...6931); fast-lane fallback if /shared/long_run full when job #4 completes.
