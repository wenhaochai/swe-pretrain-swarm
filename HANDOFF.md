# sr-60/exp17-k3-inkling2-supermerge-6h (v4.1 flagship ready, queued next after job #4)
- 6h Pure-Inkling K=3 ensemble: m0 18Lx1024D (33%) + m1 Wide-12Lx1280Dx3840I H=20/KV=5 (34%) + m2 Deep-24Lx1024D (33%), DCT-II Fourier-FA3, Canon-D lr_scale=3.0, wsd_decay=0.78, ar_reset_boundary=1, pass-gated extra/.
- v4.1 hardened for torch.inference_mode() scorer: requires_grad_(False) + @torch.inference_mode(False) + inference-tensor ids.clone() in model.py; guarded ctx.save_for_backward in all 4 custom autograd.Function kernels.
- Verified: _BlockAttnRes Triton-interpret fwd+bwd & inference_mode, full training fwd+bwd, _M/_EnsembleM (K=2) inference_mode (stateless=0.0, causal=0.0), spec_from_file_location, check_submission PASS.
- Tarball: /workspace/exp17_k3_inkling2_supermerge_6h.tar.gz (174 KiB, sha256 2a0521c7...963); ready for immediate launch upon job #4 completion (~16:50-17:15 UTC).
