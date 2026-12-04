Hypothesis: Fused SM90 Triton lexical.py (embed fwd/bwd, compose_vocab fwd/bwd, CSR scatter_surface_grad_, in-place fold_surface_rows_) cuts >2.2 GB/step HBM traffic + post-all_gather optimizer launches vs v2 control job 5 (nanotb/546: 0.221347 in 847.47s, 1232 steps).
Tarballs: smoke job 8 PASSED ok=True in 241.70s (58 steps, score 18.07s); scored job 9 RUNNING (/workspace/sr53-ink-v2-lex15.tar.gz SHA256 3644eb69ea13ef1f61673adcf79755e2794a95cc3595033d647f045bbd9ee046).
Expected result: lower fwd_trunk, ce_mtp, bwd, and opt ms in warmed S1/S2/S3 CUDA events, >1232 steps in ~847s, and <=0.22135 dev_bpb_tool_args with exact-same-math and inference_mode parity.
Verification: 8 SM90 PTX kernels (0 spills), 890-check 2-rank Gloo + TRITON_INTERPRET suite, static+dynamic preflight (grad_modes max_diff 0.0), and GPU smoke job 8 ok=True.
Next step: poll scored job 9 at >=300s spacing while staging and preflighting orthogonal Candidate #3 (sr-53/ink-v2-dynsconv-glue15) before job 9 completes.
