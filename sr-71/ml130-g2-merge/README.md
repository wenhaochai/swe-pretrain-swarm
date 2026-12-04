# sr-71 G2 merge-ready (#50f2bd4): v1_130m + fused static_sconv + scale + residual epilogue (exact math)

Builds-on: sr-71/ml130-g2-sconv-kernel@25a8680d (job 9 evidence), which builds on /opt/start/mainline/v1_130m.

This is the merge-ready form for Group C: `/opt/start/mainline/v1_130m` with ONLY these two files changed.
`train.py` and everything else are byte-identical to v1_130m. See `g2_vs_v1_130m.diff`.
- `inkling_static_sconv.py`: new op `sr71::sconv_res`. It runs the stock static_sconv fwd body, then an epilogue computing `out = residual + y*scale` (with an optional bf16 cast) via explicit `mul.rn`/`add.rn` PTX, so there is no FMA contraction and the result is bit-identical. Backward goes through register_autograd using the stock formulas.
- `model.py`: `G2_EPILOGUE` (phase 0: residual add + cast moved into the compiled post-sublayer graphs) and `G2_KERNEL` (phase 1: the op above). Both default to True. If the kernel raises, the forward falls back to phase 0, which is the same math.

Evidence (job 9, self-contained in-run reference, `sr-71/ml130-g2-sconv-kernel`):

| arm | GPU ms/step median |
|---|---|
| stock (ref steps 21-200) | 321.4 |
| stock (ABBA) | 321.9 |
| phase 0 (ABBA) | 316.8 |
| phase 1 (parity steps 21-200) | 316.3 |
| phase 1 (ABBA) | 316.6 |

- G2 saves 5.3 ms/step (1.6%). Phase 1 and phase 0 are equally fast within noise.
- `[g2k]` on-device check: 0/4,194,304 elements differ from stock, in both the fp32-out and bf16-out modes.
- `[parity]` vs in-run stock over 200 steps from seed 0: step-1 |dL| = 0, max |dL| 0.0315 @197, final 0.0023, so PASS. Step 2 differs by 1e-6 because the dscale reduction order differs.
- Judge checks: ok, roundtrip, causal, stateless, offsets all True; dev_access []. Peak memory 18.42 GiB.
- CPU tests (`t_g2c_*.py`) all show 0.0 diff, including the inference_mode and aot_eager compile tests.

The job from this directory is a full FRAC=0.1 seed 0 run with stock train.py, as an end-to-end confirmation.
