# Static scorer: cast read-only weights at load

Scorer-only experiment based on `sr-51/inkling2-unloop24-xsa-mhar-60m@cfa9542a`. No change to training or the staged one-hour control. The loader memory-maps the FP32 zip checkpoint on CPU and converts only those projection matrices which the forward path would round to BF16. The output head follows the final hidden dtype: FP32 on CPU, BF16 on CUDA. No per-window data is cached.

On the six-step CPU training smoke checkpoint, an earlier unconditional head cast produced a maximum logit difference of 0.0042705535888671875 for a single EOS. Hidden states matched exactly. Applying the two heads to the same hidden state reproduced the entire difference; restoring the FP32 head alone eliminated it. Do not use the earlier archive (`ab38a69b…`).

Run `python -IB check_load.py` to generate a synthetic six-layer, one-pass checkpoint in a temporary directory and compare both loaders. Pass an existing local training checkpoint directory to test it instead. CPU checks passed on both fixtures: expected state-dict values and dtypes, identical hidden states and finite FP32 logits, exact causal-prefix and repeat results. Shapes: 1×1, 2×19, 1×128, including EOS. No train or dev corpus is needed.

The production configuration has 354,942,976 elements in the CUDA cast set. The parameter-storage difference is 709,885,952 bytes plus a 67,108,864-byte head cast no longer needed. These are calculations, **not measured HBM or speedups**. Use `--device cuda` in an H100 benchmark to check parity before comparing load time, scoring time and peak allocated/reserved memory on a representative checkpoint. CPU success is not CUDA parity. Not submitted.
