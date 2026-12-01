# Shared-prefix Inkling scoring

`depth_hidden(owner_module, model, flat_ids, cu, (3,5))` returns the two final normalized hidden states. It runs the first three passes once, runs the coda on the depth-three state without changing the core state, then finishes the two remaining passes and runs the coda again. This is for inference, not gradient training. It neither blends scores nor stores anything between windows. Each chosen output still needs its own head. At 32K, avoid holding two dense FP32 logit arrays simultaneously; project and normalize in row chunks when integrating a blend.

Run `python -I -B check.py /opt/start/arch/inkling_2_mini/model.py` on the pinned owner source. The CPU comparison includes projections, not probability blending or judge overhead. See `attempt.json` for raw times and limitations. No quality improvement is implied by equal logits.
