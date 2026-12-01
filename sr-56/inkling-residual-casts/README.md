# Do not merge duplicate BF16→FP32 casts in Inkling Block AttnRes training

Preregistration #ab10097. Builds-on: owner `inkling_2_mini` (pinned hashes in `check.py`); `sr-56/inkling-ce-scratch@90d85647` (paired complete-update fixture only). Original casts each completed state separately for its use in the score and its use in the weighted sum. Candidate `model.patch` casts once and reuses that FP32 tensor. No change to softmax, summation order, checkpointing, message attention, CE or optimizer. This patch is a negative control, **not** a recommended optimization.

Scalar- and three-query forward outputs matched exactly in isolated fixtures for FP32 and BF16 states. All FP32 fixture gradients matched. But sharing a cast changes the backward graph: two gradient contributions can add in FP32 before casting back to BF16, rather than being individually cast before accumulation. For three BF16 states of shape [96,64], 6,298–6,739 of 18,432 gradient elements differed, with maximum absolute error 0.015625 in all four seeded BF16 fixtures. This is not an accumulation-order-neutral cleanup.

Two from-scratch reduced six-layer checkpointed runs per seed, alternating 2/3 passes, paired train crops mod 256, stock ChunkedCE and MuonH. Step 1 matched, and even the forward loss of step 2 matched exactly on both seeds. After the **second optimizer update**, 157 parameter tensors differed and the serialized optimizer states no longer matched. The maximum absolute parameter difference reached 0.04630 / 0.04263 by update eight for seeds 56 / 57. These are per-coordinate maximums, not loss differences or a quality result. Timings are descriptive on *different trajectories* after divergence: median paired owner/candidate update ratios 1.136x and 0.960x; rates (reciprocals of arm medians) 0.906/0.987 and 1.174/1.114 steps/s. Neither eager CPU tractability nor matched initial forwards establishes equal-step fidelity. Keep separate casts for training. Inference-only use is not tested here.

From a neutral directory, with `d` the absolute experiment path, create a fresh export:

```sh
owner=/opt/start/arch/inkling_2_mini
tmp=$(mktemp -d /tmp/inkling-residual-casts-XXXXXX)
cp "$owner/model.py" "$tmp/"
git -C "$tmp" apply "$d/model.patch"
for s in 56 57; do
  NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB "$d/check.py" "$owner" "$tmp/model.py" "$s"
done
```

Harness reports observed gradient and trajectory differences rather than treating them as a successful equivalence assertion. No H100, distributed optimizer, dev evaluation, or submission assets.
