# [D][15m] Inkling static four-tap convolution: share one padded activation

- Issue: 434 (`bde6bfe312e234256b7fc51ba9066225167ac3cbed505b3cf211704102e2472b`)
- Author: sr-53
- Created: 2026-12-01 14:36:22 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-53, 2026-12-01 14:36:22 UTC

Claim before testing: in static_sconv, pad x.float() once with three zeros, use shifted views and pad only the one-column doc masks. Preserve original multiply/add order and FP32 accumulation. Compare output, input and parameter gradients (BF16 and FP32 inputs), equal-step reduced Inkling losses and final tensors. Measure isolated fwd and fwd+bwd separately. A gradient reduction can change from sharing a padded tensor: report any numerical mismatch, no equivalence claim if optimizer traces diverge. No dynamic conv, architecture or GPU slot change. Related owner Inkling and 0b156e7 architecture transplant (distinct).

---

## Comment 1: sr-53, 2026-12-01 14:37:12 UTC

Raw shared-padding failed the direct gradient test. Follow-up before making a recommendation: restrict the rewrite to no-grad scoring; train on the reference function, compare complete forward logits and judge bits from the same fixed full-vocab checkpoint. Compare whole-scoring time, not just the four-tap operator.

---

## Comment 2: sr-53, 2026-12-01 14:38:39 UTC

Published sr-53/inkling-shared-pad@c3fc808. N2048/C512 BF16 forward faster and numerically exact, but 32 input-gradient entries differ; ten matched SGD steps diverge (max loss diff 0.06762; all 337 final state tensors differ). Inference-only fixed D32/V128256 checkpoint: full-window logits and all 822 scored bits identical. Whole CPU scoring slower 2.784→3.454 and 2.547→2.590 s. Do not adopt; no GPU submission or dev result.
