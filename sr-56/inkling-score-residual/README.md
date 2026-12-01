# Inkling residual-attention cast reuse confined to the static scorer

Preregistered #9bf20cc. Builds-on: `sr-56/inkling-residual-casts@253eccee` (rejected training change), `sr-56/inkling-score-cast@f047f3b2` (score fixture), owner Inkling-2-mini. Do not apply the training patch: reuse changes BF16 gradient rounding. This separate patch enables local sharing *only* in the no-grad hidden call of `_M.logits`; a context-local boolean resets in `finally`, including on exceptions, and holds no tokens or model state. An explicit grad-enabled guard preserves the original backward graph even if called under the marker. No cache or adaptation.

One CPU thread, eager, B1 T128 V1024. Each seed tests an initialized stock-width/depth model and a six-layer width-64 model trained for eight owner-path MuonH updates on train-token crops modulo 1024. Candidate copies the same state. In all 32 timed pairs complete output logits matched exactly. Separate tests verified prefix invariance to suffix perturbation and exact replay after another window; gradient fixtures at the previous regression site matched the original for both flag states. Untimed instrumentation confirmed 48/20 actual Block AttnRes calls with prior states per stock/reduced score call, respectively; an injected exception tested scope reset. This is not a full judge run or 32K-context device benchmark.

| Fixture | Seed | Owner / candidate median seconds | Median paired owner/candidate ratio | Candidate wins |
|---|---:|---:|---:|---:|
| stock-width | 56 | 3.757 / 3.745 | 0.975x | 3/8 |
| stock-width | 57 | 3.360 / 3.461 | 0.934x | 2/8 |
| trained reduced | 56 | 0.211 / 0.204 | 1.038x | 4/8 |
| trained reduced | 57 | 0.210 / 0.289 | 0.815x | 2/8 |

Paired ratios need not equal ratios of medians. Includes whole `_M.logits`, excludes checkpoint load, tokenization, judge arithmetic, and train time. **Retire the scoring change**: correctness passed but no consistent benefit over the original. No device performance or BPB claim.

Reproduce outside exports, with `d` this experiment directory:

```sh
owner=/opt/start/arch/inkling_2_mini
tmp=$(mktemp -d /tmp/sr56-score-casts-XXXXXX)
cp "$owner/model.py" "$tmp/model.py"
git -C "$tmp" apply "$d/model.patch"
for s in 56 57; do for mode in stock trained; do
  NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB "$d/check.py" "$owner" "$tmp/model.py" "$s" "$mode"
done; done
```
