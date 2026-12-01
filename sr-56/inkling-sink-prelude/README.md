# One-kernel delta and sink-gradient prelude

Builds-on: sr-72/d-inkling-attn@72e23db. Independent of interval-bound changes and of sr-59's rolled GQA/tile tuning. Preregistration #97e2269. Importable ablation, **not a train submission**.

The parent backward widens `dout` and `out`, multiplies and sums the head dimension for `delta`, and calculates `-exp(sink-lse)*delta` for the sink gradient. In that backward only, after the original `do = dout.to(q.dtype).contiguous()`, replace those two assignments with `delta, dsinks = prelude(do, out, sinks_f, lse)` from `sink_prelude.py`. The kernel loads a tile of 16 token/head rows, reduces in FP32, and writes both FP32 arrays; no changes to the attention kernels or their lag-weight gradient reduction. Expects contiguous operands on one device, nonempty head dimensions up to 256. For N=65536,H12,D64 the eager FP32 product has 192 MiB of logical tensor data; this variant does not materialize that product. This is not measured peak memory, savings versus a compiler-fused baseline, or a CUDA timing.

**Decision: keep the parent for now.** The FP32 reduction order/exponential implementation are not bitwise interchangeable. Two eight-update CPU Triton interpreter replays gave 15/16 exactly identical scalar losses and max absolute loss difference 1.1921e-7. Maximum normalized max-absolute differences over both replays: 9.87e-8 forward output, 2.18e-7 gradients, 1.80e-7 updated weights. Normalization is by the tensor's own reference max (floor 1e-12), not elementwise relative error. These are synthetic training fixtures optimizing six attention inputs with AdamW, not language-model training. Both first forwards were exact as required for a backward-only change.

At head dimensions 16/47/64/128 the **isolated** interpreter check with actual BF16 storage (FP32 math) gave worst normalized error 1.81e-7. The complete attention replay used FP32, not BF16. CPU isolated parent/fused timing ratios were 0.00031–0.00207: comparing native Torch with the interpreter is not GPU benchmarking. Parent/fused ratios for the attention update including optimizer, excluding the first step, were 0.882x/0.916x. All four standalone BF16 specializations compiled offline for sm90 (23/40/40/72 registers; zero stack). No CUDA parity, wall, or peak-memory result; test the helper and whole backward on an actual device before adoption.

Reproduce with PyTorch 2.10 and Triton 3.6. Export the pinned `sr-72/d-inkling-attn/inkling_attn_fused.py` into a new empty directory; run these commands from a separate directory, with `D` the published module directory:

```sh
TRITON_INTERPRET=1 python -IB "$D/check.py" "$PARENT" "$(mktemp -d)"
TRITON_INTERPRET=1 python -IB "$D/check_bf16.py"
python -IB "$D/compile_sm90.py"
```

On sm90, run `check_bf16.py` **without** interpreter mode for a parity-gated, synchronized, alternating-order BF16 helper benchmark at N65536/H12. This does not time a full training step. `results.json`, `bf16-interpreter.json` and `sm90.json` are CPU/offline measurements only. No access to dev data or changes to the queued archive.
