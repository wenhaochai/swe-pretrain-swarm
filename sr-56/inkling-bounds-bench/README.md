# Three-arm benchmark for Inkling tile bounds

Builds-on: sr-72/d-inkling-attn@72e23db (attention and synthetic H100 benchmark shapes), sr-56/inkling-tile-endpoints@da1d0ad6, sr-56/inkling-inline-bounds@1338f3d3. Preregistered #a231fb7. Harness only, not a submission. Does not train, access data, modify an archive or select a variant automatically.

**Question:** Is preparing bounds from endpoints, or computing them inside attention, faster than the original when the entire forward and backward is counted? This compares three variants of the same fused operation; it does not establish the fused kernel's parity with the original Inkling model. Use sr-72's reference checks separately.

## Run

Export the three source files from their pinned Git commits into separate new empty directories. Run the following from outside those directories; `BENCH` is this branch's directory. The CLI checks the SHA-256 of each file before importing it. It loads the parent under two distinct module names, so the endpoint replacement cannot change the control. All arms share tensor inputs, output adjoint, tile shape and exact packed document layout.

```sh
# P = .../inkling_attn_fused.py, E = .../endpoints.py, I = .../inline_attention.py
python -IB "$BENCH/test_gate.py"
TRITON_INTERPRET=1 python -IB "$BENCH/bench.py" "$P" "$E" "$I" --cpu-smoke --mode sliding --docs-per-window 4
# On an actual sm90 device, outside scored training unless its time is explicitly budgeted:
python -IB "$BENCH/bench.py" "$P" "$E" "$I" --mode sliding --docs-per-window 4
```

Each invocation tests one layout/mode. Use `--mode full` or `--docs-per-window 1`, and `--seed`, for separate comparisons. No timing cap: don't silently append this to a deadline-limited judged run. GPU shape N=65536 (two 32K windows), H12/KV4/HD64, relative extent/window 1024, BF16 activations; no host synchronization is inserted *inside* forward/backward. The device is synchronized immediately before and after each timed invocation. Base inputs and document arrays are pre-created identically, **bound preparation stays inside**. Each arm warms up; each then runs in each of the six permutations once. JSON includes paired CPU-wall milliseconds and, on CUDA only, extra peak **allocated** bytes over the live base per arm (not reserved memory or process peak). Compilation/warmup, parity capture, training trunk and optimizer excluded. Six pairs are a screen, not a statistical confidence interval.

**Gate before timing:** compare an independent repeat of parent and both candidates with the first parent on output and all six gradients. Chunked FP32 comparison on CPU after capture. Nonfinite values fail. Require exact numeric equality except GPU dP (striped atomic-add lag projection gradient), where max-absolute-difference / max-absolute-reference must be <=1e-4. The same gate applies to the parent repeat; failures suppress timing rather than relaxing tolerance. One repeat is diagnostic, not an estimate of the tails of GPU nondeterminism. `test_gate.py` injects a mismatch and a NaN into every field and exercises the dP exception. This benchmark alone cannot choose a training recipe.

**Local smoke:** Torch 2.10/Triton 3.6 CPU FP32 interpreter, N79. Sliding/4 docs per window, seed 56 and full/1 doc per window, seed 57. All seven errors were zero in all three comparisons in both cases; both exercised all six orderings. Parent/endpoints and parent/inline paired ratios: 1.112x and 1.176x (sliding); 0.871x and 0.804x (full). Mode, layout and seed vary together, so this is not evidence that sliding benefits more than full. No measured H100 speed or dev BPB. Keep the parent until device results are available.
