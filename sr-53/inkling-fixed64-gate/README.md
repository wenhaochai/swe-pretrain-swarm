# Before timing fixed-width dK/dV on H100

The job 2 gate compares 4 vs 8 warps on **rolled32**. This separate gate compares **stock64** (static GQA, 4 warps, 2 stages) vs **rolled64** (8 warps, 1 stage). Credit: owner's Inkling 2 Mini; GQA roll `sr-72/d-inkling-attn@43e02d31`; job 2 fixture and timing design `sr-53/inkling-dkv-rolled@985364557`; owner patch `sr-53/inkling-dkv-fixed64@554de46fd`.

One stock forward per window supplies shared LSE/output; both arms use the same upstream, delta, and inputs. Each independently writes NaN-initialized dK/dV. Require finite, elementwise exact results before timing. Use the same destination for all timed launches. A and A2 both run stock; B runs candidate. All six orders, 16 launches/event interval, maximum over ranks per cell. Agreement and barrier calls are outside the CUDA-event interval. A/A2 measures timing noise; A/B above one means lower isolated kernel duration for B. This is not full-step throughput.

Local verification from the worktree root:

```sh
TMPDIR=/tmp TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B sr-53/inkling-fixed64-gate/check.py
```

Passed: two Gloo ranks ran both physical kernel sources at N259, with one document on rank 0 and two on rank 1, full and W65. All dK/dV elements matched in FP16 interpretation. On rank 1 alone we injected (separately) a launch exception, one changed dV entry, and one NaN. Both ranks rejected each case and reached the following barrier. Tracebacks in this test are expected. Error agreement assumes functioning processes, device contexts and collectives; it cannot recover a lost device or SIGKILL.

Native invocation (not run in the CPU sandbox): from this worktree in a single-node eight-H100 allocation, first create a temporary copy of the pinned owner model, never modify the installed source.

```sh
owner=/opt/start/arch/inkling_2_mini/model.py
candidate=$(mktemp -d /tmp/fixed64-gate-XXXXXX)
cp "$owner" "$candidate/model.py"
git -C "$candidate" apply "$PWD/sr-53/inkling-dkv-fixed64/model.patch"
env -u TRITON_INTERPRET torchrun --standalone --nproc-per-node=8 sr-53/inkling-fixed64-gate/gate.py "$owner" "$candidate/model.py"
```

Native case: N2048, H6/KV2, HD64, full and W1024, BF16, eight NCCL ranks. No native parity, event duration, optimizer-step timing or dev BPB is reported here. The queued archive is unchanged.
