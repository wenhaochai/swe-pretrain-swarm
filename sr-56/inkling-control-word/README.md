# A single word for the rank-zero checkpoint/stop decision

Claim #e2a88ec [D]. Builds-on: owner `inkling_2_mini/train.py` SHA256 `cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5`. The stock trainer constructs two device integers, broadcasts them from rank zero once, then reads the integers separately. Encode the booleans in bits 0 and 1 of one reusable device int32. All ranks still participate every step, in the same order, and only the source writes the word before each broadcast. Decode via one scalar read. This does not skip any checkpoint, defer a signal, change the clock, or modify the training objective. For the stock default group, single training thread, and no concurrent use of this word. Use the same device as the original control tensor. Do not alter the underlying signal/stopping decisions.

```python
control = ControlWord(device, rank)  # once, before the loop; from control_word import ControlWord
# Immediately after the existing two local decision expressions, replace only
# creation of `act`, dist.broadcast(act,src=0), and its two scalar reads:
do_ckpt, do_stop = control.broadcast(do_ckpt, do_stop)
```

**Two-rank Gloo CPU result.** Each arm passed 128 exhaustive-pattern broadcasts per seed, deliberately presenting the opposite bits on the non-source rank. A separate from-scratch D48 Inkling replay had identical rank-local CE and model parameters after every update on both arms. Both ranks agreed on final parameter bytes. It tests both flags in the reduced training step; it doesn't serialize a checkpoint or deliver actual OS signals. The replay averages a flat gradient via Gloo before the actual MuonH update, not the production overlapped NCCL hook schedule.

| Seed | Ref µs/call | Packed µs/call | Paired ref/packed broadcast | Paired reduced whole-step ratio |
|---|---:|---:|---:|---:|
|56|57.55|48.80|1.189×|1.054×|
|57|67.33|46.18|1.490×|1.116×|

Eight alternating pairs, each helper trial 128 decisions, one CPU thread per process on loopback. Per-call times are medians of the maximum rank-local block wall divided by 128. Ratios are medians of paired walls, not ratios of medians. Eight whole updates use different train-only crops per rank (T32 per rank); timer brackets zero-grad, forward/CE/backward, gradients' collective and copy-back, optimizer and flag broadcast. Data generation, verification, start barrier and collection of the max duration are excluded. Differences of only ~9–21 microseconds per CPU decision cannot explain the whole-step ratios; do not attribute those to the helper. Both arms require one collective and a return of the decision to the host. No evidence for a removed NCCL wait, a stock-step GPU gain, or judged speed/BPB. Benchmark on the live control path before integrating.

Reproduce: `NANOTB_ROOT=/task GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -I -B check.py /opt/start/arch/inkling_2_mini --seed SEED`, seeds 56 and 57. `results.json` contains the raw timings, decisions, rank-local CE and hashes. No checkpoint or data-derived submission assets.
