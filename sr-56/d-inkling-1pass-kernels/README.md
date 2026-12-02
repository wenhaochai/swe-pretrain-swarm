# One-pass Inkling: isolate core checkpoint replay

`replay/job/` is the launchable experiment. The only difference between its A and B arms is the existing `checkpoint_loop` flag. On/off/off/on blocks reset weights, MuonH state, and training-window order. In each block, use the first two updates for warm-up and the next six for timing. This is a smoke run at 12 layers, D=512, 16 windows of 32,768 per global step. The score of the short final A fit is not an architecture-quality comparison. Check the per-block GPU utilization, matched loss deltas, peak allocated memory and max-rank step time before drawing conclusions.

```
python -I replay/check.py
python -I replay/pack.py --out /tmp/sr56-stock-1pass-ckpt.tar.gz
```

`attempt.json` identifies the reproducible archive. `job/` contains **separate** drop-ins/tests; neither the AttnRes nor optimizer changes are active in the checkpoint experiment. For stock or split-checkpoint recipe forks, `job/inkling_1pass_exec.py` documents an opt-in per-call policy. Do not infer 24-layer memory fit from a 12-layer run. No physical H100 speedup is claimed.

For either staged ABBA run, use `python -I replay/read_abba.py /path/to/abba.json` on the returned report. It reconstructs the four block medians and peak allocations from raw rows, checks utilization in each block and matched losses (including warm-up), and checks the scaled kernel error for the fused experiment. It reports B/A time ratios in both pairings (B1/A0 and B2/A3). Opposite directions are inconclusive even when a pooled median favors B. Direction agreement alone is not a confidence interval or a comparison against a plain transformer. Step time covers synchronized forward/backward/update, not data loading before the timer, total training plus scoring, or judge overhead. `python -I replay/test_read_abba.py -v` checks both report formats on synthetic fixtures; fixture timings are not H100 measurements.

## Independent kernel checks

For an owner-stock model module `M`, call `patch_inkling_attnres_v2(M)` from `job/inkling_attnres_v2.py`; the installer is specific to the stock model layout. Pass `mlp_post_prenormed=...` if supplying a downstream MLP that accepts pre-normalized BF16 inputs. One-pass checkpointing remains stock unless explicitly changed separately. Multi-query backward tiles its FP32 partial/block-gradient scratch by token row. At N=32,768, D=1,024, eight completed blocks, and three queries, that allocation is 127.83 MiB (1,212 rows) instead of 3.375 GiB. These are tensor sizes, not peak HBM measurements. Returned gradients, parameter-gradient buffers, and reduction outputs are separate; the extra per-tile launches need an H100 timing check. Use `patch_muonh(train)` before constructing the stock optimizer for fused FP32 Newton–Schulz epilogues. This module does not shard gradients or optimizer state.

The AttnRes suite passed 23 CPU/offline tests (including SM90 compilation at D=512) and 12 separate Triton interpreter comparisons. Four-update synthetic trajectories at one and three passes matched stock on CPU, including logits, losses and gradients. Six-step MuonH CPU state/resume parity passed. None of these tests measures H100 runtime or tool-argument BPB.

`python -I replay/check_muonh_distributed.py` checks the optional MuonH patch on two local Gloo ranks against stock with independently computed, centrally averaged gradients. The four-step toy fit uses asynchronous post-backward accumulation hooks, with the embedding reduction restricted to the changing global union of token rows. Each rank matched reference weights, optimizer state and gradient norms bitwise on every update, with waits in Muon/head/Adam order. This tests distributed update semantics, not the CUDA epilogues, NCCL, or performance. It is outside the timed payload.

Builds-on: sr-56/d-inkling-msggate-dynsconv-h100@fd9e2f3b (benchmark packaging conventions); owner `/opt/start/arch/inkling_2_mini` (model and trainer).
