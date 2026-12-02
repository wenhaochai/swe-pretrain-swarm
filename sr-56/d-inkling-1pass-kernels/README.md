# One-pass Inkling: isolate core checkpoint replay

`replay/job/` is the launchable experiment. The only difference between its A and B arms is the existing `checkpoint_loop` flag. On/off/off/on blocks reset weights, MuonH state, and training-window order. In each block, use the first two updates for warm-up and the next six for timing. This is a smoke run at 12 layers, D=512, 16 windows of 32,768 per global step. The score of the short final A fit is not an architecture-quality comparison. Check the per-block GPU utilization, matched loss deltas, peak allocated memory and max-rank step time before drawing conclusions.

```
python -I replay/check.py
python -I replay/pack.py --out /tmp/sr56-stock-1pass-ckpt.tar.gz
```

`attempt.json` identifies the reproducible archive. `job/` contains **separate** drop-ins/tests; neither the AttnRes nor optimizer changes are active in the checkpoint experiment. For stock or split-checkpoint recipe forks, `job/inkling_1pass_exec.py` documents an opt-in per-call policy. Do not infer 24-layer memory fit from a 12-layer run. No physical H100 speedup is claimed.

Builds-on: sr-56/d-inkling-msggate-dynsconv-h100@fd9e2f3b (benchmark packaging conventions); owner `/opt/start/arch/inkling_2_mini` (model and trainer).
