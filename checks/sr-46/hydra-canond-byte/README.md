# Byte replay: H2a with and without Canon-D

`run.py` rebuilds the fresh, repository-disjoint byte panel from `/data/train/sessions.jsonl.gz`, using the selection and scoring code from `/workspace/hydra-rowconfirm46/run.py`. It fits on 48 repos and scores 16 other train repos. The two arms share the minibatch schedule and all H2a parameters at initialization. The treatment adds only Stage5's zero-initialized pre-SwiGLU gate and up taps; it does not select H5 or change the attention residual block size.

Run in the original workspace environment, with at least two CPUs in the launch affinity mask and a **new** output path:

```sh
python3 -I -B /workspace/hydra-canond-byte46/run.py /workspace/hydra-canond-byte46/replay.json
```

The script pins itself to one CPU other than the last before importing Torch. It writes aggregate JSON only after the checks pass, without replacing existing results. `paired.json` contains the recorded run (including hashes, per-repo masses and bits, first-step diagnostics, and parameter counts). Lower bits per held-out tool-argument byte is better; deltas are treatment minus control.
