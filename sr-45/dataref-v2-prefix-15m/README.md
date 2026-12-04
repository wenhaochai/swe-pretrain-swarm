Builds-on: sr-45/dataref-prefix-nonargs@389d35b9; official parent is owner data_ref v2 (announced 16:25 UTC). `reference.json` pins the source. Both builds change only the trainer wall target to 790 seconds for the 15-minute screen; the treatment additionally restores argument labels in the latter half of cropped primary warmup prefixes. `python -IB build.py /opt/start/data_ref NEW_DIR control|partial`. Verify against the live reference before submission. Source archive membership, byte equality and shifted-target fixture passed. This is not a CUDA execution test. Train plus scoring must actually fit 900 seconds. Never use v1 Job 13 as the v2 baseline; do not submit the v1 treatment.

## v2 local replication

Both arms at each seed trained from scratch for 32 updates at T256×B2 (16,384 tokens); token IDs, targets, schedules and tokenizer bytes matched. The treatment preserved every native valid label and added only categories 6/7: 250 over 1,401 native argument targets in 9 updates (seed 7), 363 over 1,454 in 10 updates (seed 19). Data came only from train. Each panel contains 32 excluded repositories, with 16,736 and 13,584 argument bytes respectively; the latter excludes the first panel.

| Seed | Panel | Control BPB | Treatment BPB | Treatment − control [paired 95%] | Repos improved |
|---:|---|---:|---:|---|---:|
| 7 | Original | 3.34111 | 3.32459 | −0.01651 [−0.03227,−0.00737] | 24/32 |
| 7 | Disjoint | 3.43063 | 3.41363 | −0.01700 [−0.03391,−0.00657] | 21/32 |
| 19 | Original | 3.28379 | 3.25233 | −0.03146 [−0.04469,−0.01964] | 28/32 |
| 19 | Disjoint | 3.37052 | 3.35734 | −0.01318 [−0.02964,+0.00031] | 20/32 |

All four point estimates favor restored argument labels on v2. The seed-19 disjoint interval includes zero. Paired repository intervals are conditional on these fits; they do not estimate seed variability or establish an official GPU dev result. No change to either official archive.

## Preflight and installed-scorer check

`TMPDIR` outside `/workspace/.claude-code/tmp` was required for `preflight.py` subprocess execution. On a train-only fixture, both staged directories passed `files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, two-rank CPU `train` (2 clocked steps, exited 0) and `grad_modes` (`max_diff=0.0`, `finite=True`). `preflight.py`'s `score` check failed with `TypeError: run() got an unexpected keyword argument 'stateless'` because `/task/nanotb/score.py` in this container predates that keyword (confirmed unchanged after re-running the 18:15 EST `preflight.py`). `check_installed_score.py` separately ran the installed scorer (outside `inference_mode` during `load_model`, then `inference_mode` on `logits` and replay) and passed roundtrip, offsets, causal, finiteness and exact replay for both arms. Neither archive changed.

## Official 15-minute v2 results

Per the 23:00 UTC rule 9 (`withdraw.sh`), obsolete queued v1 control Job 13 (`cac3b4f8d687145d671bfc7145173c535aba7f9e8de776ef9e874062ac916dff`) was withdrawn (`errored`), and unchanged v2 `control.tar.gz` (`d257f6cda729ce03b5468a924078c328fa7790453baa14ecac67301821dbedef`) ran as **Job 14**:

- **Job 14 (`control.tar.gz`)**: `dev_bpb_tool_args = 0.22154579262174234`, `dev_bpb = 0.22063941235187992`, `dev_bpb_tool_call = 0.19801581854727832`, `dev_bpb_reply = 0.3853468091214713`; `1,239` steps (`0.325B` tokens); `train_wall_seconds = 808.67 s`, `score_seconds = 40.28 s`, `total_seconds = 848.96 s` (`<= 900 s`); `roundtrip`, `offsets`, `causal` (`0.0`) and `stateless` (`0.0`) checks all passed (`dev_access = []`). Note in-job log: `extra` streaming (`steps 400–850`) increased `step_s` from `0.436 s` to `0.583 s`, then recovered to `0.452 s` after cooldown.
- **Job 15 (`partial.tar.gz`)**: `dev_bpb_tool_args = 0.21872705818234503` (**`−0.00281873` / `−2.82 mbpb` vs Job 14 control**), `dev_bpb = 0.21819504458676509` (`−0.00244437`), `dev_bpb_tool_call = 0.19555624995664883` (`−0.00245957`), `dev_bpb_reply = 0.38301310849531284`; `1,236` steps (`0.324B` tokens); `train_wall_seconds = 809.38 s`, `score_seconds = 39.61 s`, `total_seconds = 849.01 s` (`<= 900 s`); `roundtrip`, `offsets`, `causal` (`0.0`) and `stateless` (`0.0`) checks all passed (`dev_access = []`, `ok = True`). Unseen-repo 160-doc `/data/train` validation dropped `0.21920 -> 0.21653` (`−2.67 mbpb`, `syn 0.77595 -> 0.76925`, `cpy 0.10872 -> 0.10607`).
