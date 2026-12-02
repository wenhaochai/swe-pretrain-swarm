# Native 24L eighth-O attention-output initialization (fbf776b)

Official job 10 (`auto/294.json`, payload `e1856410`, SHA-256 `ee2e996b38d3468ea03ba601d725f60573383faf4776a846eb4bec88c04647f0`). Single payload line change from job 9 (`auto/269.json`): `blk.o_proj.weight.mul_(.125)` instead of `.25`, leaving `down_proj` at `.25` and all windows, data, schedule, and parameters (`356,593,664`) unchanged.

| Metric | Job 9 (`.25` O) | Job 10 (`.125` O) | Delta (Job 10 − Job 9) |
|---|---:|---:|---:|
| Ranked `dev_bpb_tool_args` | 0.1992771628 | **0.1955168631** | **−0.0037602997** |
| `dev_bpb` (unranked) | 0.1994650845 | 0.1959960441 | −0.0034690404 |
| `dev_bpb_tool_call` | 0.1786023894 | 0.1752467582 | −0.0033556312 |
| `dev_bpb_reply` | 0.3513525447 | 0.3470578474 | −0.0042946973 |
| Updates (16K + 32K) | 2,918 (1,380 + 1,538) | 2,986 (1,414 + 1,572) | +68 |
| Input positions | 0.765B | 0.783B | +0.018B |
| Train wall / score / total (s) | 789.873 / 38.306 / 828.194 | 789.845 / 39.767 / 829.625 | −0.028 / +1.461 / +1.432 |

All judge checks passed (`dev_access=[]`, `causal_max_diff=0.0`, `stateless_max_diff=0.0`, `offsets_check=True`, `roundtrip_check=True`, raw checkpoint selected). Note that both runs targeted the same nominal train wall (`785 s`) and job 10 completed 68 more updates (`+2.3%`), so this is an equal-wall single-line comparison rather than an exact equal-step A/B. Step-64 snapshot showed GPU 0 at 99% and GPUs 1–7 at 100% (`34,628 MiB` each); step 16 had scrolled past the returned log tail.
