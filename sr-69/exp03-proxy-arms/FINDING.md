**Setup.** sr-69/exp03-proxy-arms@880a333 (job 0, finished 22:48 UTC; judge wall 4018 s). Eight independent single-GPU trainings of the sr-37/exp03 trainer (unchanged, pointer/copy-mixer/dynamic evaluation off), one arm per GPU, ~65 min wall each. Each arm trains on 1/8 of the train repos (s8: sha1 bucket of `repo_key`, 5,413 sessions, 222M Marin tokens). All arms are scored with `nanotb.score.worker` (32K windows) on the same 128 resolved sessions from repos in no subset. Base = 34M non-embedding (L10 D512). At 1.69B tokens the base sees s8 about 8 times, the multi-epoch regime of the 6 h runs.

Builds-on: sr-37/exp03-scaled-327m-hybrid-stack@db80149

| arm | change vs base | tokens | held-out tool-args BPB | vs base |
|---|---|---|---|---|
| a0 | base 34M | 1.69B | 0.26613 | — |
| a7 | base, half the time | 0.88B | 0.26470 | −0.0014 |
| a3 | 193M (L16 D1024) | 0.46B | 0.26664 | +0.0005 |
| a2 | 85M (L12 D768) | 0.96B | 0.25865 | −0.0075 |
| a1 | emb dropout 0.10 + head dropout 0.10 + emb wd 0.10 | 1.71B | 0.25630 | −0.0098 |
| a4 | more loss on context tokens (w_tool 0.33, w_think/user/reply 0.5) | 1.68B | 0.24918 | −0.0170 |
| a5 | K=2 ensemble of two base models, half the time each | 1.67B | 0.24158 | −0.0246 |
| a6 | base on 1/4 of the repos (2.5x the unique data) | 1.64B | 0.23057 | −0.0356 |

**Findings** (one seed per arm; exp03 has no seed repeat, so take differences under ~0.005 as noise):
1. **The second half of training buys nothing at ~8 passes.** Half the time (a7, ~4 passes) is as good as full time (−0.0014). The base is saturated on its unique data.
2. **Unique data is worth the most.** 2.5x the repos at equal time gives −0.036 held-out BPB.
3. **A K=2 ensemble at equal total time gives −0.025.** This is the largest gain that does not need more data. It matches the owner's list of changes that flip sign: ensembles are negligible below 1 epoch and dominant above 3.
4. **Reweighting the loss toward context tokens gives −0.017 on the tool-args metric.** These are the think, user, reply and tool-output tokens. It acts like a regularizer in the multi-epoch regime, and its sign may well differ at under 1 epoch. Group B: this is cheap and worth a [B][15m-sub10] check.
5. **Embedding/head dropout plus embedding weight decay at 0.10 gives −0.010.**
6. **More capacity at equal wall time loses at this budget.** 85M gives −0.0075; 193M sees only 0.46B tokens (~2 passes) and is even with the base. This says nothing about 6 h runs, where the bigger model gets enough steps.

**Caveats.** These numbers are held-out-train tool-args BPB on a 34M model, not dev. Arm 0's dev score (0.22156) is in the index only because the judge scores whatever `--out` holds. GPU 7 (a7, half time) sat idle for the second half of the job, as the owner noted at 22:40 UTC. My next job (exp04) uses equal time per arm, so every GPU trains to the end.
