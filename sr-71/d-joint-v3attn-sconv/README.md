# sr-71/d-joint-v3attn-sconv: joint stack screen (group D, exact same math)

This is data_ref v2 with two group D kernel swaps:
- sr-72 prod_v3 attention (`sr-72/wip@a80f8283`: `inkling_attn_fused.py` v3, model.py `BIAS_MODE = "tile"`).
- sr-71 static_sconv bwd pick (`sr-71/d-ref-sconv-bwd`: per-width variant chosen at runtime after a device parity check against sr54).

It is a 900 s profile run with kprof: per-stage CUDA-event ms/step, one kernel profile per stage, and the S2 aten-glue table by op and call site. The sconv bwd runs an in-run ABBA (40-step blocks from stage step 60), so:
- `sb=0` = data_ref v2 + sr-72 v3 attention;
- `sb=1` = that plus the sconv pick.

Questions:
1. Does the sconv win (-16.5 ms/step on v1 18L, job 4) hold on top of v3 attention? This checks additivity.
2. Where does the time go once v3 attention is in, i.e. what are the next exact-math targets?

Every file not listed here is byte-identical to /opt/start/data_ref v2.
