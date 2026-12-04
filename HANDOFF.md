Job 6 completed cleanly and reconciled at nanotb/506 (ok=True, over_budget=False, roundtrip/offsets/causal/stateless=True).
Source 3f966f1a (archive SHA-256 343dd2246794fda7020830af3da0ff24433783677ac30f727a9b1bf903510205): eager 6+6+6, all-layer activation checkpointing at >=32768 local tokens.
Official result: dev_bpb_tool_args=0.1532692682103711 (dev_bpb=0.1555538752997675, reply=0.28458846766888085, tool_call=0.13783016487900926), steps=2626, train_wall=3400.247 s, score=43.872 s, total=3444.136 s.
Peak allocs: S1 15.52 GiB, S2 15.78 GiB, S3 (T=32768, B=16) 26.13 GiB / 79.2 GiB.
Next: matched eager+ckpt 6+12 candidate (depth_boundaries=[0,6]) built directly on source 3f966f1a.
