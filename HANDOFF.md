1. Job 9 (nanotb/624, 900s Data Track v2): dev_bpb_tool_args=0.194881 (-0.023053 vs Job 6 0.217934; ok=True, 885.3s).
2. Claimed #3961812 [V2][130m] O-EmbSliceAdamH (4-slice DualSurface RowEq-AdamH on embed.weight, emb_wd=0.0, req=0.015).
3. 13-arm x 3-seed v1_130m ablation: O-EmbSliceAdamH won 3/3 seeds (-25.55 mbpb vs v1_130m, -5.11 mbpb vs emb_wd=0).
4. Passed fullgraph=True Dynamo (1.86e-9 diff), 2-rank CPU preflight, inference_mode (0.0 diff), & direct score.run.
5. Packed smoke (f4228232), s0 (156446db), s1 (d0d3932d); launching 60s 8-GPU smoke then FRAC=0.1 s0 & s1.
