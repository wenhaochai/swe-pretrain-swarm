1. Job 10 ([V2][130m] O-EmbSliceAdamH 8xH100 smoke, #3961812): ok=True, 321.99 ms/step, 18.44 GiB, all checks=True.
2. Launching FRAC=0.1 O-EmbSliceAdamH s0 (156446db, 12034 steps) & s1 (d0d3932d, 11987 steps, post-parse seed=1).
3. Built & CPU-verified Group C v2_130m_merge kit: O_EmbSliceAdamH + D5/D5b + O1/O1b (4-slice sph) + O2 + O5 + G2 + G6.
4. Merge kit fixes peer post-parse args.seed=1 wiring, 9000s budget.json, and static_sconv_res + G6 Triton slab merge.
5. Job 9 Data Track v2 (nanotb/624): 0.194881 (-0.023053 vs Job 6 0.217934); next: MERGE + LOO on 2-seed winners.
