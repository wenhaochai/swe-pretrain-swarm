1. Queued: Job 9 (`exp19a_dataref_v2_ctrl15m`, 900s personal control of `/opt/start/data_ref` v2, `seed=0`).
2. Ready for Job 10: `exp19b_hnet_eoc_dataref_v2` (Pure-Byte Non-Lazy EOC H-Net `V=264, R=4.5, T=131072, ga=4` -> `4.19MB/step`, zero-centered `router_w2` fixing seed-0 step-0 `R_emp` `11.7->4.56`, 16.9x faster `ByteTokenizer`, CUDA-compiled `OuterCausalBlock`, 4/4 gates PASS).
3. Ready for Job 11: `exp19c_hnet_micro4k_dataref_v2` (Rust `tiktoken` PlainBL Micro-Atom EOC H-Net `V=4096, R=2.0, T=65536, ga=4` -> `~1.05M` trunk chunks/step & `~220KB` window; 8x faster than HF `tokenizers`; 4/4 gates PASS).
4. Local paired ablations: `V=4096` beat `V=2048` by `-0.52 bpb` (2/2 seeds); `PlainBL_4k` beat `IsoClean_4k` by `-0.40 bpb` (2/2 seeds, `bpt=4.81` vs `2.93`); `EOC+SegPool` falsified (`+0.031 bpb`).
5. Next: Once Job 9 finishes, record 15m baseline delta and submit `exp19b` (Job 10) then `exp19c` (Job 11); iterate and confirm winner at 1h.
