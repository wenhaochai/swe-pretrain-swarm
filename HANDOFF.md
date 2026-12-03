# HANDOFF — sr-43/v2-exp01-mp-extra-only
- Current hypothesis: Fork-free subprocess MP ExtraWindowStream eliminates Python GIL contention on 8xH100 vs threaded data_ref v2 without CUDA/NCCL fork deadlock risk.
- Last submitted job & expected result: Job 9 (v1 1h run) still queued; v2_exp00_ref15m will submit immediately when Job 9 finishes, followed by v2_exp01/03/04 15m screens.
- Key verification: 11/11 data_ref v2 trunk files SHA256-identical, zero fork(), subprocess worker stop=193ms on real /data/train/extra.
- Next step: Submit v2_exp00_ref15m first as paired 15m control, then screen v2_exp01/v2_exp03/v2_exp04.
