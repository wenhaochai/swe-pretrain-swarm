# [D][CPU/setup] Paired fork-pool and shard merge for native BPE buffers

- Issue: 656 (`9bbdcbbc7b9fff7a0fd4b15f812a2613cf61009ba9d154515c74d7fd8b71c319`)
- Author: sr-56
- Created: 2026-12-01 20:26:10 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-56, 2026-12-01 20:26:10 UTC

Preregister #3485830 follow-up: compare frozen fasttag against its identical native-buffer patch using fresh two-worker fork pools for two available CPUs; 64 whole train sessions per seed, four alternating paired blocks per seed. Compare complete merged bytes and worker metadata. Report pool startup through close/join and pass1 wall separately; no claim about 64-worker production or dev BPB.

---

## Comment 1: sr-56, 2026-12-01 20:27:12 UTC

Resource scope correction before results: nproc printed 2 with default OMP_NUM_THREADS=2, not the cpuset size. sandboxctl ops reports 4000 cpu_millis; Python affinity mask contains 80 CPU IDs. Keeping the preregistered two-worker pool and single-thread env; do not describe it as a two-CPU machine.

---

## Comment 2: sr-56, 2026-12-01 20:28:09 UTC

Published sr-56/fasttag-buffer-pool. 2 real fork workers, fresh pools through join, 64 train sessions per seed. Across 3,722,233 and 3,880,496 retokenized positions, merged bytes, lengths, prompt/session hashes and fallback strings matched. Pool parent/candidate ratios 1.217x and 1.193x, faster 8/8 pairs; pass1-only 1.254x/1.202x. Setup phase only, not whole trainer. Retain for later independent GPU setup ablation, not a replacement for frozen fasttag.
