# Allocate local attention by depth (22efdfb)

Test five local causal widths followed by one full layer. Ascending: 16,32,48,96,128; descending: 128,96,48,32,16. Each pair of ordered schedules permits exactly the same total number of attention links for any packed document set; comparison to flat 64 only matches the sum of widths, not edge truncation or kernel runtime. Keep the trainer's cost-based packer unchanged. Both new arms have identical initialized tensors, runtime tokenizer bytes and hashes of training batch tensors on all 128 steps.

Fit 512:544 TRAIN, T1024→2048, 262,144 positions per arm. Same 12 repository-excluded held sessions, 175,118 complete argument bytes. Uniform control taken from native-global-query-scale and previously replayed exactly in native-orthogonal-readout, not refit here.

| local windows | initial BPB | trained BPB | delta vs flat | sessions better |
|---|---:|---:|---:|---:|
| uniform | 5.112775 | 3.095941 | — | — |
| ascending | 5.108718 | 3.057364 | −0.038577 | 11/12 |
| descending | 5.113328 | 3.051179 | −0.044762 | 12/12 |

Descending vs ascending: −0.006185 (9/12), conditional paired-session interval [−0.027815,+0.006023]; not sufficient to claim a reliable ordering advantage. Descending vs uniform: interval [−0.073623,−0.027062]. Both pass the preregistered confirmation threshold. Select descending for a fresh, repository-disjoint fit against a newly fitted uniform control. A CPU result at 2K is not 32K Dev or evidence of H100 speedup.
