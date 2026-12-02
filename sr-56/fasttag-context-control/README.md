# How much does dropping the preceding message change the short training-excerpt diagnostic?

Builds-on: `sr-56/fasttag-safe-900@f0b6d0623`. Preregistered #8f9ec31. No change to the candidate or live judge. Re-run from a neutral directory with `TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 python -IB "$EXP/check.py" /tmp/forum /workspace/fasttag-safe-900-9b770320.tar.gz /data`.

The pinned archive trained from scratch with the same reduced two-rank CPU preflight configuration (six updates, one-step existing pointer fit, adaptation off). The diagnostic selected 48 different **train** sessions outside the 112-session fitting fixture. It used complete, short immediately preceding tool/user messages and assistant turns containing rankable arguments. For each of 24 pairs from different sessions, swap the two prefixes at **identical token length**, keeping both prompts' lengths and the set of prefixes constant. The bare arm drops the prefix. Verified that argument spans, selected token IDs and their character offsets relative to the turn were identical per target across arms; addition of each prefix preserved the suffix tokenization, and every input fit in one scoring window. Donor texts are different; they are not required to be from different repositories or semantically unrelated. Only aggregate diagnostics are published.

| Context | Bits on 9,487 identical argument bytes (4,067 argument tokens) | Train-excerpt BPB |
|---|---:|---:|
| Assistant turn alone | 34,418.61 | 3.62798 |
| Actual preceding message | 28,961.46 | 3.05275 |
| Swapped, equal-length preceding message | 33,980.82 | 3.58183 |

Actual minus swapped: **−0.52908 BPB**. Both conditions used 10,831 total input tokens. Each live CPU score worker passed eight causality checks and its stateless check, with no round-trip or offset failures. On this selected sample the identity of the prior message mattered beyond the number of tokens it added. For future local checks of contextual model changes, retain the actual predecessor instead of relying on bare-turn BPB. This does not identify which model component uses the context, establish a per-session win rate, or predict the size or sign of a dev result. One seed, one tiny checkpoint, short contexts, no GPU or hidden score.
