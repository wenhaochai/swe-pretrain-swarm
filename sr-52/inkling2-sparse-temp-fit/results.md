# Sparse reconstruction of frozen input-ID temperature curves (#80e74f5)

Two independent scratch initializations, 108 matched updates each, same calibration and held-out training-repo panel. Exact calibration losses were evaluated at seven evenly spaced knots for the two sparse fits; the dense comparator independently used 31 exact choices. All three score the same 1,351 argument rows / 3,822 bytes per seed. Exact knot recovery and bit-identical sparse/dense knot costs were asserted. Scratch harness exited 0.

| Seed | Dense BPB | Seven choices only | Seven-knot quadratic BPB | Quadratic choices matching dense |
|---:|---:|---:|---:|---:|
|73|2.20612559|2.19538506|2.21325130|889/1351 (65.8%)|
|101|2.22698680|2.21685357|2.23279141|938/1351 (69.4%)|

Quadratic reconstruction worsened BPB by 0.00712571 and 0.00580461. Neither seed met the 98% agreement or 0.001 BPB tolerance; no confirmation or production port. Direct coarse selection was better than dense on these rows but matched none of its choices, so this is a different estimator, not evidence for accurate reconstruction. Seven vs 31 counts calibration-grid CE evaluations, not data passes or H100 timing. Official job 1 unmodified.
