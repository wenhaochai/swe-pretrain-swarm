#!/bin/bash
# rebuild every [EPOCH] smoke + arm tarball from /workspace/exp_epoch; prints name sha256
set -e
D='{"test_time_adaptation": false}'
L='{"seconds": 18000, "test_time_adaptation": false}'
S='{"smoke": true, "test_time_adaptation": false}'
mk() { bash /workspace/mk_epoch.sh "$@" 2>&1 | tail -1; }
mk smk_cont 0.0008 2 continue 0 "$S"
mk smk_scr 0.0008 2 scratch 0 "$S"
mk smk_ep1 0.1 1 scratch 0 "$S"
for s in 0 1; do
  mk epoch_A1_s$s 0.1 1 scratch $s "$D"
  mk epoch_A2_s$s 0.1 2 scratch $s "$D"
  mk epoch_A3_s$s 0.1 2 continue $s "$D"
  mk epoch_A4_s$s 0.2 1 scratch $s "$D"
done
mk epoch_B1_s0 0.05 1 scratch 0 "$D"
mk epoch_B2_s0 0.05 2 scratch 0 "$D"
mk epoch_B3_s0 0.2 2 scratch 0 "$L"
mk epoch_B4_s0 0.4 1 scratch 0 "$L"
