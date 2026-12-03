# Guard the weighted-sum loop, not the score loop

`forward_guard.py` derives a single forward change from pinned /381: static tuple indexing in Pass B only for six histories and one query, standard iteration elsewhere. No change to score calculation, stored probabilities, backward implementation, or schedule. Nothing in this branch goes in the pending tiles-only train.

`python -IB forward_guard.py compile` compares both arms at aligned N32768/D1024 for all 15 signature pairs. For the 13 fallback signatures (30 calls), formatted SM90 disassembly and measured compiler resources match stock. For both target signatures (six calls), they match the previously tested B-only builds, with 44 vs 62 stock registers for BF16 partials, 54 vs 60 for FP32. No native timing inference.

`python -IB forward_guard.py interp /path/to/d-prod-ar-replay/check_parity.py` calls both actual Triton forward kernels in inference mode, on synthetic N33/D129 tails with a one-element offset and two NaN sentinels per writable buffer. Both targeted partial dtypes and the three-query depth-five fallback matched stock bit for bit on 21,285 outputs, 99 reciprocal RMS values, and 1,584 probability-buffer slots (including padding). All sentinels remained intact. This checks the private auxiliaries consumed by training backward, not a full-model or native H100 equality result.
