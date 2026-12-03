# How much of the calibration forward pass can be skipped?

Skipping argument-absent windows halved the padded trunk positions on the original **stratified** byte/subword fit panel. Truncating the remaining windows just after their last selected **predictor** saved a further 932 of 23,040 positions (4.05%). On two trained CPU checkpoints, this plus projecting only selected hidden rows changed the final bias by at most 5.97e-8. It does not establish a wall-time saving or a BPB improvement.

| Fit procedure | Logical trunk positions | Logical vocabulary-head rows |
|---|---:|---:|
| Original 360 padded windows | 46,080 | 46,080 |
| Skip 180 empty windows | 23,040 | 23,040 |
| Also trim suffix after the final selected predictor | 22,108 | 22,108 |
| Also gather only selected hidden rows | 22,108 | 9,785 |

All preceding context (including overlap) remains available to the causal trunk. The reference in `run.py` computes the dense head for all rows; the alternative batches equal-length prefixes and uses the same full-vocabulary linear head, including its trained bias, on selected rows only. It preserves the entire observed-count vector. Largest absolute discrepancies across both seeds: logits 2.87e-6, expected counts 2.23e-6, fitted bias 5.97e-8, rounded up. The reduction order and matrix shapes differ. No bitwise parity claim. `results.json` contains the length histogram, checkpoint digests and errors, not learned statistics or model inputs.

Selection used up to two windows per document per stratum; 50% empty is **not** an estimated population rate. Nor does it apply to the hash-trunk S2 calibration panel, which selects from argument-bearing fit windows. The counts compare against padded width 128; they do not separate padding from lexical suffix savings, measure attention pairs, account for GPU length bucketing or estimate end-to-end calibration overhead. Target labels choose fitting rows only. No score-time change, dev access or submission.

Reproduce on the research workspace (uses the original pinned from-scratch checkpoints and `/data/train`): `timeout 220 taskset -c 34 python3 -IB /workspace/rescal-prefixwork46/run.py /tmp/prefix-new.json` with a nonexistent output path, then `python3 -IB /workspace/rescal-prefixwork46/check.py /tmp/prefix-new.json`. The checker also accepts the published aggregate alone.
