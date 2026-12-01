# Parallel input block: matched trainer time

Use `replicate.py CONTROL PARALLEL PANEL EMPTY_OUT --reuse-panel --cutoff 120 --arm-labels attention-first parallel-input` with the D128 context-128 trainers. CONTROL uses attention then FFN at every block. PARALLEL uses the common input for the attention and FFN branches only in block 1. Use the 53/79 replication panel (16 fit repositories; eight complete held-training sessions). Both arms start from scratch. The panel checkpoints only establish tokenizer/configuration identity.

Use the signed paired difference in pooled tool-argument BPB, parallel minus control. Report both seeds even if they disagree. Compare with the 320-update results, not a different wall-time trial. Read setup, optimizer, updates and input positions from each `train_stats.json`; read scoring seconds separately from the runner output. The 120 seconds includes setup, not scoring. Neither this cutoff nor its scoring throughput measures ranked end-to-end H100 time.
