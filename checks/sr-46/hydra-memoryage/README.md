# Learned hash values vs a zero depth slot vs no hash path

At fixed 32, 96 and 256 optimizer updates, does the hash source improve argument predictions beyond the change it makes to depth routing? Use the original six-layer width-32 H2a scratch training trajectory, optimizer and S2 panel; two seeds. No prior or logit calibration. All arms are initialized as H2a with the same seed and fed the same batches. Three training arms (six scratch runs):

- **Learned:** ordinary hash tables and learned projection into the depth-source list.
- **Zero:** freeze the memory module with its projection initialized to all zeros. A zero source still occupies the same slot in the softmax over depth, and the H2a layer-0 depth read remains active. The rest of the trunk learns with this routing.
- **Absent:** disable the H2a input path from initialization, with the same underlying parameter initialization and schedule. The extra depth slot is removed; the special layer-0 read is bypassed when the original code would bypass it. This is a functional no-path comparison, not parameter- or compute-matching to a newly designed control.

Two additional readouts of the *learned* checkpoint: **mute** zeros just the projection at evaluation (same slot); **drop** additionally disables the path. Both changes are undone before the next training update. These are dependence tests, not the performance of a trunk trained without memory. Learned vs zero tests learning a useful value at the same slot; zero vs absent captures the routing change; learned vs absent is the net practical contrast in this micro-model. Timing differences between implementations are not being measured.

All three archived learned-native checkpoints must reproduce the argument and other-token bit sums of every repo. Pool losses over 3,924 literal argument bytes and 12,746 nonargument, non-EOS targets (14 disjoint-from-fit training repos, 1,562 argument targets). Seeds share the same panel. The small-panel sampling and width do not establish production BPB. No dev reads, retained weights or learned tables. Control modules unused by AdamW have no gradients; no inference state is carried between samples.

## Result

At 256 updates, learned minus absent was −0.019074/−0.004363 argument BPB (7/14 and 8/14 repo wins), and −0.263745/−0.151446 other BPT. Learned minus zero was −0.018063/−0.003425 argument BPB. By contrast, **muting the already-trained memory** raised argument BPB by +0.361452/+0.287197, and other BPT by +0.799792/+0.847770 (worse on all 14 repos for both seeds and buckets). Replacing the learned source only at evaluation grossly overstates the disadvantage of training a trunk without it. At steps 32/96 the learned-minus-absent argument deltas were −0.070345/−0.043073 and −0.085826/−0.034799; the final argument advantage was smaller in both seeds. This doesn't establish a production break-even point or speedup.

The outer background shell hit its time limit. All six individual result files nevertheless contain their post-loop completion markers and all 32/96/256 cells; the offline verifier checked every arm and 168 exact archived baseline bit sums. No worker retry or inferred exit-code claim.

## Reproduce

For each seed in 46211,46212 and arm in learned,zero,absent use `timeout 780 taskset -c CPU python3 -IB /workspace/hydra-memoryage46/run.py NEW_JSON SEED ARM`. Original CPU assignments in that order by arm then seed: 25,29,34,35,37,38. Requires the pinned original workspace harness and training corpus. `python3 -IB /workspace/hydra-memoryage46/check.py` needs only the saved aggregate seed/arm files, source and pinned reference results; checks replay and reports paired pooled deltas and repo wins. No H100 cost or official time-to-score measured.
