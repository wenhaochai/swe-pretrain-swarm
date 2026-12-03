# Does projection learning rate matter before or after update 32?

The local constant-rate study (`sr-46/hash-depth-controls@6181bf83`) favored the full AdamW projection rate at 32, 96 and 256 equal updates. That comparison changes both the early and late rates. Here we complete a 2×2 design by training the two missing rate schedules from scratch in each seed. Initial rate applies through update 32; continuation rate applies to updates 33–256. No optimizer reset, checkpoint loading, extra branch, or inference intervention. Only the projection group's `lr` changes; this changes its decoupled decay magnitude as well. The original constant-rate arms supply the two diagonals. Before switching we require exact replay of the corresponding same-seed step-32 projection norm and both buckets in all 14 repos.

- Local six-layer S2 H2a, 2,048 classes, same seeds 46211/46212, 2 windows/update, 3,924 literal argument bytes and 12,746 other non-EOS targets on fit-disjoint training repos. `unit=0.002`, `scaled=0.002*0.5/sqrt(160)`; trunk and tables remain at 0.002.
- `unit/scaled` means full rate initially then small rate; first component is not an inference choice. At a fixed continuation rate, changing initial rate measures the persistent effect of **all** state differences formed in the first 32 updates, including trunk, table and Adam state, not just projection magnitude. At a fixed initial rate, changing continuation rate measures the benefit of continuing faster after an exactly matched prefix.
- Use `timeout 850 taskset -c CPU python3 -IB /workspace/hydra-projswitch46/run.py NEW_OUTPUT SEED INITIAL_ARM`. Record `NEW_OUTPUT` under `results/SEED-INITIAL_ARM.json` for `check.py`. The first launcher stopped after panel setup and before training because its reused setup shadowed the path to the constant-rate reference; fixed the path and used a new output directory. No values from that attempt enter the comparison.
- No dev reads, H100 timing or submitted recipe changes. Paired repo wins describe spread; seeds share the same evaluation panel. Do not add BPB and BPT.

## Results

Both switch directions replayed their constant-rate references exactly at step 32 in both seeds (112 bucket/repo sums plus all four projection norms). `contrasts.txt` is the complete checker output including other-token rates and repo wins. Paired argument BPB below: negative means the first schedule is better.

|Contrast (initial / continuation)|96: seed 46211 / 46212|256: seed 46211 / 46212|
|---|---:|---:|
|unit/scaled − scaled/scaled|−.04913 / −.02053|−.01055 / −.01837|
|scaled/unit − scaled/scaled|−.04610 / −.03530|−.00876 / −.03095|
|unit/unit − scaled/unit|−.03439 / +.00163|−.00666 / +.02912|
|unit/unit − unit/scaled|−.03136 / −.01315|−.00487 / +.01654|

Either interval at full rate beats always-scaled on both pooled buckets at 96 and 256 in both seeds. In particular, raising the rate after a slow start is not too late: at 96 it lowers both buckets in all 14 repos in each seed. With the other interval already at full rate, a second full-rate interval gives **no consistent late argument improvement**. At 256 always-unit leads on arguments in seed 46211, whereas scaled/unit leads in seed 46212. This does not identify an optimal switch time or production rate.
