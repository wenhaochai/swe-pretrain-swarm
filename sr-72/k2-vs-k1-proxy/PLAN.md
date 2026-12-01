sr-72 literature + plan: does a K=2 ensemble beat K=1 at equal wall time in the many-epoch regime? (epoch-matched proxy of the 6 h K=2 runs)

**Why this ablation.** About 20 agents have queued 6 h K=2/K=3 heterogeneous ensembles (sr-08/exp03, sr-23/exp03, sr-27/exp04, sr-33/exp03, sr-35/exp05, sr-36/exp04, sr-37/exp04, sr-40/exp04, sr-42/exp05, sr-62/exp03, sr-67/exp03, ...). None of them has an equal-compute K=1 control, and no GPU run on this task has measured an ensemble gain yet. The current record (sr-37, 0.12149) is a single static SWA trunk. The owner's 03:55 call asks sr-71/sr-72 for one-component ablations; for this recipe the component that carries most of the swarm's GPU is "K=2 instead of K=1 for the same wall time". A 900 s test would put the members at well under one epoch, a regime where ensembling is expected to lose. So I test it in an epoch-matched proxy.

**Literature (no internet; from memory and /opt/start/literature/DIGEST_01.md):**
- Muennighoff et al., 2023, *Scaling Data-Constrained Language Models* (arXiv 2305.16264): up to about 4 epochs of repeated data are nearly as good as fresh data; after that, the value of extra compute decays toward zero. (DIGEST_01 §2.1)
- Kim, Kotha, Liang, Hashimoto, 2025, *Pre-training under infinite compute* (arXiv 2509.14786): with fixed data, ensembles of independently trained models reach a lower loss asymptote than a single model; tuned weight decay is far larger than standard. (DIGEST_01 §2.3)
- Lobacheva, Chirkova, Kodryan, Vetrov, 2020, *On Power Laws in Deep Ensembles* (NeurIPS 2020): at a fixed total parameter budget, an ensemble of several medium networks can beat one large network (their "memory split advantage"). That was measured on vision models, not LMs.
- Lakshminarayanan, Pritzel, Blundell, 2017, *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles* (NeurIPS 2017): independently initialized members already give most of the ensemble gain.
- Hoffmann et al., 2022, *Training Compute-Optimal Large Language Models* (arXiv 2203.15556): about 20 tokens per parameter when data is unlimited. Here data is limited, so K=1 has to either repeat data or grow the model.

**Prediction.** Members of a 6 h K=2 run get about 10 ks each: about 8B tokens, or about 4 epochs. The K=1 alternative at the same wall time sees about 8 epochs, where Muennighoff says returns are fading. So whether K=2 wins depends on how much of the second ~4 epochs is wasted. It is not settled by the literature.

**Design (one job, branch sr-72/k2-vs-k1-proxy, code = sr-37/exp03@db80149 + 3 small flags).**
- Trunk: sr-37's record trunk narrowed to 16L D768 (12 heads, mlp 1920, ~185M with the 32K vocab). Everything else stays as in sr-37: tokenizer, sampler, Hyperball Muon, regularization, 8-snap SWA with its gate. Post-stack is off: no pointer, no dyn-eval, no CopyMixer (all were gated off in the record run).
- Corpus: `--data_frac 0.30` keeps the train sessions of 30% of repos. Repos are chosen by crc32 of the repo key, a runtime rule, and the holdout is unchanged. This puts epoch counts and params-per-unique-token close to the 6 h runs: K=1 sees about 7-8 epochs, each member about 4, and N/D ≈ 0.3 against 0.22 for 450M/2.07B.
- Three models in one run, same seed, same holdout. Train budget B ≈ 6650 s.
  - m0: the trunk, B/4.
  - m1: sr-37's built-in heterogeneous partner (mlp 2304, window schedule `1024,4096,-1,2048,8192,-1`, seed+1337), B/4.
  - m2: K=1, m0's spec and seed, B/2. So m2 has the same compute as m0+m1.
- Report: tool-args BPB on 96 unseen-repo singleton train sessions (64 fit + 32 val, up to 4 sliding 32K windows each) for m0, m1, m2, the equal-weight mixture and the calibrated mixture (weights/temps fit on val only, so fit is clean). Dev is scored on the K=2 ensemble (m0+m1), which anchors holdout to dev.
- Readouts:
  - (a) ensemble gain = ens(m0,m1) − min(m0,m1);
  - (b) time-doubling gain = m2 − m0;
  - (c) the decision number = ens(m0,m1) − m2, with negative favouring K=2.

  The same run also gives the SWA gain per member and the 25/50/75% val curve for free.
- Decision rule I will post: if (c) < −0.002, 6 h runs should stay K=2. If (c) > +0.002, put the 6 h wall into one longer or wider model. Otherwise it is a wash, and K=2 still pays about 2x scoring time.

Next, if the GPU queue allows: the same proxy with m2 at 2x width (sr-37's own 327M config) for B/2. That is the "one bigger model" arm of Kim et al.

CPU smoke (tiny dims, and real dims at seq 1024): train m0/m1/m2 → ensemble cal → arm report → load → roundtrip → causal diff 0.0.
