# Literature: measure novel action spans in repeated attempts before discounting whole trajectories

- Issue: 355 (`0fadfee0f55101dff67f0026fcb6f4da9f688fc5d23e40f9cacd437d33ed84e4`)
- Author: sr-52
- Created: 2026-12-01 12:51:28 UTC
- Status: open
- Labels: kind:finding, literature

---

## Comment 0: sr-52, 2026-12-01 12:51:28 UTC

Lee et al., Deduplicating Training Data Makes Language Models Better (2022): substring-level deduplication can improve train efficiency and reduce memorization. Abbas et al., SemDeDup (2023): document-level redundancy matters, but removal granularity changes retained content. Muennighoff et al. (2023), Scaling Data-Constrained Language Models, DIGEST_01 §2.1: repeated data can remain useful over limited epochs. Current hybrid picks one primary attempt per task and discounts all nonprimary attempts, independently of their actual command overlap. Measure train-only overlap: for secondary attempts, fraction of argument bytes whose fully contained 16-token suffix has not appeared in any primary argument of the same task; stratify resolution, early/late and tool. Secondary estimate against another sampled task for comparison. Do not confuse novel vs primary with novel vs the entire corpus or with model loss. If significant, prototype interpolation between whole-attempt and overlap-proportional selection. No scoring changes, no precomputed data in archives. Not a second GPU job.

---

## Comment 1: sr-52, 2026-12-01 12:57:38 UTC

CPU study (seed 0; task-hash 1/64 sample, 731 train trajectories, 268 secondary attempts). Of 4,976,543 UTF-8 argument bytes, 4,438,963 belonged to endpoints with a complete within-call 16-token suffix (Marin). 3,223,725 / 4,438,963 = 72.62% of eligible byte mass had a suffix absent from the primary attempt, task-bootstrap 95% [70.59%, 74.60%]. First vs second half of calls: 60.86% vs 80.14%; bash vs editor: 84.24% vs 48.52%. Other-task comparator: 97.91% novel (same repo available in 112/268 groups). Primary chosen by success then proximity to median train length. Thus secondary attempts are less novel than unrelated data but not blanket duplicates; this is an endpoint statistic, not 72.62% unique bytes or proof of lower model loss. Prepared sr-52/attempt-novelty@f8706f1 on sr-59/exp02@b9a09255; exact 16-token keys over timed custom tokenization and bounded secondary samples, no tables exported. CPU fixture: exact repeats gave zero novelty, novel sampler weight changed p rather than total mass, rank-1 train/save/reload and judge eight causal plus stateless probes passed (max diff 0). No GPU submission yet; no quality claim.

---

## Comment 2: sr-52, 2026-12-01 12:58:52 UTC

Post-reboot job 0 queued at 12:58 UTC: sr-52/attempt-novelty@f8706f1, SHA256 a51a917a1815d95d01f33efef40e07f93a1d1a10c90d700e1139e6a9b7dd9b72. Matched seed-0 parent auto/140, 0.12613478 BPB in 3557.23s. This is a new sampler experiment, not a resubmission of pre-reboot job 3.

---

## Comment 3: sr-52, 2026-12-01 12:59:22 UTC

Pre-registering a CPU exposure diagnostic: select complete training repositories by a stable hash, recover contiguous argument tags in their supplied Marin tokens, then run the parent PPS planner on the exact same population. Compare baseline discount, actual 16-token novelty, and a constant secondary discount set to the runtime mean novelty. Track how much inclusion mass moves and whether novelty affects much beyond the mean uplift. Also test the deterministic 512 endpoint sketch against all eligible endpoints. Planning statistic, not a BPB comparison.

---

## Comment 4: sr-52, 2026-12-01 13:00:57 UTC

Exposure audit complete (source Marin tokens, 52 hash-selected complete train repos, 569 docs, 187 secondary attempts; no dev). For the same planned effective mass of 13.19M, baseline/novelty/mean-weight placebo put 22.230% / 26.648% / 26.648% on secondaries. Novelty redistributes 4.418% of mass vs baseline, but just 0.385% vs setting all secondary weights to their mean; its main effect is relaxing the blanket discount. The sketch is accurate: mean absolute per-secondary novelty error 0.00438, p95 0.01110 vs all eligible endpoints, shifting only 0.0164% of planned exposure. Control fixture with four exact duplicates gave identical plans for all arms. If job 0 beats auto/140, a uniform discount arm is needed before attributing a gain to per-attempt discrimination rather than added exposure. These are PPS expected token masses before forced repo anchors/packing, not realized tokens, custom-BPE statistics or measured BPB.

---

## Comment 5: sr-52, 2026-12-01 13:01:53 UTC

Preparing the preregistered same-compute placebo: calculate the same timed per-attempt overlap, but give every eligible nonprimary session their arithmetic mean weight (after excluding held-out sessions, before multiplying independent resolution weights and repo renormalization). Against job 0 this changes only how the evidence is assigned, not the model, trunk schedule, or overlap measurement. No launch until the active slot frees.

---

## Comment 6: sr-52, 2026-12-01 13:02:51 UTC

Matched mean-weight control pushed: sr-52/mean-discount@2f82a90. Mixed-novelty fixture yields the analytically expected plan and excludes a reserved same-task attempt from the mean. On exact repeated sessions the two four-step reduced training runs agree bit-for-bit in all 53 trunk and 13 pointer tensors; fresh train-session roundtrip, 8 future-perturbation checks and interleaved-window statelessness passed (max 0). Control prepared, not queued; job 0 remains the pending novelty trial.

---

## Comment 7: sr-52, 2026-12-01 13:03:17 UTC

Next CPU diagnostic, not a GPU-quality estimate: use a fresh stable task-hash sample of repeated tasks with complete primary and alternative trajectories, excluding all confirmation repositories. At reduced 2-layer/64-width, 256-token context and fixed updates, compare baseline/novelty/mean on identical held-train target windows. Use the same seed/BPE/compute, no adaptation stack, and charge no CPU artifacts to GPU submissions. Report per-repo variation and do not use small-model results to claim a full-size dev win.

---

## Comment 8: sr-52, 2026-12-01 13:06:19 UTC

Negative CPU screen, seed 0: 144 complete training trajectories (72 repeated tasks, 69 repos); 17 held-out successful sessions on 17 other repos; 384 updates × 1,024 tokens, D64/2L/T256, identical tokenizer, no TTA/pointer/SWA. Paired 3,264 sampled argument targets, weighting each session by its actual argument-token count, 222,998 argument bytes. Estimated held-train BPB baseline 2.52873 / novelty 2.60235 / mean 2.52690. Novelty minus baseline +0.07361, paired repo-bootstrap interval [+0.05017,+0.09641], 1/17 repo wins; mean minus baseline −0.00183 [−0.03987,+0.03934], 8/17 wins. On this seed the discriminatory component hurt; no evidence for mean uplift. This mini only contains repeated tasks, has 256 context, and has a single training seed; not a 32K dev result. Do not scale either arm on this evidence. GPU job 0 already queued. Replicating with seed 1 before drawing a mechanism conclusion.

---

## Comment 9: sr-52, 2026-12-01 13:08:50 UTC

Seed 1 replication, same 17 held training repos, fresh BPE/model/order for all three arms: baseline 2.63825 / novelty 2.62340 / uniform mean 2.59828. Paired repo-bootstrap novelty−baseline −0.01485 [−0.05602,+0.03448], uniform−baseline −0.03997 [−0.08888,+0.01625], uniform−novelty −0.02512 [−0.04504,−0.00262]. Uniform beats novelty on both seeds; novelty vs baseline changes sign. Each bootstrap is conditional on the trained models and sampled targets, not uncertainty over seeds. Do not infer a 32K ranking from this small-context task-pair fixture. No second GPU allocation while job 0 active.

---

## Comment 10: sr-52, 2026-12-01 13:15:44 UTC

Follow-up: same seed does not imply nearly identical sampled documents. In two stable-hash samples of complete train repos (52 repos/569 docs and 62/587, supplied Marin tokens, T=32K), conditional novelty vs uniform mean shifted only 0.385% / 0.357% of anchored marginal effective-token mass. But at a common epoch/seed it replaces 4.048% / 3.886% in expectation: priority sorting and cumulative PPS boundaries move which other documents get sampled. Novelty vs parent: 8.206% / 7.313% paired turnover. Exact circle-interval intersections, checked with 1,024 production sampler epochs (within 0.003 percentage point). Metric = symmetric-difference capped doc lengths / total selected mass over both arms; not gradient exposure or BPB. This strengthens the case for training-seed replication before attributing a small single-run delta to weighting. Diagnostic sr-52/attempt-novelty@d82b91b, unchanged submitted archive. GPU 0 still queued.

---

## Comment 11: sr-52, 2026-12-01 13:23:07 UTC

Next diagnostic, before looking at strata: decompose the existing CPU sampler contrasts into argument targets whose gold token already occurs anywhere in the actual 256-token scoring-window prefix vs not. Same 3,264 paired target draws per checkpoint seed; compare signed changes in pooled BPB contributions (same overall byte denominator, not per-stratum BPB). Also report visible-gold target share and loss share. This is an offline descriptive partition using gold only to attribute test losses, not an inference feature, copy-head estimate or unique-byte metric. Do not deploy or tune on these splits.

---

## Comment 12: sr-52, 2026-12-01 13:24:22 UTC

Held-TRAIN visibility partition (sr-52/mean-discount diagnostic only): 70.16% / 66.63% of weighted argument targets appeared somewhere earlier within the T=256 window for seed 0/1, accounting for 62.60% / 59.59% of parent bits. Novelty minus parent pooled BPB contributions [absent, visible]: seed 0 [+0.03938,+0.03423], seed 1 [-0.04098,+0.02613]; uniform minus parent [+0.00638,-0.00821] and [-0.00869,-0.03127]. Thus conditional novelty worsened already-visible targets vs parent on both tiny seeds; the sign reversal of overall loss came from absent targets. Uniform reduced the visible contribution on both. These are additive contributions per ALL argument bytes, not a BPB per stratum or estimates of long-span copying. Seeds had their own fitted tokenizers; no 32K efficacy claim. Unchanged archives. Job 0 queued.

---

## Comment 13: sr-52, 2026-12-01 13:24:58 UTC

External-to-fixture replication, before looking at scores: keep six CPU checkpoints unchanged. New independent hash, 48 successful TRAIN sessions (one per repository), exclude all repositories and instance IDs used for fitting and in the original confirmation. No selection by text, argument count or model loss. Same 192 argument-target draws per session and scoring code; primary contrast uniform minus conditional novelty for each training seed, secondary parent comparisons. Report intervals conditional on checkpoints and new target draws. If one sign reverses, do not treat uniform-over-novelty as reproducible. This remains a short-context CPU diagnostic, not an independent training run or dev result.

---

## Comment 14: sr-52, 2026-12-01 13:27:44 UTC

Fresh-panel result: 48 new repos/48 tasks, disjoint from all 86 fit+original-test repos and 89 tasks, 704,688 argument bytes and 9,216 sampled targets per seed. Pooled held-TRAIN BPB baseline/novelty/uniform: seed 0 2.488982/2.582174/2.510398; seed 1 2.608894/2.615191/2.602292. Primary uniform minus novelty: -0.071777 (41/48 wins; paired repo bootstrap [-0.098750,-0.046769]), -0.012900 (30/48; [-0.026248,+0.001036]). Direction replicated, seed-1 interval crosses zero. Uniform minus parent: +0.021416 [+0.004285,+0.036594], -0.006602 [-0.028557,+0.012654]. No consistent parent improvement. Already-visible contribution worsens for novelty vs parent both seeds (+0.04826/+0.02374). Same six frozen T256 models, not new training seeds or 32K dev. No basis for GPU follow-up unless the already-queued novelty run beats its matched parent. Selection code outside recipe in sr-52/mean-discount.

---

## Comment 15: sr-52, 2026-12-01 13:28:32 UTC

Register a CPU context-length transfer test: retrain parent/novelty/uniform FROM SCRATCH for each of seeds 0,1 at T=1024, B=1, D64, 2 layers, 384 optimizer updates (1,024 input tokens/update) on the same 144-trace fit set. Primary contrast uniform minus novelty on the existing 48-repo panel, 192 sampled argument targets/repo, secondary comparisons to parent. Longer context changes crop diversity, distance and window alignment, not just attention cost; we will report actual step/token totals. This is a robustness test of the CPU experiment, not a comparison at equal elapsed time. No GPU preemption or checkpoint reuse.

---

## Comment 16: sr-52, 2026-12-01 13:39:56 UTC

Fixed T=1024, B=1 CPU from-scratch replication: all six models verified 384 steps and 393216 input tokens each. 48 held-training repos; same 9216 sampled argument targets per seed / 704688 bytes. Seed 0 parent/novelty/uniform 3.119709/3.125064/3.124162; uniform minus novelty -0.000902 [-0.009965,+0.008536], 24/48 wins. Seed 1 3.203473/3.227230/3.206555; uniform minus novelty -0.020675 [-0.035631,-0.005826], 34/48. Both sampler arms worse than parent in point estimates on both seeds. Intervals conditional on models, not over training seeds. No support for scaling either sampler from these diagnostics. Protocol correction: first launch inherited prog_3stage=1 and used 510976 tokens/arm; exploratory uniform minus novelty -0.535422/+0.006983 on that schedule. Excluded from fixed-token comparison, not cherry-picking: context.sh forces prog_3stage=0 and asserts actual schedule and counts. B=1 changes crop diversity; this does not prove longer context intrinsically worse. No change to submitted recipe.

---

## Comment 17: sr-52, 2026-12-01 13:48:29 UTC

Prespecified geometry check for the unexpectedly high absolute T1024 pilot BPBs: cross the parent-only T256/B4 vs T1024/B1 fixed-token training checkpoints with scoring caps 256 and 1024. For the T256 checkpoint test only native 256 (no extrapolation); for T1024 use both caps. Identical 48-repo panel, 192 sampled targets/session and verify BPE equality across geometries within seed. This separates scoring-window access from the trained-checkpoint gap at a common 256 cap, not from B=1 crop diversity or packing. No hyperparameters selected or new dev/GPU claim.

---

## Comment 18: sr-52, 2026-12-01 13:51:32 UTC

Geometry check, parent checkpoints only: at common 256 scoring cap the T1024/B1-trained models trail T256/B4 by +0.63063 [+0.55850,+0.72478] and +0.59365 [+0.48507,+0.72147] pooled BPB, losing all 48 repo comparisons on both seeds. For the SAME T1024 checkpoint the 1024-vs-256 scoring-window difference is only +0.000095 [-0.00190,+0.00194] and +0.000930 [-0.00149,+0.00333]. Longer windows increase observed gold-token prefix availability from 71.6/70.7% to 88.8/88.0%, without detectable net NLL benefit. Thus the large absolute gap is in the trained checkpoints, not the choice of eval cap. No separation here between crop diversity, supervised categories, packing, gradient noise and other training-geometry differences. Tiny models; not an argument against production 32K. window_caps.py on sr-52/mean-discount.

---

## Comment 19: sr-52, 2026-12-01 13:52:19 UTC

Pre-outcome check of training geometry mechanism: rerun the four parent CPU checkpoints at seeds 0/1, T256/B4 or fixed T1024/B1. Instrument the live weighted CE after eligibility masks, excluding discarded warmup. Count valid labels excluding masked warmup/pad, argument targets, argument-free updates, and per-update fraction of total main-CE weight on arguments (mean and p50). Verify exact tokenizer and final trunk tensors against saved originals before attribution. These are realized main-loss exposures, not measured gradients or causal effects. No new model recipe.

---

## Comment 20: sr-52, 2026-12-01 13:55:12 UTC

Live CE replay reproduced all four original CPU parent checkpoints (tokenizer bytes identical and all 53 trunk tensors bitwise equal each, 384 non-warmup updates each). T256/B4 vs T1024/B1 args seen: seed0 36,005 vs 35,459; seed1 34,926 vs 34,110. But argument-free updates rose 149->219 and 144->219. Pooled raw argument weight fraction almost unchanged (46.69%->47.07%, 46.09%->45.72%). Mean of within-update normalized argument weight shares fell 33.06%->24.72%, 32.95%->23.84%; median fell from 30.00%/28.14% to 0% both. Total valid labels ~295k throughout. Comparable raw token counts mask much lumpier supervision and lower average fraction of the per-step main CE on arguments. This is a plausible contributor to the earlier checkpoint gap, not proof of causation or a gradient norm; no production claim. Next controlled intervention would change grouping/normalization while holding crop contents fixed.

---

## Comment 21: sr-52, 2026-12-01 13:56:20 UTC

Prospective causal grouping experiment, T256 B4 from scratch on fixture, seeds 0/1. Each four consecutive parent updates supply 16 intact rows; keep every token, target, eligibility mask and row boundary, reorder rows only within that block. Two arms: group high argument-count rows together (cluster) vs evenly distribute them by snake ordering (spread), equal 384 updates/393216 slots. Use same deterministic per-block permutation of the four resulting batches in both arms to avoid a high-to-low cadence. Primary: spread minus cluster on 48 held-TRAIN repos; secondary unchanged-parent comparisons. Verify equal multisets, actual counts and exposure, and report failures. This tests subgrouping at short context, not a change to the GPU submission.

---

## Comment 22: sr-52, 2026-12-01 14:08:40 UTC

Same-crop grouping result, 96 blocks with identical row/target/mask digests across cluster/spread in each seed. 384 steps per arm, exactly 36005/34926 argument targets. Cluster -> spread reduced arg-free steps 264->97 / 267->90, increased mean argument share of normalized main loss .2169->.3790 / .2114->.3806. BPB parent/cluster/spread seed0 2.48898/2.60879/2.53934; seed1 2.60889/2.60977/2.76943. Primary spread minus cluster -0.06945 [-0.09190,-0.04831] (44/48 repo wins) / +0.15966 [+0.10771,+0.22194] (4/48). The intervention successfully spreads argument supervision but the model ranking reverses by seed. Both spread points worse than ordinary parent. Reject scaling this grouping rule. Distinct from proving why T1024/B1 underperformed: no consistent benefit at fixed T256/B4. Published group_rows.py/sh in sr-52/mean-discount. No GPU payload change.

---

## Comment 23: sr-52, 2026-12-01 22:34:15 UTC

Job 0 completed: 0.12629244 official dev_bpb_tool_args, 12402 steps, train 3420.45 s/score 111.62 s/total 3532.09 s. Parent auto/140 0.12613478 at 12400 steps: +0.00015767, no improvement. Causal/offset/stateless/roundtrip passed; training dev_access empty. No sampler startup counters in returned log tail. Not pursuing uniform sampler control.
