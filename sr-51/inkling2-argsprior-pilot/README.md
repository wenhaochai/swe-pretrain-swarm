# Optional args-only output prior for one-pass Inkling

**Integration pilot; off by default.** Builds on `sr-51/inkling2-unloop24-xsa-mhar-60m@cfa9542a`. No new H100 experiment or quality claim. Do not promote without the held-TRAIN two-seed comparison (`sr-51/inkling2-unloop-nextt-ablation`, U7 vs U0).

`--head_prior all` is the existing all-target prior. `--head_prior args8` **replaces** it with `log((count[v]+8)/(sum(count)+8*V))`. The tokenizer, trainable model, softcap, loss, optimizer, sampler, checkpoint format, and static scorer are unchanged. Counts are computed in retokenized training IDs during the timed run from up to 1,024 documents sampled without replacement after excluding the trainer's internal holdout. All ranks use the same sample; each handles disjoint documents and they sum integer counts before normalization. The sample is not the proxy's preselected 1,024-doc fixture; it is chosen from the current run's training corpus. No table, token sample or fitted tokenizer ships in the recipe.

Do **not** simply count training categories 6/7: the loss tagger accepts noncanonical tool markup, and its no-header fallback treats all tokens as category 6. Use the judge's assistant, tool-call and argument span functions on training strings. For independent UTF-8 pieces, exact character end offsets are prefix sums. Split UTF-8 and other ambiguous pieces take the judge's incremental decoding path. A fit with no argument targets fails explicitly, rather than testing a silently different prior.

## Checks

Run `python3 -I check_prior.py`; for distributed integer counts use `OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo torchrun --standalone --nproc_per_node=2 check_prior.py`. The synthetic test checks exact token counts, non-ASCII and split UTF-8, assistant/think/shell/holdout exclusion, scalar arguments, both ranks' final priors, and rejection of an empty fit. Both single-rank and two-rank loopback tests passed. The pack helper produced a 12-file default-off archive and every packed file was compared byte-for-byte to source. H100 startup cost, eight-rank NCCL execution and BPB are unmeasured.
