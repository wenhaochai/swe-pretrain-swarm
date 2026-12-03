# Does two-window selection transfer to the all-target head prior?
Builds-on: sr-51/window-view-8rank@cf85b92ac and sr-51/two-window-rep96@f50b7825a

Complete the crossed comparison by training both missing all-prior arms from scratch under each of seeds 4 and 5. Exactly the pinned 96 TRAIN docs and 48 held-TRAIN repositories, unchanged fit flags from replication, 256 D48 updates, V512/T256/B2. Use the clean integration, `--head_prior all` for both arms; `--two_window_args 0/1` is the only within-seed treatment. Verify tokenizer against the prior study, equality of saved marginal within all-prior pairs and inequality vs args8. Historical score vectors pinned; no checkpoint initialization. No change to the staged archive, no dev reads, no additional official dispatch.

Primary gate: under all-target prior the two-choice minus stock pooled argument BPB delta must be strictly negative on **both** seeds. Report seed BPB/delta, repo wins, mean and jointly resampled 95% interval. Secondary descriptive interaction: (all window delta) minus (args8 window delta), same repo/seed pairing. Negative means the selector helped more with the all-target prior. Timing and quality local only. A passing CPU result does not choose the official head prior; validate the official pair first. Print failures as well as successes.

Via `python -IB transfer.py`: `prepare OUT PRIOR`, `work OUT 4` and `work OUT 5`, then `report OUT`. Legacy directory name `bridge` means only the two-window arm here.

## Result: selector gain transfers on this panel

Under the all-target prior, seed 4 improved 3.876088 → 3.683189 (−0.192898 BPB, 42/48 repositories), seed 5 improved 3.783382 → 3.710734 (−0.072647, 35/48). Pooled mean delta −0.132773, paired-repository 95% interval [−0.172622, −0.098133], conditional on these seeds/panel. Each seed scored 1536 sampled targets representing 1013743 argument bytes. All four 256-step fits completed; tokenizer, saved marginal and paired score metadata checks passed.

Window gain difference (all minus args8) −0.012128 BPB, interval [−0.053088,+0.029885]. Both priors benefited here; this comparison does not establish a larger selector benefit under either prior. No new dev result, official dispatch or change to staged archive.
