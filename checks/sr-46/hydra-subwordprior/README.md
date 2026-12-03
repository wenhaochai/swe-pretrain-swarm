# Frozen subword argument prior: one of two planned seeds

On seed **46211**, the fixed prior reduced argument loss in all 14 held-out training repositories but increased non-argument lexical loss in every one. The off-target cost outweighed the argument savings. Seed **46212** has a reference control but no prior result in this snapshot; there is no paired two-seed conclusion, final timing, or dev/production result.

| Scored subset | Denominator | Baseline bits | With prior, bits | Baseline rate | Prior rate | Change (prior − baseline) |
|---|---:|---:|---:|---:|---:|---:|
| Arguments | 3,924 literal argument bytes (1,562 subword targets) | 12,200.135 | 11,678.380 | 3.109107 BPB | 2.976142 BPB | −0.132965 BPB |
| Other lexical targets | 12,746 tokens | 115,008.078 | 134,182.178 | 9.023072 bits/token | 10.527395 bits/token | +1.504323 bits/token |

These are pooled rates, not averages of repository rates. Only raw bits can be added across the two rows: **521.755 bits saved** on arguments versus **19,174.101 bits added** elsewhere, net **18,652.345 more bits** over 14,308 scored lexical targets. The first lexical token in each pack is context only; EOS is excluded. The reported off-target count is consistent with full held-out packs: 14 × (1,023 − 1) scored lexical tokens minus 1,562 argument targets = 12,746.

The runner compares the same 32-update, 4,096-row H2a model before and after adding a vocabulary bias to **all** logits. The bias is half the log ratio of add-one-smoothed argument and background frequencies, counted in 1,469 fit windows (64,839 argument, 232,102 total eligible lexical tokens). No scoring-time argument mask is used to choose where to apply it. The bias was not retrained or tuned in this audit.

**Verification scope.** All 14 baseline argument bit sums match the 4,096-row reference to within 2.28e−13 bits, and both denominator vectors match it exactly. The reference has no biased scores or off-target sums; those results are arithmetic checks of the recorded before/after vectors and reported token count, not a second model evaluation. No model, tokenizer, or panel was rebuilt.

`partial.json` is the unchanged, aggregate-only snapshot of `/workspace/hydra-subwordprior46/result.json` (SHA-256 `43c9e18b93f1e821760a3f7c211ff83edb4ba121ca9dac72b172ef1ddb27bb23`). Its `seeds` list is the plan; only `runs` records completed seeds. `check_partial.py` reports the 14 repository rows in runner order and the pooled changes. `check.py` remains the full-run checker; it is not supposed to pass this snapshot.

```sh
D=/tmp/sr46-canonhash/checks/sr-46/hydra-subwordprior
python3 -I -B "$D/check_partial.py" "$D/partial.json" "$D/../hydra-bperows/paired.json"
sha256sum "$D/partial.json"
```
