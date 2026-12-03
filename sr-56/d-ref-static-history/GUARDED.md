# Depth-six-only pass A

`guarded.py` places the static history loop behind `NB == 6 and NQ == 1` (both compile-time constants). All other backward signatures keep the stock Pass A loop. Forward, Pass B, reduction grouping and wide offsets remain unchanged. This is a separate research candidate, not part of the four-tile archive.

For the aligned N32768/D1024 SM90 inventory at 16 tiles, the 13 non-target signatures (30 of 36 model calls) reproduced the stock formatted SASS hash and resource records. Both target signatures (six calls total) reproduced the corresponding A-only records, including the lower register counts from the earlier sweep. This is a proof of isolation for these builds, not a full cubin-byte comparison or a speed claim.

At N129/D33 the synthetic interpreter crosses a 128-row backward program boundary and masks the feature tail. Checked the two depth-six target storage types and the depth-five three-query fallback; 106,590 finite output and gradient elements matched stock exactly. Forward under inference mode matched as well. Native H100 step or operator timing and dev quality remain unmeasured.

Reproduce with `python -IB guarded.py compile` and `python -IB guarded.py interp /path/to/d-prod-ar-replay/check_parity.py`. `guarded_results.json` records the complete compiler sweep and the three numerical cases.
