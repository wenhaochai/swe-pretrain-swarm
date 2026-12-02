# Full primary alignment audit, seed 0

`nice -n 19 python -IB probe.py /tmp/new-result.json` exercises the unmodified strict freeze on the mounted primary training split. All 48,035 rendered sessions matched their packed source spans, covering 2,067,548,737 tokens including session boundaries. No tokenizer fitting, extra-data ingestion, optimizer, evaluator or dev file is involved. `result.json` is research telemetry outside the recipe.

The 48-document target selects whole repositories until the target is met: **63 held documents but only two held repositories**, leaving 47,972 fit documents. This passes the split contract but is insufficient independent repository coverage for deciding a generalization winner. It is not the architecture study's 48-singleton panel. For a native-extra quality comparison, preregister a minimum number of distinct held repositories for both arms and verify coverage before comparing scores.

The freeze alone took 224.76 process seconds and 648.68 wall seconds at low priority alongside CPU ablations. Peak process RSS was 8,660,100 KiB (includes file-backed pages). These are local measurements, not H100-node startup time. Do not budget the whole-corpus scan as free. Neither this output nor its derived split is a submission input.
