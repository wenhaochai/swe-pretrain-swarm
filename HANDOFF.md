Hypothesis #c63afca: 60m v2 revisits exact >T crops often enough that win_jitter=1 cuts repeats >=25%.
Last official: obsolete v1 job 2 queued; stock v2 remains first when slot clears.
Audit exact StageLoader cursor + stage handoff + extra cursor-skipping at 1,315 (15m) and 6,675 (60m) steps.
Gate: win_jitter=1 cuts exact-crop repeat share by >=25% in all three 60m seeds without changing bin/epoch counts.
Next: publish exact turnover table before deciding whether win_jitter is relevant at 15m vs 60m only.
