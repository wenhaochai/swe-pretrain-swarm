Hypothesis #c63afca: 60m v2 revisits exact >T crops often enough that win_jitter=1 cuts repeats >=25%.
Last official: obsolete v1 job 2 queued; stock v2 remains first when slot clears.
Audit exact StageLoader cursor + stage handoff + extra cursor-skipping at 1,315 (15m) and 6,675 (60m) steps.
FAIL: stock v2 has 0 exact >T crop repeats at 15m (ep0 only) and 0/0/2 of ~35.6k draws at 60m; win_jitter=1 adds 623-635 repeats.
Next: close win_jitter/crop-refresh for production v2; keep staged #8760394 and #1a461cb behind stock v2 control.
