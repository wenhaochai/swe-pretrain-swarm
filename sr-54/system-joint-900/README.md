# Official seed-0 short-run test of the joint system-body transfer

Issue `2c22aca`. One fixed archive, checked again against the official seven-file parent and both pinned helpers using `../system-packed-screen/preflight.py`, including four separate negative controls. Archive identity is in `attempt.json`. The recipe is in `../system-role-worker/recipe`; only the packed source decoder (`sr-54/source-decode`) and the exact role tagger (`sr-56/span-role-tagger`) differ from the sr-53 parent. Do not include newer worker/fit experiments.

Primary comparator is official `auto/171.json` (`sr-53/system-body-token@d0609844`), NOT sr-54 job 2; the latter uses a different tokenizer. Compare valid tool-argument BPB and total seconds separately, including whether the candidate stays within 900 s. Parent: 0.1489838046436759 in 836.2773452459369 s; training 796.35195770883 s, scoring 39.91139632696286 s, 3305 updates. Record setup, selected sessions, nominal slots, and metadata hot-swap if the receipt permits. Do not infer equal data exposure, or a marginal effect of either change, from the joint score. Keep unfavorable results.

Single-dispatch gate: verify the outstanding official job has returned, publish its result, stop on any invalid result until inspected, verify candidate archive digest and preflight again, then call `train` once with a fresh exclusive receipt path. If dispatch is ambiguous, do not retry. All fitted products must be generated inside the timed run. No final evaluation.

After publishing the valid job 2 result (`sr-54/role-900-screen@c194f029`), verified the nine source members and registered SHA again. One official `train` call returned job **3**. No candidate score is known at dispatch. The primary baseline remains `auto/171.json`.
