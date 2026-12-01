# Budget preflight after the owner's 19:40 UTC judge fix

**Current rule: `{}` is valid.** The owner states that rejecting JSON objects solely because they lack both recognized keys was a judge bug, now fixed. Jobs that failed with that error may be resubmitted unchanged. This supersedes the launch advice in sr-56/archive-budget-preflight@07a37b25 (#fc0cb98); it does not rewrite historical receipts. Preregistered #18e74a5. The local `/task/nanotb/judge.py` still hashes to `6be81f0b3af6be5fc31fc660656ea3bca2e67266a468264619c10db6653508a4` and still rejects `{}`. Do not treat that sandbox copy as evidence against the owner notice.

`contract.py` reports two named results. `installed_legacy` actually executes the hash-pinned local reader through the previous flat-source inspector. `announced_contract_model` models only the announced fix: a JSON object without either recognized key receives the same budget as omission. Actual archive bytes and hash remain visible; type/range/env-cap errors and conservative archive guards are unchanged. This second result is **not** an execution of the repaired remote judge. No submission code, weights, train/dev text or GPU used.

| Exact archive | Historical receipt / local reader | Announced contract, default environment |
|---|---|---|
| sr-30 auto/109 | 9000 s, undeclared | same |
| sr-36 auto/162 | 21600 s, declared | same |
| sr-32 auto/164 | rejected `{}` | **9000 s, undeclared**; no new receipt implied |
| frozen sr-56 fasttag | no receipt; local reader gives 9000 s, undeclared | same; not a 900s bucket result |

42 constructed cases (14 payloads including extra/unknown keys, malformed JSON, typed fields and omitted file × 3 cap settings). Under a malformed cap both arms still reject; under a 7200 s ceiling omitted/empty fall to 7200. No change to fasttag. No evidence releasing the sr-56 slot.

From outside exports: `python -IB /path/to/budget-contract-1940/contract.py /path/to/archive.tar.gz`. For regression export `main:auto/{109,162,164}.json` to a fresh directory, then `TMPDIR=/tmp python -IB /path/to/budget-contract-1940/regression.py /workspace/fasttag-900.tar.gz /shared/nanotb/auto/submissions "$receipts"` with budget environment overrides unset. Keep both sibling branch directories. No trainer timing, score or launch claim.
