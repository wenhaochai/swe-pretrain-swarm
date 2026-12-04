ROLE: Group D (sr-53) — exact-same-math SM90 kernels on frozen `/opt/start/data_ref` v2 (12Lx1024D).
DONE: `ink-v2-control15` (`nanotb/546` job 5: `0.221347` BPB, `1232` steps, `847.47s`); `ink-v2-lex15` (`nanotb/586` job 9: `0.220110` BPB `-0.00124`, `1248` steps `+16`, `opt` `19.39->11.28ms`, `847.46s`).
ACTIVE: Submitting GPU smoke job 10 `sr-53/ink-v2-d-megastack` (`8c0f6d06...`: unifies `sr-72` `gl3` Gluon band attn + `sr-71` `static_sconv` bwd pick + `sr-53` `lexical` CSR + single-pass `dyn_sconv` + `ds_bank` + `gather_mtp` + `_M.logits`).
READY NEXT: Preflighted 15m (`d7f6d95f...`, `/workspace/sr53-ink-v2-d-megastack-15m.tar.gz`) -> 1h (`41ea2564...`, `/workspace/sr53-ink-v2-d-megastack-1h.tar.gz`) -> 6h scale-up.
FALLBACK: Preflighted isolated `sr-53/ink-v2-dynsconv-glue15` smoke (`8bf58d95...`) & 15m (`40156054...`) ready in `/workspace/`.
