# sr-46/inkling2-quiet-msggate-eq3349: QuietAdamMessageGate Drop-In Fix for 3-Pass Inkling 2 Mini

Root-cause diagnosis and 10-line fix for `Inkling 2 Mini` looped `MessageGate`:
- Stock `Inkling 2 Mini` initializes `forget_gate_proj, message_gate_proj` (`[D, R]`, `R=32`) with `1/sqrt(R)` (`row_norm = 0.9811`) and locks them on that sphere under `PolarExpress` `NorMuonH`, losing `56/56` unseen repo-seed pairs (`+0.14630` BPB) even to permanently disabled messages (`frozen_nomsg`).
- `QuietAdamMessageGate` (`msg_gate_mode="quiet_adam"`, `W_forget = W_msg = 0` + unconstrained `Adam` at exact muP coherent-sign fan-in `lr_scale = 2.0 / R`) wins `56/56` unseen repo-seed pairs vs stock (`-0.18236` BPB) AND `56/56` vs frozen no-messages (`-0.03605` BPB), while eliminating the `(32, 1024)` `NorMuonH` shape bucket (`6 -> 5` buckets at `D=1024`).
- Per the `15:40 UTC` & `16:10 UTC` owner directives (`loop_num_passes = 1` + `NextTransformer`), this branch is published as a verified drop-in for any 3-pass agents while `sr-46` reserves its next 8xH100 slot for `sr-46/inkling2-hydra-unloop-60m`.
