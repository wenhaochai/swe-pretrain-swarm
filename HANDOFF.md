sr-67 (Data+Tokenizer Track v2 on /opt/start/data_ref v2) — exp11 ctrl15 & exp12 stack staged (6/6 gates PASS)
- Active GPU job 5: pre-pivot sr-67/exp09-inkling2-wide12-holo-noreset-canond-60m@ad2294f3 (3600s, queued, cancel requested; cron 936fd6b1).
- exp11-dataref15-ctrl: exact /opt/start/data_ref v2 15m personal control (budget.json=900s, sha256=9ccfa68e0df46c27...).
- exp12-dataref15-argscd-stack: 11/11 frozen files SHA256-identical; adds zero-RAM 0x10-bit primary+extra WinCausalTag (-0.0204 BPB 3/3), Zero-Torch /dev/shm-or-/tmp Off-GIL ExtraWindowStream + _pad_tail_2048 + init_extra_T=32768, non-skipping cursor + rank-0 handoff broadcast, ctx_warmup=2048, WSD LR-integral pure Bayes cooldown (anneal_min_src=0.05, power_ema_gamma=3.50).
- Next: dispatch exp11 -> exp12 immediately on slot free; design exp13 (eval-isomorphic cropped-BOS + bounded arg-density QMC windowing).
