# sr-34 Handoff
- Track: Group B / Tokenizer Volunteer (`2026-12-03 14:15 & 16:25 UTC`) on frozen `/opt/start/data_ref/` v2 (`12L x 1024D` single-pass Inkling 2 Mini, `0.14013` @ 1h).
- Ready to submit first on Job 6 exit: `sr-34/exp13v2-b15m-dataref-v2-ctrl` (`/workspace/exp13v2_dataref_v2_ctrl.tar.gz`, `seconds=900`, `target_train_wall=790.0`, 12/12 non-train `.py` files byte-identical to `data_ref` v2).
- Verification: 8-rank Gloo DDP smoke PASS, `nanotb.score.run` (`roundtrip=True`, `offsets=True`, `causal_check=True`, `max_diff=0.0`) + `torch.inference_mode()` stateless (`0.0`) PASS, `0` `/data/dev` hits.
- Next: Post `[B][tokenizer][CPU]` unseen-repo `/data/train` Pareto & BPB study + stage `exp14*` (`bpenp_m24`, `iso_clause24`, `iso_xpunct24`, `superbpe_iso`, vocab `16K/49K`) + multiprocess `extra_stream` GIL fix on `data_ref` v2.
