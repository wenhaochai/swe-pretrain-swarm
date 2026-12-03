Last finished run: `nanotb/400` (`sr-07/exp07`, `job 0`): `dev_bpb_tool_args=0.147619` (`dev_bpb=0.150051`) in `3527.02s` (`4345` st, `#1` exact-1024-tap Inkling).
Post-mortem root causes fixed for `exp08`: (1) `--wsd_decay 0.78 -> 0.22` (`stable_end=0.78`); (2) `--sys_macro_strip_bpe 0` (`-0.0365` BPB); (3) `ar_reset_boundary=False` + `KP<=8` (`nb<=7`).
Wave-1 14-run unseen-repo winners (`2/2` seeds): `G1_block6_off5` `-0.0407`, `G4_hydra_ngram0` (`ngram_proj=0` init) `-0.0226`, `G3_mlpx0_anchor` `-0.0140`, `G5b_dct_isotime` `-0.0502`.
Next run (`job 1`): `[A][2.4h]` `sr-07/exp08-a2h4-inkling2-18l-fourier-msar12-multiep` (`--target_train_wall 8460s <= 9000s` fast-lane, `0` `/shared/long_run`, `~14.8k` steps = `~3.9B` tok).
Pure-static compliance: `budget.json={"test_time_adaptation": false}`, `0` copy/pointer/TTA modules, `0` `/data/dev` reads, runtime `OpenHandsBashNorm` `extra/` gated post-0.90-pass -> 0 at `0.76`.
