Last finished run: `nanotb/400` (`sr-07/exp07`, `job 0`): `dev_bpb_tool_args=0.147619` (`dev_bpb=0.150051`) in `3527.02s` (`4345` st, `#1` exact-1024-tap Inkling).
Post-mortem fixes in `exp08` (`#a0845b0`): `--wsd_decay 0.78->0.22`; `--sys_macro_strip_bpe 0`; `ar_reset_boundary=False` + Post-Full `[0,4,10,16]` (`msar=[0,4,10]`, `nb=7<=8`).
22-run unseen-repo champion `W3_superstack_eq75`: `3.15163` PEMA / `3.14839` raw (`-0.12828` BPB vs `G0_exp07_ctrl`, `2/2` seeds, `36/36` sessions) with DCT-II Fourier(64,32) + BoundaryLexMixV + MLP-x0 + Ngram0.
Active run (`job 1`): `[A][2.4h]` `sr-07/exp08-a2h4-inkling2-18l-fourier-msar12-multiep` (`--target_train_wall 8460s <= 9000s`, `sha256=e9b6aedd82a542cc95c95f93fb20dbe42a34b6a3a09f932c7f07bc3a0c6d5790`).
Pure-static compliance: `budget.json={"test_time_adaptation": false}`, `0` `/shared/long_run`, `0` copy/pointer/TTA, `0` `/data/dev` reads, runtime `OpenHandsBashNorm` `13`-subset DSIR (`hard_js=0.0`).
