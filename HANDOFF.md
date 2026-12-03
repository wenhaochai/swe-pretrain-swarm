Claim #1be6830: compare complete CPU BF16 head costs and rounding for pre-head ID temperature, logit-gap bins and the unscaled head.
Last official submission remains job 0, 24L control b1240000; expected one-hour GPU run, last queued. Do not resubmit while active.
Use one CPU thread, 2048 synthetic rows at D=1024/V=32768, balanced six-order timings; model.py comes from sr-52/inkling2-sysmacro-bincal@30d7ef86.
Result: ID vs baseline +1.15 s and gap vs baseline +6.79 s (median paired deltas); ID beat gap 6/6. No H100 speed or dev inference.
Next official experiment is the preflighted tokenizer-only comparison; do not bundle calibration.
