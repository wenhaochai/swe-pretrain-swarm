# Disable early alternative-token targets

Local comparison (#3206c6c). Native main CE shifts up to 10% of target probability to a tokenizer-derived alternative for eligible mapped targets, then decays the coefficient to zero by 70% of scheduled progress. This test sets only `--beta_conj_max 0`; it retains the vocabulary, mapping construction, category weights and MTP. Run `bash probe.sh SEED FIT_DIR CONTROL NEW_OUTPUT PRIOR_PANEL_DIR`. Compare pooled tool-argument BPB at exactly 96 steps, not the tiny training validation sentinel or timing.
