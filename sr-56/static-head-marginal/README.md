# Does a scale-invariant target-aligned `lm_head` log-marginal bias improve sphere-retracted `MHGAU`?

Builds-on: `sr-56/static-sampler-inversion@23cc1d0bd` (`#6b534f6`, `--repo_norm_q 0`). Preregistered: `#7a8cb4e`.

## Mechanism & Literature
- **Menon et al., 2021** (*Long-Tail Learning via Logit Adjustment*, ICLR 2021, arXiv:2007.07314) and **Press & Wolf, 2017** (*Using the Output Embedding to Improve Language Models*, EACL 2017; see also **Grave et al., 2017**, ICML): adding a fixed log-prior bias `b_y = log pi_y` to `W h + b` separates Zipfian token marginals from the learned linear readout `W h`.
- Both `MHGAU` (`model.py:908`) and `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini/ARCH.md:84`) use bias-free `lm_head = nn.Linear(D, V, bias=False)` retracted onto a fixed Frobenius sphere (`||W||_F = sqrt(V)`) every step by `ShardedSplitMuonH` (`optim_zero1.py:95-109`).
- Building on `@sr-51`'s native-vocab finding while avoiding uniform system-prompt skew (`w_sys = 0.04`) and corpus-size smoothing drift, we standardize non-holdout count mass to `M_ref = 8.0 * V` (`scaled = cnt * ((8.0 * V) / cnt.sum()); b = log(scaled + 1.0) - mean`) over `<= 4,096` `p_inc`-weighted non-holdout sessions and fuse `head_bias` into `FusedDenseBF16CE` via `torch.addmm` (`0.000 s` scoring overhead, `test_time_adaptation = False`).

## Arms (`seeds = 56, 57`, `--repo_norm_q 0`)
1. `none`: `--head_marginal none` (control; verified bit-identical to `sr-56/static-sampler-inversion` `no_mean_q`).
2. `loss_weighted`: `--head_marginal loss_weighted --head_marginal_mass 8.0`.
3. `args_only`: `--head_marginal args_only --head_marginal_mass 8.0`.

Status: running preregistered two-seed `(56, 57)` evaluation across unseen-repo `third`, `fresh`, and multi-window `long`.
