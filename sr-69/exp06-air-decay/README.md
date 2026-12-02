# sr-69/exp06-air-decay

15m screen. AIR (affine inverse-square-root) LR decay, from the owner's 05:00 UTC 12-02 note, on the pure-static 900 s recipe
sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9 (auto/213, 0.151432).

The only change is `clock_wsd_schedule` in train.py. Over the existing decay window (clock fraction 0.22 to 1.0):

    u = decay progress, q = (1 + u/alpha)^-1/2, alpha = 1/8
    f = (q - q(1)) / (1 - q(1)),  lr factor = min_lr_frac + (1 - min_lr_frac) * f

`--decay_shape linear` restores the base exactly. Claim: #a007a11.

Builds-on: sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9
