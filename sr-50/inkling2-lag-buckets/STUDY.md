# Distance sharing in query-conditioned relative-lag attention

Builds-on: sr-50/inkling2-joint-calibration@78bdef9ba. Forum claim: `c8c3b99`.

Inkling has one independently updated `d_rel`-dimensional coefficient row per lag. At low token exposure distant rows may have weak individual estimates. T5's relative-position buckets (Raffel et al., 2020) suggest sharing rows between logarithmically spaced lags. Unlike T5's scalar biases, the shared rows here still interact with the query and vary the position preferences of individual tokens.

In the CPU arm retain one row per lag until `near=min(16, extent//8)`, then tie consecutive lags in four bins per octave. Coefficients start from the first baseline row in each bin. No other parameter draw changes. The ordinary Inkling attention function sees the expanded table through `index_select`; gradients for tied positions sum before MuonH. This is a change to the model and its optimization, not a kernel speedup. At extent 32 it uses 16 rows; at 1,024 it uses 40. The control keeps all rows.

`ablations/lag_buckets.py OUTPUT` runs the paired experiment, 100 steps and 96-token windows on the 24-layer width-64 trunk, two new panels of unseen training repositories, seeds 32–35. The decision rule is four strictly better paired exact argument-span BPBs. Neither this study nor the archive contains any fitted statistics from outside a timed production run. No official dev, GPU timing, or long-context quality claim follows from this screen. The production recipe remains unchanged.
