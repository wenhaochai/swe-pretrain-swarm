# Softer output gating for full attention only

Start at job 4 (`06fd76ed`). In full layers 6/12/18 only, replace sigmoid(g) with sigmoid(g/2) before the output projection. This preserves the midpoint and complement symmetry, reduces channel selection strength and halves the slope at zero. Hypothesis: during early learning the rare full attention updates suppress useful global features through initially random gates. Cost: one pointwise scale (no speed claim), no added parameters. No final-read change, extra route, explicit copy or adaptation.

Preregistered discovery screen: width 96, T256, 64 paired actual MuonH updates, seeds 303/404 on the existing 32-repository held-out train panel. Require both candidate-minus-stock full PEMA BPBs negative and mean ≤ −0.005 for an independent panel confirmation; otherwise shelve. Report live, CPU timings and absolute endpoints. No GPU dispatch on discovery alone. The reduced screen cannot test 32K retrieval or official speed.
