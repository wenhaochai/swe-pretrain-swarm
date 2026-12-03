# Tighter SwiGLU gate softcap, 2 vs 4

Keep the qualified 6+12 baseline. Set only its saved gate cap C to 2 rather than 4 in C*tanh(g/C)*sigmoid(g). The earlier 8-vs-4 loss does not predict whether more compression helps or suppresses useful features. No change to the up cap (25), attention, parameters, production operation count, optimizer or score-time state. Measure first-stock-batch relative RMS intermediate activation change at identical inputs across all 18 MLPs, outside timed updates.

Preregistered T256/D96, seeds 707/808 on the same existing train-only 32-repository panel, 64 paired MuonH updates per arm. Compare cap 2 only against stock cap 4, not the losing cap 8. Require exact historical stock endpoints, both full-PEMA tool-argument BPB deltas negative, and mean ≤−0.005 to earn confirmation on previously unused repositories. Otherwise shelve. Report live BPB, CPU time and activation changes. No GPU promotion on discovery alone.
