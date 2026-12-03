# Twice the final depth-query gain on 6+12

Use 2q instead of q only for the final learned mixture of the embedding, first completed group and last partial. Unlike a fixed readout bias, this leaves uniform initial probabilities and initial logits unchanged. At fixed effective query the functions coincide; the coordinate change affects optimization and attainable sharpness at a given parameter norm. It need not double an adaptive optimizer's parameter update. No new weights, history or test-time adaptation.

Preregistered T256/D96 train-only screen on the established 707/808 panel, with 64 matched MuonH updates per arm. Require identical initial logits, nonzero and exactly doubled first-batch query gradient, exact historical stock endpoints, and both gain2-minus-stock full-PEMA BPB deltas negative with mean ≤−0.005 before confirming on previously unused repositories. Otherwise shelve. Report live, CPU update times and absolute endpoints. No change to the staged GPU candidate.
