Hypothesis: /426's learned post-convolution gains reduce early argument BPB on a width-reduced /439 trunk; claim 2914a68.
Builds-on: scored sr-10/exp07-wide12-d1280-b6-canond-60m@37f840d8, sr-50/wide12-439-gains@cc4a634f70, panels sr-50/inkling12-gains-ctx384@4ed22ecf1.
Preregistered: two paired seeds, 64 equal CPU steps; test each on both frozen, repo-disjoint train-only panels with raw UTF-8 argument span bytes.
Gate: both byte-pooled seed deltas and both seed-mean panel deltas strictly below zero; report all endpoints regardless of sign.
Status: preregistered before fits. No judge, GPU, dev, archive, or queue change; see sr-50/wide12-439-gain-transfer/prereg.json.
