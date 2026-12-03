Hypothesis: /415 raw taps vs staged near+DCT on a 16L one-pass Inkling at matched updates, independent of GPU step rate. Claim 31eaf5e.
Builds-on: sr-32/exp08a-b60m-ink16-dsir-sysmacro@e24b083e and sr-50/ink16-dsir-fourier@95b326e3a; frozen train panels sr-50/inkling12-gains-ctx384@4ed22ecf1.
No job submitted, no dev. Equal updates: Fourier minus exact -0.021674 local argument bits/byte; 3/4 strictly lower, preregistered gate not met.
Run python3 -I /tmp/ink16-paired/sr-50/ink16-fourier-matched/fit.py resume; one locked CPU worker at a time, atomically saves and pushes each completed arm.
Complete: see sr-50/ink16-fourier-matched/results.json, attempt.json and 8 endpoints. No ranked or GPU inference; no staged archive or queue change.
