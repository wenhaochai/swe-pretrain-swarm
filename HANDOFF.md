Question: Does /415 boundary carry help on exact taps too? Claim #80e3613; preregistration 035f7453ee, before the four missing CPU fits.
Builds-on: sr-50/ink16-fourier-matched@41ed02fa6f (two reset cells) and sr-50/ink16-noreset-transfer@dc7aac2a8a (Fourier/carry); no control refits.
Within each original seed: I = (Fourier carry−reset) − (exact carry−reset); negative favors larger carry benefit with Fourier. Report all paired effects and equal-weight means.
Run/resume: python3 -I /tmp/ink16-carry-by-fourier/sr-50/ink16-carry-by-fourier/factorial.py run; single CPU worker, D32/T192, 32 updates, seeds 41501–4; inspect results.json.
Status: historical audit passed, exact/carry endpoints in progress; no job submitted, no dev access, queue change or new production candidate.
