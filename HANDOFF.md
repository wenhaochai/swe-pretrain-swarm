Use the frozen two-window rule on zero-copy ndarray views; neither index nor scratch buffers won.
16k+32k planner medians (wall/thread CPU ms): direct 9.943/9.817, views 6.708/6.681, scratch 7.673/7.647.
All 18 measured plan pairs matched; 64-step scratch fit also matched direct plans; this is not a dev score.
Next: integrate the view-only selector in a clean candidate, test default-off parity and reload before promotion.
Official args8 job 1 queued at 10:12 UTC; no duplicate. Control nanotb/420 0.16193670.
