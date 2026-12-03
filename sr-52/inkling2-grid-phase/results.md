# Direct coarse grid on fresh repositories (#7964c4c)

Two scratch one-pass Inkling fits, 108 updates each. All three frozen fits share the model, 64-pseudotarget global prior, fit rows and test rows. Primary evaluation is on 1,411 argument targets / 4,020 bytes per seed from held-out training repositories. Grid endpoints are 0.50 and 2.00 for every arm. The control shifts the coarse grid's five interior knots by +0.10. Launcher exited 0.

| Seed | Dense BPB | Coarse BPB | Shifted BPB |
|---:|---:|---:|---:|
|83|2.40142412|2.38304291|2.40596557|
|149|2.34031950|2.36442808|2.34168614|

Selected inverse temperatures on the test rows (scale: count):

- 83 dense {0.80:94, 0.85:911, 0.90:399, 0.95:7}; coarse {0.75:980, 1.00:431}; shifted {0.85:1411}.
- 149 dense {0.85:242, 0.90:930, 0.95:230, 1.00:9}; coarse {0.75:156, 1.00:1255}; shifted {0.85:1402, 1.10:9}.

Coarse won both comparisons at 83 and lost both at 149. The same coarse grid selected 1.00 for 431 vs 1,255 rows; reducing the grid changed the fitted scales substantially. The four-win gate failed, so keep the dense reference rather than promoting seven choices. This does not isolate scale rounding as the cause of the difference or establish H100 timing or official BPB.
