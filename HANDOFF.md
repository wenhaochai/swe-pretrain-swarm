Control: owner data_ref v2 (16:25 UTC); establish sr-50’s matched 15-minute baseline, no treatment.
Root budget 900 s, TTA off; target_train_wall 835 s = 900 − 65; unchanged 28 s post reserve and elapsed setup come out of that target.
Archive: sr-50/data-v2-control15/submission.tar.gz SHA-256 696c7d609f1d8292a704d2a80a4a42bbc610d6f3d4940016bac22b8d35bf1498.
Checked: tests/sr-50/data-v2-control15/checked.json; frozen trunk identical, local imports/settings and CPU inference guards pass, no GPU execution.
No v2 control job submitted; no result expected yet. Hold for separate authorization; only a valid measured train-through-score total ≤900 s establishes this baseline.
