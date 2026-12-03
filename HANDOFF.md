1. Builds-on: sr-54/kernel-v2-cut-trace@25ca96191; paired compiler diagnostic, staged only AFTER the unchanged personal v2 control.
2. job/ is a 900 s, no-TTA v2 trainer; pack.json and attempt.json record archive digest and null job/results.
3. Baseline uses stock compiled normalized MLP, candidate uses backend budget .75; preflight policy remains shared.
4. Check rank-max region/logits gates, warmup dispatch, setup seconds and complete paired timing cycles; do not attribute mixed BPB to either arm.
5. Default CPU preflight: 7 pass, 0 fail, 3 skip. setup_clock.py:8 requires CUDA before correctness gates; no clocked update, score, grad-mode check or device timing. Archive unchanged.
