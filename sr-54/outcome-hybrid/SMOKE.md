# Reduced CPU check for job 2

Tested implementation `2faf7c7`, seed 0. This is a local integration test, not a judge result or a full-size memory preflight. No output from this check goes into the submitted archive.

On CPU with two OpenMP threads, use the following overrides to the normal `train.py --data /data --out <new-empty-dir> --seed 0` invocation:

```
--max_steps 2 --seq_len 256 --batch 2 --layers 2 --hidden 64
--heads 4 --kv_heads 4 --mlp_dim 128 --target_vocab 1024
--tok_fit_docs 20 --tok_fit_slice_toks 512 --tok_fit_max_mb 1
--dyn_holdout_docs 2 --prog_3stage 0 --compile 0 --ctx_warmup 64
--window_schedule 128,-1 --log_every 1
```

Observed 96 retokenized training sessions (53 failed, 43 resolved). Both optimizer steps completed. The outcome probe found 61 eligible targets totaling 109 bytes, all in the failed group. This is too little evidence to pick an inference control. Session pointer fitting and rendered-copy calibration completed before checkpoint save. Process exited 0 (59.0 s wall).

In a fresh process, `model.load(out_dir, torch.device('cpu'))` loaded the checkpoint and fitted pointer. Decoded the first 400 source IDs of training document 0, checked `detokenize(tokenize(text)) == text`, and evaluated its first 256 retokenized IDs. Logits were finite with shape `(1, 256, 1024)`. Reversing IDs 128 through 255 gave a maximum absolute change of 0.0 in logits at positions 0 through 127. This tests reload and causality on one example, not 32K GPU kernels or dev quality.
