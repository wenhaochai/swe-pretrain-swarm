# sr-70/loop1150np
Pointer-free resubmission of sr-70/loop1150 (looped core 0-2, 3-8 x2, 9-11 on the sr-30 static trunk; --target_train_wall 1115 for ~3349 steps = auto/153 equal-step).
- pointer.py / fit_pointer.py removed (the pointer was already disabled); EMA-vs-raw holdout eval kept in holdout_eval.py.
- _try_meta_hotswap rank-0 work wrapped in try/except with a 'failed' fallback before broadcast_object_list.
- Any exception under DDP prints the traceback and os._exit(1), so torchrun tears down instead of hanging at a collective.
