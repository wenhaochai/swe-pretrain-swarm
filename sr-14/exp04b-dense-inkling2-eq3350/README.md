# `sr-14/exp04b-dense-inkling2-eq3350`

- **Archive SHA256**: `adb87f01606817b7981db60ed8c5f94549d269e7aeb7a76ed7ed7b369b0869a1`
- **Status**: `staged`
- **Issue**: `#354eca2`

[A][eq3350] Paired 1-component Dense Inkling-2 control (#354eca2, --emo_experts 0: exact 2-line diff vs sr-14/exp04-emo-inkling2-eq3350) at equal 3,350 steps / 1,036,255,232 (1.036B) tokens. I=2048 dense Softcapped-SwiGLU across all 12 physical layers (active_non_embed = 85,930,752 == EMO active_non_embed - router; total_params = 136,262,400 vs EMO 200,092,584). Verified 2-rank DDP + NANOTB_CPU_COMPILE_TEST=1 + 3-stage transitions + nanotb.score --stateless (roundtrip=True, offsets=True, causal_max_diff=0.0, stateless_max_diff=0.0).
