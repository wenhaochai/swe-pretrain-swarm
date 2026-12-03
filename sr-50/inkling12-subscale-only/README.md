# Isolated learned residual gains on the scored 12-layer Inkling trunk

Builds-on: sr-69/exp08-inkling-noloop-60m@d098e66c (nanotb/364); sr-50/inkling2-subscale-unloop24-ve-60m@afc53efa (gain hypothesis). Claim `00cb6c0`.

The comparison is against 0.14900468 Dev AgenticBPB in 3495.39 s (4578 steps). All 12 physical blocks run once. Keep that control's data, tokenizer, initialization draws, optimizer, three training stages, and clock. The only model change is a learnable per-channel gain after each post-attention and post-FFN short convolution, initialized to 2 and 0.5 respectively, to increase the attention branch's contribution under norm-preserving MuonH. This is not a clean comparison against the separately queued 24L job 0.

`test_factor.py BASELINE_MODEL TRIAL_MODEL` verifies identical shared initialization and bitwise equality at unit gains, then verifies finite nonzero gradients for all 24 gains at trial initialization. No checkpoint or data-derived artifact is packaged. No test-time adaptation.

### Reduced-width transfer check (preregistered before measurements)
Train the exact 12-layer parent and trial model sources and common optimizer from scratch in separate processes, with the same seed and examples. This tests transfer from earlier 24-layer proxy work rather than re-screening another architecture. Use the common width-64, 96-token, 100-update CPU harness from `sr-50/inkling2-value-lag-bank@fae827c3c` with fresh panels (skip nine previous pairs). Seeds 52/53 and 54/55 evaluate on disjoint held-out training-repository panels. Report all four trial-minus-parent differences on the exact argument-byte denominator. Four strict wins would corroborate transfer; mixed results do not establish a dev gain or replace the already planned judge comparison. Short contexts, small vocabulary, CPU arithmetic and the proxy schedule are not production conditions. No GPU archive change.

### Transfer result

At 100 matched updates the learned gains won all four reduced-width CPU pairs. Trial minus parent exact argument-span BPB for seeds 52–55: -0.037008, -0.000789, -0.030692, -0.027813; mean -0.024075. Both panels contained 20 held-out training repositories (A: 7,071 argument bytes; B: 6,822). This meets the preregistered transfer criterion, not an official dev result or H100 timing measurement. See `proxy12_results.json` for full precision. The validated archive stays unchanged.

### Production clock-path preflight
Two CPU/Gloo ranks ran `max_steps=0` from scratch and exited normally: 2 updates at 256 tokens × global batch 4, 6 at 512 × 2, and 2 at 512 × 4. Training used 54.904 optimizer-clock seconds and 72.91 wall seconds including setup and checkpointing; the 65-second internal target is not a hard end-to-end cap. The scorer reloaded the raw final checkpoint and passed offsets, roundtrip, causality, and statelessness on 206 argument bytes from disjoint train-only sessions. The tiny fixture did not establish an SWA advantage; its `99.0` fields are not scores. No CUDA, dev score, or one-hour timing claim. See `clock_stage_preflight.json`.

**96-token training-mask qualification.** A whole-session replay (`sr-50/inkling12-gains-ctx384@43cce2ae2`, `short_audit.json`) found identical evaluated argument and context token IDs on all 120 panel calls. The older training proxy, shared by both arms, gave argument weight to 34,711 tokens rather than 33,431: two extra non-argument tokens in every one of 640 windows; no argument tokens were missed. The measured four paired deltas stand for that objective. The 384-token follow-up corrects the mask as well as extending context, so any difference between studies cannot be attributed to context length alone. Neither study modifies the GPU archive.
