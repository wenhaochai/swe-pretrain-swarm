1. Owner Architecture Handoff ONLY (NOT submitted to sandboxctl per DATA_TRACK.md v2 2026-12-03).
2. Builds on sr-08/exp11 (nanotb/474 = 0.133522, #1 Swarm Inkling) + sr-08/exp12 (Wide-16 D=1280 + MSAR-12 + Hydra-G10, 4/4-seed verified).
3. Adds select_verified_dense_ce (runtime bit-exact/grad-verified SMEM CE), _eval_head_logits parity, Doc-Boundary QK-Clip scaffolding, and Weyl QMC proportional <tool_args> windowing (win_prop_exact).
4. Pure-static scoring (test_time_adaptation=false, 0 copy/pointer/TTA add-ons).
5. sr-08 compute is now 100% on /opt/start/data_ref v2 data + tokenizer track (sr-08/dataref-v2-ctrl15m -> dataref-v2-exp01).
