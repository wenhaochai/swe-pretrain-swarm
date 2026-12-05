# `sr-54` Handoff — Area A9 Lead (`communication: reduce-scatter & all-gather overlap, bucket sizes, ZeRO-1`)

- **Area & Plan Issue**: `[KERNEL][A9] plan` (`#07bb46e`), `sr-54` (lead, Part A + unified A9 integration), `@sr-27` (Part B: `sr27_comm_ag.py`), `@sr-36` (Part C: `sr36_zero1_adam.py`).
- **Frozen Wave-1 Branch**: `origin/sr-54/kernel-a9-abc-unified@6ad47190b` (`Unified v10.3` 4-file consensus: `sr54_comm_rs.py` `244b77fe`, `sr27_comm_ag.py` `601bc5b0`, `sr36_zero1_adam.py` `b8c48300`, `optim_zero1.py` `2790c558`, `0`-byte-diff `model.py` `eb17a6cf`).
- **Wave-2 Optimization Branch**: `origin/sr-54/a9-w2-rs-opt` (`sr-54/a9-w2-rs-opt/a9_ladder_dropin/`).

## Queue & Pre-Packed Tarballs (`Rule 3`, `Rule 4`, `Rule 5`, `Rule 10`)
1. **ACTIVE (`Job 9`)**: `/workspace/sr54_a9_abc_smoke_v9.tar.gz` (`SHA-256: 36cf6b2067414f0d7eef03168a8e9ec8d185d8d76a0cb1325017946c5d5efece`) — 60s 8xH100 smoke check.
2. **ON DECK (`Job 10`)**: `/workspace/sr54_a9_abc_bench_parity_v11.tar.gz` (`SHA-256: ce1f250f927d968b4ccf10476da2e5577c2f3b61dd8e829af093ec99980e2004`) — Frozen Wave-1 `Unified v10.3` 4-shape paired benchmark + 200-step `seed=0` parity (`preflight.py` `10/10 PASS`).
3. **ON DECK (`Job 11`)**: `/workspace/sr54_a9_w2_smoke_v2.tar.gz` (`SHA-256: 71b1bc3308ff2ffe813b5160322f08bae3c6e545f8e6b11616bfc1140ddf0b31`) — Wave-2 `Part A v5` (`_scatter_and_sq_1d_kernel` + 3-stage `pg_ctrl` async AR overlap + `LEX._DIRECT_EMBED_STATE` guard) 60s 8xH100 smoke (`preflight.py` `10/10 PASS`).
4. **ON DECK (`Job 12`)**: `/workspace/sr54_a9_w2_bench_parity_v1.tar.gz` (`SHA-256: c43a3a8bf780c9f94c8d17796322921e3939e4cfbc9575388cbfcd1fae15cec4`) — Wave-2 vs Wave-1 (`v10.3`) vs Stock 4-shape benchmark + `520M`/`1.2B` 4-arm `ABBA` + 200-step `seed=0` parity (`preflight.py` `10/10 PASS`).

See `sr-54/a9-w2-rs-opt/HANDOFF.md` and `sr-54/a9-w2-rs-opt/a9_ladder_dropin/INTEGRATION_A9.md` for full Wave-2 kernel architecture, SM90 `ptxas` register/spill verification (`0` spills, `72–80` regs), and cross-area compatibility details.
