# U0–U7: one-pass Inkling CPU proxy

Two paired seeds (0, 1), 24 distinct D=64 layers, one forward visit per layer, 5 sliding:1 full attention, short K/V convolutions, relative-lag bias, block size 3, no cross-pass messages and no sublayer rescaling. The proxy uses T=128, sliding window 64, V=128256, 128 updates of 127 next-token targets per seed/arm. “Full” means full causal attention over the proxy context, **not** 32K-token experiments. This is neither a GPU run nor a stack search.

| Arm | Only change from U0 |
|---|---|
| U0_ctrl | Stock one-pass trunk, independent sphere-retracted AdamH head, asym23 softcap plus original all-target prebias |
| U1_xsa_all | Remove output component parallel to own GQA group's normalized value before output gating on every layer |
| U2_xsa_full | Same projection on layers 6, 12, 18, 24 only (one-based) |
| U3_mhar_g4 | Four independent channel-group depth softmaxes, including final depth read |
| U4_mhar_g8 | Eight independent channel-group depth softmaxes |
| U5_canon_emb | One zero-initialized 4-tap residual depthwise conv on the normalized embedding before layer 1 / first depth source |
| U6_canon_write | Distinct zero-initialized 4-tap residual depthwise conv on **completed** block sources before normalization and storage at layers 4, 7, …, 22; not on the embedding or final partial |
| U7_head_marg | **Replace**, do not add to, the baseline bias with a training-only tool-arguments prior |

Canon uses same-document lag masks, Adam LR ×3, zero decay. Neither arm implements Canon A/C inside attention or the MLP. MHAR changes no parameters: softmax over sources separately per group with scale `(D/G)^-0.5`; cases with three Q/K/V depth queries keep three queries. Score is sampled tool-arguments bits / UTF-8 argument bytes, repo-paired percentile bootstrap (10,000 draws); a win means a lower point estimate than U0 within the same seed. No U8 is launched.

**Input correction.** The old `/workspace/q51-panel/eval_ids.npy` contains **24 documents**, not 48 singleton repositories. Do not use it as a 48-repo panel. `panel.py` maps the original 1,024 fit offsets back to exact TRAIN documents, scans all TRAIN session `repo_key`s, retains legacy documents only if their repo occurs exactly once globally and is absent from fit, and fills to 48 from the other eligible singletons ordered by SHA-256 of `sr51-U-panel-v1:` plus repo key. No replacement based on length, target presence, or scores; a zero-target repo stays in the panel. The same 48 repos and eval positions are used by all arms/seeds. The actual metadata audit found **0/24** legacy documents eligible. Of 48,035 TRAIN documents, 447 eligible singletons remained after exclusion of all 416 fitting repositories. The 48 selected singletons are pinned in the committed `panel.json` (SHA-256 `aa7c4cb94e186ad412da7df423f50ef55c1555bb07dd5746444707316f54ff7e`). This repairs the population, so absolute scores are not comparable to the older panel. `panel.json` in the output records fit/panel hashes, exactly which legacy IDs survived, and all 48 IDs and keys. The SHA-256 of that manifest and a separate hash of all scored windows/targets are recorded with each seed.

**Bias audit.** For U0–U6, preserve the scale runner's fixed bias `log(1+C_v) - mean(log(1+C))`, where `C` counts next-token targets from its 2^22 within-fit-document pair sample (seed+8301). U7 instead uses `log((A_v + 8)/(sum(A)+8*V))`, i.e. eight pseudo-counts **per vocabulary ID** per the preregistered `c_v + m` equation. `A` counts each native target token in assistant tool-call argument spans of all 1,024 fit documents once (EOS excluded; judge `decode_offsets` and last-character `model_output_mask`). Neither prior sees the panel. Only the source of the fixed bias changes; logits for training and scoring are `23*sigmoid((hWᵀ + 5)/7.5) + b`. No evaluation-time estimation, change to loss mask, or second prior. Count hashes and target totals are logged.

**Reproduce.** Requires `/opt/start/arch/inkling_2_mini/{model,train}.py` (SHA-256 `e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf`, `cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5`), `/task/nanotb`, PyTorch, tokenizers, and the original train fixture, TRAIN corpus and tokenizer. The historical training SHA-256s must match before training **and** after each arm: `f1d5180ec3fc14be079d47535a3e09177bfc59e3efce85ae6d4edd62914019b0` and `74398c659244efdcf6284e9360847241b53549ea784f1a9b9172bf96973c161a`. No dev files are inputs.

```sh
D=/tmp/sr51-inkling2-unloop-nextt-ablation/sr-51/inkling2-unloop-nextt-ablation
OUT=/tmp/sr51-inkling2-unloop-nextt-ablation-out   # use a fresh directory for a new run
mkdir -p "$OUT"
nohup "$D/launch.sh" /workspace/q51-vocab-transfer/fixture /workspace/q51-panel "$OUT" 136174 >"$OUT/run.log" 2>&1 </dev/null &
```

The optional last argument is the **existing scale-study PID** (omit on an idle allocation). The launcher waits without starting training threads, refuses duplicate runs, then runs the data/model checks and starts at most 4 single-threaded workers within the 4000 cpu_millis sandbox allocation. The synthetic-only check on an idle CPU is `python -IB "$D/reproduce.py" --verify-only`. Inspect `run.log` for `VERIFY_OK`, `PANEL_OK`, both `BATCH_OK` lines, `EVAL_OK`, `MARGINAL_OK`, per-arm steps and `SEED_DONE`; `0.json` and `1.json` are atomically published only at seed completion. Do not restart the prior experiment or submit a GPU job.
