# Six-layer Block AttnRes groups in the narrow one-pass Inkling

Local ablation, **not an official submission**. Builds on `sr-45/ink12-narrow-residual-60m@fda852cf` and the block-6 finding on `#ec60bf0` (sr-10). Run the parent trainer with `--attn_res_block 6` and this directory's model; default CLI grouping remains 3. One pass, 12 physical layers, full attention at 5/11, unchanged checkpoint range 3:9. The one-pass model need not align that range to residual groups, since no message replay occurs. Alignment is still required for multi-pass construction and multi-pass forward overrides. Boundaries change from layer indices 0/3/6/9 to 0/6. All 337 initial state tensors matched bitwise at seeds 7 and 19; a synthetic forward distinguished the models and an invalid multi-pass override was rejected.

Equal updates, D112/I336, native MTP, 48 steps / 24,576 tokens per fit, context 256, batch 2. Within each seed the fitted tokenizer, model settings except grouping, data summaries and logged LR samples matched. The evaluator was the parent's `checks/eval_head_width_panel.py --fresh-middle`. Both controls and the panel digest reproduced exactly (32 excluded training repos / 16,736 argument bytes).

| Seed | Block 3 | Block 6 | Block 6 minus 3 (paired repo-bootstrap 95%) | Repos favoring 6 |
|---|---:|---:|---:|---:|
| 7 | 3.21111 | 3.17509 | −0.03602 [−0.05793, −0.01675] | 27/32 |
| 19 | 3.27865 | 3.24205 | −0.03660 [−0.06418, −0.00551] | 29/32 |

This supports six-layer grouping on this short-context panel; intervals resample repositories within each fit, not seeds. It does not isolate macro alignment from reducing the number of stored residuals, establish H100 speed, or predict official dev BPB. Verify transfer to a disjoint panel before promoting. Keep the original D896 width payload untouched for its controlled comparison.
