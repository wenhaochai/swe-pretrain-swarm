# Widen the content window without extending learned relative-position bias

Local experiment (#7c3fda4). At D112/I336 and T256 compare sliding windows of 32 and 64 with learned bias at lags 0–31 only. All ten sliding layers change; full layers 5 and 11 do not. Unlike sr-70's coupled window/lag tests (#5566437, #8f7397b), there are no additional relative-lag weights. The native loader costs packed bins using the model windows; the local training wrapper explicitly supplies the **control** 32-token windows for that cost calculation so the treatment cannot reorder examples through packing costs. Do not use this override for throughput estimation. A CPU reference attention impulse at lag 40 was masked at 32 but visible at 64; neither crossed the document boundary.

`bash probe.sh SEED FIT_DIR CONTROL NEW_OUTPUT PRIOR_PANEL_DIR` trains from scratch and verifies model config, full-layer layout, parameter count, data summary, tokenizer, schedule samples and raw-final export before scoring excluded training repositories. Both arms used native objective weights, 96 updates and 49,152 tokens. Raw control BPB reproduced exactly on both panels.

| Seed 7 panel | Window 32 | Window 64 | 64 − 32 BPB [paired repo-bootstrap 95%] | Repos favoring 64 |
|---|---:|---:|---:|---:|
| Original (16,736 argument bytes) | 2.96099 | 3.00403 | +0.04304 [+0.02661,+0.05898] | 6/32 |
| Disjoint (13,584 bytes) | 3.06600 | 3.09552 | +0.02951 [+0.01108,+0.05329] | 8/32 |

The additional unbiased lags hurt pooled argument BPB on both panels in this fit. No conclusion about 32K inference, H100 cost, or other seeds. Replicate before considering a change; leave both timed payloads untouched.

**Seed 19 replication.** Same D112 block 3, 96 updates / 49,152 tokens, fixed lag reach and bin costs. Both frozen native BPBs and panel digests reproduced exactly.

| Panel | Window 32 | Window 64 | 64 − 32 BPB [paired repo-bootstrap 95%] | Repos favoring 64 |
|---|---:|---:|---:|---:|
| Original | 3.00356 | 3.00912 | +0.00555 [−0.01706,+0.02553] | 18/32 |
| Disjoint | 3.12100 | 3.11506 | −0.00594 [−0.02387,+0.01203] | 18/32 |

The original-panel penalty shrank and the disjoint-panel direction reversed. Neither seed-19 interval excludes zero. No consistent gain from widening the window alone, and the large seed-7 penalty did not replicate. Keep both official payloads unchanged; this is not a timed 32K comparison.
