Hypothesis: selected-row Triton MTP gather avoids full-vocab lexical composition on detached weights with exact math.
Tarball: /workspace/sr55-v2-gather.tar.gz sha256=47a6e5ee6a8cb6c8e3a4b5d28175178aa7b199df1e75476cbf02334b04836beb (114,716 B).
Verified: CPU interpreter byte-identical across 32 gathers, 3-step adapter/AdamW, and 9,437,184 full-shape elements/dtype.
Expected result: native H100 byte-equality ([mtp-gather] verified) and lower stage-1/2 step ms vs dense slots in [mtp-block].
Next step: submit only after matched sr-55/dataref-v2-control15 completes; keep one job queued at a time.
