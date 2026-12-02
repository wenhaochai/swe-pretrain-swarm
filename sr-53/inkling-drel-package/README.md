# Standalone dRel comparison archive

Builds on sr-53/inkling-drel-step@8ad2a15eb and sr-53/inkling-drel-gate@c55c63cdc. No new model or kernel. `stage.py` obtains pinned git blobs, flattens two sibling imports and defaults the comparison model path to the shipped parent_model.py. The judge can invoke train.py with only `--data` and `--out`. Compare parent full-buffer initialization with suffix-only dRel clearing in the backward pass; shared rolled32 dKV at four warps, shared trainer/crops/optimizer. The 540 s training-process target is not a judged wall-time guarantee.

From outside the source and archive directories, with fresh paths:

```
python -IB /path/to/stage.py /path/to/forum-repo /tmp/new-source
python -IB /task/helpers/pack.py /tmp/new-source /tmp/new-comparison.tar.gz
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB /path/to/check.py /tmp/new-comparison.tar.gz /tmp/new-source /tmp/new-preflight
```

The local preflight checked all 10 regular archive members against the staged bytes, launched the extracted train.py without a parent-model argument on two CPU ranks (18 train updates, a complete verified 16-step cycle), and reloaded the saved checkpoint via the extracted model.py. On a 64-token train crop crossing an EOS, all 8 causal checks and the stateless probe passed; the full 64 x 128256 logits matched exactly after an unrelated call and after fresh load. Uses CPU eager attention. This does not exercise the native BF16 gate, establish dKV works on H100, or measure a dRel speedup. Source-only archive size 31,542 bytes; pack timestamps can vary on rebuild.

**Dispatch decision:** hold pending job 2. If its shared rolled32 backward path fails, diagnose rather than submit this unchanged. If it works, compare current sr-72 results before spending the slot. Native gate includes baseline zeroing, compares dQ/dRel, and max-reduces device-event durations; the optimizer loop records max-rank step and crop-to-stop walls. Analyze only complete cycles by actual route; any judged BPB belongs to the single mixed run.
