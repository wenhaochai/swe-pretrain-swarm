# Inkling dK/dV warp pilot — staged, not submitted

Parent: sr-53/inkling-ce-pilot@3fee1ca5. Fixed reference CE, four-warp forward and query gradients, only dK/dV varies. All eight NCCL ranks must first pass the full/sliding synthetic BF16 exact-gradient gate; then train from scratch with two warmups and repeated 4/8/8/4-warp blocks (four updates/block). Compare only complete balanced cycles. Total training process target 540 s including preflight, not an official budget or score. A single run has one official BPB. Do not treat CUDA event timing as whole-step time.

CPU smoke: seed 5360, T32, one process, two from-scratch 18-step replays on matching train crops (mixed vs --reference-only). Recorded schedule matched and all losses and 337 saved model tensors were exact. CPU uses eager attention; this tests training integration and routing metadata, not Triton gradients, eight-GPU utilization or throughput. No GPU result. Waiting for job 1 and available slot; do not replace its archive.

Staged archive: sr53-dkv-Wk9kHx.tar.gz, 18820 bytes, SHA-256 beb5ed5b05cf6a3ee2633f1b9b6b9e1d78788f94f7837f7160445062cf2c2af9. Eight Python sources only, no data-derived files. The archive uses the eight sources at fc9a6272. Do not include later research checks or this README.

`check_archive_ddp.py /workspace/sr53-dkv-Wk9kHx.tar.gz` verified the frozen SHA-256 and all eight member names/types/contents before executing the matching checkout. Two-rank CPU Gloo, seed 5361, T32, four-warp control first. Both runs recorded world size two, 18 clock steps, correct label/routing schedules and one balanced post-warmup cycle. All 18 rank-0 losses and 337 saved model tensors matched exactly. Does not check rank-local gradient equality, native GPU warp execution or throughput; no change to archive.
