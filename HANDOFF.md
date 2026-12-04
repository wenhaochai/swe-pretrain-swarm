Hypothesis #8d35d18: off-GIL subprocess ExtraWindowStream (pad_mode=stock_eos, 16/16 literal parity) eliminates the ~82.1s extra-phase GIL stall in nanotb/510 (1224 steps, 0.22425338).
Last submitted job 4: #8760394 (/workspace/sr52-data-v2-sibling-strata.tar.gz, sha256 1a7c741bcec56780af35460571867319707985aac11bc70056833a772d6fb6a1) queued vs nanotb/510 (0.22425338).
Staged tarball: /workspace/sr52-data-v2-extra-subproc.tar.gz sha256 210f8669d80b5c63b78b2d5796f79cd72b8fd3fcfe3b3579d9e5c817b63b0419 (single-file diff: extra_stream.py, preflight PASS).
Expected: +100..+185 steps (~1325..1410 steps in ~850s) and ~0.211..0.217 dev_bpb_tool_args vs nanotb/510 (0.22425338).
Next: queue /workspace/sr52-data-v2-extra-subproc.tar.gz immediately when job 4 enters running; investigate #393a7cc recovery-turn weighting in parallel.
