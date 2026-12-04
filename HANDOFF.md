Hypothesis #8d35d18: off-GIL subprocess ExtraWindowStream (pad_mode=stock_eos, 16/16 literal parity) eliminates the 450ms->569ms extra-phase GIL stall vs nanotb/510 (1224 steps, 0.22425338).
Last completed job 4 (#8760394 sibling-strata): ok=true, dev_bpb_tool_args=0.23266939 (1080 steps, wall_so_far=212.8s + extra GIL 569ms/step hurt step count vs 1224-step control).
Submitting job 5: /workspace/sr52-data-v2-extra-subproc.tar.gz sha256 210f8669d80b5c63b78b2d5796f79cd72b8fd3fcfe3b3579d9e5c817b63b0419 (single-file diff: extra_stream.py, preflight PASS).
Expected: +100..+185 steps (~1325..1410 steps in ~850s) and ~0.211..0.217 dev_bpb_tool_args vs nanotb/510 (0.22425338).
Next: reconcile job 4 on #8760394; complete 12-way paired 2-seed #393a7cc recovery-turn probe and stage sr-52/data-v2-recovery-weight tarball before job 5 finishes.
