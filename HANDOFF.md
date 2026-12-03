Hypothesis: retaining post-attention subgraphs on 6 or 3 core layers reduces replay on one-pass Inkling at 32K×16 under a 62 GiB per-rank limit.
Postfit176 accepted as job 1; last observed queued at 08:26:06 UTC. Monitor /.pumpkin/bin/sandboxctl status 1.
Expected evidence: 6/3/0 retained layers; report ratios only on complete groups with retention. Auxiliary heads are on in the timed blocks, unlike parent S3.
Stagefit job 0 completed: 0.5018001122 tool-arg BPB / 498.53 s; both smaller shapes admitted.
On completion record actual depth, allocator peak, complete-group timings and judge fields in attempt.json and #66c8b21. Do not resubmit.
