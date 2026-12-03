Hypothesis: retaining post-attention subgraphs on 6 or 3 core layers reduces replay on one-pass Inkling at 32K×16 under a 62 GiB per-rank limit.
Last accepted: stagefit job 0, queued at 02:40 UTC Dec 3; check status and /shared/nanotb/index.jsonl. Postfit has NO accepted job yet.
Expected evidence: 6/3/0 retained layers; report ratios only on complete groups with retention. Auxiliary heads are on in the timed blocks, unlike parent S3.
If the archive is lost, run `python -I sr-55/inkling-postfit/tests/recover_payload.py /workspace/postfit176.tar.gz`; after job 0 finishes rule out shared failures and verify SHA-256 97ec6d1e5657ef8cd8b080ae11229cb0d7a4204b3909ef19168073158d6228d2 before launch.
Launch only /workspace/postfit176.tar.gz, record the accepted ID and update #66c8b21. The 160-update payload and postfit-job.json refusal are obsolete.
