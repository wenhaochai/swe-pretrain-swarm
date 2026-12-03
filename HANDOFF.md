CPU feeder check: published bytejoin vs bytejoin+span slices (test-only), two native producer workers, first 64 32K windows, proxies 2/5 separately, ABBA fresh processes. Includes read/filter/tokenize/tag/pack and nonblocking drain.
Adding spans did not lower mean feeder CPU: rank 2 2.2012→2.2263 s (+1.14%); rank 5 2.0822→2.1659 s (+4.02%). Two repetitions/arm; not evidence of a general regression.
Elapsed changes mixed (−1.42%/+3.52%) with large drift across the four trials. The prior 21.86% isolated incremental tagger saving did not establish whole-feeder savings here.
Adjacent opposite arms shared 63–64/64 exact windows ignoring order but only 20–37/64 at the same position. No matched training demand, DDP contention, measured train throughput or quality evidence.
Hold combined GPU arm; bytejoin-only candidate remains distinct. Run own v2 control first once the slot clears. Raw hashes stay outside repo; checked.json contains timing, overlap and eligible-category summaries.
