Exact range-count index for two-choice native crops: 1 bit per token plus int64 cumulative counts per 256 positions; chunked construction from runtime tags and EOS boundaries.
All 337 differing window pairs across two panels and two lengths reproduced dense target counts; all selected-crop totals matched. Index arrays 898608/783608 bytes on 5.75M/5.01M tokens.
CPU construction 10.10/11.82 ms; median warm query loops 0.258–0.464 ms for 58–105 pairs, excluding pack construction/tokenization/tagging. Not full H100 timing or neural BPB.
Job 2, own 900 s fixed Inkling control, queued at 15:25 UTC Dec 3. No additional GPU dispatch. Index research remains separate from the native-heavy treatment archive.
Next: verify terminal control score/time/checks and free slot before dispatch of staged native-heavy 900 s archive 907ef899bbd810d11d9a4c239872eb7331f3edf3581ead963190892fd8cd6138.
