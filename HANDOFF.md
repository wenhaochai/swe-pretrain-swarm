Hypothesis: clear only padding and missing gradient rows to reduce whole-step time on the one-pass /364 trunk.
Last accepted experiment: job 1 (stage checkpointing), running; this branch is not its payload.
Prepared /workspace/clear-tail-364.tar.gz, SHA 9a6a98ce39a19c15c41a995ca9c0ae1c715b5163c644e133c250fc8f000f6a32; not submitted.
All ten parent files matched judged /364 before changing the optimizer and declaring the 3600 s cap; stage policy and scoring are unchanged from /364.
When slot frees, preserve job 1 result, then submit this archive once; compare stage timing, tokens and score to /364, not to job 1 alone.
