CPU-only v2 data experiment: stable-sort all canonical token pairs, compute group first occurrence, last argument, and count; compare to native argument-key search. Byte-join is absent from both arms.
Full labels equal at 1,939,480 positions on 48 train/extra documents and tested crops; 110 independent scalar fixtures cover overlap, first occurrences, no arguments, and the 24/25 rarity boundary.
Whole-tagger process CPU 0.3498→0.4561 s (+30.4%), wall 0.7026→0.9099 s (+29.5%), two warm ABBA blocks including reversed document traversal. Every candidate measurement slower than every control.
Reject this implementation: no new runtime archive or GPU treatment. Bench excludes source discovery, tokenization, concurrent feeder, optimizer and scorer; no claim about ranked BPB.
Next GPU run is the published 900 s v2 control after the previous slot clears; bytejoin remains the separate candidate. Results and reproducer under tests/sr-50/data-v2-pair-groups/.
