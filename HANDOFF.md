Question: how often is a native /381 category-7 target also an exact, nonoverlapping repeat in the last 64 token positions of its own packed segment?
T=16,384: 77,964 / 286,667 (27.20%); 187,061 further back but visible, 13,536 not wholly in the crop, 8,106 with no raw nonoverlap match earlier in the session.
T=32,768: 133,156 / 501,814 (26.53%); corresponding other counts 346,386 / 7,672 / 14,600. Native copy uses canonical IDs and permits overlap; it does not mean a nearby literal repeat.
Uniform train-only 96-session panel, two native rotations, unchanged 32K panel tokenizer. Target counts are exposures, not unique text or official sampler shares; no models or quality estimates.
Replay tests/sr-50/data-copy-distance-audit/audit.py with the pinned panel tokenizer path. No production edits, archive, dev access or judge call in this audit.
