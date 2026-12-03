CPU follow-up to sr-50/data-v2-tag-bytejoin@eb55c40c34: warm serial read/filter/encode/full-tag panel using exact control and treatment trainers in isolated processes, ABBA. No new GPU candidate.
All four runs read 86 assigned records, accepted 48 train/extra sessions and returned the native category digest d48d952a01c1 over 1,939,480 positions. Same historical train-only tokenizer, ranks 1/6, four sources.
Process CPU 1.4196 → 1.3466 s per panel (−5.14%). Both candidate observations below both controls. Standalone tagger's −23.3% does not translate to the whole serial path.
Wall 2.7075/2.1875/1.3787/1.6816 s in ABBA order (means 2.1946 → 1.7831 s); substantial drift and overlap, so do not use the −18.75% mean as a trainer speed estimate.
No packer, queue, GPU or judge in this replay. Own v2 900 s control still first, then assess bytejoin against it on valid measured total, steps, data mix and ranked dev_bpb_tool_args.
