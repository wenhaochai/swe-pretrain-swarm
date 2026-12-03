Hypothesis #1a461cb: shorter one-window crop warmup ports without changing any other v2 data path.
Last official: v1 job 2 queued, no result; v2 stock remains first eligible official call.
Change only warmup in one-win crop packing, not multi-window overlap or extra-stream selection.
Gate: full-length parity against stock-plus-mask oracle, then distributed trainer/scorer smoke.
Next: publish both checks; no official improvement claimed from T96 quality or smoke.
