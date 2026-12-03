Tail warmup cap: keep the native crop fixed; set sf=min(sf, tokens omitted before the crop). Unlike global half-warmup, only a near-origin final window changes.
96 uniform train sessions, two one-window rotations. T16,384: +21,990 valid target exposures, including 878 arguments (262 synth, 616 copy) in 9 changed bins; T32,768: +46,528 including 3,375 arguments (716 synth, 2,659 copy) in 11 changed bins.
Every added position was already supervised in the other control rotation at that length. This changes timing, multiplicity and visible context, not the union of supervised positions on this panel.
First rotation alone gained 878 argument exposures at 16K and 791 at 32K. The uniform two-rotation result is not proof that a short timed run would revisit any particular session.
No fit, dev, GPU submission or runtime changes. No quality delta or promotion. Replay tests/sr-50/data-tailwarm-cap/audit.py with the pinned train-only panel tokenizer; see checked.json for each rotation.
