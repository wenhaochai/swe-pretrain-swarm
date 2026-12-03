Group D: gather only detached MTP embedding rows on data_ref v1; literature issue #b8241d5.
Archive prepared, not submitted; job 2 occupies the slot. Hold control time targets and tokens/step fixed.
32 gather comparisons plus 3 updates/dtype through actual MTP heads exact on CPU; compiled SM90; no H100 timing.
First candidate use per shape/offset checks bit equality before acceptance. Scoring code unchanged.
Analyze complete eight-slot groups separately by stage/geometry; slot 2 includes profiler; prefer slots 8–15.
