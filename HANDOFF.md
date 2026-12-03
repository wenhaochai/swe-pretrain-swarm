Question: can the /381 native packed loss batch alone distinguish a true argument onset from a continuation at the first supervised target after warmup?
No in general: four synthetic role pairs have identical IDs, packed categories, target eligibility and dense next-target arrays yet opposite source-category onset labels.
Using reference train.py (SHA 7272462c…): assemble_and_tag_bin_fast leaves warmup categories zero; build_dense_targets rolls the target category/validity. All four negative controls retain the difference with no warmup.
Replay: python3 -I tests/sr-50/data-onset-packing-audit/check.py. Synthetic role arrays, no train/dev data, literal-span prevalence, score, GPU, or production code change.
For any onset experiment derive the predicate on the full source session, then slice and shift it with targets. A synth/copy transition alone does not constitute a new argument.
