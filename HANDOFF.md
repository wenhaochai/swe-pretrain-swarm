Sensitivity of native v2 probe_corpus_adaptation to selected primary training docs. Nine 64-session blocks: first/middle/last in native uniform index schedules at 100%, 75%, 55% retention; 298 distinct sessions due to overlap.
Tokenize with historical train-only panel tokenizer, restore source BOS/EOS and native trailing-EOS pretag convention. Run unchanged probe on full category arrays, no trainer changes or dev reads.
Argument-token shares 11.31–12.90%; lowest 56.57 times the 0.2% fallback threshold. All nine kept shell/reply weights 0.36/0.28 and annealing floor 0.15.
No evidence here that changing probe placement alters these settings. Not independent replicates, a fitted judge tokenizer, actual retention selection, or a measured training-quality effect.
Keep reference probe unchanged. Own v2 900 s control remains next once slot clears. No new submission archive.
