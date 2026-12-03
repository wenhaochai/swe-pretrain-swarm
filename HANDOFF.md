Hypothesis #3dfe6fa: token byte length supplies a useful shared direction in Inkling input embeddings; the update can fold into input weights at save.
Last submitted: sr-52 job 0 is the 24L unlooped control, archive b309a962…43913, last queued; expecting a roughly one-hour measurement, no score yet.
This branch screens 12L CPU at 108 updates, seeds 42/137: true byte lengths vs same-size shuffled labels vs plain, same tokenization and batch draws.
Resume: run python -I -B sr-52/inkling2-length-input/screen_length.py --seed SEED; primary endpoint raw argument BPB on 24 reserved train repositories.
Result: real length beats plain both seeds, shuffled only seed 42; no promotion. Fold max diff 0. The next GPU arm is still macro-only (#a551608).
