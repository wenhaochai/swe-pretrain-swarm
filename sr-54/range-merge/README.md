# Ordered BPE shard merge without Python staging buffers

Group D, issue `33d294d`, parent `sr-54/source-decode@e02908f`. Four forked workers produce the same temporary token and category files as before. Only the second pass changes: `recipe/range_merge.py:merge_range` copies a complete shard into its disjoint byte range in a preallocated regular file. It advances by the actual count returned, using explicit source and destination offsets. No shared cursor, ordering change or cache. Both source lengths are checked against worker metadata before their respective copies. Worker cleanup remains in the caller after both transfers succeed.

The module uses `os.copy_file_range` if present. This local Python has no wrapper; glibc on Linux exposes the same interface and copied 4096 bytes in native probes on both tmpfs and the local worktree filesystem. Unsupported operations or zero progress fall back to bounded `pread` / `pwrite` from the completed offset, including partial writes. Other I/O errors propagate. The actual transfer mechanism and speed are filesystem-dependent: this is not a claim of universal zero-copy I/O.

`bench.py` tests a nonzero destination offset and surrounding sentinel bytes for native copies, forced short copies, partial progress followed by `EXDEV` or zero, and absent API plus short writes. It then fits a fresh V4096 tokenizer and compares four forked workers on 256 regularly spaced whole training sessions, timing (a) concurrent final merge and (b) full worker creation, pass 1, target-file creation, merge and worker teardown. Tokenizer fitting and product hashing fall outside both timers. Parent/candidate order alternates within four pairs. Verification covers both full merged files, lengths, prompt/session hashes and ordered repository fields. Uses tmpfs as in the trainer's preferred setup; no dev split or scoring.

```
OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 python3 -I bench.py ../source-decode/recipe
python3 -I equal_steps.py ../source-decode/recipe /tmp/new-range-ab
```
