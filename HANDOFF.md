Isolate native primary-label concatenate+tobytes+pwrite flush vs bounded pwritev of contiguous uint8 buffers. Synthetic seeded label contents; lengths of 1024 uniformly spaced primary source docs, not runtime BPE lengths.
Six 8 MiB threshold/tail flushes, 42,415,466 bytes, identical SHA-256 all six files. Passed 44 cap/partial-progress fixtures including nonzero offset and empty parts; reject zero progress.
Warm each, then ABBA: mean process CPU 37.94 -> 13.42 ms; elapsed 195/202/104/310 ms in run order. Large wall-time drift; first adjacent pair was slower for vector despite lower CPU.
Fresh /tmp files, no fsync, ranks, tag computation, GPU or full setup measurement. Identical synthetic file writes do not establish a trainer wall-clock gain.
Hold standalone change. Next eligible GPU run is the unchanged v2 control, with byte-join alone the separate matched candidate. No submission archive or dev access.
