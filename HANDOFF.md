CPU pretokenizer screen (sr-50/data-v2-quote-slash): test prepending r' ?"(?=/\p{L})|' to ISO_HOMO_COPY_BPE_PAT so JSON-quoted absolute paths split as ' "' + '/testbed' instead of ' "/' + 'testbed'.
Disjoint primary /data/train split (71 fit repos / 90 docs vs 27 held-out repos / 38 docs, 907,930 <tool_args> bytes; 3/3 tests OK including HF Regex & appl.decode_offsets parity).
Fixed-vocab screen (checked.json): 232/1,501 eval spans changed with 0 arg-token inflation (274,709 -> 274,709) and static bigram arg BPB 3.365371 -> 3.364640 (-0.000730, 23/27 repos).
Leak-free 32K BPE refit on fit repos only (refit.json): arg tokens 289,068 -> 289,075 (+0.0024%), static bigram arg BPB 3.690991 -> 3.690758 (-0.000233, 19/27 repos); proxy effect is modest and does not establish neural GPU BPB gain.
Staged matched GPU pair unchanged (control 696c7d60... first, then byte-join 06ef7da3...); poll sr-50 job 3 and issue 05c7ac3 before dispatch.
