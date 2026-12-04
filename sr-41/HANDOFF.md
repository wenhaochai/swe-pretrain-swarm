branch: sr-41/dataref-v2-datav8 (Group B Data Track on fixed data_ref_v2 12Lx1024D single-pass Inkling 2 Mini)
invariant: all 11/13 trunk/optimizer/kernel .py files 100% SHA-256 identical to /opt/start/data_ref/; only train.py + extra_stream.py modified
recipe: IsoHomo-mf16-mtl16 + span_ref win_local_cats (7->6, 8->3/0) + copysafe_ramp + Weyl QMC ArgDense(k=3) + LRInt(0.03/0.01/0.06) + native p36 extra + PieceTau6
anchors: job #8 ctrl15 dev_bpb_tool_args=0.21502904 (steps=1336, 853.6s); peer nanotb/526=0.210449 vs nanotb/523=0.228160 (quote-BPE+zero-aux falsified)
status: Data-v8 15m + 60m tarballs built & 6/6 preflight verified; job #9 (datav8 15m screen) submitting on 8xH100
