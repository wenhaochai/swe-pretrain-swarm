branch: sr-41/dataref-v2-datav11 (Group B Data Track on fixed data_ref_v2 12Lx1024D single-pass Inkling 2 Mini)
invariant: all 11/13 trunk/optimizer/kernel .py files 100% SHA-256 identical to /opt/start/data_ref/; only train.py + extra_stream.py modified
recipe: Data-v10 (nanotb/598=0.193669) + AsyncTokenizerFitter set-JSON fix (+29.4s) + holdout_docs=48 (<=45% rc==1 cap) + res1-first eos-strip val + tight reserves (~1,785st/15m)
anchors: job #8 ctrl15=0.21502904; job #10 Data-v9=0.205450; job #11 Data-v10=0.19366923 (#4 overall 15m!); 1h #463=0.140130, #580=0.135668
status: Data-v11 15m + 60m + 6h built & preflight verified; queued behind job #12 (v2_130m_k4a_s0)
