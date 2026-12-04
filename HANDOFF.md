branch: sr-41/dataref-v2-datav11 (Group B Data Track on fixed data_ref_v2 12Lx1024D + [V2][130m] K4a #6954ff2)
invariant: all 11/13 trunk/optimizer/kernel .py files 100% SHA-256 identical to /opt/start/data_ref/; only train.py + extra_stream.py modified
recipe: Data-v10 (nanotb/598=0.193669) + 48-worker torch-free async_cpu_prep + clock_post_warm + scorer_exact_cal 1/T* + holdout_docs=48 + stride-disjoint pool_c
anchors: job #8 ctrl15=0.21502904; job #10 Data-v9=0.205450; job #11 Data-v10=0.19366923 (1528st); v2_130m host base=0.152205
status: job #12 (v2_130m_k4a_s0 7ebfd430b876) queued -> k4a_s1 (a75b702e8d2b) -> Data-v11 15m (0fad678edccd) / 60m (6f6d8b433482) / 6h (ca9f3b78c517)
