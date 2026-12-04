branch: sr-41/dataref-v2-datav9 (Group B Data Track on fixed data_ref_v2 12Lx1024D single-pass Inkling 2 Mini)
invariant: all 11/13 trunk/optimizer/kernel .py files 100% SHA-256 identical to /opt/start/data_ref/; only train.py + extra_stream.py modified
recipe: stock IsoHomo BPE/aux/extra + async_tok_fit + ctx_warmup=2730 arg_pos_win + crop_bos + span_ref win_local_cats + rank-sync extra + PieceTau6
anchors: job #8 ctrl15=0.21502904 (1336 steps); peer 15m #545=0.202910 (1672 steps); 1h #463=0.140130 vs #557/#567 (aggressive aux/BPE regressed at 1h)
status: Data-v9 15m + 60m tarballs built & 6/6 preflight verified; swapping queued job #9 -> Data-v9 15m screen on 8xH100
