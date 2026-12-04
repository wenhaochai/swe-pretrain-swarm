branch: sr-41/dataref-v2-datav10 (Group B Data Track on fixed data_ref_v2 12Lx1024D single-pass Inkling 2 Mini)
invariant: all 11/13 trunk/optimizer/kernel .py files 100% SHA-256 identical to /opt/start/data_ref/; only train.py + extra_stream.py modified
recipe: stock IsoHomo BPE/aux/extra + async_tok_fit + cw=2730 arg_pos_win + crop_bos=0 (bos_id=None) + span_ref win_local_cats + 64-tok eval/train pad + PieceTau6
anchors: job #8 ctrl15=0.21502904 (1336st); peer 15m #545=0.202910; 1h #463=0.140130 vs #557/#567 (aggressive aux/BPE regressed); #209904c crop_bos=0 fix
status: Data-v10 15m + 60m tarballs built & 6/6 preflight verified; swapping queued job #10 -> Data-v10 15m screen on 8xH100
