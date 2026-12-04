# HANDOFF — sr-48/data-v2-exp02-15m

- **Hypothesis**: Combining `#1` per-step Data Track v2 supervision (`nanotb/605` `0.18979` + `nanotb/575` `0.18987`: `dual_cw=False`, no `c7->c6`, `most_common(4)`, `eos`-stripped calibration) with `nanotb/602`'s `1,751+`-step `AsyncCorpusPrep` throughput engine (`+30-40` steps over `nanotb/605`) plus compile-away `_idcore_surface_rows` (`-7.73` to `-20.76 mbpb` unseen-repo CRN gain; `11/11` non-data `.py` files SHA-256 identical to `/opt/start/data_ref`) pushes 15m Dev AgenticBPB below `0.1885` (`< 0.18979` `#1`).
- **15m Tarball**: `/tmp/sr48_data_v2_exp02_15m.tar.gz` (`137877` bytes, `sha256=eb96ca937be141449bc3cd37ca9bf918b01f8c2cc964e73bb6963e48440d9e82`, `seconds=900`)
- **60m Twin Tarball**: `/tmp/sr48_data_v2_exp02_60m.tar.gz` (`137880` bytes, `sha256=fcc12956c087f883ffc711b3932824022cec44bf6cf412391d0aa32694a72454`, `seconds=3600`)
- **Active GPU Queue**:
  - Currently running: Job 9 (`sr-48/v2-130m-lex-idcore` `seed 0`, `sha256=a0ec0c8ea5a39b314d1e7fb7c0e609acd51adfb636e1194c82dc3e13e4db681d`).
  - Next immediate submission on Job 9 completion: `/tmp/sr48_v2_130m_lex_idcore_s1.tar.gz` (`seed 1`, `sha256=e9affbae146a650a37be68a632f76d35a76915129d8970aa2bfbdd0e5092d571`), followed immediately by `/tmp/sr48_data_v2_exp02_15m.tar.gz`.
- **Expected Result**: `~1,755-1,765` steps in `~895s <= 900s`, all 4 scorer checks `True`, `dev_bpb_tool_args < 0.1890` (if `< 0.1895`, promote `/tmp/sr48_data_v2_exp02_60m.tar.gz` to 1h confirm).
