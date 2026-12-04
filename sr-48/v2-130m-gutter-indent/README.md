# `sr-48/v2-130m-gutter-indent`: Indented `cat -n` Gutter Escape Conjugate + 2-Gram Copy-Source Fusion (`[V2][130m]`)

Single-factor `[V2][130m]` candidate built on `/opt/start/mainline/v1_130m` (`FRAC = 0.1`, `175,656` sessions, `12,034` steps / `6,309,281,792` tokens on `seed 0`, `11,987` steps / `6,284,640,256` tokens on `seed 1`; `12/14` files SHA-256 identical to `/opt/start/mainline/v1_130m`, only `data_prep.py` and `train.py` modified; `lexical.py` untouched so this candidate is 100% orthogonal to `sr-48/v2-130m-lex-idcore`).

## What Two Coupled Escape-Transducer Bugs It Fixes (`CANDIDATES.md` Section 1 `T1/T2` CopyTikTok Escape Transducer + Copy-Source Tagger)

1. **`74.2%` (`44,250 / 59,615`) False `b"\\n"` Conjugate Supervision & Missed Copy-Source Tagging on Indented `cat -n` Lines:**
   - In JSON `<tool_args>`, `ISO_HOMO_COPY_BPE_PAT` (`\\\\[nrt]| ?[ ]+| ?\\t+`) merges `\\n` + spaces/tabs into a **single** BPE token (e.g. `b"\\n        "`, `id=609`), whereas `cat -n` gutters (`[\r\n]+ *\p{N}{1,6}\t`) stop at `\t`, splitting indented `<tool_response>` lines into **two** tokens `[id(b"\n    43\t"), id(b"        ")]`.
   - Across `200` `/data/train` sessions (`59,615` `cat -n` gutter occurrences), **`74.2%` (`44,250 / 59,615`)** are immediately followed by leading indentation whitespace (`99.25%` single-token in vocab, `100%` mapped via `tok.encode_ordinary(rfc8259_escape_bytes(b"\n" + ws))[0]`).
   - In stock `v1_130m`, 1-token `phi_lut_gpu` supervises all `44,250` indented `cat -n` line breaks via `HomoConj-CE` (`beta_conj=0.10`) toward **0-indent `b"\\n"`** right after `def foo():` / `if cond:` instead of `b"\\n        "`, while `ToolArgsTokenTagger` fails to match indented copied lines across the `[gutter, ws]` boundary (`+866` newly matched `c6 -> c7` `args_copy` tokens and `+13,502` `+1.52%` newly promoted `c0/3 -> c8` `copy_src` tokens across 200 sessions).
2. **`23` Non-Newline TSV False-Gutter Tokens (`b"0\t"..b"32\t"`):**
   - Stock `M._RE_GUTTER_BYTES = rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$"` makes the leading newline optional, falsely assigning `canon_lut = id(b"\n")` and `phi_train = id(b"\\n")` to `23` mid-line TSV number+tab tokens (`b"0\t"..b"32\t"`). Requiring leading `[\r\n]+` (`_RE_NL_GUTTER_BYTES = rb"^[\r\n]+ *[0-9]{1,6}\t$"`) restores exact `rfc8259_escape_bytes(raw)` (`b"0\\t"`, etc.).

## Exact Parity & Preflight
- Zero vocabulary, BPE merge, token-ID, window-count, step-count, or inference (`model.py`) changes (`100%` training-side supervision + category-stream hygiene; `0` inference parameters or FLOPs).
- Passed `preflight.py` + `nanotb.score.run` (`roundtrip_check=True`, `offsets_check=True`, `causal_check=True`, `stateless_check=True`, `grad_modes=0.0`) on both `sub_s0` and `sub_s1`.
