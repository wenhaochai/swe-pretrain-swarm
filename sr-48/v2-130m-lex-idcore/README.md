# `sr-48/v2-130m-lex-idcore`: Main Line v2 (`130M`, `FRAC = 0.1`) Single-Factor Ablation — Delimiter-Stripped Identifier `DualSurface` (`lexical.py` `idcore_full`)

- **Forum Claim Issue:** `#265e367` (`[V2][130m] Delimiter-Stripped Identifier DualSurface (lexical.py idcore_full)`, mapped to `CANDIDATES.md` Section 1 Tokenizer/Lexical & `K3` `DualSurface` family per `#d915651`).
- **Reference Baseline:** `/opt/start/mainline/v1_130m` (`FRAC = 0.1`, `gd_joint_opt` kernels, `seed 0`: `12,034` steps / `6,309,281,792` tokens; `seed 1`: `11,987` steps / `6,284,640,256` tokens; official host baseline `#d915651`: `seed 0 = 0.152156`, `seed 1 = 0.152253`, **mean = `0.152205`**, accepted iff 2-seed mean `< 0.151205`).

## Single-Factor Change vs `/opt/start/mainline/v1_130m`
- **`sub_s0/` (`seed = 0`):** Only `lexical.py` changes (`+13 / -1` lines in `surface_rows`); all other 14 files (`train.py`, `model.py`, `data_prep.py`, `optim_zero1.py`, `cuda_kernels.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `source_bytes.py`, `budget.json`, `README.md`) are **100% SHA-256 byte-identical** to `/opt/start/mainline/v1_130m`.
- **`sub_s1/` (`seed = 1`):** Identical to `sub_s0/` plus `args.seed = 1` immediately after `args = parse()` in `train.py` per `/opt/start/mainline/README.md` §2.3.

## Mechanism & Exact Vocabulary Audit on `v1_130m` (`V = 32,768`, `seed = 0`)
- `ISO_HOMO_COPY_BPE_PAT` attaches leading/trailing ASCII delimiter bytes onto identifier subwords (e.g. `.py`, `.go`, `/test`, `(self`, `<tool`, `.get`, `/python`, `=None`). Stock `lexical.py:surface_rows` checks `_ALNUM_RE.fullmatch(norm)` (`norm = c.strip(b" ").lower()`), failing whenever any delimiter byte is attached.
- Stripping `_TRIM_PUNCT = b".,/:;!?()[]{}<>='\"+-*&|^~@$#`\r\n\t\\"` (excluding ASCII space `b" "` so `cat -n` gutter line numbers `\n   10\t` never collide with integer literals) when assigning the shared `[D/2 : D]` `(stem, digit_masked_prefix3, digit_masked_suffix3)` owners rescues **`6,088 / 32,768` subwords (`18.58%` of `v1_130m` vocab, `0` pure-numeric or gutter collisions)** while keeping `[0 : D/2]` 100% token-private, preserving exact token stream, step count, `ms/step`, memory, and bit-exact (`diff = 0.0`) checkpoint folding via `fold_surface_rows_`.
