# `sr-46/data-v2-punctlex15` — Punctuation-Invariant `DualSurface` (`L4_stem_spunct25` in `lexical.py`)

Paired 15-minute (`<= 900s`) single-file exact-CRN ablation against `sr-46/data-v2-control15` (`Builds-on: sr-46/data-v2-control15@331b73eacf6704007c8f806bcde6b771a2b50527`).

## Single-File Change (`lexical.py::surface_rows`)
- **12/12 other `.py` files** (`train.py`, `model.py`, `optim_zero1.py`, `cuda_kernels.py`, `inkling_*.py`, `extra_stream.py`, `eval_utils.py`, `source_bytes.py`) and `budget.json` are **100% SHA-256 byte-identical** to `sr-46/data-v2-control15` (and all 11 frozen trunk `.py` modules are 100% SHA-256 byte-identical to `/opt/start/data_ref`).
- `surface_rows` runs once on CPU in `~12 ms` without touching RNG, stream ordering, or per-step kernel shapes (`Δsteps = 0`), and folds away bit-exactly (`diff = 0.0`, `0.000s` eval overhead) via `fold_surface_rows_` at checkpoint save time:
  1. **Leading-delimiter identifier stems** (`_LEAD_DELIM_STEM_RE`: `.BufferWriter`, `/workspace`, `-compile`, `(Exception` produced by `[^\r\n\t"\p{L}\p{N}\\]?\p{L}+` with `len(stem) >= 2` and an alphabetic byte) route to `((0, stem), (1, numerical[:3]), (2, numerical[-3:]))`, sharing `[D/2 : D]` (`50%`) with their bare and space-prefixed counterparts while keeping `[0 : D/2]` (`50%`) delimiter-private.
  2. **Non-indentation space-prefixed / case-variant operators** (`b' "' <-> b'"' <-> b'\\"' <-> b' \\"'`, `b' -' <-> b'-'`, `b' &&' <-> b'&&'`, `b'.S' <-> b'.s'`) route to `((0, norm), (1, c), (2, c))`, sharing `[D/2 : 3D/4]` (`25%`) while keeping `[0 : D/2]` and `[3D/4 : D]` (`75%`) token-specific; newline/tab indentation tokens remain completely unmerged.
- **Local Unseen-Repo CRN Verification (`V = 32,768`, `28` unseen `/data/train` repos, `0` `/data/dev` reads, 2 seeds × 40 steps)**:
  - `L0_ctrl`: `args_bpb = 2.53389` (`s1 = 2.53627, s2 = 2.53150`)
  - `L1_stem_all3`: `args_bpb = 2.51966` (`-0.01423`)
  - `L4_stem_spunct25` (**shipped**): `args_bpb = 2.51313` (**`-0.02076`**, `s1 = 2.52616, s2 = 2.50009`), `synth_bpb`: **`-0.01117`**, `rescued_bpb`: **`-0.11114`**, `21/7` unseen repos W/L, `fold_diff = 0.0e+00`.
