# `sr-48/data-v2-exp01-15m` — Data Track v2 15-Minute Screen

## Hypothesis
Under the frozen `/opt/start/data_ref` v2 trunk (`12L × D=1024`, `I=3072`, `H=16`, `KV=4`, `hd=64`, `228.2M` params; all 10 trunk/kernel/optimizer/eval files 100% SHA-256 identical to `/opt/start/data_ref` v2 and all WSD/LR/anneal schedules untouched), we can lower 15-minute `dev_bpb_tool_args` (`900 s` budget) via five synergistic data + vocabulary-surface improvements:

1. **Delimiter-Stripped Identifier `DualSurface` (`lexical.py` `idcore_full`):**
   - `ISO_HOMO_COPY_BPE_PAT` attaches 1 leading delimiter byte onto identifier subwords (e.g. `.py`, `(self`, `/test`, `=None`), leaving `6,436` subwords (`19.6%` of `V=32,768`, `7.58%` of `args_copy`, `4.76%` of `args_synth`) orphaned as singleton surface owners in stock `lexical.py`.
   - Stripping ASCII delimiter bytes when computing the shared `[D/2:D]` `(stem, prefix3, suffix3)` owner rows binds punctuation-prefixed identifier subwords to their canonical alphanumeric identifier owners while keeping `[0:D/2]` 100% token-private and folding bit-exactly (`diff = 0.0`, `0` inference cost) at checkpoint save.
   - **3-seed CRN unseen-repo `/data/train` verification (`0` `/data/dev` reads):** `stock = 0.89816` (`[0.88818, 0.88794, 0.91836]`) -> `idcore_full = 0.89043` (`[0.88226, 0.87112, 0.91792]`), **`delta = -0.00773`, `3/3` seeds won**.
   - Also caught and rejected mid-window category retagging (`+0.094` BPB regression, `0/2` seeds) and verified `M.bos_id = None` (`nanotb/bpb.py` never prepends BOS on shifted `lo > 0` windows).

2. **Off-GIL `/dev/shm` `mmap` SPSC `ExtraWindowStream` (`extra_stream.py`):**
   - Moves `/data/train/extra/` gzip + JSON + `tiktoken` + regex/transducer tagging out of the training process into isolated `spawn` worker subprocesses (`subprocess.Popen(..., pass_fds=...)` + `PR_SET_PDEATHSIG`) writing into an unlinked `/dev/shm` `mmap` SPSC ring buffer (`0` training-process GIL contention).
   - Uses `K=8` Best-Fit packing, `<tool_args>`-positive `>T` window filtering (`sf_warm = min(2730, T // 12)`), and rank-synchronized `should_use_extra(seq)`.

3. **Non-Skipping `StageLoader` Primary Cursor + `<tool_args>`-Positive `>T` Window Pool (`train.py`):**
   - Advances `self._rank_perm` only when a primary `/data/train` bin is consumed (never skipping displaced primary bins during `/data/train/extra` mixing).
   - Filters `>T` rotating/jittered candidate windows via lazy `_ArgsSpanIndex` (`cats_mmap` categories `6, 7`) with `--ctx_warmup=2730` (`T // 12` cap) so `<tool_args>`-dense continuations are never discarded while fallback preserves synthetic/no-tool sessions.

4. **Triton-Tile-Aligned `_PAD_STRIDE = 64` `<eos>` Tail Padding (`train.py`, `extra_stream.py`):**
   - Replaces `2,048`-token padding segments with `64`-token `<eos>`-isolated segments, eliminating wasted quadratic causal attention area on tail padding.

5. **Parallel Corpus Prep & Stage/Holdout Overhead Trim (`train.py`):**
   - Overlaps single-open `1 MiB` `pyarrow` `AsyncMetadataScanner` AND zero-recipe-diff `AsyncTokFitter` (`ES.auto_discover_subsets` + `fit_copy_tokenizer`, verified 100% SHA-256 bit-identical `custom_tok.json`, saving `~28.5 s` = `~+65` extra 32K steps) behind `_run_early_gpu_preflight`, parallelizes `retokenize_corpus_parallel` (`RAYON_NUM_THREADS`, chunked `ThreadPoolExecutor`) and `pretag_corpus_parallel` (`pyarrow` `_gather_bytes`), collapses duplicate `(32768, 8) == (32768, 8)` stage transition (`0` ring flush), pre-targets `ExtraWindowStream` at `32768`, and trims post-training Pareto SWA/EMA evaluation (`5` candidates, `gap_probe_docs=32`, `holdout_docs=80`, `post_reserve_s=38.0`, `score_reserve_s=60.0`) to convert setup/eval wall time directly into productive `32K` steps inside `900 s`.
