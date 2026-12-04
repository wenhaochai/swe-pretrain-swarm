import hashlib
import json
import os
import pathlib
import shutil

REF_DIR = pathlib.Path("/opt/start/data_ref")
SR25_TRAIN = pathlib.Path("/workspace/refs_stack/sr25_exp20_train.py").read_text()
SR25_EXTRA = pathlib.Path("/workspace/refs_stack/sr25_exp20_extra_stream.py").read_text()

FROZEN_11 = [
    "cuda_kernels.py",
    "eval_utils.py",
    "inkling_attn_fused.py",
    "inkling_attnres_v2.py",
    "inkling_ckpt.py",
    "inkling_sconv.py",
    "inkling_static_sconv.py",
    "lexical.py",
    "model.py",
    "optim_zero1.py",
    "source_bytes.py",
]


def patch_train_py(src: str) -> str:
    # 1. Add --tok_mode CLI argument (default: snake_qfix; supports ref_iso for clean single-factor ablation)
    old_cli = '    ap.add_argument("--target_vocab", type=int, default=32768)\n'
    new_cli = (
        '    ap.add_argument("--target_vocab", type=int, default=32768)\n'
        '    ap.add_argument("--tok_mode", type=str, default="snake_qfix",\n'
        '                    help="Pretokenizer mode: snake_qfix (ISO_SNAKE_QFIX_PAT) or ref_iso (ISO_HOMO_COPY_BPE_PAT)")\n'
    )
    assert src.count(old_cli) == 1, "CLI anchor count != 1"
    src = src.replace(old_cli, new_cli, 1)

    # 2. Pass tok_mode through _run_fit_tok_worker -> fit_copy_tokenizer
    old_worker_call = """    ctok = fit_copy_tokenizer(
        src_toks, src_offs, src_dec,
        target_vocab=int(cfg["target_vocab"]),
        fit_docs=int(cfg["fit_docs"]),
        seed=int(cfg["seed"]),
        exclude_src_set=set(),
        slice_toks=int(cfg["slice_toks"]),
        max_mb=float(cfg["max_mb"]),
        tc_frac=float(cfg["tc_frac"]),
        extra_gz_paths=extra_gz,
    )"""
    new_worker_call = """    ctok = fit_copy_tokenizer(
        src_toks, src_offs, src_dec,
        target_vocab=int(cfg["target_vocab"]),
        fit_docs=int(cfg["fit_docs"]),
        seed=int(cfg["seed"]),
        exclude_src_set=set(),
        slice_toks=int(cfg["slice_toks"]),
        max_mb=float(cfg["max_mb"]),
        tc_frac=float(cfg["tc_frac"]),
        extra_gz_paths=extra_gz,
        tok_mode=str(cfg.get("tok_mode", "snake_qfix")),
    )"""
    assert src.count(old_worker_call) == 1, "worker fit_copy_tokenizer anchor != 1"
    src = src.replace(old_worker_call, new_worker_call, 1)

    # 3. Define ISO_SNAKE_QFIX_PAT and wire tok_mode + 12-slot SystemBodyMacro inside fit_copy_tokenizer
    old_fit_def = """def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 76.0,
    tc_frac: float = 0.10,
    extra_gz_paths=None,
) -> M.CopyTikTok:"""
    new_fit_def = """ISO_SNAKE_QFIX_PAT = (
    r'[\\r\\n]+ *\\p{N}{1,6}\\t|'
    r'(?:\\\\\\\\[nrt])+[\\t ]*|(?:\\\\[nrt])+[\\t ]*|'
    r' ?(?:\\\\\\\\["\\'\\\\])+[^\\s\\\\\\p{L}\\p{N}"_]*| ?(?:\\\\["\\'\\\\])+[^\\s\\\\\\p{L}\\p{N}"_]*|\\\\u[0-9a-fA-F]{4}|'
    r'(?:\\'s|\\'t|\\'re|\\'ve|\\'m|\\'ll|\\'d)|'
    r'[^\\r\\n\\t"\\p{L}\\p{N}\\\\_]?_{0,4}[\\p{L}][\\p{L}\\p{N}_]{0,31}|\\p{N}{1,3}|'
    r' ?[^\\s\\\\\\p{L}\\p{N}_]+|_+|\\\\+|[\\r\\n]+[\\t ]*|\\t+| +|\\s+'
)


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 76.0,
    tc_frac: float = 0.10,
    extra_gz_paths=None,
    tok_mode: str = "snake_qfix",
) -> M.CopyTikTok:"""
    assert src.count(old_fit_def) == 1, "fit_copy_tokenizer def anchor != 1"
    src = src.replace(old_fit_def, new_fit_def, 1)

    old_sys_bpe = """    bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]

    chunks = []
    for s in texts:
        sc = s
        for bd in bodies:
            if bd in sc:
                sc = sc.replace(bd, "\\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    os.environ.setdefault("RAYON_NUM_THREADS", str(min(32, os.cpu_count() or 16)))
    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))"""
    new_sys_bpe = """    bodies = [body for body, n in sys_counts.most_common(12) if n >= 4]

    mode = str(tok_mode or "snake_qfix").strip().lower()
    if mode == "snake_qfix":
        pat_str = ISO_SNAKE_QFIX_PAT
    elif mode == "ref_iso":
        pat_str = M.ISO_HOMO_COPY_BPE_PAT
    else:
        raise ValueError(f"Unknown tok_mode: {tok_mode!r}")

    chunks = []
    for s in texts:
        sc = s
        for bd in bodies:
            if bd in sc:
                sc = sc.replace(bd, "\\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    os.environ.setdefault("RAYON_NUM_THREADS", str(min(32, os.cpu_count() or 16)))
    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))"""
    assert src.count(old_sys_bpe) == 1, "sys_counts/n_bpe anchor != 1"
    src = src.replace(old_sys_bpe, new_sys_bpe, 1)

    # 4. Note: sr25_exp20_train.py already contains the 64KB L1 `pres2` prefilter in ToolArgsTokenTagger.
    assert "self._tls.pres2 = pres2" in src, "Expected pres2 prefilter in sr25_exp20_train.py"

    # 5. Add _retag_left_cropped_c7 (exact orphan-copy cat 7 -> cat 6 promotion preserving forward cat 8)
    old_asm = """def assemble_and_tag_bin_fast(toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int):
    \"\"\"Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` (`100%` bit-exact to `assemble_and_tag_bin`).\"\"\"
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]"""
    new_asm = """def _retag_left_cropped_c7(seg_ids: np.ndarray, seg_cats: np.ndarray, sf: int, canon_lut: np.ndarray) -> None:
    \"\"\"Upgrade session-level cat-7 tokens to cat-6 (synthesis) when their canonical bigram antecedent was left-cropped.\"\"\"
    c7_rel = np.flatnonzero(seg_cats == 7)
    if len(c7_rel) == 0 or sf < 1:
        return
    L = len(seg_ids)
    c7_pos = c7_rel + sf
    valid_m = (c7_pos >= 1) & (c7_pos < L)
    if not np.all(valid_m):
        c7_rel = c7_rel[valid_m]
        c7_pos = c7_pos[valid_m]
        if len(c7_rel) == 0:
            return
    c_ids = canon_lut[seg_ids]
    bg = (c_ids[:-1] << 16) | c_ids[1:]
    i_arg = c7_pos - 1
    arg_keys = bg[i_arg]
    u_keys, inv = np.unique(arg_keys, return_inverse=True)
    U = len(u_keys)
    idx_c = np.searchsorted(u_keys, bg)
    hit = (idx_c < U) & (u_keys[np.minimum(idx_c, U - 1)] == bg)
    q_c = np.flatnonzero(hit)
    first_q = np.full(U, L + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, idx_c[q_c], q_c)
    seg_cats[c7_rel[first_q[inv] >= i_arg]] = 6


def assemble_and_tag_bin_fast(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    canon_lut: np.ndarray = None,
):
    \"\"\"Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` with exact left-crop cat-7->6 causal repair.\"\"\"
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
            if sf > 0 and canon_lut is not None:
                _retag_left_cropped_c7(ids[pos:pos + L], cats[pos + sf:pos + L], sf, canon_lut)"""
    assert src.count(old_asm) == 1, "assemble_and_tag_bin_fast anchor != 1"
    src = src.replace(old_asm, new_asm, 1)

    # Wire canon_lut into StageLoader
    old_sl_init = """        autostart: bool = True,
        extra_stream=None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap"""
    new_sl_init = """        autostart: bool = True,
        extra_stream=None,
        canon_lut: np.ndarray = None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap"""
    assert src.count(old_sl_init) == 1, "StageLoader __init__ anchor != 1"
    src = src.replace(old_sl_init, new_sl_init, 1)

    old_sl_attr = """        self.extra_stream = extra_stream

        self._cur_ep = -1"""
    new_sl_attr = """        self.extra_stream = extra_stream
        self.canon_lut = canon_lut

        self._cur_ep = -1"""
    assert src.count(old_sl_attr) == 1, "StageLoader attr anchor != 1"
    src = src.replace(old_sl_attr, new_sl_attr, 1)

    old_sl_call = """                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id
                        )"""
    new_sl_call = """                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id, self.canon_lut
                        )"""
    assert src.count(old_sl_call) == 1, "StageLoader assemble call anchor != 1"
    src = src.replace(old_sl_call, new_sl_call, 1)

    old_sl_sites = [
        """                    toks, cats_mmap, T_s, B_s, rank, world, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                )""",
        """                start_ep=0, start_frac=0.0,
                extra_stream=extra_stream,
            )""",
        """                            start_ep=0, start_frac=0.0,
                            extra_stream=extra_stream,
                        )""",
        """                            start_ep=ep_next, start_frac=frac_next,
                            extra_stream=extra_stream,
                        )""",
    ]
    new_sl_sites = [
        """                    toks, cats_mmap, T_s, B_s, rank, world, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    canon_lut=tagger.canon_lut,
                )""",
        """                start_ep=0, start_frac=0.0,
                extra_stream=extra_stream,
                canon_lut=tagger.canon_lut,
            )""",
        """                            start_ep=0, start_frac=0.0,
                            extra_stream=extra_stream,
                            canon_lut=tagger.canon_lut,
                        )""",
        """                            start_ep=ep_next, start_frac=frac_next,
                            extra_stream=extra_stream,
                            canon_lut=tagger.canon_lut,
                        )""",
    ]
    for o_s, n_s in zip(old_sl_sites, new_sl_sites):
        assert src.count(o_s) == 1, f"StageLoader site count != 1 for {o_s[:40]!r}"
        src = src.replace(o_s, n_s, 1)

    # 6. Pass tok_mode in AsyncTokenizerFitter launch & inline fallback
    old_tf_cfg = """                    "tc_frac": float(args.tok_fit_tc_frac),
                    "discover_extra": bool(int(args.extra_enable) and float(args.extra_p_max) > 0.0 and ES is not None),
                    "extra_gz_paths": [],
                    "tok_out_path": os.path.join(args.out, "custom_tok.json"),"""
    new_tf_cfg = """                    "tc_frac": float(args.tok_fit_tc_frac),
                    "tok_mode": str(args.tok_mode),
                    "discover_extra": bool(int(args.extra_enable) and float(args.extra_p_max) > 0.0 and ES is not None),
                    "extra_gz_paths": [],
                    "tok_out_path": os.path.join(args.out, "custom_tok.json"),"""
    assert src.count(old_tf_cfg) == 1, "tok_fitter cfg anchor != 1"
    src = src.replace(old_tf_cfg, new_tf_cfg, 1)

    old_inline_fit = """                    ctok = fit_copy_tokenizer(
                        src_toks, src_offs, src_dec,
                        target_vocab=args.target_vocab,
                        fit_docs=args.tok_fit_docs,
                        seed=args.seed,
                        exclude_src_set=pre_hold_src,
                        slice_toks=args.tok_fit_slice_toks,
                        max_mb=args.tok_fit_max_mb,
                        tc_frac=args.tok_fit_tc_frac,
                        extra_gz_paths=extra_gz_p,
                    )"""
    new_inline_fit = """                    ctok = fit_copy_tokenizer(
                        src_toks, src_offs, src_dec,
                        target_vocab=args.target_vocab,
                        fit_docs=args.tok_fit_docs,
                        seed=args.seed,
                        exclude_src_set=pre_hold_src,
                        slice_toks=args.tok_fit_slice_toks,
                        max_mb=args.tok_fit_max_mb,
                        tc_frac=args.tok_fit_tc_frac,
                        extra_gz_paths=extra_gz_p,
                        tok_mode=args.tok_mode,
                    )"""
    assert src.count(old_inline_fit) == 1, "inline fit_copy_tokenizer anchor != 1"
    src = src.replace(old_inline_fit, new_inline_fit, 1)

    # 7. Safe score_reserve_s: 55.0s for 15m (~894s <= 900s), 65.0s for 1h (~3575s <= 3600s), 180.0s for >=2h
    old_hw_est = "hw_cap_est = max(60.0, raw_b_est - (180.0 if raw_b_est >= 7200.0 else 52.0)) if raw_b_est > 0.0 else 0.0"
    new_hw_est = "hw_cap_est = max(60.0, raw_b_est - (180.0 if raw_b_est >= 7200.0 else (65.0 if raw_b_est >= 2400.0 else 55.0))) if raw_b_est > 0.0 else 0.0"
    assert src.count(old_hw_est) == 1, "hw_cap_est anchor != 1"
    src = src.replace(old_hw_est, new_hw_est, 1)

    old_sc_res = "score_reserve_s = 0.0 if smoke_mode else (180.0 if raw_budget_s >= 7200.0 else 52.0)"
    new_sc_res = "score_reserve_s = 0.0 if smoke_mode else (180.0 if raw_budget_s >= 7200.0 else (65.0 if raw_budget_s >= 2400.0 else 55.0))"
    assert src.count(old_sc_res) == 1, "score_reserve_s anchor != 1"
    src = src.replace(old_sc_res, new_sc_res, 1)

    return src


def patch_extra_stream_py(src: str) -> str:
    # Add _retag_left_cropped_c7 in extra_stream.py (both off-GIL ring worker and threaded fallback)
    old_pdeath = "def _set_pdeathsig_kill() -> None:\n"
    new_pdeath = """def _retag_left_cropped_c7(seg_ids: np.ndarray, seg_cats: np.ndarray, sf: int, canon_lut: np.ndarray) -> None:
    \"\"\"Upgrade session-level cat-7 tokens to cat-6 (synthesis) when their canonical bigram antecedent was left-cropped.\"\"\"
    c7_rel = np.flatnonzero(seg_cats == 7)
    if len(c7_rel) == 0 or sf < 1:
        return
    L = len(seg_ids)
    c7_pos = c7_rel + sf
    valid_m = (c7_pos >= 1) & (c7_pos < L)
    if not np.all(valid_m):
        c7_rel = c7_rel[valid_m]
        c7_pos = c7_pos[valid_m]
        if len(c7_rel) == 0:
            return
    c_ids = canon_lut[seg_ids]
    bg = (c_ids[:-1] << 16) | c_ids[1:]
    i_arg = c7_pos - 1
    arg_keys = bg[i_arg]
    u_keys, inv = np.unique(arg_keys, return_inverse=True)
    U = len(u_keys)
    idx_c = np.searchsorted(u_keys, bg)
    hit = (idx_c < U) & (u_keys[np.minimum(idx_c, U - 1)] == bg)
    q_c = np.flatnonzero(hit)
    first_q = np.full(U, L + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, idx_c[q_c], q_c)
    seg_cats[c7_rel[first_q[inv] >= i_arg]] = 6


def _set_pdeathsig_kill() -> None:
"""
    assert src.count(old_pdeath) == 1, "_set_pdeathsig_kill anchor != 1"
    src = src.replace(old_pdeath, new_pdeath, 1)

    old_w_crop = """                if sf > 0:
                    w_elig[:sf] = 0
                if not _emit_to_ring(w_ids, w_cats, w_elig, T, gen):"""
    new_w_crop = """                if sf > 0:
                    w_elig[:sf] = 0
                    if sf < T:
                        _retag_left_cropped_c7(w_ids, w_cats[sf:], sf, wtag.canon_lut)
                if not _emit_to_ring(w_ids, w_cats, w_elig, T, gen):"""
    assert src.count(old_w_crop) == 1, "worker crop anchor != 1"
    src = src.replace(old_w_crop, new_w_crop, 1)

    old_t_crop = """                    if sf > 0:
                        w_elig[:sf] = False
                    _emit_window(w_ids, w_cats, w_elig)"""
    new_t_crop = """                    if sf > 0:
                        w_elig[:sf] = False
                        _clut = getattr(self.tagger, "canon_lut", None)
                        if sf < T and _clut is not None:
                            _retag_left_cropped_c7(w_ids, w_cats[sf:], sf, _clut)
                    _emit_window(w_ids, w_cats, w_elig)"""
    assert src.count(old_t_crop) == 1, "thread crop anchor != 1"
    src = src.replace(old_t_crop, new_t_crop, 1)

    return src


def populate_submission_dir(out_dir: pathlib.Path, budget_seconds: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in FROZEN_11 + ["DATA_TRACK.md", "README.md"]:
        shutil.copy2(REF_DIR / fn, out_dir / fn)
    (out_dir / "train.py").write_text(patch_train_py(SR25_TRAIN))
    (out_dir / "extra_stream.py").write_text(patch_extra_stream_py(SR25_EXTRA))
    (out_dir / "budget.json").write_text(
        json.dumps({"seconds": int(budget_seconds), "test_time_adaptation": False}) + "\n"
    )
    # Verify 11/11 frozen .py files are byte-identical to /opt/start/data_ref/
    for fn in FROZEN_11:
        h_ref = hashlib.sha256((REF_DIR / fn).read_bytes()).hexdigest()
        h_out = hashlib.sha256((out_dir / fn).read_bytes()).hexdigest()
        assert h_ref == h_out, f"SHA mismatch on frozen file {fn}: {h_out} != {h_ref}"
    print(f"Built {out_dir} (budget={budget_seconds}s): 11/11 frozen .py SHA-256 IDENTICAL to /opt/start/data_ref/")


if __name__ == "__main__":
    populate_submission_dir(pathlib.Path("/workspace/exp21_v2_stack_15m"), 900)
    populate_submission_dir(pathlib.Path("/workspace/exp21_v2_stack_1h"), 3600)
    populate_submission_dir(pathlib.Path("/workspace/exp21_v2_stack_6h"), 21600)
