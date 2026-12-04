#!/usr/bin/env python3
"""Main Line v2 (`[V2][130m]`) Universal Multi-Candidate Merger & LOO Generator (`sr-62`).

Cleanly composes any subset of `[V2][130m]` Quality, Knockout, and Group D exact-math speedup
candidates onto `/opt/start/mainline/v1_130m` with zero category-ID collisions:
  1. Universal 26-slot category algebra (`0..25` in `uint8`):
       - `0..8`   : standard 9 `ToolArgsTokenTagger` categories
       - `9`      : `think_src` (`d4_wincats`: `copy_src` inside `<think>`, weight `0.42`, `conj=True`)
       - `10`     : `dead_resp` (`d9_hygiene`: `>3072`-tok `<tool_response>` interior, `w_hyg=0.11`, `conj=False`)
       - `11`     : `dead_think` (`d9_hygiene`: `>2560`-tok `<think>` tail + `lag<=512` 8-gram loop, `w_hyg=0.20`, `conj=False`)
       - `12..23` : `is_res0` (`resolved <= 0`) counterparts (`+12` shift when `w_res0` active)
       - `24`     : `CAT_MASKED` (`d5_cropwarm` masked prefix tokens: `0.0` weight, NOT in `boundary`)
       - `25`     : `CAT_PAD` (`doc_pack` pad `<eos>`/`<bos>` tail: `0.0` weight, IN `boundary`)
  2. Per-segment (`(k, a, ln)` under CSR `doc_pack`, or window slice under flat `v1_130m`)
     vectorized `D4` (`d4_wincopyfix` or `d4_wincats`) executed strictly BEFORE `D5` non-(6,7)
     + severed mid-`<tool_call>` prefix masking, preserving `d9_hygiene` (`10/11`, `22/23`) untouched.
  3. Pure single-tier FFD window packing (`build_packed_plan_tiered`) when `doc_pack` + `d2_cooldown`
     are both active, preserving 100% of `tier >= 1` (`--data/train` + target-harness) windows inside
     exact `target_n = sum(lengths) // T` (`12,034` / `11,987` steps) with zero cross-tier bin dilution.
  4. Full FP32 `export_folded_eval_state_dict(avg_kind=...)` for `O1` (`swa_sph05`) and
     `O1b` (`ema_slow_sph075`) without BF16 intermediate quantization.
  5. Seamless composition of Group D's exact-math speedups (`g1_attn`, `g2_sconv_epi`,
     `g2b_lex_mtp`, `g3_fastprep`, `g4_dynsconv`, `g5_attnres`) with `gutter_indent`,
     `forge_rareid`, `lex_idcore`, `ls_nonargs`, and all quality/knockout flags.
  6. Rule-2.3 `args.seed = 1` override immediately after `args = parse()` in `seed 1` tarballs.
"""
import argparse
import hashlib
import os
import shutil
import subprocess

V1_BASE = "/opt/start/mainline/v1_130m"
DOCPACK_DP = "/workspace/v2_130m_docpack_s0/data_prep.py"
FORUM_REPO = "/tmp/forum"

RES0_OFFSET = 12
CAT_MASKED = 24
CAT_PAD = 25

GROUP_D_BLOBS = {
    "g1_attn": [
        ("f6f1ff09e", "sr-72/wip/exp_v2g1_s0/inkling_attn_fused.py", "inkling_attn_fused.py"),
        ("f6f1ff09e", "sr-72/wip/exp_v2g1_s0/sr72_attn_gl.py", "sr72_attn_gl.py"),
        ("f6f1ff09e", "sr-72/wip/exp_v2g1_s0/sr72_attn_gl2.py", "sr72_attn_gl2.py"),
    ],
    "g2_sconv_epi": [
        ("0aaa881c8", "sr-71/ml130-g2-sconv-epilogue/model.py", "model.py"),
    ],
    "g2b_lex_mtp": [
        ("99b564dc6", "sr-53/v2-130m-g2b-lexical/lexical.py", "lexical.py"),
    ],
    "g4_dynsconv": [
        ("b36743fd4", "sr-53/v2-130m-g4-dynsconv/inkling_sconv.py", "inkling_sconv.py"),
    ],
    "g5_attnres": [
        ("95453f530", "sr-53/v2-130m-g5-attnres/inkling_attnres_v2.py", "inkling_attnres_v2.py"),
    ],
}

ALL_FLAGS = (
    # Quality & Data candidates
    "doc_pack",        # #685d63c (sr-62): <eos>-isolated CSR document-boundary window packing
    "d2_cooldown",     # #5262eb8 (sr-28): 5-tier dynamic source discovery + WSD domain-annealed window curriculum
    "d4_wincopyfix",   # #8168047 (sr-26): vectorized left-cropped segment orphan cat 7 -> 6 promotion
    "d4_wincats",      # #dacab75 (sr-45): window-local cat 7 -> 6 AND forwardless cat 8/9 -> 0/3 recalibration
    "d5_cropwarm",     # #fa45473 (sr-50): cropped-prefix <tool_args>-only + severed <tool_call> masking
    "d5b_cw12",        # #6465da3 (sr-38): all-category cropped-prefix cold-start mask (crop_warm = T // 12, ao = 0)
    "d8_sysmacro",     # #d6ac16e (sr-66): encode-only SystemBodyMacro (max 16 bodies, keep in BPE)
    "d9_hygiene",      # #ea5f55d (sr-68): Stage 1-2 in-place dead-span target hygiene (cat 10/11 + [0.75,0.85] ramp)
    "snake_qfix",      # #f11bb0c (sr-35): bounded snake_case + RFC-8259 quote-escape-safe pre-tokenizer
    "gutter_indent",   # #e082a43 (sr-48): indented cat -n gutter escape conjugate + 2-gram copy-source fusion
    "forge_rareid",    # #905307c (sr-39): context-budget-neutral MiniMax Forge rare-identifier context reweighting
    "w_res0",          # #10120ef (sr-38): assistant-category w_res0=0.16 downweighting on resolved <= 0 trajectories
    "lex_idcore",      # #265e367 (sr-48): delimiter-trimmed identifier core DualSurface
    "ls_nonargs",      # #cbc4645 (sr-40): O(N*D) exact FP32 uniform label smoothing=0.10 strictly on non-tool_args
    "o1_swa_sph05",    # #99a2ea7 (sr-27): spherical tail SWA over t_frac in [0.80, 1.00]
    "o1b_pema_sph075", # #0564b38 (sr-20): spherical EDM2 Power-EMA gamma=2.50 over [0.78, 1.00]
    "o2_aux_cool",     # #6f978c2 (sr-42): cosine auxiliary loss floor calibration over [0.65, 0.90]
    # Knockouts
    "k1_no_mtp",       # #217e9f0 (sr-69/70): TF-MTP-{2,3} knockout (use_mtp=False)
    "k2_no_conj",      # #35bc73f (sr-39): HomoConj-CE knockout (has_conj_vocab=False)
    "k3_no_dualsurf",  # #582dce5 (sr-08): DualSurface knockout (surface_rows=None)
    "k4a_no_smear",    # #6954ff2 (sr-41): SmearGate knockout (use_smear=False)
    "k4b_no_subscale", # #8a309c5 (sr-63): SublayerScale knockout (sublayer_scale=False)
    "k4c_ar6",         # #04ccef4 (sr-36): BlockAttnRes stride 3 -> 6
    "k5_no_headdrop",  # #7c8bc3b (sr-69): pre-head dropout knockout (head_drop=0.0)
    "k6_flat_ce",      # #e215483 (sr-64): flat 1.0 CE on all eligible categories
    # Group D exact-math speedups
    "g1_attn",         # #b7c094e (sr-72): Gluon sm_90 wgmma band attention + _gl_pick fallback
    "g2_sconv_epi",    # #50f2bd4 (sr-71): residual add/cast fused into post-sconv compiled graphs
    "g2b_lex_mtp",     # #d9a8d49 (sr-53): fused SM90 DualSurface Triton kernels + LEX.gather_mtp
    "g3_fastprep",     # #e96fd91-compat: bit-exact pyarrow C++ 8MiB gzip stream + C map tagger + 128-doc Rayon batch
    "g4_dynsconv",     # #78c22bd (sr-53): single-pass SM90 Triton dyn_sconv + dyn_sconv_bwd
    "g5_attnres",      # #4da91f2 (sr-53): single-CTA 3-way BlockAttnRes+RMSNorm & zero-spill SM90 occupancy
)


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"[{label}] expected exact 1 match, found {cnt}:\n{old[:200]}")
    return src.replace(old, new, 1)


def _git_blob(rev: str, rel_path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", FORUM_REPO, "show", f"{rev}:{rel_path}"], text=True
    )


def build_variant(out_dir: str, active: set[str], seed: int, variant_name: str, smoke: bool = False):
    unknown = active - set(ALL_FLAGS)
    if unknown:
        raise ValueError(f"Unknown flags: {sorted(unknown)}")
    if "o1_swa_sph05" in active and "o1b_pema_sph075" in active:
        raise ValueError("Choose at most one checkpoint averaging export: o1_swa_sph05 or o1b_pema_sph075")
    if "d4_wincopyfix" in active and "d4_wincats" in active:
        raise ValueError("Choose at most one D4 variant: d4_wincopyfix or d4_wincats")
    if "d5_cropwarm" in active and "d5b_cw12" in active:
        raise ValueError("Choose at most one D5 variant: d5_cropwarm or d5b_cw12")
    if "k3_no_dualsurf" in active and "lex_idcore" in active:
        raise ValueError("k3_no_dualsurf and lex_idcore are mutually exclusive")

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    shutil.copytree(V1_BASE, out_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # --- 0. Group D drop-in kernel files (applied BEFORE lexical/train patches so lex_idcore composes cleanly) ---
    for gd_flag in ("g1_attn", "g2_sconv_epi", "g2b_lex_mtp", "g4_dynsconv", "g5_attnres"):
        if gd_flag in active:
            for rev, repo_path, dst_name in GROUP_D_BLOBS[gd_flag]:
                content = _git_blob(rev, repo_path)
                with open(os.path.join(out_dir, dst_name), "w", encoding="utf-8") as f:
                    f.write(content)

    # --- 1. data_prep.py ---
    if "doc_pack" in active:
        with open(DOCPACK_DP, "r", encoding="utf-8") as f:
            dp_src = f.read()
        dp_src = _replace_once(
            dp_src,
            "            if pos > 0 and int(out_t[pos - 1]) != self.eos_id:\n"
            "                out_t[pos] = self.eos_id\n"
            "                out_c[pos] = 9\n"
            "                pos += 1\n"
            "            if pos < self.T:\n"
            "                out_t[pos : self.T] = self.bos_id\n"
            "                out_c[pos : self.T] = 9",
            "            if pos > 0 and int(out_t[pos - 1]) != self.eos_id:\n"
            "                out_t[pos] = self.eos_id\n"
            f"                out_c[pos] = {CAT_PAD}\n"
            "                pos += 1\n"
            "            if pos < self.T:\n"
            "                out_t[pos : self.T] = self.bos_id\n"
            f"                out_c[pos : self.T] = {CAT_PAD}",
            "doc_pack_cat_pad_25",
        )
    else:
        with open(os.path.join(out_dir, "data_prep.py"), "r", encoding="utf-8") as f:
            dp_src = f.read()

    if "snake_qfix" in active:
        snake_pat_block = r'''ISO_SNAKE_QFIX_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"_]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"_]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\_]?_{0,4}[\p{L}][\p{L}\p{N}_]{0,31}|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}_]+|_+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)


'''
        dp_src = _replace_once(
            dp_src,
            "def fit_copy_tokenizer(\n"
            "    src_toks,\n"
            "    src_offs: np.ndarray,\n"
            "    src_dec: SourceDecoder,\n"
            "    target_vocab: int = 32768,\n"
            "    fit_docs: int = 2800,\n"
            "    seed: int = 0,\n"
            "    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,",
            snake_pat_block
            + "def fit_copy_tokenizer(\n"
            "    src_toks,\n"
            "    src_offs: np.ndarray,\n"
            "    src_dec: SourceDecoder,\n"
            "    target_vocab: int = 32768,\n"
            "    fit_docs: int = 2800,\n"
            "    seed: int = 0,\n"
            "    pat_str: str = ISO_SNAKE_QFIX_PAT,",
            "snake_qfix_pat",
        )

    if "d8_sysmacro" in active:
        dp_src = _replace_once(
            dp_src,
            "    for idx in cand_idxs[:128]:",
            "    for idx in cand_idxs[:256]:",
            "d8_cand_idxs_256",
        )
        dp_src = _replace_once(
            dp_src,
            "            for raw_ln in _sample_gz_lines(gz_p, max_lines=16):",
            "            for raw_ln in _sample_gz_lines(gz_p, max_lines=32):",
            "d8_extra_lines_32",
        )
        dp_src = _replace_once(
            dp_src,
            "                    if len(sys_sample_texts) < 6:\n"
            "                        sys_sample_texts.append(hdr_s + body + eot_s + \"\\nhello\")\n"
            "    bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]\n"
            "\n"
            "    chunks: list[str] = []\n"
            "    for s in texts:\n"
            "        sc = s\n"
            "        for bd in bodies:\n"
            "            if bd in sc:\n"
            "                sc = sc.replace(bd, \"\\n\")",
            "                    if len(sys_sample_texts) < 8:\n"
            "                        sys_sample_texts.append(hdr_s + body + eot_s + \"\\nhello\")\n"
            "    bodies = [body for body, n in sys_counts.most_common(16) if n >= 4]\n"
            "    for bd in bodies:\n"
            "        sys_sample_texts.append(M.SYSTEM_HEADER + bd + \"<|eot_id|>\\nhello\")\n"
            "\n"
            "    chunks: list[str] = []\n"
            "    for s in texts:\n"
            "        sc = s",
            "d8_sysmacro_body",
        )

    if "d4_wincats" in active:
        dp_src = _replace_once(
            dp_src,
            "    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:",
            "    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, encode_think_src_as_9: bool = False) -> np.ndarray:",
            "d4_wincats_tag_sig",
        )
        dp_src = _replace_once(
            dp_src,
            "            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8",
            "            if encode_think_src_as_9:\n"
            "                cat_slice[src_tok_mask & (cat_slice == 0)] = 8\n"
            "                cat_slice[src_tok_mask & (cat_slice == 3)] = 9\n"
            "            else:\n"
            "                cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8",
            "d4_wincats_tag_src9",
        )
        dp_src = _replace_once(
            dp_src,
            "            cats = tagger.tag_session_slice(ids_no_eos, 0, L)",
            "            cats = tagger.tag_session_slice(ids_no_eos, 0, L, encode_think_src_as_9=True)",
            "d4_wincats_call_src9",
        )

    need_seg_hooks = ("d4_wincopyfix" in active) or ("d4_wincats" in active) or ("d5_cropwarm" in active) or ("d5b_cw12" in active)
    if ("gutter_indent" in active) or need_seg_hooks:
        bg2_helper = '''def _build_bg_canon_2gram(ids64: np.ndarray, canon_lut: np.ndarray, gut_tables: tuple | None = None) -> np.ndarray:
    canon_ids = canon_lut[ids64]
    if gut_tables is None:
        return (canon_ids[:-1] << 16) | canon_ids[1:]
    is_nl_gutter, ws_canon_first, ws_canon_last = gut_tables
    g_pos = np.flatnonzero(is_nl_gutter[ids64[:-1]])
    if len(g_pos) > 0:
        nxt = ids64[g_pos + 1]
        c0_all = ws_canon_first[nxt]
        cl_all = ws_canon_last[nxt]
        ok = (c0_all >= 0) & (cl_all >= 0)
        if np.any(ok):
            gk = g_pos[ok]
            c0 = c0_all[ok]
            cl = cl_all[ok]
            canon_left = canon_ids.copy()
            canon_right = canon_ids.copy()
            canon_left[gk] = c0
            canon_right[gk] = c0
            canon_left[gk + 1] = cl
            canon_right[gk + 1] = cl
            bg_canon = (canon_right[:-1] << 16) | canon_left[1:]
            same = c0 == cl
            if np.any(same):
                gk_s = gk[same]
                pos_s = gk_s >= 1
                bg_canon[gk_s[pos_s]] = bg_canon[gk_s[pos_s] - 1]
                bg_canon[gk_s[~pos_s]] = -2
            return bg_canon
    return (canon_ids[:-1] << 16) | canon_ids[1:]


'''
        dp_src = _replace_once(
            dp_src,
            "class ToolArgsTokenTagger:",
            bg2_helper + "class ToolArgsTokenTagger:",
            "bg2_canon_helper",
        )

    if "gutter_indent" in active:
        gutter_helpers = r'''_RE_NL_GUTTER_BYTES = re.compile(rb"^[\r\n]+ *[0-9]{1,6}\t$")


def build_gutter_indent_tables(tok: M.CopyTikTok, vocab_size: int):
    """Context-sensitive `cat -n` gutter+indent transducer tables over `CopyTikTok` (sr-48 #e082a43)."""
    phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(tok, vocab_size)
    phi_fix = phi_arr.copy()
    canon_fix = canon_lut.copy()
    is_nl_gutter = np.zeros(vocab_size, dtype=bool)
    is_ws_indent = np.zeros(vocab_size, dtype=bool)
    ws_escnl_first = np.full(vocab_size, -1, dtype=np.int64)
    ws_canon_first = np.full(vocab_size, -1, dtype=np.int64)
    ws_canon_last = np.full(vocab_size, -1, dtype=np.int64)

    if not isinstance(tok, M.CopyTikTok):
        return phi_fix, canon_fix, is_nl_gutter, is_ws_indent, ws_escnl_first, ws_canon_first, ws_canon_last

    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks

    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if M._RE_GUTTER_BYTES.match(b_seq) is not None:
            if _RE_NL_GUTTER_BYTES.match(b_seq) is not None:
                is_nl_gutter[tid_i] = True
            else:
                canon_fix[tid_i] = tid_i
                b_esc = M.rfc8259_escape_bytes(b_seq)
                dst = mr.get(b_esc, -1)
                phi_fix[tid_i] = (
                    int(dst) if (0 <= dst < vocab_size and dst != tid_i and dst not in specials_set) else -1
                )
        if all(ch in (32, 9) for ch in b_seq):
            is_ws_indent[tid_i] = True
            esc_str = M.rfc8259_escape_bytes(b"\n" + b_seq).decode("ascii")
            esc_ids = tok._enc.encode_ordinary(esc_str)
            if esc_ids:
                e0 = int(esc_ids[0])
                el = int(esc_ids[-1])
                if 0 <= e0 < vocab_size and e0 not in specials_set:
                    ws_escnl_first[tid_i] = e0
                    ws_canon_first[tid_i] = int(canon_fix[e0])
                if 0 <= el < vocab_size and el not in specials_set:
                    ws_canon_last[tid_i] = int(canon_fix[el])

    return phi_fix, canon_fix, is_nl_gutter, is_ws_indent, ws_escnl_first, ws_canon_first, ws_canon_last


'''
        dp_src = _replace_once(
            dp_src,
            "class ToolArgsTokenTagger:",
            gutter_helpers + "class ToolArgsTokenTagger:",
            "gutter_indent_helpers",
        )
        dp_src = _replace_once(
            dp_src,
            "        phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)\n"
            "        self.phi_arr = phi_train\n"
            "        self.bij_lut = bij_lut\n"
            "        self.canon_lut = canon_lut",
            "        _, bij_lut, _, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)\n"
            "        (\n"
            "            phi_fix,\n"
            "            canon_fix,\n"
            "            self.is_nl_gutter,\n"
            "            self.is_ws_indent,\n"
            "            self.ws_escnl_first,\n"
            "            self.ws_canon_first,\n"
            "            self.ws_canon_last,\n"
            "        ) = build_gutter_indent_tables(tok, tok.vocab_size)\n"
            "        self.phi_arr = phi_fix\n"
            "        self.bij_lut = bij_lut\n"
            "        self.canon_lut = canon_fix",
            "gutter_indent_tagger_init",
        )
        dp_src = _replace_once(
            dp_src,
            "            canon_ids = self.canon_lut[ids64]\n"
            "            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]",
            "            bg_canon = _build_bg_canon_2gram(\n"
            "                ids64, self.canon_lut, (self.is_nl_gutter, self.ws_canon_first, self.ws_canon_last)\n"
            "            )",
            "gutter_indent_tag_slice",
        )

    if "d9_hygiene" in active:
        hyg_helpers = '''def _rolling_8gram_hashes(ids_u64: np.ndarray) -> np.ndarray:
    """Fast vectorized 64-bit rolling 8-gram hash (`n - 7` entries)."""
    p0 = np.uint64(0x9E3779B97F4A7C15)
    p1 = np.uint64(0xBF58476D1CE4E5B9)
    p2 = np.uint64(0x94D049BB133111EB)
    p3 = np.uint64(0xD6E8FEB86659FD93)
    h4 = (
        (ids_u64[:-3] * p0)
        ^ (ids_u64[1:-2] * p1)
        ^ (ids_u64[2:-1] * p2)
        ^ (ids_u64[3:] * p3)
    )
    h4 = h4 ^ (h4 >> np.uint64(31))
    return (h4[:-4] * p0) ^ (h4[4:] * p2)


def _find_contiguous_runs(mask: np.ndarray):
    """Returns `(starts, ends)` arrays of all contiguous `True` runs in boolean 1D `mask`."""
    if not np.any(mask):
        return (), ()
    d = np.diff(mask.astype(np.int8), prepend=0, append=0)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


'''
        dp_src = _replace_once(
            dp_src,
            "class ToolArgsTokenTagger:",
            hyg_helpers + "class ToolArgsTokenTagger:",
            "d9_hygiene_helpers",
        )
        dp_src = _replace_once(
            dp_src,
            "        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)",
            "        cat_slice_hyg = full_cat[:n_ids]\n"
            "        resp_starts, resp_ends = _find_contiguous_runs(cat_slice_hyg == 0)\n"
            "        think_starts, think_ends = _find_contiguous_runs(cat_slice_hyg == 3) if n_ids >= 24 else ((), ())\n"
            "        arg_pos = np.flatnonzero(cat_slice_hyg == 6)",
            "d9_hygiene_runs",
        )
        dp_src = _replace_once(
            dp_src,
            "        return full_cat[c_lo:c_hi].copy()",
            "        # Stage 1-2 dead-span hygiene (sr-68 #ea5f55d, Universal 26-Slot: cat 10=dead_resp, cat 11=dead_think)\n"
            "        for r0, r1 in zip(resp_starts, resp_ends):\n"
            "            r0_i, r1_i = int(r0), int(r1)\n"
            "            if r1_i - r0_i > 3072:\n"
            "                sub = cat_slice_hyg[r0_i + 1024 : r1_i - 1024]\n"
            "                sub[sub == 0] = 10\n"
            "        if len(think_starts) > 0:\n"
            "            ids_u64 = None\n"
            "            for r0, r1 in zip(think_starts, think_ends):\n"
            "                r0_i, r1_i = int(r0), int(r1)\n"
            "                if r1_i - r0_i > 2560:\n"
            "                    sub_t = cat_slice_hyg[r0_i + 2560 : r1_i]\n"
            "                    sub_t[sub_t == 3] = 11\n"
            "                r_cap = min(r1_i, r0_i + 2560)\n"
            "                if r_cap - r0_i >= 24:\n"
            "                    if ids_u64 is None:\n"
            "                        ids_u64 = np.asarray(ids_no_eos, dtype=np.uint64)\n"
            "                    h8 = _rolling_8gram_hashes(ids_u64[r0_i:r_cap])\n"
            "                    n8 = len(h8)\n"
            "                    keys8 = (h8 & np.uint64(0xFFFFFFFFFFF00000)) | np.arange(n8, dtype=np.uint64)\n"
            "                    keys8.sort(kind=\"quicksort\")\n"
            "                    sh8 = keys8 >> np.uint64(20)\n"
            "                    sp8 = (keys8 & np.uint64(0xFFFFF)).astype(np.int32)\n"
            "                    rep8 = (sh8[1:] == sh8[:-1]) & ((sp8[1:] - sp8[:-1]) <= 512)\n"
            "                    if np.any(rep8):\n"
            "                        rep_pos = r0_i + sp8[1:][rep8] + 7\n"
            "                        m_rep = cat_slice_hyg[rep_pos] == 3\n"
            "                        if np.any(m_rep):\n"
            "                            cat_slice_hyg[rep_pos[m_rep]] = 11\n"
            "        return full_cat[c_lo:c_hi].copy()",
            "d9_hygiene_tag_10_11",
        )

    if "w_res0" in active:
        dp_src = _replace_once(
            dp_src,
            "import tempfile\nimport time",
            "import tempfile\nimport threading\nimport time",
            "w_res0_import_thr",
        )
        dp_src = _replace_once(
            dp_src,
            "_EMPTY_ARGS_TC_RE = re.compile(\n"
            "    r'<tool_call>\\s*\\{\\s*\"name\"\\s*:\\s*\"[^\"]+\"\\s*,\\s*\"arguments\"\\s*:\\s*\\{\\s*\\}\\s*\\}\\s*</tool_call>'\n"
            ")",
            "_EMPTY_ARGS_TC_RE = re.compile(\n"
            "    r'<tool_call>\\s*\\{\\s*\"name\"\\s*:\\s*\"[^\"]+\"\\s*,\\s*\"arguments\"\\s*:\\s*\\{\\s*\\}\\s*\\}\\s*</tool_call>'\n"
            ")\n"
            "_RE_RES_HEAD = re.compile(rb'\"resolved\"\\s*:\\s*(-?\\d+|null|true|false)')",
            "w_res0_re_head",
        )
        decomp_expr = 'shutil.which("pigz")' if "g3_fastprep" in active else 'shutil.which("pigz") or shutil.which("gzip")'
        scan_fn = f'''
def _scan_gz_res0_flags(gz_path: str, n_expected: int) -> np.ndarray:
    """Streams header bytes of `sessions.jsonl.gz` / `traces.jsonl.gz` to mark `resolved <= 0` trajectories."""
    flags = np.zeros(max(0, int(n_expected)), dtype=np.bool_)
    if n_expected <= 0 or not gz_path or not os.path.isfile(gz_path):
        return flags
    decomp = {decomp_expr}
    proc = None
    try:
        if decomp is not None:
            proc = subprocess.Popen([decomp, "-dc", gz_path], stdout=subprocess.PIPE, bufsize=1 << 23)
            assert proc.stdout is not None
            line_iter = enumerate(proc.stdout)
        elif _HAS_PA:
            raw_in = _pa.input_stream(gz_path, compression="gzip")
            line_iter = enumerate(io.BufferedReader(raw_in, buffer_size=8 << 20))
        else:
            line_iter = enumerate(gzip.open(gz_path, "rb"))

        for line_no, raw_ln in line_iter:
            if line_no >= n_expected:
                break
            m = _RE_RES_HEAD.search(raw_ln, 0, 1024)
            if m is None:
                m = _RE_RES_HEAD.search(raw_ln)
            if m is not None:
                val = m.group(1)
                if val == b"false" or (val not in (b"null", b"true") and int(val) <= 0):
                    flags[line_no] = True
    finally:
        if proc is not None:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return flags


'''
        dp_src = _replace_once(
            dp_src,
            "def _encode_one_source_task(task: dict) -> dict:",
            scan_fn + "def _encode_one_source_task(task: dict) -> dict:",
            "w_res0_scan_fn",
        )
        dp_src = _replace_once(
            dp_src,
            "        return {\"sk\": sk, \"name\": name, \"docs\": 0, \"tokens\": 0, \"elapsed_s\": 0.0}",
            "        return {\"sk\": sk, \"name\": name, \"docs\": 0, \"tokens\": 0, \"res0_docs\": 0, \"res0_tokens\": 0, \"elapsed_s\": 0.0}",
            "w_res0_empty_ret",
        )
        dp_src = _replace_once(
            dp_src,
            "    buf_toks = 0\n"
            "    batch_items: list[tuple[str, bool, bool, int]] = []",
            "    buf_toks = 0\n"
            "    res0_docs = 0\n"
            "    res0_toks = 0\n"
            "    batch_items: list[tuple[str, bool, bool, int, bool]] = []",
            "w_res0_batch_vars",
        )
        dp_src = _replace_once(
            dp_src,
            "        nonlocal buf_toks",
            "        nonlocal buf_toks, res0_docs, res0_toks",
            "w_res0_nonlocal",
        )
        dp_src = _replace_once(
            dp_src,
            "        for ids, (_, hb, he, out_k) in zip(enc_list, batch_items):",
            "        for ids, (_, hb, he, out_k, is_res0) in zip(enc_list, batch_items):",
            "w_res0_unpack",
        )
        tag_anchor = (
            "            cats = tagger.tag_session_slice(ids_no_eos, 0, L, encode_think_src_as_9=True)"
            if "d4_wincats" in active
            else "            cats = tagger.tag_session_slice(ids_no_eos, 0, L)"
        )
        dp_src = _replace_once(
            dp_src,
            tag_anchor,
            tag_anchor + "\n"
            "            if is_res0:\n"
            f"                cats = cats + np.uint8({RES0_OFFSET})\n"
            "                res0_docs += 1\n"
            "                res0_toks += L",
            "w_res0_shift12",
        )
        dp_src = _replace_once(
            dp_src,
            "                    batch_items.append((body, hb, he, k))",
            "                    batch_items.append((body, hb, he, k, False))",
            "w_res0_bin_item",
        )
        dp_src = _replace_once(
            dp_src,
            "                        rec = json.loads(raw_ln)\n"
            "                        t = rec[\"text\"]\n"
            "                        body = t[bos_len:] if t.startswith(BOS_LITERAL) else t\n"
            "                        batch_items.append((body, True, True, ptr))",
            "                        rec = json.loads(raw_ln)\n"
            "                        rv = rec.get(\"resolved\") if isinstance(rec, dict) else None\n"
            "                        is_r0 = (rv is False) or (rv is not None and not isinstance(rv, bool) and int(rv) <= 0)\n"
            "                        t = rec[\"text\"]\n"
            "                        body = t[bos_len:] if t.startswith(BOS_LITERAL) else t\n"
            "                        batch_items.append((body, True, True, ptr, is_r0))",
            "w_res0_gz_item",
        )
        dp_src = _replace_once(
            dp_src,
            "        \"docs\": n_want,\n"
            "        \"tokens\": int(ends[-1]),",
            "        \"docs\": n_want,\n"
            "        \"tokens\": int(ends[-1]),\n"
            "        \"res0_docs\": int(res0_docs),\n"
            "        \"res0_tokens\": int(res0_toks),",
            "w_res0_task_ret",
        )
        dp_src = _replace_once(
            dp_src,
            "    if rank == 0:\n"
            "        os.makedirs(out_dir, exist_ok=True)\n"
            "        t_fit = time.perf_counter()\n"
            "        src_offs = np.load(os.path.join(train_dir, \"offsets.npy\"))",
            "    prim_scan_thr = None\n"
            "    prim_flags_box: list = [None]\n"
            "    if rank == 0:\n"
            "        os.makedirs(out_dir, exist_ok=True)\n"
            "        tmp_dir = tempfile.mkdtemp(prefix=\"nanotb_v2_store_\")\n"
            "        t_fit = time.perf_counter()\n"
            "        src_offs = np.load(os.path.join(train_dir, \"offsets.npy\"))\n"
            "        prim_gz = \"\"\n"
            "        for _fn in (\"sessions.jsonl.gz\", \"traces.jsonl.gz\"):\n"
            "            _cand_gz = os.path.join(train_dir, _fn)\n"
            "            if os.path.isfile(_cand_gz):\n"
            "                prim_gz = _cand_gz\n"
            "                break\n"
            "        if prim_gz and (not is_cpu_only or os.path.getsize(prim_gz) <= (64 << 20)):\n"
            "            n_prim_sess = len(src_offs)\n"
            "            def _bg_prim_res0():\n"
            "                prim_flags_box[0] = _scan_gz_res0_flags(prim_gz, n_prim_sess)\n"
            "            prim_scan_thr = threading.Thread(target=_bg_prim_res0, daemon=True)\n"
            "            prim_scan_thr.start()",
            "w_res0_prim_thr_start",
        )
        dp_src = _replace_once(
            dp_src,
            "        tmp_dir = tempfile.mkdtemp(prefix=\"nanotb_v2_store_\")\n"
            "        meta_bcast = [tmp_dir, fit_s]",
            "        meta_bcast = [tmp_dir, fit_s]",
            "w_res0_rm_dup_tmpdir",
        )
        dp_src = _replace_once(
            dp_src,
            "        all_stats = [x for sub_l in gathered_stats for x in sub_l]\n"
            "        dist.barrier()\n"
            "    else:\n"
            "        all_stats = my_stats\n"
            "\n"
            "    all_stats.sort(key=lambda x: int(x[\"sk\"]))",
            "        all_stats = [x for sub_l in gathered_stats for x in sub_l]\n"
            "    else:\n"
            "        all_stats = my_stats\n"
            "\n"
            "    all_stats.sort(key=lambda x: int(x[\"sk\"]))\n"
            "    prim_r0_meta = [0, 0]\n"
            "    if rank == 0 and prim_scan_thr is not None:\n"
            "        prim_scan_thr.join()\n"
            "        prim_flags = prim_flags_box[0]\n"
            "        if prim_flags is not None and len(sources) > 0 and sources[0][\"kind\"] == \"bin\":\n"
            "            offs_00 = np.load(os.path.join(tmp_dir, \"src_00.offs.npy\"))\n"
            "            sorted_lines_00 = per_source_plan[0][1]\n"
            "            if len(offs_00) > 0:\n"
            "                n_t0 = int(offs_00[-1, 1])\n"
            "                u8_00 = np.memmap(os.path.join(tmp_dir, \"src_00.u8\"), dtype=np.uint8, mode=\"r+\", shape=(n_t0,))\n"
            "                r0_d = 0\n"
            "                r0_t = 0\n"
            "                for k_i, orig_ii in enumerate(sorted_lines_00):\n"
            "                    ii = int(orig_ii)\n"
            "                    if ii < len(prim_flags) and bool(prim_flags[ii]):\n"
            "                        s_i, e_i = int(offs_00[k_i, 0]), int(offs_00[k_i, 1])\n"
            f"                        u8_00[s_i:e_i] += np.uint8({RES0_OFFSET})\n"
            "                        r0_d += 1\n"
            "                        r0_t += (e_i - s_i)\n"
            "                u8_00.flush()\n"
            "                del u8_00\n"
            "                prim_r0_meta = [r0_d, r0_t]\n"
            "    if use_ddp:\n"
            "        dist.broadcast_object_list(prim_r0_meta, src=0)\n"
            "        dist.barrier()\n"
            "    if len(all_stats) > 0 and len(sources) > 0 and sources[0][\"kind\"] == \"bin\":\n"
            "        all_stats[0][\"res0_docs\"] = int(prim_r0_meta[0])\n"
            "        all_stats[0][\"res0_tokens\"] = int(prim_r0_meta[1])",
            "w_res0_prim_join_shift12",
        )

    if "g3_fastprep" in active:
        dp_src = _replace_once(
            dp_src,
            "                    b_raw = b\"\".join(pb[int(t)] for t in body_ids)",
            "                    b_raw = b\"\".join(map(pb.__getitem__, body_ids.tolist()))",
            "g3_tagger_map_join",
        )
        dp_src = _replace_once(
            dp_src,
            "                decomp = shutil.which(\"pigz\") or shutil.which(\"gzip\")",
            "                decomp = shutil.which(\"pigz\")",
            "g3_prefer_pyarrow_gzip",
        )
        dp_src = _replace_once(
            dp_src,
            "                        raw_in = _pa.input_stream(gz_path, compression=\"gzip\")\n"
            "                        line_iter = enumerate(io.BufferedReader(raw_in, buffer_size=4 << 20))",
            "                        raw_in = _pa.input_stream(gz_path, compression=\"gzip\")\n"
            "                        line_iter = enumerate(io.BufferedReader(raw_in, buffer_size=8 << 20))",
            "g3_pyarrow_8mb_buf",
        )
        dp_src = _replace_once(
            dp_src,
            "                    if len(batch_items) >= 32:\n                        _flush_batch(ft, fc)",
            "                    if len(batch_items) >= 128:\n                        _flush_batch(ft, fc)",
            "g3_bin_batch128",
        )
        dp_src = _replace_once(
            dp_src,
            "                        if len(batch_items) >= 32:\n                            _flush_batch(ft, fc)",
            "                        if len(batch_items) >= 128:\n                            _flush_batch(ft, fc)",
            "g3_gz_batch128",
        )

    if "d2_cooldown" in active:
        tier_fn = '''def compute_dynamic_source_tiers(
    train_dir: str,
    sources: list[dict],
    src_dec: SourceDecoder | None = None,
    src_toks: np.ndarray | None = None,
    src_offs: np.ndarray | None = None,
    sample_lines: int = 24,
) -> list[int]:
    """Dynamically classify sources into 5 domain tiers (`0..4`) against `--data/train` with zero hardcoded names."""
    from concurrent.futures import ThreadPoolExecutor

    if not sources:
        return []
    if len(sources) == 1:
        return [4]

    prim_path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_path = p
            break

    prim_texts: list[str] = []
    if prim_path is not None:
        prim_objs = []
        for raw in _sample_gz_lines(prim_path, max(sample_lines, 32)):
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        use_res1 = bool(any(o.get("resolved") in (1, True) for o in prim_objs))
        for obj in prim_objs:
            if use_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if txt:
                prim_texts.append(txt)
    elif src_dec is not None and src_toks is not None and src_offs is not None and len(src_offs) > 0:
        n_probe = min(max(int(sample_lines), 32), int(len(src_offs)))
        step_idx = max(1, int(len(src_offs)) // n_probe)
        for idx in range(0, int(len(src_offs)), step_idx):
            if len(prim_texts) >= n_probe:
                break
            a, b = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            if b > a:
                txt, _, _ = src_dec.decode_body(src_toks, a, b)
                if txt:
                    prim_texts.append(txt)

    prim_tools: set[str] = set()
    prim_think = 0
    prim_tc_docs = 0
    for txt in prim_texts:
        if "<think>" in txt:
            prim_think += 1
        if "<tool_call>" in txt:
            prim_tc_docs += 1
            prim_tools.update(_TOOL_NAME_RE.findall(txt))

    n_prim = len(prim_texts)
    prim_think_rate = (prim_think / n_prim) if n_prim > 0 else 1.0
    prim_tc_rate = (prim_tc_docs / n_prim) if n_prim > 0 else 1.0
    require_think = bool(prim_think_rate >= 0.50)
    require_tool_call = bool(prim_tc_rate >= 0.50)

    def _score_one(s: dict) -> int:
        if int(s["sk"]) == 0:
            return 4
        gz_path = str(s.get("gz_path") or "")
        if not gz_path or not os.path.isfile(gz_path):
            return 0
        lines = _sample_gz_lines(gz_path, sample_lines)
        n_docs = 0
        n_res1 = 0
        n_think = 0
        n_tc_docs = 0
        tc_tot = 0
        tc_match = 0
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_docs += 1
            if obj.get("resolved") in (1, True):
                n_res1 += 1
            if "<think>" in txt:
                n_think += 1
            tcs = _TOOL_NAME_RE.findall(txt)
            if tcs:
                n_tc_docs += 1
                tc_tot += len(tcs)
                if prim_tools:
                    tc_match += sum(1 for t in tcs if t in prim_tools)
        if n_docs == 0:
            return 0
        think_ok = (not require_think) or ((n_think / n_docs) >= max(0.25, 0.50 * prim_think_rate))
        tc_ok = True
        if require_tool_call:
            tc_ok = (n_tc_docs > 0) and ((not prim_tools) or (tc_tot > 0 and (tc_match / tc_tot) >= 0.80))
        if not tc_ok:
            return 0
        if not think_ok:
            return 1
        return 3 if (n_res1 / n_docs) >= 0.95 else 2

    with ThreadPoolExecutor(max_workers=min(8, len(sources))) as ex:
        return list(ex.map(_score_one, sources))


'''
        dp_src = _replace_once(
            dp_src,
            "def _hash64_nonzero(b: bytes) -> int:",
            tier_fn + "def _hash64_nonzero(b: bytes) -> int:",
            "d2_tier_fn",
        )
        dp_src = _replace_once(
            dp_src,
            "    ctok = M.CopyTikTok.load(ctok_out_path)\n\n"
            "    is_smoke_lane = os.environ.get(\"NANOTB_SMOKE\") == \"1\"\n"
            "    eff_frac = min(frac, 0.02) if (is_smoke_lane and frac > 0.02) else frac\n"
            "    sources = discover_all_sources(train_dir, include_extra=(not is_cpu_only))\n",
            "    ctok = M.CopyTikTok.load(ctok_out_path)\n",
            "d2_rm_dup_sources",
        )
        dp_src = _replace_once(
            dp_src,
            "    ctok_out_path = os.path.join(out_dir, \"custom_tok.json\")\n",
            "    ctok_out_path = os.path.join(out_dir, \"custom_tok.json\")\n"
            "    is_smoke_lane = os.environ.get(\"NANOTB_SMOKE\") == \"1\"\n"
            "    eff_frac = min(frac, 0.02) if (is_smoke_lane and frac > 0.02) else frac\n"
            "    sources = discover_all_sources(train_dir, include_extra=(not is_cpu_only))\n",
            "d2_hoist_sources",
        )
        dp_src = _replace_once(
            dp_src,
            "        meta_bcast = [tmp_dir, fit_s]\n"
            "    else:\n"
            "        meta_bcast = [None, 0.0]",
            "        source_tiers = compute_dynamic_source_tiers(\n"
            "            train_dir, sources, src_dec=src_dec, src_toks=src_toks, src_offs=src_offs, sample_lines=24\n"
            "        )\n"
            "        meta_bcast = [tmp_dir, fit_s, source_tiers]\n"
            "    else:\n"
            "        meta_bcast = [None, 0.0, None]",
            "d2_bcast_tiers",
        )
        dp_src = _replace_once(
            dp_src,
            "    fit_s = float(meta_bcast[1])\n",
            "    fit_s = float(meta_bcast[1])\n"
            "    source_tiers = [int(x) for x in meta_bcast[2]]\n",
            "d2_unpack_tiers",
        )
        if "doc_pack" in active:
            tiered_pack_fn = '''
def build_packed_plan_tiered(lengths: np.ndarray, sess_tier: np.ndarray, T: int, seed: int):
    """Pure single-tier FFD + donor top-off window packing (`doc_pack` x `d2_cooldown`):
    - Packs each domain tier `t in (4, 3, 2, 1, 0)` independently with zero cross-tier bin mixing.
    - Retains 100% of `tier >= 1` (`--data/train` + target-harness) windows inside `target_n = sum(lengths) // T`.
    """
    total_toks = int(np.sum(lengths, dtype=np.int64))
    target_n = total_toks // T
    if target_n <= 0:
        raise RuntimeError(f"Stream tokens {total_toks} < seq_len {T}")

    min_fill = min(256, max(16, T // 64))
    cand_wins: list[list[tuple[int, int, int]]] = []
    n_segs = 0

    for tr in (4, 3, 2, 1, 0):
        ks = np.flatnonzero(sess_tier == tr)
        if len(ks) == 0:
            continue
        w0_full: list[tuple[int, int, int]] = []
        cont_pool: list[tuple[int, int, int]] = []
        eos_sub: list[tuple[int, int, int, int]] = []
        for k_np in ks:
            k = int(k_np)
            L = int(lengths[k])
            if L <= 0:
                continue
            if L == T:
                w0_full.append((k, 0, T))
            elif L < T:
                eos_sub.append((L, 0, k, 0))
            else:
                w0_full.append((k, 0, T))
                q, r = divmod(L, T)
                for m in range(1, q):
                    cont_pool.append((k, m * T, T))
                if r > 0:
                    eos_sub.append((r, 1, k, q * T))

        eos_sub.sort(key=lambda x: (-x[0], x[1]))
        M_seg = 1
        while M_seg < max(1, len(eos_sub)):
            M_seg <<= 1
        seg = np.full(2 * M_seg, T, dtype=np.int32)
        bins: list[list[tuple[int, int, int]]] = []
        bin_used: list[int] = []
        n_bins = 0
        for length, _, k, a in eos_sub:
            node = 1
            while node < M_seg:
                left = node << 1
                node = left if seg[left] >= length else (left + 1)
            b_idx = node - M_seg
            if b_idx >= n_bins:
                n_bins = b_idx + 1
                bins.append([])
                bin_used.append(0)
            bins[b_idx].append((k, a, length))
            u = bin_used[b_idx] + length
            bin_used[b_idx] = u
            seg[node] = T - u
            node >>= 1
            while node >= 1:
                lc = seg[node << 1]
                rc = seg[(node << 1) + 1]
                nw = lc if lc >= rc else rc
                if seg[node] == nw:
                    break
                seg[node] = nw
                node >>= 1

        inc_bins = [(T - u, bi) for bi, u in enumerate(bin_used) if T - u >= min_fill]
        inc_bins.sort(key=lambda x: -x[0])
        D_seg = 1
        while D_seg < max(1, len(inc_bins)):
            D_seg <<= 1
        d_seg = np.zeros(2 * D_seg, dtype=np.int32)
        donors: list[list[int]] = []
        n_donors = 0

        def _d_update(idx: int, val: int) -> None:
            nd = D_seg + idx
            d_seg[nd] = val
            nd >>= 1
            while nd >= 1:
                lc = d_seg[nd << 1]
                rc = d_seg[(nd << 1) + 1]
                nw = lc if lc >= rc else rc
                if d_seg[nd] == nw:
                    break
                d_seg[nd] = nw
                nd >>= 1

        leftover_slices: list[tuple[tuple[int, int, int], int]] = []
        for gap, bi in inc_bins:
            if d_seg[1] >= gap:
                node = 1
                while node < D_seg:
                    left = node << 1
                    node = left if d_seg[left] >= gap else (left + 1)
                di = node - D_seg
                dk, da, drem = donors[di]
                bins[bi].append((dk, da, gap))
                bin_used[bi] += gap
                new_rem = drem - gap
                donors[di] = [dk, da + gap, new_rem]
                _d_update(di, new_rem if new_rem >= min_fill else 0)
                if 0 < new_rem < min_fill:
                    leftover_slices.append(((dk, da + gap, new_rem), new_rem))
            elif cont_pool:
                dk, da, dlen = cont_pool.pop()
                bins[bi].append((dk, da, gap))
                bin_used[bi] += gap
                new_rem = dlen - gap
                if new_rem >= min_fill and n_donors < D_seg:
                    di = n_donors
                    n_donors += 1
                    donors.append([dk, da + gap, new_rem])
                    _d_update(di, new_rem)
                elif new_rem > 0:
                    leftover_slices.append(((dk, da + gap, new_rem), new_rem))

        donor_wins: list[tuple[list[tuple[int, int, int]], int]] = []
        for di in range(n_donors):
            dk, da, drem = donors[di]
            if drem >= min_fill:
                donor_wins.append(([(dk, da, drem)], drem))
        for sl, drem in leftover_slices:
            if drem > 0:
                donor_wins.append(([sl], drem))

        bin_order = sorted(range(n_bins), key=lambda i: -bin_used[i])
        donor_wins.sort(key=lambda x: -x[1])

        for item in w0_full:
            if len(cand_wins) >= target_n:
                break
            cand_wins.append([item])
            n_segs += 1
        for item in cont_pool:
            if len(cand_wins) >= target_n:
                break
            cand_wins.append([item])
            n_segs += 1
        for bi in bin_order:
            if len(cand_wins) >= target_n:
                break
            cand_wins.append(bins[bi])
            n_segs += len(bins[bi])
        for dw, _ in donor_wins:
            if len(cand_wins) >= target_n:
                break
            cand_wins.append(dw)
            n_segs += len(dw)
        if len(cand_wins) >= target_n:
            break

    if len(cand_wins) != target_n:
        raise RuntimeError(f"Packed tiered windows {len(cand_wins)} != target_n {target_n}")

    rng = np.random.default_rng(int(seed) + 104729)
    w_perm = rng.permutation(target_n)
    win_off = np.empty(target_n + 1, dtype=np.int64)
    seg_k = np.empty(n_segs, dtype=np.int32)
    seg_a = np.empty(n_segs, dtype=np.int32)
    seg_len = np.empty(n_segs, dtype=np.int32)
    win_off[0] = 0
    ptr = 0
    real_kept = 0
    for out_w, src_w in enumerate(w_perm):
        segs = cand_wins[int(src_w)]
        for k, a, ln in segs:
            seg_k[ptr] = k
            seg_a[ptr] = a
            seg_len[ptr] = ln
            real_kept += ln
            ptr += 1
        win_off[out_w + 1] = ptr
    return win_off, seg_k, seg_a, seg_len, int(real_kept)
'''
            dp_src = _replace_once(
                dp_src,
                "class FracInklingStream:",
                tiered_pack_fn + "\n\nclass FracInklingStream:",
                "d2_docpack_tiered_fn",
            )
            dp_src = _replace_once(
                dp_src,
                "        seg_len: np.ndarray,\n    ):",
                "        seg_len: np.ndarray,\n        src_tiers: list[int] | None = None,\n    ):",
                "d2_docpack_stream_sig",
            )
            dp_src = _replace_once(
                dp_src,
                "        if self.n <= 0:\n            raise RuntimeError(f\"Stream tokens {self.tokens} < seq_len {self.T}\")",
                "        if self.n <= 0:\n            raise RuntimeError(f\"Stream tokens {self.tokens} < seq_len {self.T}\")\n"
                "        self.src_tiers = list(src_tiers) if src_tiers is not None else None\n"
                "        if src_tiers is not None and len(src_tiers) > 0:\n"
                "            src_tiers_u8 = np.asarray(src_tiers, dtype=np.uint8)\n"
                "            sess_tier = src_tiers_u8[self.src]\n"
                "            self.win_tier = sess_tier[self.seg_k[self.win_off[:-1]]].astype(np.uint8)\n"
                "        else:\n"
                "            self.win_tier = np.full(self.n, 4, dtype=np.uint8)",
                "d2_docpack_win_tier",
            )
            dp_src = _replace_once(
                dp_src,
                "        win_off, seg_k, seg_a, seg_len, real_kept = build_packed_plan(stream_len, T=T, seed=int(seed))",
                "        sess_tier_r0 = np.asarray(source_tiers, dtype=np.uint8)[stream_src]\n"
                "        win_off, seg_k, seg_a, seg_len, real_kept = build_packed_plan_tiered(stream_len, sess_tier_r0, T=T, seed=int(seed))",
                "d2_docpack_call_tiered",
            )
            dp_src = _replace_once(
                dp_src,
                "        seg_len=seg_len,\n    )",
                "        seg_len=seg_len,\n        src_tiers=source_tiers,\n    )",
                "d2_docpack_pass_tiers",
            )
        else:
            dp_src = _replace_once(
                dp_src,
                "        total_universe_sessions: int,\n    ):",
                "        total_universe_sessions: int,\n        src_tiers: list[int] | None = None,\n    ):",
                "d2_flat_stream_sig",
            )
            dp_src = _replace_once(
                dp_src,
                "        if self.n <= 0:\n            raise RuntimeError(f\"Stream tokens {self.tokens} < seq_len {self.T}\")",
                "        if self.n <= 0:\n            raise RuntimeError(f\"Stream tokens {self.tokens} < seq_len {self.T}\")\n"
                "        self.src_tiers = list(src_tiers) if src_tiers is not None else None\n"
                "        if src_tiers is not None and len(src_tiers) > 0:\n"
                "            src_tiers_u8 = np.asarray(src_tiers, dtype=np.uint8)\n"
                "            sess_tier = src_tiers_u8[self.src]\n"
                "            w_idx = np.arange(self.n, dtype=np.int64)\n"
                "            k_lo = np.searchsorted(self.cum, w_idx * self.T, \"right\") - 1\n"
                "            k_hi = np.searchsorted(self.cum, (w_idx + 1) * self.T - 1, \"right\") - 1\n"
                "            self.win_tier = np.minimum(sess_tier[k_lo], sess_tier[k_hi]).astype(np.uint8)\n"
                "        else:\n"
                "            self.win_tier = np.full(self.n, 4, dtype=np.uint8)",
                "d2_flat_win_tier",
            )
            dp_src = _replace_once(
                dp_src,
                "    stream = FracInklingStream(\n"
                "        tok_mmaps=tok_mmaps,\n"
                "        cat_mmaps=cat_mmaps,\n"
                "        start=stream_start,\n"
                "        length=stream_len,\n"
                "        src=stream_src,\n"
                "        T=T,\n"
                "        total_universe_sessions=N_sess,\n"
                "    )",
                "    src_tiers_arr = np.asarray(source_tiers, dtype=np.uint8)\n"
                "    tier_order = np.argsort(src_tiers_arr[stream_src], kind=\"mergesort\")\n"
                "    stream_src = np.ascontiguousarray(stream_src[tier_order])\n"
                "    stream_start = np.ascontiguousarray(stream_start[tier_order])\n"
                "    stream_len = np.ascontiguousarray(stream_len[tier_order])\n"
                "    stream = FracInklingStream(\n"
                "        tok_mmaps=tok_mmaps,\n"
                "        cat_mmaps=cat_mmaps,\n"
                "        start=stream_start,\n"
                "        length=stream_len,\n"
                "        src=stream_src,\n"
                "        T=T,\n"
                "        total_universe_sessions=N_sess,\n"
                "        src_tiers=source_tiers,\n"
                "    )",
                "d2_flat_sort_and_pass",
            )
        dp_src = _replace_once(
            dp_src,
            "        \"source_names\": [s[\"name\"] for s in sources],\n",
            "        \"source_names\": [s[\"name\"] for s in sources],\n"
            "        \"source_tiers\": source_tiers,\n"
            "        \"window_tier_counts\": [int(np.sum(stream.win_tier == t)) for t in range(5)],\n",
            "d2_prep_info_tiers",
        )

    need_seg_hooks = ("d4_wincopyfix" in active) or ("d4_wincats" in active) or ("d5_cropwarm" in active) or ("d5b_cw12" in active)
    if need_seg_hooks:
        c6_r0 = 6 + RES0_OFFSET   # 18
        c7_r0 = 7 + RES0_OFFSET   # 19
        c8_r0 = 8 + RES0_OFFSET   # 20
        c9_r0 = 9 + RES0_OFFSET   # 21
        r0_lim = 2 * RES0_OFFSET  # 24
        helper_code = f'''
def _retag_left_cropped_c7_inplace(
    seg_ids: np.ndarray, seg_cats: np.ndarray, canon_lut: np.ndarray, eos_id: int, gut_tables: tuple | None = None
) -> None:
    """Vectorized orphan cat-7/{c7_r0} -> cat-6/{c6_r0} promotion (sr-26 #8168047), trailing eos_id excluded."""
    n_raw = len(seg_ids)
    if n_raw <= 0:
        return
    L = (n_raw - 1) if (eos_id >= 0 and int(seg_ids[n_raw - 1]) == eos_id) else n_raw
    if L <= 0:
        return
    sub_ids = seg_ids[:L]
    sub_cats = seg_cats[:L]
    c7_pos = np.flatnonzero((sub_cats == 7) | (sub_cats == {c7_r0}))
    if len(c7_pos) == 0:
        return
    if c7_pos[0] == 0:
        sub_cats[0] -= np.uint8(1)
        c7_pos = c7_pos[1:]
        if len(c7_pos) == 0:
            return
    if L < 2:
        sub_cats[c7_pos] -= np.uint8(1)
        return
    if gut_tables is not None:
        bg = _build_bg_canon_2gram(np.asarray(sub_ids, dtype=np.int64), canon_lut, gut_tables)
    else:
        c_ids = canon_lut[sub_ids]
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
    orph = c7_pos[first_q[inv] >= i_arg]
    if len(orph) > 0:
        sub_cats[orph] -= np.uint8(1)


def _recalibrate_segment_cats_inplace(
    seg_t: np.ndarray,
    seg_c: np.ndarray,
    a: int,
    take: int,
    full_L: int,
    canon_lut: np.ndarray,
    v_canon: int,
    eos_id: int,
    gut_tables: tuple | None = None,
) -> None:
    """Window-local D4 cat 7->6 and forwardless cat 8/9->0/3 recalibration (sr-45 #dacab75, RES0_OFFSET={RES0_OFFSET} aware)."""
    if a == 0 and take == full_L:
        m9 = (seg_c == 9) | (seg_c == {c9_r0})
        if np.any(m9):
            seg_c[m9] -= np.uint8(1)
        return
    m = (take - 1) if (take > 0 and eos_id >= 0 and int(seg_t[take - 1]) == eos_id) else take
    if m < 2:
        if m == 1:
            v0 = int(seg_c[0])
            if v0 < {r0_lim}:
                b0 = v0 % {RES0_OFFSET}
                o0 = (v0 // {RES0_OFFSET}) * {RES0_OFFSET}
                if b0 == 7:
                    seg_c[0] = o0 + 6
                elif b0 == 8:
                    seg_c[0] = o0 + 0
                elif b0 == 9:
                    seg_c[0] = o0 + 3
        if m < take:
            mt9 = (seg_c[m:] == 9) | (seg_c[m:] == {c9_r0})
            if np.any(mt9):
                seg_c[m:][mt9] -= np.uint8(1)
        return
    if a > 0 and (seg_c[0] == 7 or seg_c[0] == {c7_r0}):
        seg_c[0] -= np.uint8(1)
    c_sub = seg_c[:m]
    c1 = c_sub[1:]
    arg_pos = np.flatnonzero((c1 == 6) | (c1 == 7) | (c1 == {c6_r0}) | (c1 == {c7_r0})) + 1
    if len(arg_pos) == 0:
        m8 = (c_sub == 8) | (c_sub == {c8_r0})
        if np.any(m8):
            c_sub[m8] -= np.uint8(8)
        m9 = (c_sub == 9) | (c_sub == {c9_r0})
        if np.any(m9):
            c_sub[m9] -= np.uint8(6)
        if m < take:
            mt9 = (seg_c[m:] == 9) | (seg_c[m:] == {c9_r0})
            if np.any(mt9):
                seg_c[m:][mt9] -= np.uint8(1)
        return

    i_arg = arg_pos - 1
    if gut_tables is not None:
        bg_all = _build_bg_canon_2gram(np.asarray(seg_t[:m], dtype=np.int64), canon_lut, gut_tables)
        arg_keys = bg_all[i_arg]
        uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
        U = len(uniq_keys)
        idx_all = np.searchsorted(uniq_keys, bg_all)
        hit_all = (idx_all < U) & (uniq_keys[np.minimum(idx_all, U - 1)] == bg_all)
        q_c = np.flatnonzero(hit_all)
        u_c = idx_all[q_c]
    else:
        canon_ids = canon_lut[seg_t[:m]]
        c_a0 = canon_ids[i_arg]
        c_a1 = canon_ids[arg_pos]
        arg_keys = (c_a0 << 16) | c_a1
        uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
        U = len(uniq_keys)

        pres0 = np.zeros(v_canon, dtype=bool)
        pres1 = np.zeros(v_canon, dtype=bool)
        pres0[c_a0] = True
        pres1[c_a1] = True
        cand_q = np.flatnonzero(pres0[canon_ids[:-1]] & pres1[canon_ids[1:]])
        if len(cand_q) > 0:
            cand_bg = (canon_ids[cand_q] << 16) | canon_ids[cand_q + 1]
            idx_c = np.searchsorted(uniq_keys, cand_bg)
            hit = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == cand_bg)
            q_c = cand_q[hit]
            u_c = idx_c[hit]
        else:
            q_c = np.empty(0, dtype=np.int64)
            u_c = np.empty(0, dtype=np.int64)

    if a > 0:
        first_q = np.full(U, m + 1, dtype=np.int64)
        if len(q_c) > 0:
            np.minimum.at(first_q, u_c, q_c)
        no_ante = first_q[inv_arg] >= i_arg
        if np.any(no_ante):
            op = arg_pos[no_ante]
            op7 = op[(seg_c[op] == 7) | (seg_c[op] == {c7_r0})]
            if len(op7) > 0:
                seg_c[op7] -= np.uint8(1)

    has_src = (c_sub == 8) | (c_sub == 9) | (c_sub == {c8_r0}) | (c_sub == {c9_r0})
    if np.any(has_src):
        last_i_arg = np.full(U, -1, dtype=np.int64)
        np.maximum.at(last_i_arg, inv_arg, i_arg)
        occ_u = np.bincount(u_c, minlength=U)
        rare_u = occ_u <= 24
        keep = np.zeros(m, dtype=bool)
        if len(q_c) > 0:
            vqc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
            keep[vqc] = True
            keep[vqc + 1] = True
        drop = has_src & (~keep)
        if np.any(drop):
            d8 = drop & ((c_sub == 8) | (c_sub == {c8_r0}))
            if np.any(d8):
                c_sub[d8] -= np.uint8(8)
            d9 = drop & ((c_sub == 9) | (c_sub == {c9_r0}))
            if np.any(d9):
                c_sub[d9] -= np.uint8(6)
        k9 = (c_sub == 9) | (c_sub == {c9_r0})
        if np.any(k9):
            c_sub[k9] -= np.uint8(1)
    if m < take:
        mt9 = (seg_c[m:] == 9) | (seg_c[m:] == {c9_r0})
        if np.any(mt9):
            seg_c[m:][mt9] -= np.uint8(1)


def _mask_cropped_prefix_nonargs_inplace(
    seg_ids: np.ndarray,
    seg_cats: np.ndarray,
    T: int,
    tc_open_id: int | None,
    tc_close_id: int | None,
) -> None:
    """Cropped-prefix non-(6,7,{c6_r0},{c7_r0}) + severed mid-<tool_call> warmup masking to CAT_MASKED={CAT_MASKED} (sr-50 #fa45473)."""
    warm_hi = min(len(seg_cats), max(0, T // 8))
    if warm_hi > 1:
        sub_c = seg_cats[1:warm_hi]
        keep_arg = (sub_c == 6) | (sub_c == 7) | (sub_c == {c6_r0}) | (sub_c == {c7_r0})
        sub_c[~keep_arg] = {CAT_MASKED}
        if tc_open_id is not None and tc_close_id is not None:
            sub_t = seg_ids[:warm_hi]
            opens = np.flatnonzero(sub_t == tc_open_id)
            closes = np.flatnonzero(sub_t == tc_close_id)
            first_open = int(opens[0]) if len(opens) > 0 else warm_hi
            first_close = int(closes[0]) if len(closes) > 0 else -1
            if (first_close >= 0 and first_close < first_open) or len(opens) == 0:
                cut = min(warm_hi, (first_close + 1) if first_close >= 0 else warm_hi)
                if cut > 1:
                    seg_cats[1:cut] = {CAT_MASKED}
'''
        dp_src = _replace_once(
            dp_src,
            "class FracInklingStream:",
            helper_code + "\n\nclass FracInklingStream:",
            "seg_helpers",
        )
        if "doc_pack" in active:
            dp_src = _replace_once(
                dp_src,
                "        self.seg_len = seg_len\n",
                "        self.seg_len = seg_len\n"
                "        self.canon_lut = None\n"
                "        self.v_canon = 0\n"
                "        self.gut_tables = None\n"
                "        self.tc_open_id = None\n"
                "        self.tc_close_id = None\n",
                "doc_pack_init_hooks",
            )
            seg_post = []
            if "d4_wincats" in active:
                seg_post.append(
                    "            if self.canon_lut is not None:\n"
                    "                _recalibrate_segment_cats_inplace(out_t[pos : pos + ln], out_c[pos : pos + ln], a, ln, int(self.len[k]), self.canon_lut, self.v_canon, self.eos_id, self.gut_tables)"
                )
            elif "d4_wincopyfix" in active:
                seg_post.append(
                    "            if a > 0 and self.canon_lut is not None:\n"
                    "                _retag_left_cropped_c7_inplace(out_t[pos : pos + ln], out_c[pos : pos + ln], self.canon_lut, self.eos_id, self.gut_tables)"
                )
            if "d5_cropwarm" in active:
                seg_post.append(
                    "            if a > 0:\n"
                    "                _mask_cropped_prefix_nonargs_inplace(out_t[pos : pos + ln], out_c[pos : pos + ln], self.T, self.tc_open_id, self.tc_close_id)"
                )
            elif "d5b_cw12" in active:
                seg_post.append(
                    "            if a > 0 and ln > 1:\n"
                    f"                out_c[pos + 1 : pos + 1 + min(ln - 1, self.T // 12)] = {CAT_MASKED}"
                )
            dp_src = _replace_once(
                dp_src,
                "            out_t[pos : pos + ln] = self.toks[sk][s0 : s0 + ln]\n"
                "            out_c[pos : pos + ln] = self.cats[sk][s0 : s0 + ln]\n"
                "            pos += ln",
                "            out_t[pos : pos + ln] = self.toks[sk][s0 : s0 + ln]\n"
                "            out_c[pos : pos + ln] = self.cats[sk][s0 : s0 + ln]\n"
                + "\n".join(seg_post)
                + "\n            pos += ln",
                "doc_pack_seg_hooks",
            )
        else:
            dp_src = _replace_once(
                dp_src,
                "        self.n = self.tokens // self.T\n",
                "        self.n = self.tokens // self.T\n"
                "        self.canon_lut = None\n"
                "        self.v_canon = 0\n"
                "        self.gut_tables = None\n"
                "        self.eos_id = -1\n"
                "        self.tc_open_id = None\n"
                "        self.tc_close_id = None\n",
                "flat_init_hooks",
            )
            flat_post = []
            if "d4_wincats" in active:
                flat_post.append(
                    "            if self.canon_lut is not None:\n"
                    "                _recalibrate_segment_cats_inplace(out_t[dst0 : dst0 + take], out_c[dst0 : dst0 + take], a, take, int(self.len[k]), self.canon_lut, self.v_canon, self.eos_id, self.gut_tables)"
                )
            elif "d4_wincopyfix" in active:
                flat_post.append(
                    "            if dst0 == 0 and a > 0 and self.canon_lut is not None:\n"
                    "                _retag_left_cropped_c7_inplace(out_t[:take], out_c[:take], self.canon_lut, self.eos_id, self.gut_tables)"
                )
            if "d5_cropwarm" in active:
                flat_post.append(
                    "            if dst0 == 0 and a > 0:\n"
                    "                _mask_cropped_prefix_nonargs_inplace(out_t[:take], out_c[:take], self.T, self.tc_open_id, self.tc_close_id)"
                )
            elif "d5b_cw12" in active:
                flat_post.append(
                    "            if dst0 == 0 and a > 0 and take > 1:\n"
                    f"                out_c[1 : 1 + min(take - 1, self.T // 12)] = {CAT_MASKED}"
                )
            dp_src = _replace_once(
                dp_src,
                "            out_t[dst0 : dst0 + take] = self.toks[sk][s0 : s0 + take]\n"
                "            out_c[dst0 : dst0 + take] = self.cats[sk][s0 : s0 + take]\n"
                "            pos += take",
                "            out_t[dst0 : dst0 + take] = self.toks[sk][s0 : s0 + take]\n"
                "            out_c[dst0 : dst0 + take] = self.cats[sk][s0 : s0 + take]\n"
                + "\n".join(flat_post)
                + "\n            pos += take",
                "flat_seg_hooks",
            )

    with open(os.path.join(out_dir, "data_prep.py"), "w", encoding="utf-8") as f:
        f.write(dp_src)

    # --- 2. lexical.py (exact sr-48 #265e367 _TRIM_PUNCT, composes on stock OR G2b lexical.py) ---
    if "lex_idcore" in active:
        with open(os.path.join(out_dir, "lexical.py"), "r", encoding="utf-8") as f:
            lx_src = f.read()
        lx_src = _replace_once(
            lx_src,
            "_DIGIT_RE = re.compile(rb\"[0-9]\")\n",
            "_DIGIT_RE = re.compile(rb\"[0-9]\")\n"
            "_TRIM_PUNCT = b\".,/:;!?()[]{}<>='\\\"+-*&|^~@$#`\\r\\n\\t\\\\\"\n",
            "lex_idcore_trim_const",
        )
        lx_src = _replace_once(
            lx_src,
            "        else:\n"
            "            keys = ((0, c), (1, c), (2, c))",
            "        else:\n"
            "            core = norm.strip(_TRIM_PUNCT)\n"
            "            if len(core) >= 2 and _ALNUM_RE.fullmatch(core) and len(core.strip(b\"_\")) >= 2:\n"
            "                numerical = _DIGIT_RE.sub(b\"#\", core)\n"
            "                keys = ((0, core), (1, numerical[:3]), (2, numerical[-3:]))\n"
            "            else:\n"
            "                keys = ((0, c), (1, c), (2, c))",
            "lex_idcore_else_branch",
        )
        with open(os.path.join(out_dir, "lexical.py"), "w", encoding="utf-8") as f:
            f.write(lx_src)

    # --- 3. optim_zero1.py (FP32 spherical avg export if O1 or O1b active) ---
    if "o1_swa_sph05" in active or "o1b_pema_sph075" in active:
        with open(os.path.join(out_dir, "optim_zero1.py"), "r", encoding="utf-8") as f:
            oz_src = f.read()
        oz_src = _replace_once(
            oz_src,
            "    def export_folded_eval_state_dict(self, use_ema_slow: bool = False) -> dict | None:\n"
            "        \"\"\"Gathers FP32 master weights (or `ema_slow` if requested & available) into a rank-0 CPU `state_dict`\n"
            "        with `DualSurface` folded into cloned `embed.weight` and `lm_head.weight`, WITHOUT mutating live training state!\n"
            "        \"\"\"\n"
            "        use_dist = dist.is_initialized() and self.world > 1\n"
            "        is_gloo = use_dist and dist.get_backend() == \"gloo\"\n"
            "\n"
            "        use_ema = bool(use_ema_slow and self.ema_n >= 1 and self.ema_slow_P_sh is not None)\n"
            "        P_src = self.ema_slow_P_sh if use_ema else self.P_sh\n"
            "        head_src = self.ema_slow_head_sh if use_ema else self.head_sh\n"
            "        adam_src = self.ema_slow_adam if use_ema else [p.detach().float() for p in self.adam_params]",
            "    def export_folded_eval_state_dict(self, use_ema_slow: bool = False, avg_kind: str = \"final\") -> dict | None:\n"
            "        \"\"\"Gathers FP32 master or spherical SWA/PEMA weights into rank-0 CPU `state_dict` without BF16 loss.\"\"\"\n"
            "        use_dist = dist.is_initialized() and self.world > 1\n"
            "        is_gloo = use_dist and dist.get_backend() == \"gloo\"\n"
            "        sph_ref_P = None\n"
            "        sph_ref_h = None\n"
            "        if avg_kind == \"swa_sph05\" and self.swa_n >= 1 and self.swa_P_sh is not None:\n"
            "            P_src = {k: 0.5 * self.swa_P_sh[k] + 0.5 * self.P_sh[k] for k in self.P_sh}\n"
            "            head_src = 0.5 * self.swa_head_sh + 0.5 * self.head_sh\n"
            "            adam_src = [0.5 * a + 0.5 * p.detach().float() for a, p in zip(self.swa_adam, self.adam_params)]\n"
            "            sph_ref_P, sph_ref_h = self.P_sh, self.head_sh\n"
            "        elif avg_kind == \"ema_slow_sph075\" and self.ema_n >= 1 and self.ema_slow_P_sh is not None:\n"
            "            P_src = {k: 0.75 * self.ema_slow_P_sh[k] + 0.25 * self.P_sh[k] for k in self.P_sh}\n"
            "            head_src = 0.75 * self.ema_slow_head_sh + 0.25 * self.head_sh\n"
            "            adam_src = [0.75 * a + 0.25 * p.detach().float() for a, p in zip(self.ema_slow_adam, self.adam_params)]\n"
            "            sph_ref_P, sph_ref_h = self.P_sh, self.head_sh\n"
            "        else:\n"
            "            use_ema = bool(use_ema_slow and self.ema_n >= 1 and self.ema_slow_P_sh is not None)\n"
            "            P_src = self.ema_slow_P_sh if use_ema else self.P_sh\n"
            "            head_src = self.ema_slow_head_sh if use_ema else self.head_sh\n"
            "            adam_src = self.ema_slow_adam if use_ema else [p.detach().float() for p in self.adam_params]\n"
            "        if sph_ref_P is not None:\n"
            "            P_normed = {}\n"
            "            for key, sh_t in P_src.items():\n"
            "                n_ref = torch.linalg.matrix_norm(sph_ref_P[key], keepdim=True).clamp(min=1e-10)\n"
            "                n_cur = torch.linalg.matrix_norm(sh_t, keepdim=True).clamp(min=1e-10)\n"
            "                P_normed[key] = sh_t * (n_ref / n_cur)\n"
            "            P_src = P_normed\n"
            "        if sph_ref_h is not None:\n"
            "            sq = torch.stack((sph_ref_h.double().square().sum(), head_src.double().square().sum()))\n"
            "            if use_dist:\n"
            "                dist.all_reduce(sq, op=dist.ReduceOp.SUM)\n"
            "            head_src = head_src * (sq[0].clamp(min=1e-24).sqrt() / sq[1].clamp(min=1e-24).sqrt()).float()",
            "oz_fp32_sph_export",
        )
        with open(os.path.join(out_dir, "optim_zero1.py"), "w", encoding="utf-8") as f:
            f.write(oz_src)

    # --- 4. train.py ---
    with open(os.path.join(out_dir, "train.py"), "r", encoding="utf-8") as f:
        tr_src = f.read()

    if "forge_rareid" in active:
        tr_src = _replace_once(
            tr_src,
            "import queue\n",
            "import queue\nimport re\n",
            "forge_import_re",
        )

    if "gutter_indent" in active:
        tr_src = _replace_once(
            tr_src,
            "        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)",
            "        _, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)\n"
            "        phi_arr, canon_tag_lut, is_nl_gutter_arr, is_ws_indent_arr, ws_escnl_arr, ws_c0_arr, ws_cl_arr = DP.build_gutter_indent_tables(\n"
            "            ctok, ctok.vocab_size\n"
            "        )",
            "gutter_indent_train_tables",
        )

    if "d2_cooldown" in active:
        cd_helpers = '''
def build_cooldown_window_order(stream: DP.FracInklingStream, B: int, data_seed: int) -> np.ndarray:
    """Bijective 1-pass domain-annealed WSD window permutation (`D2`, sr-28 #5262eb8)."""
    n = int(stream.n)
    b_step = max(1, int(B))
    if n <= 1:
        return np.arange(n, dtype=np.int32)
    rng = np.random.default_rng(int(data_seed))
    win_tier = getattr(stream, "win_tier", None)
    n_used = (n // b_step) * b_step
    if win_tier is None or len(np.unique(win_tier)) <= 1 or n_used == 0:
        return rng.permutation(n).astype(np.int32)

    rem = n - n_used
    perm_all = rng.permutation(n)
    if rem > 0:
        by_tier = perm_all[np.argsort(win_tier[perm_all], kind="mergesort")]
        tail_wids = by_tier[:rem]
        active_wids = by_tier[rem:]
    else:
        tail_wids = np.empty(0, dtype=np.int64)
        active_wids = perm_all

    tiers = win_tier[active_wids]
    u_phase = rng.random(n_used)
    u_pos = rng.random(n_used)
    keys = np.empty(n_used, dtype=np.float64)

    m0 = tiers == 0
    m0_e = m0 & (u_phase < 0.90)
    m0_l = m0 & (~m0_e)
    keys[m0_e] = 0.72 * u_pos[m0_e]
    keys[m0_l] = 0.72 + 0.09 * (1.0 - np.sqrt(1.0 - u_pos[m0_l]))

    m1 = tiers == 1
    m1_e = m1 & (u_phase < 0.30)
    m1_l = m1 & (~m1_e)
    keys[m1_e] = 0.75 * u_pos[m1_e]
    keys[m1_l] = 0.75 + 0.14 * u_pos[m1_l]

    m2 = tiers == 2
    m2_e = m2 & (u_phase < 0.22)
    m2_l = m2 & (~m2_e)
    keys[m2_e] = 0.76 * u_pos[m2_e]
    keys[m2_l] = 0.80 + 0.188 * u_pos[m2_l]

    m3 = tiers == 3
    m3_e = m3 & (u_phase < 0.15)
    m3_l = m3 & (~m3_e)
    keys[m3_e] = 0.76 * u_pos[m3_e]
    keys[m3_l] = 0.84 + 0.16 * np.sqrt(u_pos[m3_l])

    m4 = tiers >= 4
    m4_e = m4 & (u_phase < 0.15)
    m4_l = m4 & (~m4_e)
    keys[m4_e] = 0.76 * u_pos[m4_e]
    keys[m4_l] = 0.85 + 0.15 * np.sqrt(u_pos[m4_l])

    ordered_active = active_wids[np.argsort(keys, kind="mergesort")]
    ordered_active = rng.permuted(ordered_active.reshape(-1, b_step), axis=1).reshape(-1)
    return np.concatenate([ordered_active, tail_wids]).astype(np.int32)


def summarize_cooldown_schedule(stream: DP.FracInklingStream, win_order: np.ndarray, B: int) -> dict:
    n_used = (int(stream.n) // max(1, int(B))) * max(1, int(B))
    if n_used <= 0 or getattr(stream, "win_tier", None) is None:
        return {}
    tr = stream.win_tier[win_order[:n_used]]
    out = {}
    for label, lo_f, hi_f in (
        ("trunk_00_78", 0.0, 0.78),
        ("ramp_78_84", 0.78, 0.84),
        ("cool_84_91", 0.84, 0.91),
        ("cool_91_100", 0.91, 1.00),
        ("tail_96_100", 0.96, 1.00),
    ):
        i0, i1 = int(round(lo_f * n_used)), int(round(hi_f * n_used))
        seg = tr[i0:i1]
        if len(seg) > 0:
            out[label] = {
                "tc_match_frac": round(float(np.mean(seg >= 1)), 4),
                "full_schema_frac": round(float(np.mean(seg >= 2)), 4),
                "gold_frac": round(float(np.mean(seg >= 3)), 4),
                "prim_frac": round(float(np.mean(seg >= 4)), 4),
            }
    return out
'''
        tr_src = _replace_once(
            tr_src,
            "class InklingLoader:",
            cd_helpers + "\n\nclass InklingLoader:",
            "d2_train_helpers",
        )
        tr_src = _replace_once(
            tr_src,
            "    def __init__(self, stream: DP.FracInklingStream, B: int, rank: int, world: int, data_seed: int, start_step: int, pin: bool = True):\n"
            "        self.st = stream\n"
            "        self.n = stream.n\n"
            "        rng = np.random.default_rng(data_seed)\n"
            "        if self.n == 1:\n"
            "            self.a, self.b = 1, 0\n"
            "        else:\n"
            "            while True:\n"
            "                a = int(rng.integers(1, self.n))\n"
            "                if math.gcd(a, self.n) == 1:\n"
            "                    break\n"
            "            self.a, self.b = a, int(rng.integers(0, self.n))",
            "    def __init__(self, stream: DP.FracInklingStream, B: int, rank: int, world: int, data_seed: int, start_step: int, pin: bool = True, win_order: np.ndarray | None = None):\n"
            "        self.st = stream\n"
            "        self.n = stream.n\n"
            "        self.win_order = win_order if win_order is not None else build_cooldown_window_order(stream, int(B), int(data_seed))",
            "d2_loader_init",
        )
        tr_src = _replace_once(
            tr_src,
            "    def wid(self, i: int) -> int:\n"
            "        return (self.a * (i % self.n) + self.b) % self.n",
            "    def wid(self, i: int) -> int:\n"
            "        return int(self.win_order[i % self.n])",
            "d2_loader_wid",
        )
        tr_src = _replace_once(
            tr_src,
            "        # Untimed Triton/Inductor compile warmup (`lr=0`), restoring exact initial weights before `clock.init()`\n",
            "        win_order = build_cooldown_window_order(stream, B, 42 + args.seed)\n\n"
            "        # Untimed Triton/Inductor compile warmup (`lr=0`), restoring exact initial weights before `clock.init()`\n",
            "d2_build_win_order",
        )
        tr_src = _replace_once(
            tr_src,
            "            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)",
            "            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True, win_order=win_order)",
            "d2_warm_loader",
        )
        tr_src = _replace_once(
            tr_src,
            "                \"prep\": {k: v for k, v in prep_info.items() if k != \"tmp_dir\"},\n",
            "                \"prep\": {k: v for k, v in prep_info.items() if k != \"tmp_dir\"},\n"
            "                \"cooldown_curriculum\": summarize_cooldown_schedule(stream, win_order, B),\n",
            "d2_plan_summary",
        )
        tr_src = _replace_once(
            tr_src,
            "        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == \"cuda\"))",
            "        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == \"cuda\"), win_order=win_order)",
            "d2_main_loader",
        )

    # Universal 26-slot category LUTs (`0..11` normal, `12..23` is_res0 (+12), `24=CAT_MASKED`, `25=CAT_PAD`)
    wr_expr = "0.16" if "w_res0" in active else "1.0"
    if "k6_flat_ce" in active:
        new_luts = (
            f"        wr = {wr_expr}\n"
            "        # Slots: 0..11 normal (9=think_src, 10=dead_resp, 11=dead_think), 12..23 is_res0, 24=CAT_MASKED, 25=CAT_PAD\n"
            "        w_dead_lut = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0 * wr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_hyg_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0 * wr, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_ctx_lut = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0 * wr, 1.0 * wr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0 * wr, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 * wr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 * wr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.50 * wr, 1.00 * wr, 1.00 * wr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True, True, False, False, True, False, True, True, False, False, False, False, True, True, False, False, False, False], dtype=torch.bool, device=device)\n"
            "        args_mask_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)"
        )
    else:
        new_luts = (
            f"        wr = {wr_expr}\n"
            "        # Slots: 0..11 normal (9=think_src, 10=dead_resp, 11=dead_think), 12..23 is_res0, 24=CAT_MASKED, 25=CAT_PAD\n"
            "        w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.11, 0.0, 0.0, 0.20 * wr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_hyg_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.11, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.11, 0.20 * wr, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.28, 0.0, w_reply * wr, w_tc_shell * wr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42, 0.42, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42, 0.42 * wr, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, wr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, wr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.50 * wr, 1.00 * wr, 1.00 * wr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True, True, False, False, True, False, True, True, False, False, False, False, True, True, False, False, False, False], dtype=torch.bool, device=device)\n"
            "        args_mask_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)"
        )
    tr_src = _replace_once(
        tr_src,
        "        w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
        "        w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
        "        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)\n"
        "        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
        "        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)\n"
        "        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)\n"
        "        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)",
        new_luts,
        "train_luts_26",
    )
    tr_src = _replace_once(
        tr_src,
        "                a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf",
        "                a_mask_m = args_mask_lut.index_select(0, cat_idx) * vf",
        "train_amask_lut",
    )

    hyg_expr = "min(1.0, max(0.0, (t_frac - 0.75) / 0.10))" if "d9_hygiene" in active else "1.0"
    if "k6_flat_ce" in active:
        tr_src = _replace_once(
            tr_src,
            "            w_lut_cur = (\n"
            "                af_dead * w_dead_lut\n"
            "                + af_cur * w_ctx_lut\n"
            "                + af_src * w_src_lut\n"
            "                + w6_cur * w_synth_lut\n"
            "                + w7_cur * w_copy_lut\n"
            "            )",
            f"            hyg_unmask = {hyg_expr}\n"
            "            w_lut_cur = w_dead_lut + hyg_unmask * w_hyg_lut + w_ctx_lut + w_src_lut + w_synth_lut + w_copy_lut",
            "k6_flat_wlut",
        )
    else:
        tr_src = _replace_once(
            tr_src,
            "            w_lut_cur = (\n"
            "                af_dead * w_dead_lut\n"
            "                + af_cur * w_ctx_lut\n"
            "                + af_src * w_src_lut\n"
            "                + w6_cur * w_synth_lut\n"
            "                + w7_cur * w_copy_lut\n"
            "            )",
            f"            hyg_unmask = {hyg_expr}\n"
            "            w_lut_cur = (\n"
            "                af_dead * w_dead_lut\n"
            "                + (af_dead * hyg_unmask) * w_hyg_lut\n"
            "                + af_cur * w_ctx_lut\n"
            "                + af_src * w_src_lut\n"
            "                + w6_cur * w_synth_lut\n"
            "                + w7_cur * w_copy_lut\n"
            "            )",
            "wlut_with_hyg",
        )

    if "doc_pack" in active:
        tr_src = _replace_once(
            tr_src,
            "                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)",
            f"                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id) | (cat_tgt_2d == {CAT_PAD})",
            "doc_pack_boundary_25",
        )

    stream_attach_lines = []
    if "d4_wincopyfix" in active or "d4_wincats" in active:
        if "gutter_indent" in active:
            stream_attach_lines.append("        stream.canon_lut = canon_tag_lut")
            stream_attach_lines.append("        stream.v_canon = (int(canon_tag_lut.max()) + 1) if len(canon_tag_lut) > 0 else 0")
            stream_attach_lines.append("        stream.gut_tables = (is_nl_gutter_arr, ws_c0_arr, ws_cl_arr)")
        else:
            stream_attach_lines.append("        stream.canon_lut = canon_lut")
            stream_attach_lines.append("        stream.v_canon = (int(canon_lut.max()) + 1) if len(canon_lut) > 0 else 0")
        stream_attach_lines.append("        stream.eos_id = int(eos_id)")
    if "d5_cropwarm" in active:
        stream_attach_lines.append("        stream.tc_open_id = ctok.token_to_id(\"<tool_call>\")")
        stream_attach_lines.append("        stream.tc_close_id = ctok.token_to_id(\"</tool_call>\")")
    if stream_attach_lines:
        tr_src = _replace_once(
            tr_src,
            "        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)",
            "\n".join(stream_attach_lines)
            + "\n        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)",
            "attach_stream_hooks",
        )

    if "gutter_indent" in active:
        tr_src = _replace_once(
            tr_src,
            "        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)",
            "        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)\n"
            "        is_nl_gutter_gpu = torch.from_numpy(is_nl_gutter_arr).to(device=device, dtype=torch.bool)\n"
            "        is_ws_indent_gpu = torch.from_numpy(is_ws_indent_arr).to(device=device, dtype=torch.bool)\n"
            "        ws_escnl_lut_gpu = torch.from_numpy(ws_escnl_arr).to(device=device, dtype=torch.long)",
            "gutter_indent_gpu_luts",
        )
        tr_src = _replace_once(
            tr_src,
            "                if beta_conj_cur > 0.0:\n"
            "                    raw_phi = phi_lut_gpu.index_select(0, tgt_1d)",
            "                if beta_conj_cur > 0.0:\n"
            "                    raw_phi = phi_lut_gpu.index_select(0, tgt_1d)\n"
            "                    tgt2_2d = torch.roll(tgt_2d, -1, dims=1)\n"
            "                    has_2nd = (~boundary) & (~torch.roll(boundary, -1, dims=1))\n"
            "                    has_2nd[:, -2:] = False\n"
            "                    tgt2_1d = tgt2_2d.reshape(-1)\n"
            "                    gut_ws_m = (\n"
            "                        is_nl_gutter_gpu.index_select(0, tgt_1d)\n"
            "                        & has_2nd.reshape(-1)\n"
            "                        & is_ws_indent_gpu.index_select(0, tgt2_1d)\n"
            "                    )\n"
            "                    raw_phi = torch.where(gut_ws_m, ws_escnl_lut_gpu.index_select(0, tgt2_1d), raw_phi)",
            "gutter_indent_conj_step",
        )

    if "forge_rareid" in active:
        forge_setup = (
            "        _ident_re = re.compile(rb\"[A-Za-z_]\")\n"
            "        _v_sz = int(ctok.vocab_size)\n"
            "        _n_fw = min(int(stream.n), 1024)\n"
            "        _st_fw = max(1, int(stream.n) // max(1, _n_fw))\n"
            "        _tok_cnt = np.zeros(_v_sz, dtype=np.int64)\n"
            "        for _wf in range(_n_fw):\n"
            "            _w_ids = stream.window((_wf * _st_fw) % max(1, int(stream.n)))[0]\n"
            "            _tok_cnt += np.bincount(_w_ids.astype(np.int64), minlength=_v_sz)[:_v_sz]\n"
            "        _spec_set = set(int(s) for s in surf_specials)\n"
            "        _has_ident = np.zeros(_v_sz, dtype=bool)\n"
            "        for _vid in range(min(_v_sz, len(ctok.pb))):\n"
            "            if _vid not in _spec_set:\n"
            "                _raw_p = ctok.pb[_vid]\n"
            "                if _raw_p and _ident_re.search(_raw_p):\n"
            "                    _has_ident[_vid] = True\n"
            "        _seen_id_cnts = _tok_cnt[_has_ident & (_tok_cnt > 0)]\n"
            "        _med_id_cnt = float(np.median(_seen_id_cnts)) if len(_seen_id_cnts) > 0 else 0.0\n"
            "        rare_ident_gpu = torch.from_numpy(_has_ident & (_tok_cnt <= _med_id_cnt)).to(device=device, dtype=torch.bool)\n"
            "        ctx_floor_cat_lut = torch.tensor([True, False, True, True, True, False, False, False, False, False, True, True, True, False, True, True, True, False, False, False, False, False, True, True, False, False], dtype=torch.bool, device=device)\n"
            "        forge_base_lut = torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, wr, wr, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        forge_hyg_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, wr, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        if rank == 0:\n"
            "            print(\n"
            "                f\"[forge_rare_id] sampled_wins={_n_fw} rare_ident={int(rare_ident_gpu.sum().item())}/{int(_has_ident.sum())} \"\n"
            "                f\"(med_cnt={_med_id_cnt:.1f})\",\n"
            "                flush=True,\n"
            "            )"
        )
        tr_src = _replace_once(
            tr_src,
            "        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):",
            forge_setup + "\n\n        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):",
            "forge_rareid_setup",
        )
        tr_src = _replace_once(
            tr_src,
            "            mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)",
            "            forge_floor_cur = (0.42 * af_src) * (forge_base_lut + hyg_unmask * forge_hyg_lut)\n"
            "            mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)",
            "forge_rareid_step_lut",
        )
        tr_src = _replace_once(
            tr_src,
            "                w_m = w_lut_cur.index_select(0, cat_idx) * vf",
            "                w_m = w_lut_cur.index_select(0, cat_idx) * vf\n"
            "                is_ctx_m = ctx_floor_cat_lut.index_select(0, cat_idx) & valid\n"
            "                is_rare_ctx_m = is_ctx_m & rare_ident_gpu.index_select(0, tgt_1d)\n"
            "                f_floor_m = forge_floor_cur.index_select(0, cat_idx) * vf\n"
            "                w_m_boost = torch.where(is_rare_ctx_m, torch.maximum(w_m, f_floor_m), w_m)\n"
            "                ctx_orig = torch.where(is_ctx_m, w_m, 0.0).sum()\n"
            "                ctx_new = torch.where(is_ctx_m, w_m_boost, 0.0).sum()\n"
            "                ctx_scale = torch.where(ctx_new > 1e-8, ctx_orig / ctx_new.clamp(min=1e-8), torch.ones_like(ctx_orig))\n"
            "                w_m = torch.where(is_ctx_m, w_m_boost * ctx_scale, w_m)",
            "forge_rareid_micro",
        )

    if "ls_nonargs" in active:
        ls_cls = '''

class _NonArgsLinearLS(torch.autograd.Function):
    """Exact O(N*D) FP32 uniform label smoothing strictly on non-`<tool_args>` tokens (`w > 0 & a_mask == 0`, sr-40 #cbc4645)."""

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, min_denom: float,
        ws: CK.DenseBF16CEWorkspace, ls_gW_buf: torch.Tensor,
        conj_tgt, beta_conj: float, ls_val: float,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        chunk = ws.chunk
        inv_w = 1.0 / w_mean.clamp(min=min_denom)
        ls_scale = float(ls_val) * inv_w
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0

        W_f = W_bf16.detach().float()
        W_mean = W_f.mean(dim=0)
        gh_ls = torch.empty_like(h)
        ls_gW_buf.zero_()
        h_sum = torch.zeros((D,), dtype=torch.float32, device=h.device)
        loss_ls = torch.zeros((), dtype=torch.float32, device=h.device)

        for i in range(0, N, chunk):
            m = min(chunk, N - i)
            wc = w[i:i + m]
            ac = a_mask[i:i + m]
            tc = tgt[i:i + m]
            sc = torch.where((wc > 0.0) & (ac <= 0.0), wc * ls_scale, 0.0)
            tc_safe = tc.clamp(min=0, max=V - 1)
            W_q = W_f.index_select(0, tc_safe)
            if b_conj_val > 0.0:
                ctc = conj_tgt[i:i + m]
                has_c = (ctc >= 0) & (ctc < V) & (ctc != tc)
                ct_safe = ctc.clamp(min=0, max=V - 1)
                bc = torch.where(has_c, b_conj_val, 0.0)
                W_q = (1.0 - bc).unsqueeze(1) * W_q + bc.unsqueeze(1) * W_f.index_select(0, ct_safe)
            else:
                bc = None
                ct_safe = None
            W_diff = W_q - W_mean.unsqueeze(0)
            hc_f = h[i:i + m].detach().float()
            loss_ls = loss_ls + (sc * (hc_f * W_diff).sum(dim=-1)).sum()
            gh_ls[i:i + m].copy_((sc.unsqueeze(1) * W_diff).to(h.dtype))

            sh = sc.unsqueeze(1) * hc_f
            h_sum.add_(sh.sum(dim=0))
            if bc is not None:
                ls_gW_buf.index_add_(0, tc_safe, (1.0 - bc).unsqueeze(1) * sh)
                ls_gW_buf.index_add_(0, ct_safe, bc.unsqueeze(1) * sh)
            else:
                ls_gW_buf.index_add_(0, tc_safe, sh)

        ls_gW_buf.sub_((h_sum * (1.0 / float(V))).unsqueeze(0))
        if ws.surf_rows is not None:
            LEX.scatter_surface_grad_(ls_gW_buf, ws.surf_rows, ws.surf_tmp)
        ws.gW_fp32.add_(ls_gW_buf)

        ctx.save_for_backward(gh_ls)
        return loss_ls

    @staticmethod
    def backward(ctx, go):
        (gh_ls,) = ctx.saved_tensors
        return (
            gh_ls * go.to(gh_ls.dtype),
            None, None, None, None, None, None, None, None, None, None, None,
        )
'''
        tr_src = _replace_once(
            tr_src,
            "    return af_dead, af_src, w6_cur, w7_cur, beta_conj, lam2, lam3, head_drop\n",
            "    return af_dead, af_src, w6_cur, w7_cur, beta_conj, lam2, lam3, head_drop\n" + ls_cls,
            "ls_nonargs_cls",
        )
        tr_src = _replace_once(
            tr_src,
            "        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None",
            "        ls_nonargs = 0.10\n"
            "        ls_gW_buf = torch.empty((ctok.vocab_size, mcfg[\"hidden\"]), dtype=torch.float32, device=device)\n"
            "        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None",
            "ls_nonargs_buf",
        )
        tr_src = _replace_once(
            tr_src,
            "                if n_micro == 1:\n"
            "                    loss_m = CK.FusedDenseBF16CE.apply(\n"
            "                        h, opt.head_act, tgt_1d, w_m, a_mask_m,\n"
            "                        w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,\n"
            "                        conj_m, beta_conj_cur, True, 0.0,\n"
            "                    )\n"
            "                else:\n"
            "                    loss_m = CK.FusedDenseBF16CE.apply(\n"
            "                        h, opt.head_act, tgt_1d, w_m, a_mask_m,\n"
            "                        w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,\n"
            "                        conj_m, beta_conj_cur, True, 0.0,\n"
            "                    )\n"
            "                    gW_acc.add_(ce_ws.gW_fp32_pad)\n"
            "                    if is_last:\n"
            "                        if world > 1 and dist.get_backend() != \"gloo\":\n"
            "                            head_works.append(\n"
            "                                dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)\n"
            "                            )\n"
            "                        elif world > 1:\n"
            "                            head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))\n"
            "                        else:\n"
            "                            opt.g_head_sh.copy_(gW_acc[: opt.g_head_sh.shape[0]])",
            "                loss_m = CK.FusedDenseBF16CE.apply(\n"
            "                    h, opt.head_act, tgt_1d, w_m, a_mask_m,\n"
            "                    w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,\n"
            "                    conj_m, beta_conj_cur, True, 0.0,\n"
            "                )\n"
            "                loss_m = loss_m + _NonArgsLinearLS.apply(\n"
            "                    h, opt.head_act, tgt_1d, w_m, a_mask_m,\n"
            "                    w_stats[0], 1.0, ce_ws, ls_gW_buf, conj_m, beta_conj_cur, ls_nonargs,\n"
            "                )\n"
            "                src_pad = ce_ws.gW_fp32_pad\n"
            "                if n_micro > 1:\n"
            "                    gW_acc.add_(src_pad)\n"
            "                    src_pad = gW_acc\n"
            "                if is_last:\n"
            "                    if world > 1 and dist.get_backend() != \"gloo\":\n"
            "                        head_works.append(\n"
            "                            dist.reduce_scatter_tensor(opt.g_head_sh, src_pad, op=dist.ReduceOp.AVG, async_op=True)\n"
            "                        )\n"
            "                    elif world > 1:\n"
            "                        head_works.append(dist.all_reduce(src_pad, op=dist.ReduceOp.AVG, async_op=True))\n"
            "                    else:\n"
            "                        opt.g_head_sh.copy_(src_pad[: opt.g_head_sh.shape[0]])",
            "ls_nonargs_step",
        )

    if "g2b_lex_mtp" in active:
        tr_src = _replace_once(
            tr_src,
            "            emb_det = None\n"
            "            if mtp_active:\n"
            "                emb_det = model.embed.weight.detach()\n"
            "                if model.surface_rows is not None and model.surface_rows.numel() > 0:\n"
            "                    emb_det = LEX.compose_vocab(emb_det, model.surface_rows)",
            "            emb_det = model.embed.weight.detach() if mtp_active else None\n"
            "            surf_rows_mtp = model.surface_rows if mtp_active else None",
            "g2b_mtp_setup",
        )
        tr_src = _replace_once(
            tr_src,
            "                        e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))",
            "                        e1_2 = LEX.gather_mtp(tgt_1d, idx2, 0, emb_det, surf_rows_mtp)",
            "g2b_mtp_head2",
        )
        tr_src = _replace_once(
            tr_src,
            "                        e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))\n"
            "                        e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))",
            "                        e1_3 = LEX.gather_mtp(tgt_1d, idx3, 0, emb_det, surf_rows_mtp)\n"
            "                        e2_3 = LEX.gather_mtp(tgt_1d, idx3, 1, emb_det, surf_rows_mtp)",
            "g2b_mtp_head3",
        )

    if "o2_aux_cool" in active:
        tr_src = _replace_once(
            tr_src,
            "    if t_frac <= anneal_start:\n"
            "        af = 1.0\n"
            "    else:\n"
            "        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))\n"
            "        af = 1.0 - (1.0 - anneal_min) * a_prog",
            "    if t_frac <= 0.65:\n"
            "        af = 1.0\n"
            "    elif t_frac >= 0.90:\n"
            "        af = 0.06\n"
            "    else:\n"
            "        u = (t_frac - 0.65) / 0.25\n"
            "        a_prog = 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, u))))\n"
            "        af = 1.0 - (1.0 - 0.06) * a_prog",
            "o2_af_ctx_cos",
        )
        tr_src = _replace_once(
            tr_src,
            "    if t_frac <= anneal_start:\n"
            "        af_dead = 1.0\n"
            "        af_src = 1.0\n"
            "    else:\n"
            "        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))\n"
            "        af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog\n"
            "        af_src = 1.0 - (1.0 - anneal_min_src) * a_prog",
            "    if t_frac <= 0.65:\n"
            "        af_dead = 1.0\n"
            "        af_src = 1.0\n"
            "    elif t_frac >= 0.90:\n"
            "        af_dead = 0.05\n"
            "        af_src = 0.08\n"
            "    else:\n"
            "        u = (t_frac - 0.65) / 0.25\n"
            "        a_prog = 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, u))))\n"
            "        af_dead = 1.0 - (1.0 - 0.05) * a_prog\n"
            "        af_src = 1.0 - (1.0 - 0.08) * a_prog",
            "o2_af_dead_src_cos",
        )
        tr_src = _replace_once(
            tr_src,
            "        anneal_min = 0.15\n",
            "        anneal_min = 0.06\n",
            "o2_anneal_min_06",
        )

    if "k1_no_mtp" in active:
        tr_src = _replace_once(
            tr_src,
            "                t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min",
            "                t_frac, has_conj_vocab=has_conj_vocab, use_mtp=False, anneal_min=anneal_min",
            "k1_no_mtp",
        )

    if "k2_no_conj" in active:
        tr_src = _replace_once(
            tr_src,
            "        has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)",
            "        has_conj_vocab = False",
            "k2_no_conj",
        )

    if "k3_no_dualsurf" in active:
        tr_src = _replace_once(
            tr_src,
            "        surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)\n"
            "        model.surface_rows = surf_rows_all\n"
            "        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)\n"
            "        model.head_surface_rows = surf_rows_all\n"
            "        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)",
            "        model.surface_rows = None\n"
            "        model.head_surface_rows = None",
            "k3_no_dualsurf",
        )

    if "k4a_no_smear" in active:
        tr_src = _replace_once(tr_src, "        use_smear=True,", "        use_smear=False,", "k4a_no_smear")
    if "k4b_no_subscale" in active:
        tr_src = _replace_once(tr_src, "        sublayer_scale=True,", "        sublayer_scale=False,", "k4b_no_subscale")
    if "k4c_ar6" in active:
        tr_src = _replace_once(
            tr_src,
            "        n_layers_per_attn_res_block=3,",
            "        n_layers_per_attn_res_block=6,",
            "k4c_ar6",
        )
    if "k5_no_headdrop" in active:
        tr_src = _replace_once(
            tr_src,
            "    head_drop = 0.03 * (1.0 if t_frac <= 0.82 else max(0.0, 1.0 - (t_frac - 0.82) / 0.18))",
            "    head_drop = 0.0",
            "k5_no_headdrop",
        )

    if "o1_swa_sph05" in active:
        tr_src = _replace_once(
            tr_src,
            "    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)",
            "    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False, avg_kind=\"swa_sph05\")",
            "o1_export_call",
        )
        tr_src = _replace_once(
            tr_src,
            "            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)\n"
            "            go = clock.stop()\n"
            "            step += 1",
            "            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)\n"
            "            step += 1\n"
            "            t_frac_swa = (float(step) - 0.5) / float(max(1, total_steps))\n"
            "            if t_frac_swa >= 0.80 and (step % 6 == 0 or step == total_steps):\n"
            "                opt.update_swa()\n"
            "            go = clock.stop()",
            "o1_update_swa_loop",
        )
    elif "o1b_pema_sph075" in active:
        tr_src = _replace_once(
            tr_src,
            "    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)",
            "    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=True, avg_kind=\"ema_slow_sph075\")",
            "o1b_export_call",
        )
        tr_src = _replace_once(
            tr_src,
            "            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)\n"
            "            go = clock.stop()\n"
            "            step += 1",
            "            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)\n"
            "            step += 1\n"
            "            t_frac_post = float(step) / float(max(1, total_steps))\n"
            "            if t_frac_post >= 0.78 and (step % 4 == 0 or step == total_steps):\n"
            "                opt.update_ema(pema_gamma=2.50)\n"
            "            go = clock.stop()",
            "o1b_update_ema_loop",
        )

    tr_src = tr_src.replace("\"variant\": \"v1_130m\"", f"\"variant\": \"{variant_name}\"")

    if int(seed) != 0:
        tr_src = _replace_once(
            tr_src,
            "    args = parse()\n",
            f"    args = parse()\n    args.seed = {int(seed)}\n",
            "seed_override",
        )

    with open(os.path.join(out_dir, "train.py"), "w", encoding="utf-8") as f:
        f.write(tr_src)

    # --- 5. budget.json & README.md ---
    with open(os.path.join(out_dir, "budget.json"), "w", encoding="utf-8") as f:
        if smoke:
            f.write('{"smoke": true, "test_time_adaptation": false}\n')
        else:
            f.write('{"test_time_adaptation": false}\n')

    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(
            f"# `[V2][130m]` {variant_name} (`seed = {seed}`)\n\n"
            f"Active components ({len(active)}): `{', '.join(sorted(active)) or 'v1_130m_base'}`\n"
        )


def pack_tarball(src_dir: str, tar_path: str) -> str:
    for root, dirs, files in os.walk(src_dir):
        for d in list(dirs):
            if d == "__pycache__":
                shutil.rmtree(os.path.join(root, d))
                dirs.remove(d)
        for fn in files:
            if fn.endswith(".pyc"):
                os.remove(os.path.join(root, fn))
    subprocess.run(
        [
            "tar",
            "--sort=name",
            "--mtime=@0",
            "--owner=0",
            "--group=0",
            "--numeric-owner",
            "-czf",
            tar_path,
            "-C",
            src_dir,
            ".",
        ],
        check=True,
    )
    with open(tar_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flags", type=str, required=True, help="Comma-separated list of flags from ALL_FLAGS")
    ap.add_argument("--out_root", type=str, required=True)
    ap.add_argument("--name", type=str, default="v2_130m_merge")
    ap.add_argument("--with_loo", action="store_true", help="Also build LOO (MERGE minus X) directories")
    ap.add_argument("--pack", action="store_true", help="Also pack deterministic .tar.gz archives")
    args = ap.parse_args()

    active = {x.strip() for x in args.flags.split(",") if x.strip()}
    os.makedirs(args.out_root, exist_ok=True)

    specs = [(args.name, active)]
    if args.with_loo:
        for fl in sorted(active):
            specs.append((f"{args.name}_no_{fl}", active - {fl}))

    for vname, fl_set in specs:
        for sd in (0, 1):
            sub_dir = os.path.join(args.out_root, f"{vname}_s{sd}")
            build_variant(sub_dir, fl_set, seed=sd, variant_name=vname, smoke=False)
            msg = f"Built {sub_dir} | seed={sd} | flags={sorted(fl_set)}"
            if args.pack:
                tar_p = os.path.join(args.out_root, f"{vname}_s{sd}.tar.gz")
                sha = pack_tarball(sub_dir, tar_p)
                msg += f" | sha256={sha}"
            print(msg)


if __name__ == "__main__":
    main()
