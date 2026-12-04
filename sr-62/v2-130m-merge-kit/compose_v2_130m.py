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
        ("df8ad2662", "sr-71/ml130-g2-merge/model.py", "model.py"),
        ("df8ad2662", "sr-71/ml130-g2-merge/inkling_static_sconv.py", "inkling_static_sconv.py"),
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
    "g6_optim": [
        ("c15a32abb", "sr-68/v2-130m-merge-kit/opt_kernels/g6_optim_zero1.py", "optim_zero1.py"),
    ],
}

ALL_FLAGS = (
    # Quality & Data candidates
    "doc_pack",        # #685d63c (sr-62): <eos>-isolated CSR document-boundary window packing
    "d1_res1",         # #1b89425 (sr-52): 100% primary --data/train + extra/* resolved == 1 filtering
    "d1b_target_domain", # #5b92293 (sr-19): dynamic repo_key & language target-domain filtering on extra/*
    "d2_cooldown",     # #5262eb8 (sr-28): 5-tier dynamic source discovery + WSD domain-annealed window curriculum
    "d2a_schemamix",   # #77ab855 (sr-19): 100% primary + schema-matched Tier 2 -> Tier 1 resolved == 1 pool
    "d2b_upsample",    # #d99c742 (sr-43): 100% primary <=3x Zone P + schema-matched Zone E + [0.58,0.76] primary cooldown
    "d4_wincopyfix",   # #8168047 (sr-26): vectorized left-cropped segment orphan cat 7 -> 6 promotion
    "d4_wincats",      # #dacab75 (sr-45): window-local cat 7 -> 6 AND forwardless cat 8/9 -> 0/3 recalibration
    "d5_cropwarm",     # #fa45473 (sr-50): cropped-prefix <tool_args>-only + severed <tool_call> masking
    "d5b_cw12",        # #6465da3 (sr-38): all-category cropped-prefix cold-start mask (crop_warm = T // 12, ao = 0)
    "d8_sysmacro",     # #d6ac16e (sr-66): encode-only SystemBodyMacro (max 16 bodies, keep in BPE)
    "d9_hygiene",      # #ea5f55d (sr-68): Stage 1-2 in-place dead-span target hygiene (cat 10/11 + [0.75,0.85] ramp)
    "d_skg",           # #f4abdfa (sr-39): empirical target-schema tool & key gating in ToolArgsTokenTagger
    "d_ust",           # #3694bb7 (sr-52): runtime Universal Schema Transduction across extra/*
    "smem_49k",        # #a8580bc (sr-35): SM90 2048-aligned CopyTikTok target_vocab 32768 -> 49152
    "snake_qfix",      # #f11bb0c (sr-35): bounded snake_case + RFC-8259 quote-escape-safe pre-tokenizer
    "homoconj_bpe",    # #ef00f06 (sr-24): round-robin 60% <tool_call> + 30% RFC-8259 conjugate BPE corpus
    "gutter_indent",   # #e082a43 (sr-48): indented cat -n gutter escape conjugate + 2-gram copy-source fusion
    "forge_rareid",    # #905307c (sr-39): context-budget-neutral MiniMax Forge rare-identifier context reweighting
    "repo_pwl",        # #6a6496a-clean (sr-59): JSON-metadata-only alpha=0.50 inverse-sqrt SWE repo power-law loss weights
    "w_res0",          # #10120ef (sr-38): assistant-category w_res0=0.16 downweighting on resolved <= 0 trajectories
    "lex_idcore",      # #265e367 (sr-48): delimiter-trimmed identifier core DualSurface
    "dirpmi_d4",       # #d3d3477 (sr-46): Empirical-Bayes Directed +1 PPMI SVD init on [0 : D//4]
    "emb_slice_adamh", # #3961812 (sr-65): 4-channel DualSurface SliceRowEq-AdamH=0.015 (emb_wd=0.0)
    "ls_nonargs",      # #cbc4645 (sr-40): O(N*D) exact FP32 uniform label smoothing=0.10 strictly on non-tool_args
    "o1_swa_sph05",    # #99a2ea7 (sr-27): spherical tail SWA over t_frac in [0.80, 1.00]
    "o1b_pema_sph075", # #0564b38 (sr-20): spherical EDM2 Power-EMA gamma=2.50 over [0.78, 1.00]
    "o2_aux_cool",     # #6f978c2 (sr-42): cosine auxiliary loss floor calibration over [0.65, 0.90]
    "o4_lr072",        # #1c7c1cc (sr-44): peak LR multiplier 0.90 -> 0.72
    "o5_1msqrt",       # #8b2450b (sr-40): 1 - sqrt WSD cooldown over [0.78, 1.00]
    "o_head_row_eq",   # #bee1c43 (sr-40): stronger lm_head AdamH row-norm equilibration (0.15 -> 0.50)
    "piecetau",        # #6b7e2f4-clean (sr-46): repo-disjoint 4-fold OOF FoldedPieceTau-{6,10} folded into lm_head
    # Knockouts
    "k1_no_mtp",       # #217e9f0 (sr-69/70): TF-MTP-{2,3} knockout (use_mtp=False)
    "k2_no_conj",      # #35bc73f (sr-39): HomoConj-CE knockout (has_conj_vocab=False)
    "k3_no_dualsurf",  # #582dce5 (sr-08): DualSurface knockout (surface_rows=None)
    "k4a_no_smear",    # #6954ff2 (sr-41): SmearGate knockout (use_smear=False)
    "k4b_no_subscale", # #8a309c5 (sr-63): SublayerScale knockout (sublayer_scale=False)
    "k4c_ar6",         # #04ccef4 (sr-36): BlockAttnRes stride 3 -> 6
    "k5_no_headdrop",  # #7c8bc3b (sr-69): pre-head dropout knockout (head_drop=0.0)
    "k5b_headdrop06",  # #bd908af (sr-69): doubled pre-head dropout (head_drop=0.06)
    "k6_flat_ce",      # #e215483 (sr-64): flat 1.0 CE on all eligible categories
    # Group D exact-math speedups
    "g1_attn",         # #b7c094e (sr-72): Gluon sm_90 wgmma band attention + _gl_pick fallback
    "g2_sconv_epi",    # #50f2bd4 (sr-71): Phase 1 static_sconv + scale + residual Triton op (nanotb/629 parity PASS)
    "g2b_lex_mtp",     # #d9a8d49 (sr-53): fused SM90 DualSurface Triton kernels + LEX.gather_mtp
    "g3_fastprep",     # #e96fd91-compat: bit-exact pyarrow C++ 8MiB gzip stream + C map tagger + 128-doc Rayon batch
    "g4_dynsconv",     # #78c22bd (sr-53): single-pass SM90 Triton dyn_sconv + dyn_sconv_bwd
    "g5_attnres",      # #4da91f2 (sr-53): single-CTA 3-way BlockAttnRes+RMSNorm & zero-spill SM90 occupancy
    "g6_optim",        # #8ed9bfb (sr-53): flat-slab ZeRO-1 reduce_scatter/all_gather + sq_muon + Triton pack/unpack
    "g7_stepsync",     # #5d144c0 (sr-53): zero-sync step orchestration, Triton doc_meta & micro-prep, compiled MTP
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
    pool_flags = active & {"d1_res1", "d1b_target_domain", "d2_cooldown", "d2a_schemamix", "d2b_upsample"}
    if len(pool_flags) > 1:
        raise ValueError(f"Choose at most one source pool/curriculum builder, got {sorted(pool_flags)}")
    if "w_res0" in active and (active & {"d1_res1", "d1b_target_domain", "d2a_schemamix", "d2b_upsample", "d_ust"}):
        raise ValueError("w_res0 is incompatible with pool/UST builders (d1_res1, d1b_target_domain, d2a_schemamix, d2b_upsample, d_ust)")
    if "d_ust" in active and "d2_cooldown" in active:
        raise ValueError("d_ust is mutually exclusive with d2_cooldown")
    if "o1_swa_sph05" in active and "o1b_pema_sph075" in active:
        raise ValueError("Choose at most one checkpoint averaging export: o1_swa_sph05 or o1b_pema_sph075")
    if "d4_wincopyfix" in active and "d4_wincats" in active:
        raise ValueError("Choose at most one D4 variant: d4_wincopyfix or d4_wincats")
    if "d5_cropwarm" in active and "d5b_cw12" in active:
        raise ValueError("Choose at most one D5 variant: d5_cropwarm or d5b_cw12")
    if "k5_no_headdrop" in active and "k5b_headdrop06" in active:
        raise ValueError("Choose at most one K5 variant: k5_no_headdrop or k5b_headdrop06")
    if "k3_no_dualsurf" in active and ("lex_idcore" in active or "emb_slice_adamh" in active):
        raise ValueError("k3_no_dualsurf is mutually exclusive with lex_idcore and emb_slice_adamh")

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    shutil.copytree(V1_BASE, out_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # --- 0. Group D drop-in kernel files (applied BEFORE lexical/train patches so lex_idcore composes cleanly) ---
    for gd_flag in ("g1_attn", "g2_sconv_epi", "g2b_lex_mtp", "g4_dynsconv", "g5_attnres", "g6_optim"):
        if gd_flag in active:
            for rev, repo_path, dst_name in GROUP_D_BLOBS[gd_flag]:
                content = _git_blob(rev, repo_path)
                with open(os.path.join(out_dir, dst_name), "w", encoding="utf-8") as f:
                    f.write(content)

    if "g2_sconv_epi" in active:
        iss_path = os.path.join(out_dir, "inkling_static_sconv.py")
        with open(iss_path, "r", encoding="utf-8") as f:
            iss_src = f.read()
        iss_src = _replace_once(
            iss_src,
            "    M.static_sconv = static_sconv\n    return M",
            "    M.static_sconv = static_sconv\n    M.static_sconv_res = static_sconv_res\n    return M",
            "g2_patch_static_sconv_res",
        )
        with open(iss_path, "w", encoding="utf-8") as f:
            f.write(iss_src)

    # Guard _version reads in model.py:_get_head_weight() so constructing/calling under torch.inference_mode() is safe
    mdl_path = os.path.join(out_dir, "model.py")
    with open(mdl_path, "r", encoding="utf-8") as f:
        mdl_src = f.read()
    mdl_src = _replace_once(
        mdl_src,
        "        hsr_ver = -1 if (hsr is None or hsr.numel() == 0) else int(hsr._version)\n"
        "        key = (int(w_base.data_ptr()), int(w_base._version), hsr_ver, dtype, w_base.device)",
        "        hsr_ver = -1 if (hsr is None or hsr.numel() == 0) else (0 if hsr.is_inference() else int(hsr._version))\n"
        "        w_ver = 0 if w_base.is_inference() else int(w_base._version)\n"
        "        key = (int(w_base.data_ptr()), w_ver, hsr_ver, dtype, w_base.device)",
        "model_head_weight_inference_ver",
    )
    with open(mdl_path, "w", encoding="utf-8") as f:
        f.write(mdl_src)

    if "emb_slice_adamh" in active and "g6_optim" not in active:
        oz_emb = _git_blob("c15a32abb", "sr-68/v2-130m-merge-kit/base_fast/optim_zero1.py")
        with open(os.path.join(out_dir, "optim_zero1.py"), "w", encoding="utf-8") as f:
            f.write(oz_emb)

    if "g7_stepsync" in active:
        isf_src = _git_blob("bd9c1cf71", "sr-53/v2-130m-d-joint/inkling_step_fused.py")
        isf_src = _replace_once(
            isf_src,
            "        W_LUT_PTR,\n        PHI_LUT_PTR,",
            "        W_LUT_PTR,\n        AMASK_LUT_PTR,\n        PHI_LUT_PTR,",
            "g7_isf_amask_arg",
        )
        isf_src = _replace_once(
            isf_src,
            "        is_args0 = (cat0 == 6) | (cat0 == 7)\n"
            "        a0 = tl.where(valid0 & is_args0, 1.0, 0.0)",
            "        am0_raw = tl.load(AMASK_LUT_PTR + cat0, mask=m0, other=0.0)\n"
            "        a0 = tl.where(valid0, am0_raw, 0.0)",
            "g7_isf_amask_kernel",
        )
        isf_src = _replace_once(
            isf_src,
            "        phi_lut_gpu: torch.Tensor,\n    ):",
            "        phi_lut_gpu: torch.Tensor,\n        args_mask_lut: torch.Tensor,\n    ):",
            "g7_isf_ws_init_sig",
        )
        isf_src = _replace_once(
            isf_src,
            "        self.phi_lut_gpu = phi_lut_gpu.contiguous()\n",
            "        self.phi_lut_gpu = phi_lut_gpu.contiguous()\n"
            "        self.args_mask_lut = args_mask_lut.to(device=device, dtype=torch.float32).contiguous()\n",
            "g7_isf_ws_init_attr",
        )
        isf_src = _replace_once(
            isf_src,
            "                w_lut_use,\n                self.phi_lut_gpu,",
            "                w_lut_use,\n                self.args_mask_lut,\n                self.phi_lut_gpu,",
            "g7_isf_ws_call_arg",
        )
        isf_src = _replace_once(
            isf_src,
            "        a_mask_m.copy_(((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf)",
            "        a_mask_m.copy_(self.args_mask_lut.index_select(0, cat_idx) * vf)",
            "g7_isf_ws_fallback",
        )
        with open(os.path.join(out_dir, "inkling_step_fused.py"), "w", encoding="utf-8") as f:
            f.write(isf_src)

        with open(os.path.join(out_dir, "model.py"), "r", encoding="utf-8") as f:
            m_src = f.read()
        m_src = _replace_once(
            m_src,
            "try:\n    import inkling_static_sconv\nexcept ImportError:\n    inkling_static_sconv = None\n",
            "try:\n    import inkling_static_sconv\nexcept ImportError:\n    inkling_static_sconv = None\n\n"
            "try:\n    import inkling_step_fused as _ISF\nexcept ImportError:\n    _ISF = None\n",
            "g7_model_import_isf",
        )
        m_src = _replace_once(
            m_src,
            "def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):\n"
            "    \"\"\"Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync.\"\"\"\n"
            "    device = cu_seqlens.device",
            "def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):\n"
            "    \"\"\"Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync.\"\"\"\n"
            "    if _ISF is not None and _ISF._use_triton(cu_seqlens) and 0 < int(n_tokens) and int(cu_seqlens.numel()) - 1 < (1 << 20):\n"
            "        return _ISF.build_doc_meta_triton(cu_seqlens, n_tokens, n_floor, alpha)\n"
            "    device = cu_seqlens.device",
            "g7_model_doc_meta",
        )
        m_src = _replace_once(
            m_src,
            "        hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(act_dt)\n"
            "        if self.smear_proj is not None:\n"
            "            g_sm = 0.20 * torch.sigmoid(\n"
            "                F.linear(hidden_states, self.smear_proj.unsqueeze(0).to(act_dt)).float() + self.smear_bias.float()\n"
            "            )\n"
            "            if hidden_states.shape[0] > 1:\n"
            "                prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))\n"
            "            else:\n"
            "                prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)\n"
            "            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)",
            "        if self.smear_proj is not None and _ISF is not None:\n"
            "            hidden_states = _ISF.run_embed_norm_and_smear(\n"
            "                x_emb, self.embed_norm, self.smear_proj, self.smear_bias, same1, eps, act_dt\n"
            "            )\n"
            "        else:\n"
            "            hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(act_dt)\n"
            "            if self.smear_proj is not None:\n"
            "                g_sm = 0.20 * torch.sigmoid(\n"
            "                    F.linear(hidden_states, self.smear_proj.unsqueeze(0).to(act_dt)).float() + self.smear_bias.float()\n"
            "                )\n"
            "                if hidden_states.shape[0] > 1:\n"
            "                    prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))\n"
            "                else:\n"
            "                    prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)\n"
            "                hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)",
            "g7_model_embed_smear",
        )
        with open(os.path.join(out_dir, "model.py"), "w", encoding="utf-8") as f:
            f.write(m_src)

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

    if "homoconj_bpe" in active:
        hc_helpers = r'''_RE_GUTTER_LINE_STR = re.compile(r"([\r\n]+) *[0-9]{1,6}\t")
_RE_TC_SPAN_STR = re.compile(r"<tool_call>.*?</tool_call>", re.S)


def _rfc8259_escape_str(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


'''
        dp_src = _replace_once(
            dp_src,
            "def fit_copy_tokenizer(\n",
            hc_helpers + "def fit_copy_tokenizer(\n",
            "homoconj_bpe_helpers",
        )
        dp_src = _replace_once(
            dp_src,
            "    max_mb: float = 48.0,\n"
            "    tc_frac: float = 0.10,\n"
            "    extra_gz_paths: list[str] | None = None,",
            "    max_mb: float = 48.0,\n"
            "    tc_frac: float = 0.60,\n"
            "    conj_frac: float = 0.30,\n"
            "    rr_tc: bool = True,\n"
            "    extra_gz_paths: list[str] | None = None,",
            "homoconj_bpe_sig",
        )
        dp_src = _replace_once(
            dp_src,
            "    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))",
            "    tc_cap = 1.50 if rr_tc else 0.30\n"
            "    tc_budget = int(raw_budget * max(0.0, min(tc_cap, float(tc_frac))))\n"
            "    conj_budget = int(raw_budget * max(0.0, min(1.00, float(conj_frac))))",
            "homoconj_bpe_budgets",
        )
        dp_src = _replace_once(
            dp_src,
            "    if tc_budget > 0:\n"
            "        for s in texts:\n"
            "            pos_tc = 0\n"
            "            while tc_bytes < tc_budget:\n"
            "                p0 = s.find(\"<tool_call>\", pos_tc)\n"
            "                if p0 < 0:\n"
            "                    break\n"
            "                p1 = s.find(\"</tool_call>\", p0 + 11)\n"
            "                if p1 < 0:\n"
            "                    break\n"
            "                span = s[p0 : p1 + 12]\n"
            "                tc_spans.append(span)\n"
            "                tc_bytes += len(span)\n"
            "                pos_tc = p1 + 12\n"
            "            if tc_bytes >= tc_budget:\n"
            "                break",
            "    if tc_budget > 0:\n"
            "        if rr_tc:\n"
            "            per_doc_tc: list[list[str]] = []\n"
            "            for s in texts:\n"
            "                doc_sp: list[str] = []\n"
            "                pos_tc = 0\n"
            "                while True:\n"
            "                    p0 = s.find(\"<tool_call>\", pos_tc)\n"
            "                    if p0 < 0:\n"
            "                        break\n"
            "                    p1 = s.find(\"</tool_call>\", p0 + 11)\n"
            "                    if p1 < 0:\n"
            "                        break\n"
            "                    doc_sp.append(s[p0 : p1 + 12])\n"
            "                    pos_tc = p1 + 12\n"
            "                if doc_sp:\n"
            "                    per_doc_tc.append(doc_sp)\n"
            "            rr_pool: list[str] = []\n"
            "            rnd = 0\n"
            "            while True:\n"
            "                added = False\n"
            "                for doc_sp in per_doc_tc:\n"
            "                    if rnd < len(doc_sp):\n"
            "                        rr_pool.append(doc_sp[rnd])\n"
            "                        added = True\n"
            "                if not added:\n"
            "                    break\n"
            "                rnd += 1\n"
            "            k_rr = 0\n"
            "            while rr_pool and tc_bytes < tc_budget:\n"
            "                span = rr_pool[k_rr % len(rr_pool)]\n"
            "                tc_spans.append(span)\n"
            "                tc_bytes += len(span)\n"
            "                k_rr += 1\n"
            "        else:\n"
            "            for s in texts:\n"
            "                pos_tc = 0\n"
            "                while tc_bytes < tc_budget:\n"
            "                    p0 = s.find(\"<tool_call>\", pos_tc)\n"
            "                    if p0 < 0:\n"
            "                        break\n"
            "                    p1 = s.find(\"</tool_call>\", p0 + 11)\n"
            "                    if p1 < 0:\n"
            "                        break\n"
            "                    span = s[p0 : p1 + 12]\n"
            "                    tc_spans.append(span)\n"
            "                    tc_bytes += len(span)\n"
            "                    pos_tc = p1 + 12\n"
            "                if tc_bytes >= tc_budget:\n"
            "                    break",
            "homoconj_bpe_rr_tc",
        )
        dp_src = _replace_once(
            dp_src,
            "    chunks: list[str] = []\n"
            "    for s in texts:",
            "    chunks: list[str] = []\n"
            "    per_doc_conj: list[list[str]] = []\n"
            "    for s in texts:",
            "homoconj_bpe_init_conj",
        )
        dp_src = _replace_once(
            dp_src,
            "        for j in range(0, len(sc), 4096):\n"
            "            chunks.append(sc[j : j + 4096])\n"
            "    for span in tc_spans:\n"
            "        chunks.append(span)",
            "        for j in range(0, len(sc), 4096):\n"
            "            chunks.append(sc[j : j + 4096])\n"
            "        if conj_budget > 0:\n"
            "            ctx_only = _RE_TC_SPAN_STR.sub(\"\\n\", sc) if \"<tool_call>\" in sc else sc\n"
            "            ungut = _RE_GUTTER_LINE_STR.sub(r\"\\1\", ctx_only)\n"
            "            esc = _rfc8259_escape_str(ungut)\n"
            "            doc_cj = [esc[j : j + 4096] for j in range(0, len(esc), 4096) if esc[j : j + 4096].strip()]\n"
            "            if doc_cj:\n"
            "                per_doc_conj.append(doc_cj)\n"
            "    for span in tc_spans:\n"
            "        chunks.append(span)\n"
            "    if conj_budget > 0 and per_doc_conj:\n"
            "        cj_pool: list[str] = []\n"
            "        rnd_c = 0\n"
            "        while True:\n"
            "            added_c = False\n"
            "            for doc_cj in per_doc_conj:\n"
            "                if rnd_c < len(doc_cj):\n"
            "                    cj_pool.append(doc_cj[rnd_c])\n"
            "                    added_c = True\n"
            "            if not added_c:\n"
            "                break\n"
            "            rnd_c += 1\n"
            "        cj_bytes = 0\n"
            "        k_cj = 0\n"
            "        while cj_pool and cj_bytes < conj_budget:\n"
            "            ch_c = cj_pool[k_cj % len(cj_pool)]\n"
            "            chunks.append(ch_c)\n"
            "            cj_bytes += len(ch_c)\n"
            "            k_cj += 1",
            "homoconj_bpe_conj_pool",
        )
        dp_src = _replace_once(
            dp_src,
            "            tc_frac=0.10,\n",
            "            tc_frac=0.60,\n"
            "            conj_frac=0.30,\n"
            "            rr_tc=True,\n",
            "homoconj_bpe_call",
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

    if "d_ust" in active:
        dp_src = _replace_once(
            dp_src,
            "import re\n",
            "import re\nimport shlex\nimport statistics\nimport threading\n",
            "d_ust_imports",
        )
        dp_src = _replace_once(
            dp_src,
            "_TOOL_NAME_RE = re.compile(",
            'EMPTY_ARGS_B = re.compile(\n    rb\'<tool_call>\\s*\\{[^}<]*"arguments"\\s*:\\s*\\{\\s*\\}\\s*\\}\\s*</tool_call>\'\n)\n_TOOL_NAME_RE = re.compile(',
            "d_ust_empty_args_re",
        )

    pool_mode = (
        "d1" if "d1_res1" in active
        else (
            "d1b" if "d1b_target_domain" in active
            else (
                "d2a" if "d2a_schemamix" in active
                else ("d2b" if "d2b_upsample" in active else ("ust" if "d_ust" in active else None))
            )
        )
    )
    if pool_mode is not None:
        if pool_mode == "d1b":
            _d1b_blob = _git_blob("2ed315dab", "sr-19/v2_130m_d1b_s0/data_prep.py")
            d1b_extra_helpers = _d1b_blob[
                _d1b_blob.index("_RE_HDR_REPO = ") : _d1b_blob.index("def _encode_one_source_task(")
            ]
            d1b_worker_init = (
                '    require_repo = bool(task.get("require_repo", False))\n'
                '    target_langs_set = set(task.get("target_langs", ()))\n'
                '    target_langs_bytes = {s.encode("utf-8") for s in target_langs_set}\n'
            )
            d1b_dom_filter_branch = (
                '                        elif cand_mode == "dom_filter":\n'
                '                            fast_m = _fast_header_domain(raw_ln, require_repo, target_langs_bytes)\n'
                '                            if fast_m is False and not in_b:\n'
                '                                continue\n'
                '                            rec = json.loads(raw_ln)\n'
                '                            keep_c = (\n'
                '                                fast_m\n'
                '                                if fast_m is not None\n'
                '                                else _record_matches_domain(rec, require_repo, target_langs_set)\n'
                '                            )\n'
                '                            if not in_b and not keep_c:\n'
                '                                continue\n'
            )
            d1b_dom_plan_r0_expr = (
                '(\n'
                '            _infer_target_domain_plan(train_dir, sources)\n'
                '            if not is_cpu_only\n'
                '            else {"active": False, "require_repo": False, "target_langs": [], "est_tok_share": 1.0, "src_modes": {}, "src_shares": {}}\n'
                '        )'
            )
        else:
            d1b_extra_helpers = ""
            d1b_worker_init = ""
            d1b_dom_filter_branch = ""
            d1b_dom_plan_r0_expr = '{"active": False, "require_repo": False, "target_langs": [], "est_tok_share": 1.0, "src_modes": {}, "src_shares": {}}'
        if "d_ust" in active:
            _ust_blob = _git_blob("d906e6df4", "sr-52/v2-130m-ust/recipe/data_prep.py")
            ust_extra_helpers = _ust_blob[
                _ust_blob.index("# --- Zero-Hardcoding Runtime Universal Schema Transduction (UST) ---")
                : _ust_blob.index("def _encode_one_source_task(")
            ]
            ust_probe_init = (
                '        u_sp = ust_specs.get(str(sk)) if isinstance(ust_specs, dict) else None\n'
                '        u_rt = compile_align_runtime(u_sp) if u_sp is not None else None\n'
                '        u_need_rk = bool(u_sp is not None and u_sp.get("path_mode"))\n'
            )
            ust_probe_doc = (
                '            if u_rt is not None:\n'
                '                rk_p = canon_repo_key(rec.get("repo_key") or rec.get("repo") or "") if u_need_rk else ""\n'
                '                txt = align_extra_session(strip_bos_eos_text(txt), rk_p, u_rt)\n'
            )
            ust_worker_init = (
                '    ust_spec = None\n'
                '    ust_rt = None\n'
                '    ust_need_rk = False\n'
                '    ust_sp_path = str(task.get("ust_specs_path") or "")\n'
                '    if ust_sp_path and os.path.isfile(ust_sp_path):\n'
                '        with open(ust_sp_path, "r", encoding="utf-8") as _f_sp:\n'
                '            _all_sp = json.load(_f_sp)\n'
                '        tagger.mask_empty_args = bool((_all_sp.get("_meta") or {}).get("mask_empty_args", False))\n'
                '        if kind == "gz":\n'
                '            ust_spec = _all_sp.get(str(sk))\n'
                '            if ust_spec is not None:\n'
                '                ust_rt = compile_align_runtime(ust_spec)\n'
                '                ust_need_rk = bool(ust_spec.get("path_mode"))\n'
            )
            ust_worker_body = (
                '                        if ust_rt is not None:\n'
                '                            rk_u = canon_repo_key(rec.get("repo_key") or rec.get("repo") or "") if ust_need_rk else ""\n'
                '                            aln_body = align_extra_session(raw_body, rk_u, ust_rt) if keep_c else raw_body\n'
                '                        else:\n'
                '                            aln_body = raw_body\n'
                '                        if aln_body != raw_body:\n'
                '                            if in_b:\n'
                '                                batch_items.append((raw_body, True, True, line_no, True, False, ppos_i))\n'
                '                            if keep_c:\n'
                '                                batch_items.append((aln_body, True, True, line_no, False, True, ppos_i))\n'
                '                        else:\n'
                '                            batch_items.append((aln_body, True, True, line_no, in_b, keep_c, ppos_i))'
            )
            ust_fit_r0_block = (
                '        ust_specs_r0 = _fit_all_ust_specs(\n'
                '            train_dir=train_dir,\n'
                '            sources=sources,\n'
                '            src_toks=src_toks,\n'
                '            src_offs=src_offs,\n'
                '            src_dec=src_dec,\n'
                '            is_cpu_only=is_cpu_only,\n'
                '        )\n'
                '        with open(os.path.join(tmp_dir, "ust_specs.json"), "w", encoding="utf-8") as _f_ust:\n'
                '            json.dump(ust_specs_r0, _f_ust)\n'
            )
        else:
            ust_extra_helpers = ""
            ust_probe_init = ""
            ust_probe_doc = ""
            ust_worker_init = ""
            ust_worker_body = "                        batch_items.append((raw_body, True, True, line_no, in_b, keep_c, ppos_i))"
            ust_fit_r0_block = "        ust_specs_r0 = {}\n"
        use_ust_lit = "True" if "d_ust" in active else "False"
        pool_tag_call = (
            "tagger.tag_session_slice(ids_no_eos, 0, L, encode_think_src_as_9=True)"
            if "d4_wincats" in active
            else "tagger.tag_session_slice(ids_no_eos, 0, L)"
        )
        g3_batch = 128 if "g3_fastprep" in active else 32
        g3_buf = "8 << 20" if "g3_fastprep" in active else "4 << 20"
        g3_decomp = 'shutil.which("pigz")' if "g3_fastprep" in active else 'shutil.which("pigz") or shutil.which("gzip")'
        hc_fit_args = (
            "            tc_frac=0.60,\n"
            "            conj_frac=0.30,\n"
            "            rr_tc=True,\n"
            if "homoconj_bpe" in active
            else "            tc_frac=0.10,\n"
        )
        if "doc_pack" in active:
            pool_stream_build_block = '''    pack_npz = os.path.join(tmp_dir, "packed_plan.npz")
    t_pack = time.perf_counter()
    if rank == 0:
        if pool_mode_cur == "d2b" and d2b_zone_bounds is not None:
            n_p0_f, n_pw, tot_w = d2b_zone_bounds
            def _slice_sess_range(lo_tok: int, hi_tok: int):
                if hi_tok <= lo_tok:
                    return [], []
                cum_e = np.cumsum(stream_len, dtype=np.int64)
                cum_s = np.empty_like(cum_e)
                cum_s[0] = 0
                if len(cum_e) > 1:
                    cum_s[1:] = cum_e[:-1]
                ks = np.flatnonzero((cum_e > lo_tok) & (cum_s < hi_tok))
                sub_meta = []
                sub_l = []
                for ki in ks:
                    k_int = int(ki)
                    a0 = max(0, lo_tok - int(cum_s[k_int]))
                    b0 = min(int(stream_len[k_int]), hi_tok - int(cum_s[k_int]))
                    if b0 > a0:
                        sub_meta.append((k_int, a0))
                        sub_l.append(b0 - a0)
                return sub_meta, np.asarray(sub_l, dtype=np.int64)

            zones_w_off = [np.zeros(1, dtype=np.int32)]
            zones_sk, zones_sa, zones_sl = [], [], []
            real_kept = 0
            cur_seg = 0
            for z_i, (zt0, zt1) in enumerate(((0, n_p0_f * T), (n_p0_f * T, n_pw * T), (n_pw * T, int(np.sum(stream_len))))):
                s_meta, s_lens = _slice_sess_range(zt0, zt1)
                if len(s_lens) == 0 or int(np.sum(s_lens)) < T:
                    continue
                wo_z, sk_z, sa_z, sl_z, rk_z = build_packed_plan(s_lens, T=T, seed=int(seed) + 31 * z_i)
                map_k = np.asarray([m[0] for m in s_meta], dtype=np.int32)
                map_a = np.asarray([m[1] for m in s_meta], dtype=np.int32)
                zones_sk.append(map_k[sk_z])
                zones_sa.append(map_a[sk_z] + sa_z)
                zones_sl.append(sl_z)
                zones_w_off.append(wo_z[1:] + cur_seg)
                cur_seg += len(sk_z)
                real_kept += rk_z
            win_off = np.concatenate(zones_w_off).astype(np.int32)
            seg_k = np.concatenate(zones_sk).astype(np.int32) if zones_sk else np.zeros(0, dtype=np.int32)
            seg_a = np.concatenate(zones_sa).astype(np.int32) if zones_sa else np.zeros(0, dtype=np.int32)
            seg_len = np.concatenate(zones_sl).astype(np.int32) if zones_sl else np.zeros(0, dtype=np.int32)
        else:
            win_off, seg_k, seg_a, seg_len, real_kept = build_packed_plan(stream_len, T=T, seed=int(seed))
        np.savez(
            pack_npz,
            win_off=win_off,
            seg_k=seg_k,
            seg_a=seg_a,
            seg_len=seg_len,
            real_kept=np.array([real_kept], dtype=np.int64),
        )
    if use_ddp:
        dist.barrier()
    if rank != 0:
        with np.load(pack_npz) as z:
            win_off = z["win_off"].copy()
            seg_k = z["seg_k"].copy()
            seg_a = z["seg_a"].copy()
            seg_len = z["seg_len"].copy()
            real_kept = int(z["real_kept"][0])
    stream = FracInklingStream(
        tok_mmaps=tok_mmaps,
        cat_mmaps=cat_mmaps,
        start=stream_start,
        length=stream_len,
        src=stream_src,
        T=T,
        total_universe_sessions=N_sess,
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        win_off=win_off,
        seg_k=seg_k,
        seg_a=seg_a,
        seg_len=seg_len,
    )'''
        else:
            pool_stream_build_block = '''    stream = FracInklingStream(
        tok_mmaps=tok_mmaps,
        cat_mmaps=cat_mmaps,
        start=stream_start,
        length=stream_len,
        src=stream_src,
        T=T,
        total_universe_sessions=N_sess,
    )'''
        pool_helpers_and_store = d1b_extra_helpers + ust_extra_helpers + f'''
_RE_FAST_RES = re.compile(rb'"resolved"\\s*:\\s*(-?\\d+|true|false|null)')


def _fast_header_resolved(raw_ln: bytes) -> tuple[bool, bool]:
    m = _RE_FAST_RES.search(raw_ln, 0, 512)
    if m is None:
        t_pos = raw_ln.find(b'"text"')
        if t_pos > 0:
            m = _RE_FAST_RES.search(raw_ln, 0, t_pos)
    if m is None:
        return False, False
    v = m.group(1)
    return True, bool(v in (b"1", b"true"))


def _probe_pool_source_tiers(
    train_dir: str,
    tok_json: str,
    sources: list[dict],
    sample_lines: int = 32,
    ust_specs: dict | None = None,
) -> dict[int, dict]:
    """Runtime-only schema & resolved-rate probe against `--data/train` (zero hardcoded subset/tool names)."""
    offs = np.load(os.path.join(train_dir, "offsets.npy"))
    n_tr_toks = int(offs[-1, 1]) if len(offs) > 0 else 0
    toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r", shape=(n_tr_toks,))
    dec = SourceDecoder(tok_json)
    n_docs = len(offs)
    step = max(1, n_docs // 64)
    prim_tools: set[str] = set()
    n_sampled = 0
    n_think = 0
    for idx in range(0, n_docs, step):
        if n_sampled >= 64:
            break
        lo, hi = int(offs[idx, 0]), int(offs[idx, 1])
        if hi - lo <= 4:
            continue
        body, _, _ = dec.decode_body(toks, lo, min(hi, lo + 16384))
        if not body:
            continue
        n_sampled += 1
        if "<think>" in body:
            n_think += 1
        prim_tools.update(_TOOL_NAME_RE.findall(body))
    req_think = (n_think >= max(1, int(0.5 * n_sampled)))

    out: dict[int, dict] = {{}}
    for s in sources:
        sk = int(s["sk"])
        n_tot = int(s["sessions"])
        if sk == 0 or str(s["kind"]) == "bin":
            out[sk] = {{"tier": 3, "has_res1": True, "res1_rate": 1.0, "res1_est": n_tot}}
            continue
        raws = _sample_gz_lines(str(s["gz_path"]), max_lines=sample_lines)
        if not raws:
            out[sk] = {{"tier": 0, "has_res1": False, "res1_rate": 0.0, "res1_est": 0}}
            continue
{ust_probe_init}        n_valid = 0
        n_res1 = 0
        n_th = 0
        n_tc_docs = 0
        sub_tools: set[str] = set()
        for raw_ln in raws:
            try:
                rec = json.loads(raw_ln)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            txt = rec.get("text")
            if not isinstance(txt, str) or not txt:
                continue
{ust_probe_doc}            n_valid += 1
            if rec.get("resolved") in (1, True):
                n_res1 += 1
            if "<think>" in txt:
                n_th += 1
            tcs = _TOOL_NAME_RE.findall(txt)
            if tcs:
                n_tc_docs += 1
                sub_tools.update(tcs)
        if n_valid == 0:
            out[sk] = {{"tier": 0, "has_res1": False, "res1_rate": 0.0, "res1_est": 0}}
            continue
        has_r1 = n_res1 > 0
        r1_rate = n_res1 / float(n_valid)
        r1_est = int(round(r1_rate * n_tot))
        tools_ok = bool(prim_tools) and (n_tc_docs >= max(1, int(0.25 * n_valid))) and sub_tools.issubset(prim_tools)
        think_ok = (n_th >= int(0.50 * n_valid)) if req_think else True
        if has_r1 and tools_ok and think_ok:
            tier = 2
        elif has_r1 and tools_ok:
            tier = 1
        else:
            tier = 0
        out[sk] = {{"tier": tier, "has_res1": has_r1, "res1_rate": r1_rate, "res1_est": r1_est}}
    return out


def _encode_pool_shard_task(task: dict) -> dict:
    """Sharded parallel encoder for `d1_res1` / `d2a_schemamix` / `d2b_upsample`."""
    t0 = time.perf_counter()
    if str(task.get("kind")) == "bin_res_scan":
        gz_p = str(task["gz_path"])
        n_exp = int(task["sessions"])
        flags = np.ones(n_exp, dtype=np.uint8)
        decomp_r = {g3_decomp}
        proc_r = None
        try:
            if decomp_r is not None:
                proc_r = subprocess.Popen([decomp_r, "-dc", gz_p], stdout=subprocess.PIPE, bufsize=1 << 23)
                assert proc_r.stdout is not None
                it_r = enumerate(proc_r.stdout)
            elif _HAS_PA:
                it_r = enumerate(io.BufferedReader(_pa.input_stream(gz_p, compression="gzip"), buffer_size={g3_buf}))
            else:
                it_r = enumerate(gzip.open(gz_p, "rb"))
            for i_ln, raw_ln in it_r:
                if i_ln >= n_exp:
                    break
                known, is_r1 = _fast_header_resolved(raw_ln)
                if known:
                    flags[i_ln] = 1 if is_r1 else 0
                else:
                    try:
                        rec_r = json.loads(raw_ln)
                        flags[i_ln] = 1 if (isinstance(rec_r, dict) and rec_r.get("resolved") in (1, True)) else 0
                    except Exception:
                        flags[i_ln] = 0
        finally:
            if proc_r is not None:
                try:
                    if proc_r.stdout is not None:
                        proc_r.stdout.close()
                except Exception:
                    pass
                if proc_r.poll() is None:
                    proc_r.terminate()
                    try:
                        proc_r.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc_r.kill()
                        proc_r.wait()
        np.save(str(task["out_npy"]), flags)
        return {{"tid": -1, "sk": -1, "name": "train_res_scan", "docs": n_exp, "tokens": 0, "base_tokens": 0, "elapsed_s": round(time.perf_counter() - t0, 2)}}

    tid = int(task["tid"])
    sk = int(task["sk"])
    name = str(task["name"])
    kind = str(task["kind"])
    lo_idx = int(task["lo_idx"])
    hi_idx = int(task["hi_idx"])
    cand_mode = str(task["cand_mode"])
    cand_hi = int(task["cand_hi"])
{d1b_worker_init}    tmp_dir = str(task["tmp_dir"])
    u16_out_path = os.path.join(tmp_dir, f"shard_{{tid:03d}}.u16")
    u8_out_path = os.path.join(tmp_dir, f"shard_{{tid:03d}}.u8")
    meta_out_path = os.path.join(tmp_dir, f"shard_{{tid:03d}}.meta.npy")

    scan_tbl = np.load(str(task["scan_npy"]))  # shape (M, 3): [loc_idx, in_base, ppos]
    if len(scan_tbl) == 0 and cand_mode not in ("all", "res1", "dom_filter"):
        open(u16_out_path, "wb").close()
        open(u8_out_path, "wb").close()
        np.save(meta_out_path, np.zeros((0, 4), dtype=np.int64))
        return {{"tid": tid, "sk": sk, "name": name, "docs": 0, "tokens": 0, "base_tokens": 0, "elapsed_s": 0.0}}

    ctok = M.CopyTikTok.load(str(task["ctok_path"]))
    tagger = ToolArgsTokenTagger(ctok)
{ust_worker_init}    bos_id = ctok.bos_id
    eos_id = ctok.eos_id
    bos_len = len(BOS_LITERAL)

    kept_local: list[int] = []
    kept_ppos: list[int] = []
    kept_lens: list[int] = []
    base_tokens = 0
    tok_parts: list[np.ndarray] = []
    cat_parts: list[np.ndarray] = []
    buf_toks = 0
    batch_items: list[tuple[str, bool, bool, int, bool, bool, int]] = []

    def _flush_batch(ft, fc):
        nonlocal buf_toks, base_tokens
        if not batch_items:
            return
        texts_b = [x[0] for x in batch_items]
        enc_list = ctok.encode_batch(texts_b, num_threads=2)
        for ids, (_, hb, he, loc_i, in_b, keep_c, ppos_i) in zip(enc_list, batch_items):
            n_mid = len(ids)
            L = n_mid + (1 if hb else 0) + (1 if he else 0)
            if in_b:
                base_tokens += L
            if not keep_c:
                continue
            arr = np.empty(L, dtype=np.uint16)
            p = 0
            if hb:
                arr[0] = bos_id
                p = 1
            if n_mid:
                arr[p : p + n_mid] = np.asarray(ids, dtype=np.uint16)
                p += n_mid
            if he:
                arr[p] = eos_id
            ids_no_eos = arr[:-1].astype(np.int64) if he else arr.astype(np.int64)
            cats = {pool_tag_call}
            kept_local.append(loc_i)
            kept_ppos.append(ppos_i)
            kept_lens.append(L)
            tok_parts.append(arr)
            cat_parts.append(cats)
            buf_toks += L
        batch_items.clear()
        if buf_toks >= (1 << 20):
            ft.write(np.concatenate(tok_parts).tobytes())
            fc.write(np.concatenate(cat_parts).tobytes())
            tok_parts.clear()
            cat_parts.clear()
            buf_toks = 0

    with open(u16_out_path, "wb") as ft, open(u8_out_path, "wb") as fc:
        if kind == "bin":
            src_dec = SourceDecoder(str(task["tok_json"]))
            offs = np.load(str(task["offsets_npy"]))
            n_tok_src = int(offs[-1, 1]) if len(offs) > 0 else 0
            mm = np.memmap(str(task["tokens_bin"]), dtype=np.uint32, mode="r", shape=(n_tok_src,))
            for row in scan_tbl:
                loc_i, in_b_i, ppos_i = int(row[0]), bool(row[1]), int(row[2])
                in_c = (loc_i < cand_hi) if cand_mode == "all" else in_b_i
                if not in_b_i and not in_c:
                    continue
                s0, s1 = int(offs[loc_i, 0]), int(offs[loc_i, 1])
                body, hb, he = src_dec.decode_body(mm, s0, s1)
                batch_items.append((body, hb, he, loc_i, in_b_i, in_c, ppos_i))
                if len(batch_items) >= {g3_batch}:
                    _flush_batch(ft, fc)
            _flush_batch(ft, fc)
        else:
            gz_path = str(task["gz_path"])
            n_rows = len(scan_tbl)
            if n_rows > 0:
                stop_excl = min(hi_idx, int(scan_tbl[-1, 0]) + 1)
                r_ptr = 0
                decomp = {g3_decomp}
                proc = None
                try:
                    if decomp is not None:
                        proc = subprocess.Popen([decomp, "-dc", gz_path], stdout=subprocess.PIPE, bufsize=1 << 23)
                        assert proc.stdout is not None
                        line_iter = enumerate(proc.stdout)
                    elif _HAS_PA:
                        raw_in = _pa.input_stream(gz_path, compression="gzip")
                        line_iter = enumerate(io.BufferedReader(raw_in, buffer_size={g3_buf}))
                    else:
                        line_iter = enumerate(gzip.open(gz_path, "rb"))

                    for line_no, raw_ln in line_iter:
                        if line_no < lo_idx:
                            continue
                        if line_no >= stop_excl or r_ptr >= n_rows:
                            break
                        while r_ptr < n_rows and int(scan_tbl[r_ptr, 0]) < line_no:
                            r_ptr += 1
                        if r_ptr >= n_rows or int(scan_tbl[r_ptr, 0]) != line_no:
                            continue
                        in_b = bool(scan_tbl[r_ptr, 1])
                        ppos_i = int(scan_tbl[r_ptr, 2])
                        r_ptr += 1

                        if cand_mode == "none" or line_no >= cand_hi:
                            if not in_b:
                                continue
                            rec = json.loads(raw_ln)
                            keep_c = False
                        elif cand_mode == "base_only":
                            if not in_b:
                                continue
                            rec = json.loads(raw_ln)
                            keep_c = True
                        elif cand_mode == "all":
                            rec = json.loads(raw_ln)
                            keep_c = True
{d1b_dom_filter_branch}                        else:  # cand_mode == "res1"
                            if not in_b:
                                known, is_r1 = _fast_header_resolved(raw_ln)
                                if known and not is_r1:
                                    continue
                            rec = json.loads(raw_ln)
                            keep_c = bool(isinstance(rec, dict) and rec.get("resolved") in (1, True))
                            if not in_b and not keep_c:
                                continue

                        t = rec["text"]
                        raw_body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
{ust_worker_body}
                        if len(batch_items) >= {g3_batch}:
                            _flush_batch(ft, fc)
                    _flush_batch(ft, fc)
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

        if tok_parts:
            ft.write(np.concatenate(tok_parts).tobytes())
            fc.write(np.concatenate(cat_parts).tobytes())
            tok_parts.clear()
            cat_parts.clear()

    n_kept = len(kept_lens)
    if n_kept > 0:
        lens_arr = np.asarray(kept_lens, dtype=np.int64)
        ends = np.cumsum(lens_arr, dtype=np.int64)
        starts = np.empty_like(ends)
        starts[0] = 0
        if n_kept > 1:
            starts[1:] = ends[:-1]
        loc_arr = np.asarray(kept_local, dtype=np.int64)
        ppos_arr = np.asarray(kept_ppos, dtype=np.int64)
        np.save(meta_out_path, np.stack([loc_arr, starts, ends, ppos_arr], axis=1))
        tot_kept_toks = int(ends[-1])
    else:
        np.save(meta_out_path, np.zeros((0, 4), dtype=np.int64))
        tot_kept_toks = 0

    return {{
        "tid": tid,
        "sk": sk,
        "name": name,
        "docs": n_kept,
        "tokens": tot_kept_toks,
        "base_tokens": int(base_tokens),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }}


def d2b_p_extra(t_frac: float, p0: float = 0.45, anneal_start: float = 0.58, anneal_end: float = 0.76) -> float:
    import math as _m

    if t_frac <= anneal_start:
        return p0
    if t_frac >= anneal_end:
        return 0.0
    u = (t_frac - anneal_start) / max(1e-6, anneal_end - anneal_start)
    return p0 * 0.5 * (1.0 + _m.cos(_m.pi * u))


def _solve_bounded_slot_mask(p_prim: np.ndarray, target_k: int, rng: np.random.Generator) -> np.ndarray:
    n = int(len(p_prim))
    k = max(0, min(n, int(target_k)))
    if k == 0:
        return np.zeros(n, dtype=bool)
    if k == n:
        return np.ones(n, dtype=bool)
    p = np.clip(p_prim.astype(np.float64), 0.0, 1.0)
    fixed_one = p >= (1.0 - 1e-12)
    n_one = int(fixed_one.sum())
    if n_one >= k:
        idx_ones = np.flatnonzero(fixed_one)
        keep = rng.choice(idx_ones, size=k, replace=False) if n_one > k else idx_ones
        out = np.zeros(n, dtype=bool)
        out[keep] = True
        return out
    rem = (~fixed_one) & (p > 1e-12)
    rem_k = k - n_one
    n_rem = int(rem.sum())
    if n_rem <= rem_k:
        out = fixed_one.copy()
        out[rem] = True
        if int(out.sum()) < k:
            zeros = np.flatnonzero(~out)
            add = rng.choice(zeros, size=(k - int(out.sum())), replace=False)
            out[add] = True
        return out
    p_rem = p[rem]
    lo_s, hi_s = 0.0, 1e6
    for _ in range(48):
        mid = 0.5 * (lo_s + hi_s)
        if float(np.minimum(1.0, mid * p_rem).sum()) < rem_k:
            lo_s = mid
        else:
            hi_s = mid
    q_rem = np.minimum(1.0, 0.5 * (lo_s + hi_s) * p_rem)
    u = float(rng.random())
    acc = u
    chosen_rem = np.zeros(n_rem, dtype=bool)
    for i in range(n_rem):
        acc += float(q_rem[i])
        if acc >= 1.0:
            chosen_rem[i] = True
            acc -= 1.0
    diff = rem_k - int(chosen_rem.sum())
    if diff > 0:
        cand = np.flatnonzero(~chosen_rem)
        chosen_rem[cand[np.argsort(-q_rem[cand])[:diff]]] = True
    elif diff < 0:
        cand = np.flatnonzero(chosen_rem)
        chosen_rem[cand[np.argsort(q_rem[cand])[: (-diff)]]] = False
    out = fixed_one.copy()
    out[rem] = chosen_rem
    return out


def _append_pool_passes(
    pools_ordered: list[list[tuple[int, int, int, int, int]]],
    target_tok: int,
    max_passes: int,
    rng: np.random.Generator,
):
    out_tid: list[int] = []
    out_start: list[int] = []
    out_len: list[int] = []
    out_osk: list[int] = []
    out_loc: list[int] = []
    pass_toks: list[int] = []
    acc = 0
    if target_tok <= 0:
        return (
            np.zeros(0, dtype=np.int16),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int16),
            np.zeros(0, dtype=np.int64),
            pass_toks,
        )
    non_empty = [p for p in pools_ordered if len(p) > 0]
    if not non_empty:
        return (
            np.zeros(0, dtype=np.int16),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int16),
            np.zeros(0, dtype=np.int64),
            pass_toks,
        )
    for _ in range(max(1, int(max_passes))):
        before = acc
        for pool in non_empty:
            perm_idx = rng.permutation(len(pool))
            for pi in perm_idx:
                osk, loc_i, tid, s_i, L_i = pool[int(pi)]
                take = min(L_i, target_tok - acc)
                if take <= 0:
                    break
                out_tid.append(tid)
                out_start.append(s_i)
                out_len.append(take)
                out_osk.append(osk)
                out_loc.append(loc_i)
                acc += take
                if acc >= target_tok:
                    break
            if acc >= target_tok:
                break
        pass_toks.append(acc - before)
        if acc >= target_tok:
            break
    return (
        np.asarray(out_tid, dtype=np.int16),
        np.asarray(out_start, dtype=np.int64),
        np.asarray(out_len, dtype=np.int64),
        np.asarray(out_osk, dtype=np.int16),
        np.asarray(out_loc, dtype=np.int64),
        pass_toks,
    )
'''
        pool_build_fn = f'''def build_sandbox_frac_store(
    data_dir: str,
    out_dir: str,
    seed: int,
    frac: float,
    T: int,
    B: int,
    rank: int,
    world: int,
    use_ddp: bool,
    is_cpu_only: bool = False,
):
    """Fits `CopyTikTok` (`seed=0`) and builds the `{pool_mode}` mmap store across all DDP ranks."""
    import math
    import torch.distributed as dist

    if not (0.0 < frac <= 1.0):
        raise ValueError(f"FRAC must satisfy 0 < FRAC <= 1.0, got {{frac}}")

    t0 = time.perf_counter()
    train_dir = os.path.join(data_dir, "train")
    tok_json = resolve_tokenizer_json(data_dir)
    ctok_out_path = os.path.join(out_dir, "custom_tok.json")

    is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
    eff_frac = min(frac, 0.02) if (is_smoke_lane and frac > 0.02) else frac
    sources = discover_all_sources(train_dir, include_extra=(not is_cpu_only))

    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        t_fit = time.perf_counter()
        src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
        n_tr_toks = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
        src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r", shape=(n_tr_toks,))
        src_dec = SourceDecoder(tok_json)
        extra_gz_p = [] if is_cpu_only else discover_schema_matched_extra_gz(train_dir)
        fit_docs = 256 if is_cpu_only else 2800
        ctok_r0 = fit_copy_tokenizer(
            src_toks,
            src_offs,
            src_dec,
            target_vocab=32768,
            fit_docs=fit_docs,
            seed=0,
            slice_toks=4096,
            max_mb=48.0,
{hc_fit_args}            extra_gz_paths=extra_gz_p,
        )
        ctok_r0.save(ctok_out_path)
        fit_s = round(time.perf_counter() - t_fit, 2)
        tmp_dir = tempfile.mkdtemp(prefix="nanotb_v2_store_")
{ust_fit_r0_block}        ust_aligned_r0 = sum(1 for k in ust_specs_r0 if not str(k).startswith("_"))
        ust_aligned_sks_r0 = [int(k) for k in ust_specs_r0 if not str(k).startswith("_")]
        tier_map_r0 = _probe_pool_source_tiers(
            train_dir, tok_json, sources, ust_specs=(ust_specs_r0 if {use_ust_lit} else None)
        )
        dom_plan_r0 = {d1b_dom_plan_r0_expr}
        meta_bcast = [tmp_dir, fit_s, tier_map_r0, dom_plan_r0, ust_aligned_r0, ust_aligned_sks_r0]
    else:
        meta_bcast = [None, 0.0, None, None, 0, []]

    if use_ddp:
        dist.broadcast_object_list(meta_bcast, src=0)
    tmp_dir = str(meta_bcast[0])
    fit_s = float(meta_bcast[1])
    tier_map: dict[int, dict] = {{int(k): v for k, v in dict(meta_bcast[2]).items()}}
    dom_plan: dict = dict(meta_bcast[3])
    ust_aligned_sources = int(meta_bcast[4])
    ust_aligned_sks = set(int(x) for x in (meta_bcast[5] or []))
    ust_specs_path = os.path.join(tmp_dir, "ust_specs.json") if {use_ust_lit} else ""
    ctok = M.CopyTikTok.load(ctok_out_path)

    src_counts = [int(s["sessions"]) for s in sources]
    N_sess = int(sum(src_counts))
    perm = np.random.default_rng(int(seed)).permutation(N_sess)
    inv_perm = np.empty(N_sess, dtype=np.int32)
    inv_perm[perm] = np.arange(N_sess, dtype=np.int32)
    if is_cpu_only:
        k_sess = min(N_sess, max(64, int(B) * 8))
    else:
        k_sess = max(1, min(N_sess, int(round(eff_frac * N_sess))))

    pool_mode_cur = "{pool_mode}"
    dom_active_d1b = bool(dom_plan.get("active", False)) and (pool_mode_cur == "d1b") and (not is_cpu_only)
    require_repo_d1b = bool(dom_plan.get("require_repo", False))
    target_langs_d1b = list(dom_plan.get("target_langs", []))
    src_modes_d1b: dict[int, str] = {{int(k): str(v) for k, v in dict(dom_plan.get("src_modes", {{}})).items()}}
    n_oh_est = sum(int(tier_map[int(s["sk"])]["res1_est"]) for s in sources if int(tier_map[int(s["sk"])]["tier"]) in (1, 2))
    n_r1_all_est = sum(int(tier_map[int(s["sk"])]["res1_est"]) for s in sources)
    f_d1_est = max(0.05, float(n_r1_all_est) / float(max(1, N_sess)))

    if pool_mode_cur == "d1":
        cand_frac_d1 = 1.0 if is_cpu_only else min(1.0, 1.35 * ((float(k_sess) + 64.0) / float(max(1, N_sess))) / f_d1_est)
        k_cand_d1 = max(k_sess, min(N_sess, int(round(cand_frac_d1 * N_sess))))
    elif pool_mode_cur == "d1b":
        est_share_d1b = max(0.15, float(dom_plan.get("est_tok_share", 1.0)))
        k_cand_d1b = min(N_sess, max(k_sess + 512, int(math.ceil((k_sess / est_share_d1b) * 1.28)))) if dom_active_d1b else k_sess
    elif pool_mode_cur == "d2a":
        if is_cpu_only:
            cand_prefix_d2a = 1.0
            encode_t0_d2a = False
        elif is_smoke_lane:
            cand_prefix_d2a = min(1.0, max(0.32, (1.45 * k_sess) / max(1, n_oh_est)))
            encode_t0_d2a = False
        else:
            cand_prefix_d2a = 1.0
            encode_t0_d2a = bool(k_sess > int(1.50 * max(1, n_oh_est)))
    elif pool_mode_cur == "ust":
        k_cand_ust = (
            k_sess
            if (is_cpu_only or ust_aligned_sources <= 0)
            else max(k_sess, min(N_sess, int(round(1.08 * k_sess)) + 64))
        )
    else:  # d2b
        n_prim_tot = int(sources[0]["sessions"]) if sources else 0
        est_need_extra = max(0.0, float(k_sess) - min(3.0 * n_prim_tot, 0.72 * float(k_sess)))
        if is_cpu_only or len(sources) <= 1:
            k_cand_d2b = k_sess
            k_cand_t0_d2b = k_sess
        else:
            f_oh = max(0.02, float(n_oh_est) / float(max(1, N_sess)))
            cand_frac_ex = min(1.0, max(float(eff_frac), 1.45 * ((est_need_extra + 64.0) / float(max(1, N_sess))) / f_oh))
            k_cand_d2b = max(k_sess, min(N_sess, int(round(cand_frac_ex * N_sess))))
            k_cand_t0_d2b = N_sess if est_need_extra > 0.90 * float(max(1, n_oh_est)) else k_sess

    g_bounds = np.concatenate([[0], np.cumsum(src_counts, dtype=np.int64)])
    tasks_all: list[dict] = []
    tid_counter = 0

    for s in sources:
        sk = int(s["sk"])
        n_sk = int(s["sessions"])
        t_info = tier_map[sk]
        tier = int(t_info["tier"])
        has_res1 = bool(t_info["has_res1"])
        g0, g1 = int(g_bounds[sk]), int(g_bounds[sk + 1])
        ppos_src = inv_perm[g0:g1]
        in_base_src = ppos_src < k_sess

        if is_cpu_only:
            cand_mode = "base_only"
            cand_cap = n_sk
            n_sh = 1
            active_src = in_base_src
        elif pool_mode_cur == "d1":
            if sk == 0:
                cand_mode = "all"
                cand_cap = n_sk
                n_sh = 4 if n_sk >= 4096 else 1
                active_src = np.ones(n_sk, dtype=bool)
            else:
                cand_mode = "res1" if has_res1 else "none"
                cand_cap = n_sk if has_res1 else 0
                n_sh = 2 if (int(s["size_bytes"]) >= (1700 << 20) and n_sk >= 4096) else 1
                active_src = in_base_src | ((ppos_src < k_cand_d1) if has_res1 else False)
        elif pool_mode_cur == "d1b":
            c_m_d1b = src_modes_d1b.get(sk, "all") if dom_active_d1b else "all"
            if c_m_d1b == "skip":
                cand_mode = "none"
                cand_cap = 0
                n_sh = 1
                active_src = in_base_src
            elif c_m_d1b == "all":
                cand_mode = "all"
                cand_cap = n_sk
                n_sh = 4 if (sk == 0 and n_sk >= 4096) else (2 if (str(s["kind"]) == "gz" and int(s["size_bytes"]) >= (3 << 30) and n_sk >= 64) else 1)
                active_src = in_base_src | (ppos_src < k_cand_d1b)
            else:
                cand_mode = "dom_filter"
                cand_cap = n_sk
                n_sh = 2 if (str(s["kind"]) == "gz" and int(s["size_bytes"]) >= (3 << 30) and n_sk >= 64) else 1
                active_src = in_base_src | (ppos_src < k_cand_d1b)
        elif pool_mode_cur == "d2a":
            if tier == 3:
                cand_mode = "all"
                cand_cap = max(1, min(n_sk, int(round(cand_prefix_d2a * n_sk))))
                n_sh = 4 if n_sk >= 4096 else 1
                active_src = in_base_src | (np.arange(n_sk) < cand_cap)
            elif tier in (1, 2):
                cand_mode = "res1"
                cand_cap = max(1, min(n_sk, int(round(cand_prefix_d2a * n_sk))))
                n_sh = 2 if (int(s["size_bytes"]) >= (1700 << 20) and n_sk >= 4096) else 1
                active_src = in_base_src | (np.arange(n_sk) < cand_cap)
            elif encode_t0_d2a and has_res1:
                cand_mode = "res1"
                cand_cap = n_sk
                n_sh = 2 if (int(s["size_bytes"]) >= (3200 << 20) and n_sk >= 4096) else 1
                active_src = np.ones(n_sk, dtype=bool)
            else:
                cand_mode = "none"
                cand_cap = 0
                n_sh = 1
                active_src = in_base_src
        elif pool_mode_cur == "ust":
            cand_mode = "all"
            cand_cap = n_sk
            if sk == 0:
                n_sh = 4 if n_sk >= 4096 else 1
            else:
                n_sh = 2 if (int(s["size_bytes"]) >= (1700 << 20) and n_sk >= 4096) else 1
            active_src = in_base_src | (ppos_src < k_cand_ust)
        else:  # d2b
            if tier == 3:
                cand_mode = "all"
                cand_cap = n_sk
                n_sh = 4 if n_sk >= 4096 else 1
                active_src = np.ones(n_sk, dtype=bool)
            elif tier in (1, 2):
                cand_mode = "res1"
                cand_cap = n_sk
                n_sh = 2 if (int(s["size_bytes"]) >= (1700 << 20) and n_sk >= 4096) else 1
                active_src = in_base_src | (ppos_src < k_cand_d2b)
            elif has_res1 and k_cand_t0_d2b > k_sess:
                cand_mode = "res1"
                cand_cap = n_sk
                n_sh = 2 if (int(s["size_bytes"]) >= (3200 << 20) and n_sk >= 4096) else 1
                active_src = in_base_src | (ppos_src < k_cand_t0_d2b)
            else:
                cand_mode = "none"
                cand_cap = 0
                n_sh = 1
                active_src = in_base_src

        act_locs = np.flatnonzero(active_src).astype(np.int64)
        act_in_b = in_base_src[act_locs].astype(np.int64)
        act_ppos = ppos_src[act_locs].astype(np.int64)

        for sh in range(n_sh):
            lo_i = (sh * n_sk) // n_sh
            hi_i = ((sh + 1) * n_sk) // n_sh
            sh_m = (act_locs >= lo_i) & (act_locs < hi_i)
            sh_locs = act_locs[sh_m]
            sh_scan = np.stack([sh_locs, act_in_b[sh_m], act_ppos[sh_m]], axis=1) if len(sh_locs) > 0 else np.zeros((0, 3), dtype=np.int64)
            cand_hi = min(hi_i, cand_cap) if cand_mode in ("all", "res1", "dom_filter") else (hi_i if cand_mode == "base_only" else lo_i)
            scan_npy = os.path.join(tmp_dir, f"scan_{{tid_counter:03d}}.npy")
            if rank == 0:
                np.save(scan_npy, sh_scan)

            if str(s["kind"]) == "bin":
                est_work = max(1, int(s["size_bytes"]) // max(1, n_sh))
            else:
                stop_ln = (int(sh_locs[-1]) + 1) if len(sh_locs) > 0 else 0
                f_read = stop_ln / max(1, n_sk)
                f_enc = len(sh_locs) / max(1, n_sk)
                est_work = max(1, int(s["size_bytes"] * (0.65 * f_read + 1.25 * f_enc))) if len(sh_locs) > 0 else 1

            tasks_all.append({{
                **s,
                "tid": tid_counter,
                "lo_idx": lo_i,
                "hi_idx": hi_i,
                "cand_mode": cand_mode,
                "cand_hi": cand_hi,
                "require_repo": require_repo_d1b,
                "target_langs": target_langs_d1b,
                "ctok_path": ctok_out_path,
                "ust_specs_path": ust_specs_path,
                "ust_active": bool(sk in ust_aligned_sks),
                "tok_json": tok_json,
                "tmp_dir": tmp_dir,
                "scan_npy": scan_npy,
                "est_work": est_work,
            }})
            tid_counter += 1

    n_shards = tid_counter
    train_res1_npy = os.path.join(tmp_dir, "train_res1.npy")
    prim_gz_for_res = os.path.join(train_dir, "sessions.jsonl.gz")
    has_prim_res_scan = (pool_mode_cur == "d2a") and (not is_cpu_only) and os.path.isfile(prim_gz_for_res) and len(sources) > 0
    if has_prim_res_scan:
        tasks_all.append({{
            "tid": -1,
            "sk": -1,
            "name": "train_res_scan",
            "kind": "bin_res_scan",
            "gz_path": prim_gz_for_res,
            "sessions": int(sources[0]["sessions"]),
            "out_npy": train_res1_npy,
            "est_work": int(os.path.getsize(prim_gz_for_res)) // 2,
        }})

    if use_ddp:
        dist.barrier()

    rank_loads = [0] * world
    rank_tasks: list[list[dict]] = [[] for _ in range(world)]
    for t in sorted(tasks_all, key=lambda x: int(x["est_work"]), reverse=True):
        best_r = min(range(world), key=lambda r: rank_loads[r])
        rank_tasks[best_r].append(t)
        rank_loads[best_r] += int(t["est_work"])

    my_tasks = rank_tasks[rank]
    my_stats: list[dict] = []
    if my_tasks:
        if is_cpu_only or len(my_tasks) == 1:
            for t in my_tasks:
                my_stats.append(_encode_pool_shard_task(t))
        else:
            ctx = mp.get_context("spawn")
            n_workers = min(len(my_tasks), 4)
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                for res in ex.map(_encode_pool_shard_task, my_tasks):
                    my_stats.append(res)

    if use_ddp:
        gathered_stats: list[list[dict]] = [[] for _ in range(world)]
        dist.all_gather_object(gathered_stats, my_stats)
        all_stats = [x for sub_l in gathered_stats for x in sub_l]
        dist.barrier()
    else:
        all_stats = my_stats

    shard_stats = sorted([x for x in all_stats if int(x["tid"]) >= 0], key=lambda x: int(x["tid"]))
    target_tokens = int(sum(int(x["base_tokens"]) for x in shard_stats))

    tok_mmaps: list[np.ndarray] = []
    cat_mmaps: list[np.ndarray] = []
    shard_metas: list[np.ndarray] = []
    shard_sk_map: list[int] = [0] * n_shards
    for st_item in shard_stats:
        tid = int(st_item["tid"])
        sk = int(st_item["sk"])
        shard_sk_map[tid] = sk
        meta_arr = np.load(os.path.join(tmp_dir, f"shard_{{tid:03d}}.meta.npy"))
        shard_metas.append(meta_arr)
        u16_p = os.path.join(tmp_dir, f"shard_{{tid:03d}}.u16")
        u8_p = os.path.join(tmp_dir, f"shard_{{tid:03d}}.u8")
        if len(meta_arr) == 0:
            tok_mmaps.append(np.zeros(0, dtype=np.uint16))
            cat_mmaps.append(np.zeros(0, dtype=np.uint8))
        else:
            n_t = int(meta_arr[-1, 2])
            tok_mmaps.append(np.memmap(u16_p, dtype=np.uint16, mode="r", shape=(n_t,)))
            cat_mmaps.append(np.memmap(u8_p, dtype=np.uint8, mode="r", shape=(n_t,)))

    custom_win_order: np.ndarray | None = None
    d2b_zone_bounds: tuple[int, int, int] | None = None

    if is_cpu_only:
        rows_cpu = []
        for tid, meta_arr in enumerate(shard_metas):
            sk = shard_sk_map[tid]
            for row in meta_arr:
                loc_i, s_i, e_i, ppos_i = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                rows_cpu.append((ppos_i, sk, loc_i, tid, s_i, e_i - s_i))
        rows_cpu.sort(key=lambda x: x[0])
        stream_src = np.asarray([r[3] for r in rows_cpu], dtype=np.int16)
        stream_start = np.asarray([r[4] for r in rows_cpu], dtype=np.int64)
        stream_len = np.asarray([r[5] for r in rows_cpu], dtype=np.int64)
        sess_orig_sk = np.asarray([r[1] for r in rows_cpu], dtype=np.int16)
        sess_local_idx = np.asarray([r[2] for r in rows_cpu], dtype=np.int64)
        if pool_mode_cur == "d2b":
            total_win_cpu = max(1, int(np.sum(stream_len) // T))
            custom_win_order = np.random.default_rng(int(seed) + 42).permutation(total_win_cpu).astype(np.int64)
            d2b_zone_bounds = (total_win_cpu, total_win_cpu, total_win_cpu)
    elif pool_mode_cur in ("d1", "d1b", "ust"):
        cand_rows = []
        for tid, meta_arr in enumerate(shard_metas):
            sk = shard_sk_map[tid]
            for row in meta_arr:
                loc_i, s_i, e_i, ppos_i = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                if e_i > s_i:
                    cand_rows.append((ppos_i, sk, loc_i, tid, s_i, e_i - s_i))
        cand_rows.sort(key=lambda x: (x[0], x[1], x[2]))
        if not cand_rows:
            raise RuntimeError("d1_res1 candidate pool is empty")
        ch_tid, ch_s, ch_l, ch_osk, ch_loc = [], [], [], [], []
        acc = 0
        ep = 0
        while acc < target_tokens and ep < 64:
            order_ep = np.arange(len(cand_rows)) if ep == 0 else np.random.default_rng(int(seed) + 10007 * ep).permutation(len(cand_rows))
            for idx_r in order_ep:
                _, sk_r, loc_r, tid_r, s_r, L_r = cand_rows[int(idx_r)]
                take = min(L_r, target_tokens - acc)
                ch_tid.append(tid_r)
                ch_s.append(s_r)
                ch_l.append(take)
                ch_osk.append(sk_r)
                ch_loc.append(loc_r)
                acc += take
                if acc >= target_tokens:
                    break
            ep += 1
        stream_src = np.asarray(ch_tid, dtype=np.int16)
        stream_start = np.asarray(ch_s, dtype=np.int64)
        stream_len = np.asarray(ch_l, dtype=np.int64)
        sess_orig_sk = np.asarray(ch_osk, dtype=np.int16)
        sess_local_idx = np.asarray(ch_loc, dtype=np.int64)
    elif pool_mode_cur == "d2a":
        prim_res1_flags = np.load(train_res1_npy) if (has_prim_res_scan and os.path.isfile(train_res1_npy)) else np.ones(int(sources[0]["sessions"]), dtype=np.uint8)
        tier_rows: dict[int, list[tuple[int, int, int, int, int, int]]] = {{3: [], 2: [], 1: [], 0: []}}
        for tid, meta_arr in enumerate(shard_metas):
            sk = shard_sk_map[tid]
            tr = int(tier_map[sk]["tier"])
            for row in meta_arr:
                loc_i, s_i, e_i = int(row[0]), int(row[1]), int(row[2])
                L_i = e_i - s_i
                if L_i <= 0:
                    continue
                is_r1 = int(prim_res1_flags[loc_i]) if (sk == 0 and loc_i < len(prim_res1_flags)) else 1
                tier_rows[tr].append((sk, loc_i, tid, s_i, L_i, is_r1))
        for tr in (3, 2, 1, 0):
            tier_rows[tr].sort(key=lambda x: (x[0], x[1]))
        pool_t3 = tier_rows[3]
        pool_t3_r1 = [r for r in pool_t3 if r[5] == 1]
        pool_t2, pool_t1, pool_t0 = tier_rows[2], tier_rows[1], tier_rows[0]
        rng_sel = np.random.default_rng(int(seed) + 314159)
        ch_tid, ch_s, ch_l, ch_osk, ch_loc = [], [], [], [], []
        tok_acc = 0

        def _app_shuf(pool):
            nonlocal tok_acc
            if not pool or tok_acc >= target_tokens:
                return tok_acc >= target_tokens
            for idx_p in rng_sel.permutation(len(pool)):
                sk_p, loc_p, tid_p, s_p, L_p, _ = pool[int(idx_p)]
                ch_tid.append(tid_p)
                ch_s.append(s_p)
                ch_l.append(L_p)
                ch_osk.append(sk_p)
                ch_loc.append(loc_p)
                tok_acc += L_p
                if tok_acc >= target_tokens:
                    return True
            return False

        _app_shuf(pool_t3)
        _app_shuf(pool_t2)
        _app_shuf(pool_t1)
        if tok_acc < target_tokens:
            _app_shuf(pool_t3_r1 if pool_t3_r1 else pool_t3)
        t0_used = False
        safety_ep = 0
        while tok_acc < target_tokens and safety_ep < 64:
            safety_ep += 1
            if not t0_used and pool_t0:
                t0_used = True
                if _app_shuf(pool_t0):
                    break
            prev_acc = tok_acc
            _app_shuf(pool_t3)
            _app_shuf(pool_t2)
            _app_shuf(pool_t1)
            if tok_acc == prev_acc:
                if pool_t0:
                    _app_shuf(pool_t0)
                if tok_acc == prev_acc:
                    raise RuntimeError("d2a candidate pool empty")
        M_ch = len(ch_l)
        excess = tok_acc - target_tokens
        if excess > 0:
            ch_l[M_ch - 1] -= int(excess)
        arr_tid = np.asarray(ch_tid, dtype=np.int16)
        arr_s = np.asarray(ch_s, dtype=np.int64)
        arr_l = np.asarray(ch_l, dtype=np.int64)
        arr_osk = np.asarray(ch_osk, dtype=np.int16)
        arr_loc = np.asarray(ch_loc, dtype=np.int64)
        if M_ch > 2:
            shuf = np.random.default_rng(int(seed) + 271828).permutation(M_ch - 1)
            ord_f = np.concatenate([shuf, np.asarray([M_ch - 1], dtype=np.int64)])
            stream_src, stream_start, stream_len = arr_tid[ord_f], arr_s[ord_f], arr_l[ord_f]
            sess_orig_sk, sess_local_idx = arr_osk[ord_f], arr_loc[ord_f]
        else:
            stream_src, stream_start, stream_len = arr_tid, arr_s, arr_l
            sess_orig_sk, sess_local_idx = arr_osk, arr_loc
    else:  # d2b
        tier_rows_b: dict[int, list[tuple[int, int, int, int, int]]] = {{3: [], 2: [], 1: [], 0: []}}
        for tid, meta_arr in enumerate(shard_metas):
            sk = shard_sk_map[tid]
            tr = int(tier_map[sk]["tier"])
            for row in meta_arr:
                loc_i, s_i, e_i = int(row[0]), int(row[1]), int(row[2])
                if e_i > s_i:
                    tier_rows_b[tr].append((sk, loc_i, tid, s_i, e_i - s_i))
        for tr in (3, 2, 1, 0):
            tier_rows_b[tr].sort(key=lambda x: (x[0], x[1]))
        prim_pool = tier_rows_b[3]
        prim_1x_tok = int(sum(x[4] for x in prim_pool))
        extra_1x_tok = int(sum(x[4] for tr in (2, 1, 0) for x in tier_rows_b[tr]))
        total_win = max(1, target_tokens // T)
        total_steps_est = max(1, total_win // max(1, B))
        step_p_prim = np.array([1.0 - d2b_p_extra((s_i + 0.5) / total_steps_est) for s_i in range(total_steps_est)], dtype=np.float64)
        win_p_prim = np.ones(total_win, dtype=np.float64)
        usable_win = total_steps_est * B
        if usable_win > 0:
            win_p_prim[:usable_win] = np.repeat(step_p_prim, B)[:usable_win]
        sched_prim_win = int(round(float(win_p_prim.sum())))
        max_prim_win = min(total_win, (3 * prim_1x_tok) // T) if prim_1x_tok >= T else total_win
        min_prim_win = max(0, total_win - ((3 * extra_1x_tok) // T)) if extra_1x_tok > 0 else total_win
        n_prim_win = max(min_prim_win, min(max_prim_win, sched_prim_win))
        tokens_P = n_prim_win * T
        tokens_E = max(0, target_tokens - tokens_P)

        src_P, start_P, len_P, osk_P, loc_P, passes_P = _append_pool_passes([prim_pool], tokens_P, 32, np.random.default_rng(int(seed) + 101))
        extra_pools = [p for p in (tier_rows_b[2], tier_rows_b[1], tier_rows_b[0], prim_pool) if len(p) > 0]
        src_E, start_E, len_E, osk_E, loc_E, _ = _append_pool_passes(extra_pools, tokens_E, 32, np.random.default_rng(int(seed) + 202))

        tok_P0 = passes_P[0] if passes_P else 0
        n_p0_full = min(n_prim_win, tok_P0 // T)
        d2b_zone_bounds = (n_p0_full, n_prim_win, total_win)

        stream_src = np.concatenate([src_P, src_E])
        stream_start = np.concatenate([start_P, start_E])
        stream_len = np.concatenate([len_P, len_E])
        sess_orig_sk = np.concatenate([osk_P, osk_E])
        sess_local_idx = np.concatenate([loc_P, loc_E])

        rng_wo = np.random.default_rng(int(seed) + 424242)
        is_prim_slot = _solve_bounded_slot_mask(win_p_prim, n_prim_win, rng_wo)
        prim_slots = np.flatnonzero(is_prim_slot)
        extra_slots = np.flatnonzero(~is_prim_slot)
        p0_wids = rng_wo.permutation(np.arange(0, n_p0_full, dtype=np.int64))
        prep_wids = rng_wo.permutation(np.arange(n_p0_full, n_prim_win, dtype=np.int64))
        n_tail_p0 = min(len(p0_wids), len(prim_slots))
        trunk_prim = rng_wo.permutation(np.concatenate([p0_wids[: len(p0_wids) - n_tail_p0], prep_wids]))
        tail_prim = rng_wo.permutation(p0_wids[len(p0_wids) - n_tail_p0 :])
        prim_seq = np.concatenate([trunk_prim, tail_prim])
        extra_seq = rng_wo.permutation(np.arange(n_prim_win, total_win, dtype=np.int64))
        custom_win_order = np.empty(total_win, dtype=np.int64)
        custom_win_order[prim_slots] = prim_seq[: len(prim_slots)]
        custom_win_order[extra_slots] = extra_seq[: len(extra_slots)]
        if usable_win >= B and B > 1:
            for s_i in range(total_steps_est):
                a_w, b_w = s_i * B, (s_i + 1) * B
                custom_win_order[a_w:b_w] = rng_wo.permutation(custom_win_order[a_w:b_w])

    if rank == 0:
        prim_used = np.unique(sess_local_idx[sess_orig_sk == 0]) if len(sess_local_idx) > 0 else np.zeros(0, dtype=np.int64)
        np.save(os.path.join(tmp_dir, "trained_primary_idx.npy"), prim_used)

{pool_stream_build_block}

    if custom_win_order is not None and len(custom_win_order) == stream.n:
        stream.win_order = custom_win_order

    prep_info = {{
        "pool_mode": pool_mode_cur,
        "frac_requested": float(frac),
        "frac_effective": float(eff_frac),
        "smoke_lane": bool(is_smoke_lane),
        "sources_count": len(sources),
        "source_names": [s["name"] for s in sources],
        "source_tiers": {{s["name"]: int(tier_map[int(s["sk"])]["tier"]) for s in sources}},
        "universe_sessions": N_sess,
        "selected_sessions": stream.sessions,
        "selected_tokens": stream.tokens,
        "target_base_tokens": target_tokens,
        "windows": stream.n,
        "fit_tok_s": fit_s,
        "prep_total_s": round(time.perf_counter() - t0, 2),
        "slowest_source_s": max((float(x["elapsed_s"]) for x in shard_stats), default=0.0),
        "tmp_dir": tmp_dir,
    }}
    return ctok, ctok_out_path, stream, tmp_dir, prep_info
'''
        dp_src = _replace_once(
            dp_src,
            "class FracInklingStream:",
            pool_helpers_and_store + "\n\nclass FracInklingStream:",
            "pool_helpers_insert",
        )
        bs_idx = dp_src.find("def build_sandbox_frac_store(")
        if bs_idx < 0:
            raise RuntimeError("[pool_replace_store] could not find def build_sandbox_frac_store(")
        dp_src = dp_src[:bs_idx] + pool_build_fn

    if "d8_sysmacro" in active:
        dp_src = _replace_once(
            dp_src,
            "        extra_gz_p = [] if is_cpu_only else discover_schema_matched_extra_gz(train_dir)",
            "        extra_gz_p = [] if is_cpu_only else [str(s[\"gz_path\"]) for s in discover_all_sources(train_dir, include_extra=True) if s.get(\"gz_path\")]",
            "d8_all_extra_gz",
        )

    if "repo_pwl" in active:
        g3_decomp_rp = 'shutil.which("pigz")' if "g3_fastprep" in active else 'shutil.which("pigz") or shutil.which("gzip")'
        g3_buf_rp = "8 << 20" if "g3_fastprep" in active else "4 << 20"
        repo_helpers = f'''
_RE_JSON_REPO_META = re.compile(rb'"(?:repo_key|repo)"\\s*:\\s*"([^"\\\\]{{1,200}})"')


def _canon_repo_hash_meta(raw_val: str) -> int:
    s = raw_val.strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = s.strip("/")
    if "/" not in s:
        return 0
    parts = [p for p in s.split("/") if p]
    if len(parts) < 2:
        return 0
    key = f"{{parts[-2]}}/{{parts[-1]}}".encode("utf-8", errors="ignore")
    h = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
    return h if h > 0 else 1


def _extract_json_header_repo_hash(raw_ln: bytes) -> int:
    """Strictly parses documented JSON metadata fields (`repo_key` / `repo`) before `"text"` — zero body path regexes."""
    t_pos = raw_ln.find(b'"text"')
    lim = t_pos if t_pos > 0 else min(len(raw_ln), 1024)
    m = _RE_JSON_REPO_META.search(raw_ln, 0, lim)
    if m is not None:
        try:
            return _canon_repo_hash_meta(m.group(1).decode("utf-8", errors="ignore"))
        except Exception:
            return 0
    return 0


def _scan_source_repo_hashes_task(task: dict) -> tuple[int, np.ndarray]:
    osk = int(task["osk"])
    gz_path = str(task["gz_path"])
    uniq_lines = np.asarray(task["uniq_lines"], dtype=np.int64)
    out_h = np.zeros(len(uniq_lines), dtype=np.uint64)
    if len(uniq_lines) == 0 or not gz_path or not os.path.isfile(gz_path):
        return osk, out_h
    stop_excl = int(uniq_lines[-1]) + 1
    ptr = 0
    n_u = len(uniq_lines)
    decomp = {g3_decomp_rp}
    proc = None
    try:
        if decomp is not None:
            proc = subprocess.Popen([decomp, "-dc", gz_path], stdout=subprocess.PIPE, bufsize=1 << 23)
            assert proc.stdout is not None
            it = enumerate(proc.stdout)
        elif _HAS_PA:
            it = enumerate(io.BufferedReader(_pa.input_stream(gz_path, compression="gzip"), buffer_size={g3_buf_rp}))
        else:
            it = enumerate(gzip.open(gz_path, "rb"))
        for ln_no, raw_ln in it:
            if ln_no >= stop_excl or ptr >= n_u:
                break
            if ln_no == int(uniq_lines[ptr]):
                out_h[ptr] = np.uint64(_extract_json_header_repo_hash(raw_ln))
                ptr += 1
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
    return osk, out_h


def compute_repo_powerlaw_weights(
    rhash: np.ndarray,
    lengths: np.ndarray,
    alpha: float = 0.50,
    clip_lo: float = 0.20,
    clip_hi: float = 3.00,
) -> tuple[np.ndarray, dict]:
    """Cross-source SWE repository power-law de-concentration (`alpha=0.50, clip=[0.20, 3.00]`, sr-59 #6a6496a)."""
    n = int(len(lengths))
    sess_w = np.ones(n, dtype=np.float32)
    swe_mask = rhash > 0
    n_swe = int(swe_mask.sum())
    if n_swe == 0:
        return sess_w, {{"repo_unique_swe": 0, "repo_swe_tok_frac": 0.0, "repo_w_min": 1.0, "repo_w_max": 1.0}}
    uniq_r, inv = np.unique(rhash[swe_mask], return_inverse=True)
    n_repos = int(len(uniq_r))
    swe_lens = lengths[swe_mask].astype(np.float64)
    swe_tok_tot = float(swe_lens.sum())
    tot_tok = max(1.0, float(lengths.sum()))
    if n_repos < 4 or swe_tok_tot <= 0.0:
        return sess_w, {{
            "repo_unique_swe": n_repos,
            "repo_swe_tok_frac": round(swe_tok_tot / tot_tok, 4),
            "repo_w_min": 1.0,
            "repo_w_max": 1.0,
        }}
    repo_toks = np.bincount(inv, weights=swe_lens, minlength=n_repos)
    desc = np.argsort(repo_toks)[::-1]
    cum = np.cumsum(repo_toks[desc])
    piv_idx = min(n_repos - 1, int(np.searchsorted(cum, 0.5 * swe_tok_tot)))
    med_tok = max(1.0, float(repo_toks[desc[piv_idx]]))
    w_raw = np.clip((np.maximum(repo_toks, 1.0) / med_tok) ** (-float(alpha)), float(clip_lo), float(clip_hi))
    mean_swe_w = float(np.sum(repo_toks * w_raw) / swe_tok_tot)
    w_repo = (w_raw / max(1e-8, mean_swe_w)).astype(np.float32)
    sess_w[swe_mask] = w_repo[inv]
    return sess_w, {{
        "repo_unique_swe": n_repos,
        "repo_swe_tok_frac": round(swe_tok_tot / tot_tok, 4),
        "repo_w_min": round(float(sess_w.min()), 4),
        "repo_w_max": round(float(sess_w.max()), 4),
    }}


def _attach_stream_repo_powerlaw(
    stream,
    train_dir: str,
    sources: list[dict],
    sess_orig_sk: np.ndarray,
    sess_local_idx: np.ndarray,
    rank: int,
    world: int,
    use_ddp: bool,
    is_cpu_only: bool,
    prep_info: dict,
) -> None:
    import torch.distributed as dist
    from concurrent.futures import ThreadPoolExecutor

    t_rp = time.perf_counter()
    prim_gz = ""
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_gz = p
            break
    scan_tasks = []
    uniq_map: dict[int, tuple[np.ndarray, np.ndarray]] = {{}}
    for s in sources:
        osk = int(s["sk"])
        m_s = sess_orig_sk == osk
        if not np.any(m_s):
            continue
        gz_p = prim_gz if osk == 0 else str(s.get("gz_path") or "")
        if not gz_p or not os.path.isfile(gz_p):
            continue
        if is_cpu_only and os.path.getsize(gz_p) > (64 << 20):
            continue
        u_ln, inv_ln = np.unique(sess_local_idx[m_s], return_inverse=True)
        uniq_map[osk] = (m_s, inv_ln)
        f_read = (int(u_ln[-1]) + 1) / max(1, int(s["sessions"]))
        est_b = max(1, int(os.path.getsize(gz_p) * f_read))
        scan_tasks.append({{"osk": osk, "gz_path": gz_p, "uniq_lines": u_ln, "est_b": est_b}})

    r_loads = [0] * world
    r_tasks: list[list[dict]] = [[] for _ in range(world)]
    for t in sorted(scan_tasks, key=lambda x: int(x["est_b"]), reverse=True):
        br = min(range(world), key=lambda r: r_loads[r])
        r_tasks[br].append(t)
        r_loads[br] += int(t["est_b"])

    my_res: list[tuple[int, np.ndarray]] = []
    if r_tasks[rank]:
        with ThreadPoolExecutor(max_workers=min(4, len(r_tasks[rank]))) as ex:
            for item in ex.map(_scan_source_repo_hashes_task, r_tasks[rank]):
                my_res.append(item)

    if use_ddp:
        all_res_l: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(world)]
        dist.all_gather_object(all_res_l, my_res)
        flat_res = [x for sub in all_res_l for x in sub]
    else:
        flat_res = my_res

    rhash = np.zeros(stream.sessions, dtype=np.uint64)
    for osk, h_arr in flat_res:
        if osk in uniq_map:
            m_s, inv_ln = uniq_map[osk]
            rhash[m_s] = h_arr[inv_ln]

    sess_w, rp_meta = compute_repo_powerlaw_weights(rhash, stream.len)
    stream.sess_w = sess_w
    prep_info.update(rp_meta)
    prep_info["repo_scan_s"] = round(time.perf_counter() - t_rp, 2)
'''
        dp_src = _replace_once(
            dp_src,
            "class FracInklingStream:",
            repo_helpers + "\n\nclass FracInklingStream:",
            "repo_pwl_helpers",
        )
        dp_src = _replace_once(
            dp_src,
            "        self.sessions = int(len(self.len))\n",
            "        self.sessions = int(len(self.len))\n"
            "        self.sess_w = np.ones(self.sessions, dtype=np.float32)\n",
            "repo_pwl_stream_init",
        )
        if "doc_pack" in active:
            dp_src = _replace_once(
                dp_src,
                "        out_t = np.empty(self.T, dtype=np.int64)\n"
                "        out_c = np.empty(self.T, dtype=np.uint8)",
                "        out_t = np.empty(self.T, dtype=np.int64)\n"
                "        out_c = np.empty(self.T, dtype=np.uint8)\n"
                "        out_w = np.zeros(self.T, dtype=np.float32)",
                "repo_pwl_dp_alloc",
            )
            dp_src = _replace_once(
                dp_src,
                "            out_t[pos : pos + ln] = self.toks[sk][s0 : s0 + ln]\n"
                "            out_c[pos : pos + ln] = self.cats[sk][s0 : s0 + ln]",
                "            out_t[pos : pos + ln] = self.toks[sk][s0 : s0 + ln]\n"
                "            out_c[pos : pos + ln] = self.cats[sk][s0 : s0 + ln]\n"
                "            out_w[pos : pos + ln] = self.sess_w[k]",
                "repo_pwl_dp_fill",
            )
            dp_src = _replace_once(
                dp_src,
                "        return out_t, out_c\n",
                "        return out_t, out_c, out_w\n",
                "repo_pwl_dp_ret",
            )
        else:
            dp_src = _replace_once(
                dp_src,
                "        out_t = np.empty(self.T, dtype=np.int64)\n"
                "        out_c = np.empty(self.T, dtype=np.uint8)",
                "        out_t = np.empty(self.T, dtype=np.int64)\n"
                "        out_c = np.empty(self.T, dtype=np.uint8)\n"
                "        out_w = np.ones(self.T, dtype=np.float32)",
                "repo_pwl_flat_alloc",
            )
            dp_src = _replace_once(
                dp_src,
                "            out_t[dst0 : dst0 + take] = self.toks[sk][s0 : s0 + take]\n"
                "            out_c[dst0 : dst0 + take] = self.cats[sk][s0 : s0 + take]",
                "            out_t[dst0 : dst0 + take] = self.toks[sk][s0 : s0 + take]\n"
                "            out_c[dst0 : dst0 + take] = self.cats[sk][s0 : s0 + take]\n"
                "            out_w[dst0 : dst0 + take] = self.sess_w[k]",
                "repo_pwl_flat_fill",
            )
            dp_src = _replace_once(
                dp_src,
                "        return out_t, out_c\n",
                "        return out_t, out_c, out_w\n",
                "repo_pwl_flat_ret",
            )
        if pool_mode is None:
            dp_src = _replace_once(
                dp_src,
                "    stream_start = np.empty(k_sess, dtype=np.int64)\n"
                "    stream_len = np.empty(k_sess, dtype=np.int64)\n"
                "    stream_src = np.empty(k_sess, dtype=np.int16)",
                "    stream_start = np.empty(k_sess, dtype=np.int64)\n"
                "    stream_len = np.empty(k_sess, dtype=np.int64)\n"
                "    stream_src = np.empty(k_sess, dtype=np.int16)\n"
                "    sess_orig_sk = np.zeros(k_sess, dtype=np.int16)\n"
                "    sess_local_idx = np.zeros(k_sess, dtype=np.int64)",
                "repo_pwl_std_idx_init",
            )
            dp_src = _replace_once(
                dp_src,
                "        stream_src[perm_pos_sorted] = sk\n"
                "        stream_start[perm_pos_sorted] = offs_sk[:, 0]\n"
                "        stream_len[perm_pos_sorted] = offs_sk[:, 1] - offs_sk[:, 0]",
                "        stream_src[perm_pos_sorted] = sk\n"
                "        stream_start[perm_pos_sorted] = offs_sk[:, 0]\n"
                "        stream_len[perm_pos_sorted] = offs_sk[:, 1] - offs_sk[:, 0]\n"
                "        sess_orig_sk[perm_pos_sorted] = sk\n"
                "        sess_local_idx[perm_pos_sorted] = per_source_plan[sk][1]",
                "repo_pwl_std_idx_fill",
            )
        dp_src = _replace_once(
            dp_src,
            "    return ctok, ctok_out_path, stream, tmp_dir, prep_info",
            "    _attach_stream_repo_powerlaw(stream, train_dir, sources, sess_orig_sk, sess_local_idx, rank, world, use_ddp, is_cpu_only, prep_info)\n"
            "    return ctok, ctok_out_path, stream, tmp_dir, prep_info",
            "repo_pwl_attach_call",
        )

    if "d_skg" in active:
        _skg_blob = _git_blob("4126794e1", "sr-39/v2_130m_skg_s0/data_prep.py")
        _skg_consts = _skg_blob[
            _skg_blob.index("_TOOL_JSON_RE = ") : _skg_blob.index("_EMPTY_ARGS_TC_RE = ")
        ]
        _skg_helpers = _skg_blob[
            _skg_blob.index("def _skip_json_value(") : _skg_blob.index("class ToolArgsTokenTagger:")
        ]
        _skg_tag_block = _skg_blob[
            _skg_blob.index("                    is_sc = valid_tok & (last_b >= pos)")
            : _skg_blob.index("\n\n                full_cat[c_start : q + 1] = loc_cat")
        ]
        dp_src = _replace_once(
            dp_src,
            "_EMPTY_ARGS_TC_RE = re.compile(\n",
            _skg_consts + "_EMPTY_ARGS_TC_RE = re.compile(\n",
            "d_skg_consts",
        )
        dp_src = _replace_once(
            dp_src,
            "class ToolArgsTokenTagger:\n",
            _skg_helpers + "class ToolArgsTokenTagger:\n",
            "d_skg_helpers",
        )
        dp_src = _replace_once(
            dp_src,
            "    def __init__(self, tok: M.CopyTikTok):\n",
            "    def __init__(\n"
            "        self,\n"
            "        tok: M.CopyTikTok,\n"
            "        *,\n"
            "        use_skg: bool = False,\n"
            "        is_swe_source: bool = True,\n"
            "        valid_tools_b: frozenset[bytes] | None = None,\n"
            "        valid_keys_b: frozenset[bytes] | None = None,\n"
            "    ):\n",
            "d_skg_tagger_sig",
        )
        dp_src = _replace_once(
            dp_src,
            "        self.conj_stats = conj_stats\n",
            "        self.conj_stats = conj_stats\n"
            "        self.is_swe_source = bool(is_swe_source)\n"
            "        self.valid_tools_b = valid_tools_b if valid_tools_b is not None else frozenset()\n"
            "        self.valid_keys_b = valid_keys_b if valid_keys_b is not None else frozenset()\n"
            "        self.use_skg = bool(use_skg) and (\n"
            "            (not self.is_swe_source) or (bool(self.valid_tools_b) and bool(self.valid_keys_b))\n"
            "        )\n",
            "d_skg_tagger_attrs",
        )
        dp_src = _replace_once(
            dp_src,
            "                    tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]\n"
            "                    arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]\n"
            "                    is_sc = valid_tok & (last_b >= pos)\n"
            "                    if tc_spans:\n"
            "                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)\n"
            "                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)\n"
            "                        jt = np.searchsorted(ts_arr, last_b, side=\"right\") - 1\n"
            "                        is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])\n"
            "                        body_cat[is_tc] = 5\n"
            "                    if arg_spans:\n"
            "                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)\n"
            "                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)\n"
            "                        j = np.searchsorted(s_arr, last_b, side=\"right\") - 1\n"
            "                        is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])\n"
            "                        body_cat[is_arg] = 6",
            _skg_tag_block,
            "d_skg_tag_block",
        )
        dp_src = _replace_once(
            dp_src,
            "        ctok_r0.save(ctok_out_path)\n",
            "        ctok_r0.save(ctok_out_path)\n"
            "        _skg_r0 = (\n"
            "            list(discover_target_schema(src_toks, src_offs, src_dec, sample_sessions=(128 if is_cpu_only else 512)))\n"
            "            if len(src_offs) > 0\n"
            "            else [[], []]\n"
            "        )\n",
            "d_skg_r0_discover",
        )
        dp_src = _replace_once(
            dp_src,
            "    ctok = M.CopyTikTok.load(ctok_out_path)\n",
            "    ctok = M.CopyTikTok.load(ctok_out_path)\n"
            "    skg_bcast = _skg_r0 if rank == 0 else [None, None]\n"
            "    if use_ddp:\n"
            "        dist.broadcast_object_list(skg_bcast, src=0)\n"
            "    valid_tools_s = list(skg_bcast[0] or [])\n"
            "    valid_keys_s = list(skg_bcast[1] or [])\n",
            "d_skg_bcast",
        )
        _cnt_td = dp_src.count("\"ctok_path\": ctok_out_path,")
        if _cnt_td not in (1, 2):
            raise RuntimeError(f"[d_skg_task_dict] expected 1 or 2 matches, found {_cnt_td}")
        dp_src = dp_src.replace(
            "\"ctok_path\": ctok_out_path,",
            "\"ctok_path\": ctok_out_path, \"use_skg\": True, \"valid_tools_s\": valid_tools_s, \"valid_keys_s\": valid_keys_s,",
        )
        _cnt_tg = dp_src.count("    tagger = ToolArgsTokenTagger(ctok)\n")
        if _cnt_tg not in (1, 2):
            raise RuntimeError(f"[d_skg_worker_tagger] expected 1 or 2 matches, found {_cnt_tg}")
        dp_src = dp_src.replace(
            "    tagger = ToolArgsTokenTagger(ctok)\n",
            "    _vt_s = list(task.get(\"valid_tools_s\", ()))\n"
            "    _vk_s = frozenset(task.get(\"valid_keys_s\", ()))\n"
            "    _is_swe = True if (sk == 0 or kind == \"bin\" or not _vk_s or bool(task.get(\"ust_active\", False))) else bool(measure_gz_target_key_rate(str(task[\"gz_path\"]), _vk_s, sample_lines=64) >= 0.15)\n"
            "    tagger = ToolArgsTokenTagger(\n"
            "        ctok,\n"
            "        use_skg=bool(task.get(\"use_skg\", False)),\n"
            "        is_swe_source=_is_swe,\n"
            "        valid_tools_b=frozenset(s.encode(\"utf-8\") for s in _vt_s),\n"
            "        valid_keys_b=frozenset(s.encode(\"utf-8\") for s in _vk_s),\n"
            "    )\n",
        )

    if "d_ust" in active:
        dp_src = _replace_once(
            dp_src,
            "        self.conj_stats = conj_stats\n",
            "        self.conj_stats = conj_stats\n        self.mask_empty_args = False\n",
            "d_ust_tagger_attr",
        )
        dp_src = _replace_once(
            dp_src,
            "\n\n                full_cat[c_start : q + 1] = loc_cat",
            "\n                    if self.mask_empty_args:\n"
            "                        emp_spans = [(m.start(), m.end()) for m in EMPTY_ARGS_B.finditer(b_raw, pos)]\n"
            "                        if emp_spans:\n"
            "                            es_arr = np.array([x[0] for x in emp_spans], dtype=np.int64)\n"
            "                            ee_arr = np.array([x[1] for x in emp_spans], dtype=np.int64)\n"
            "                            je = np.searchsorted(es_arr, last_b, side=\"right\") - 1\n"
            "                            is_emp = is_sc & (je >= 0) & (last_b < ee_arr[np.clip(je, 0, None)])\n"
            "                            body_cat[is_emp] = 1\n\n"
            "                full_cat[c_start : q + 1] = loc_cat",
            "d_ust_tagger_emp_mask",
        )

    if "smem_49k" in active:
        dp_src = _replace_once(
            dp_src,
            "    target_vocab: int = 32768,",
            "    target_vocab: int = 49152,",
            "smem_49k_def_vocab",
        )
        dp_src = _replace_once(
            dp_src,
            "        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)",
            "        vocab_size = min(int(target_vocab), ((nxt + 2047) // 2048) * 2048)",
            "smem_49k_align_2048",
        )
        dp_src = _replace_once(
            dp_src,
            "            target_vocab=32768,",
            "            target_vocab=49152,",
            "smem_49k_call_vocab",
        )

    with open(os.path.join(out_dir, "data_prep.py"), "w", encoding="utf-8") as f:
        f.write(dp_src)

    # --- 2. lexical.py (exact sr-48 #265e367 _TRIM_PUNCT + sr-46 #d3d3477 dirpmi_d4, composes on stock OR G2b lexical.py) ---
    if "lex_idcore" in active or "dirpmi_d4" in active:
        with open(os.path.join(out_dir, "lexical.py"), "r", encoding="utf-8") as f:
            lx_src = f.read()
        if "lex_idcore" in active:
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
        if "dirpmi_d4" in active:
            _dpm_lx = _git_blob("0304b39de", "v2_130m_dirpmi_d4/sub_s0/lexical.py")
            _dpm_suffix = _dpm_lx[_dpm_lx.index("def _svd_from_matvec(") :]
            for _imp_stmt in (
                "import time",
                "import warnings",
                "import torch.distributed as dist",
                "import torch.nn.functional as F",
            ):
                if _imp_stmt not in lx_src:
                    lx_src = _replace_once(
                        lx_src,
                        "import torch\n",
                        f"import torch\n{_imp_stmt}\n",
                        f"dirpmi_lx_imp_{_imp_stmt.split()[-1]}",
                    )
            lx_src = lx_src.rstrip() + "\n\n\n" + _dpm_suffix
        with open(os.path.join(out_dir, "lexical.py"), "w", encoding="utf-8") as f:
            f.write(lx_src)

    # --- 3. optim_zero1.py (FP32 spherical avg export if O1 or O1b active; g6_optim and emb_slice_adamh already include it) ---
    if ("o1_swa_sph05" in active or "o1b_pema_sph075" in active) and "g6_optim" not in active and "emb_slice_adamh" not in active:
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

    # Unconditional N0 guard: ensure _jit_root dirs are 0o755 across container umasks
    tr_src = _replace_once(
        tr_src,
        '_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"\n',
        '_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"\n'
        'for _sub in ("", "/triton", "/inductor", "/torch_ext"):\n'
        '    os.makedirs(f"{_jit_root}{_sub}", mode=0o755, exist_ok=True)\n'
        '    try:\n'
        '        os.chmod(f"{_jit_root}{_sub}", 0o755)\n'
        '    except OSError:\n'
        '        pass\n',
        "n0_jit_chmod_755",
    )

    if "forge_rareid" in active or "piecetau" in active:
        tr_src = _replace_once(
            tr_src,
            "import queue\n",
            "import queue\nimport re\n",
            "train_import_re",
        )

    if "o4_lr072" in active:
        tr_src = _replace_once(
            tr_src,
            "    ap.add_argument(\"--lr_mult\", type=float, default=0.90)",
            "    ap.add_argument(\"--lr_mult\", type=float, default=0.72)",
            "o4_lr072",
        )

    if "o5_1msqrt" in active:
        tr_src = _replace_once(
            tr_src,
            "        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)",
            "        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * math.sqrt(cd_prog))",
            "o5_1msqrt",
        )

    if "d2b_upsample" in active:
        tr_src = _replace_once(
            tr_src,
            "        self.st = stream\n"
            "        self.n = stream.n\n",
            "        self.st = stream\n"
            "        self.n = stream.n\n"
            "        custom_wo = getattr(stream, \"win_order\", None)\n"
            "        self.win_order = np.asarray(custom_wo, dtype=np.int64) if (custom_wo is not None and len(custom_wo) == self.n) else None\n",
            "d2b_loader_init",
        )
        tr_src = _replace_once(
            tr_src,
            "    def wid(self, i: int) -> int:\n"
            "        return (self.a * (i % self.n) + self.b) % self.n",
            "    def wid(self, i: int) -> int:\n"
            "        if self.win_order is not None:\n"
            "            return int(self.win_order[i % self.n])\n"
            "        return (self.a * (i % self.n) + self.b) % self.n",
            "d2b_loader_wid",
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
    if "k5b_headdrop06" in active:
        tr_src = _replace_once(
            tr_src,
            "    head_drop = 0.03 * (1.0 if t_frac <= 0.82 else max(0.0, 1.0 - (t_frac - 0.82) / 0.18))",
            "    head_drop = 0.06 * (1.0 if t_frac <= 0.82 else max(0.0, 1.0 - (t_frac - 0.82) / 0.18))",
            "k5b_headdrop06",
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

    if "repo_pwl" in active:
        tr_src = _replace_once(
            tr_src,
            "            ids = torch.from_numpy(np.stack([p[0] for p in pairs]))\n"
            "            cats = torch.from_numpy(np.stack([p[1] for p in pairs]))\n"
            "            if self.pin:\n"
            "                ids = ids.pin_memory()\n"
            "                cats = cats.pin_memory()\n"
            "            while not self._stop.is_set():\n"
            "                try:\n"
            "                    self.q.put((ids, cats), timeout=0.2)",
            "            ids = torch.from_numpy(np.stack([p[0] for p in pairs]))\n"
            "            cats = torch.from_numpy(np.stack([p[1] for p in pairs]))\n"
            "            rws = torch.from_numpy(np.stack([p[2] for p in pairs]))\n"
            "            if self.pin:\n"
            "                ids = ids.pin_memory()\n"
            "                cats = cats.pin_memory()\n"
            "                rws = rws.pin_memory()\n"
            "            while not self._stop.is_set():\n"
            "                try:\n"
            "                    self.q.put((ids, cats, rws), timeout=0.2)",
            "repo_pwl_loader_run",
        )
        tr_src = _replace_once(
            tr_src,
            "    def next(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:\n"
            "        ids, cats = self.q.get()\n"
            "        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin)",
            "    def next(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n"
            "        ids, cats, rws = self.q.get()\n"
            "        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin), rws.to(device, non_blocking=self.pin)",
            "repo_pwl_loader_next",
        )
        tr_src = _replace_once(
            tr_src,
            "        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):",
            "        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, rws_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):",
            "repo_pwl_run_step_sig",
        )
        tr_src = _replace_once(
            tr_src,
            "                ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]\n"
            "                cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]",
            "                ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]\n"
            "                cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]\n"
            "                rws_2d = rws_bl[m_i * micro : (m_i + 1) * micro]",
            "repo_pwl_slice_rws",
        )
        tr_src = _replace_once(
            tr_src,
            "                valid = (~boundary).reshape(-1)\n"
            "                vf = valid.to(torch.float32)",
            "                rw_tgt_1d = torch.roll(rws_2d, -1, dims=1).reshape(-1)\n"
            "                valid = (~boundary).reshape(-1)\n"
            "                vf_raw = valid.to(torch.float32)\n"
            "                vf = vf_raw * rw_tgt_1d",
            "repo_pwl_vf_scale",
        )
        tr_src = _replace_once(
            tr_src,
            "                a_mask_m = args_mask_lut.index_select(0, cat_idx) * vf",
            "                a_mask_m = args_mask_lut.index_select(0, cat_idx) * vf_raw",
            "repo_pwl_amask_raw",
        )
        tr_src = _replace_once(
            tr_src,
            "                        w2_sel = w2_cand.index_select(0, idx2)",
            "                        w2_sel = (w2_cand * rw_tgt_1d[1:]).index_select(0, idx2)",
            "repo_pwl_w2_sel",
        )
        tr_src = _replace_once(
            tr_src,
            "                        w3_sel = w3_cand.index_select(0, idx3)",
            "                        w3_sel = (w3_cand * rw_tgt_1d[2:]).index_select(0, idx3)",
            "repo_pwl_w3_sel",
        )
        tr_src = _replace_once(
            tr_src,
            "            b_ids, b_cats = warm_loader.next(device)\n"
            "            warm_loader.stop()\n"
            "            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)",
            "            b_ids, b_cats, b_rws = warm_loader.next(device)\n"
            "            warm_loader.stop()\n"
            "            run_step(b_ids, b_cats, b_rws, step_1idx=1, zero_lr=True)",
            "repo_pwl_warm_call",
        )
        tr_src = _replace_once(
            tr_src,
            "            ids_bl, cats_bl = loader.next(device)\n"
            "            clock.start()\n"
            "            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)",
            "            ids_bl, cats_bl, rws_bl = loader.next(device)\n"
            "            clock.start()\n"
            "            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, rws_bl, step_1idx=step + 1, zero_lr=False)",
            "repo_pwl_main_call",
        )

    if "dirpmi_d4" in active:
        tr_src = _replace_once(
            tr_src,
            "        surf_specials = (\n"
            "            *ctok.special_tokens.values(),\n"
            "            *getattr(ctok, \"system_bodies\", {}).values(),\n"
            "            ctok.bos_id,\n"
            "            ctok.eos_id,\n"
            "        )\n",
            "        surf_specials = (\n"
            "            *ctok.special_tokens.values(),\n"
            "            *getattr(ctok, \"system_bodies\", {}).values(),\n"
            "            ctok.bos_id,\n"
            "            ctok.eos_id,\n"
            "        )\n"
            "        dirpmi_info = LEX.fit_and_install_stream_dirpmi_(\n"
            "            model.embed.weight.data,\n"
            "            model.lm_head.weight.data,\n"
            "            stream=stream,\n"
            "            vocab_size=ctok.vocab_size,\n"
            "            eos_id=eos_id,\n"
            "            specials=surf_specials,\n"
            "            seed=args.seed,\n"
            "            rank=rank,\n"
            "            world=world,\n"
            "            use_ddp=use_ddp,\n"
            "            priv_frac=0.25,\n"
            "        )\n",
            "dirpmi_d4_install",
        )
        tr_src = _replace_once(
            tr_src,
            "                \"prep\": {k: v for k, v in prep_info.items() if k != \"tmp_dir\"},\n",
            "                \"prep\": {k: v for k, v in prep_info.items() if k != \"tmp_dir\"},\n"
            "                \"dirpmi\": dirpmi_info,\n",
            "dirpmi_d4_plan",
        )

    if "emb_slice_adamh" in active:
        tr_src = _replace_once(
            tr_src,
            "            emb_wd=0.04,",
            "            emb_wd=0.0,",
            "emb_slice_adamh_wd",
        )
        tr_src = _replace_once(
            tr_src,
            "            head_row_eq=0.15,",
            "            head_row_eq=0.15,\n"
            "            emb_slice_adamh=True,\n"
            "            emb_slice_row_eq=0.015,",
            "emb_slice_adamh_kwargs",
        )

    if "o_head_row_eq" in active:
        tr_src = _replace_once(
            tr_src,
            "            head_row_eq=0.15,",
            "            head_row_eq=0.50,",
            "o_head_row_eq_050",
        )

    if "g7_stepsync" in active:
        tr_src = _replace_once(
            tr_src,
            "import inkling_static_sconv\n",
            "import inkling_static_sconv\nimport inkling_step_fused as ISF\n",
            "g7_train_import_isf",
        )
        tr_src = _replace_once(
            tr_src,
            "        inkling_ckpt.patch(M)\n",
            "        inkling_ckpt.patch(M)\n        ISF.patch(M)\n",
            "g7_train_patch_isf",
        )
        tr_src = _replace_once(
            tr_src,
            "            OZ.compile_optim_helpers()\n",
            "            OZ.compile_optim_helpers()\n            ISF.compile_step_helpers()\n",
            "g7_train_compile_isf",
        )
        tr_src = _replace_once(
            tr_src,
            "    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:\n"
            "        dt = h_sel.dtype\n",
            "    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:\n"
            "        if torch.is_grad_enabled() and h_sel.is_cuda:\n"
            "            if len(e_toks) == 1:\n"
            "                return ISF.run_mtp_head2(self, h_sel, e_toks[0])\n"
            "            if len(e_toks) == 2:\n"
            "                return ISF.run_mtp_head3(self, h_sel, e_toks[0], e_toks[1])\n"
            "        dt = h_sel.dtype\n",
            "g7_train_mtp_forward",
        )
        if "d2_cooldown" in active:
            tr_src = _replace_once(
                tr_src,
                "win_order: np.ndarray | None = None):",
                "win_order: np.ndarray | None = None, micro: int = 0, eos_id: int = -1):",
                "g7_loader_sig_d2",
            )
        else:
            tr_src = _replace_once(
                tr_src,
                "start_step: int, pin: bool = True):",
                "start_step: int, pin: bool = True, micro: int = 0, eos_id: int = -1):",
                "g7_loader_sig_std",
            )
        tr_src = _replace_once(
            tr_src,
            "        self.pin = bool(pin)\n        self.q: queue.Queue = queue.Queue(maxsize=3)",
            "        self.pin = bool(pin)\n"
            "        self.micro = int(micro)\n"
            "        self.eos_id = int(eos_id)\n"
            "        self.last_cu = None\n"
            "        self.q: queue.Queue = queue.Queue(maxsize=3)",
            "g7_loader_attrs",
        )
        tr_src = _replace_once(
            tr_src,
            "    def _run(self, start_s: int):\n"
            "        s = start_s\n"
            "        while not self._stop.is_set():\n"
            "            pairs = [self.st.window(self.wid(s * self.B + j)) for j in range(self.lo, self.lo + self.bl)]\n"
            "            ids = torch.from_numpy(np.stack([p[0] for p in pairs]))",
            "    def _run(self, start_s: int):\n"
            "        s = start_s\n"
            "        do_cu = (self.micro > 0 and self.eos_id >= 0)\n"
            "        n_m = (self.bl // self.micro) if do_cu else 0\n"
            "        while not self._stop.is_set():\n"
            "            pairs = [self.st.window(self.wid(s * self.B + j)) for j in range(self.lo, self.lo + self.bl)]\n"
            "            ids_np = np.stack([p[0] for p in pairs])\n"
            "            ids = torch.from_numpy(ids_np)",
            "g7_loader_run_ids_np",
        )
        _cu_build_lines = (
            "            cu_items = None\n"
            "            if do_cu:\n"
            "                cu_items = []\n"
            "                for m_i in range(n_m):\n"
            "                    cu_np, mx = ISF.cu_seqlens_and_max_np(ids_np[m_i * self.micro : (m_i + 1) * self.micro], self.eos_id)\n"
            "                    cu_t = torch.from_numpy(cu_np)\n"
            "                    if self.pin:\n"
            "                        cu_t = cu_t.pin_memory()\n"
            "                    cu_items.append((cu_t, mx))\n"
        )
        if "repo_pwl" in active:
            tr_src = _replace_once(
                tr_src,
                "            while not self._stop.is_set():\n"
                "                try:\n"
                "                    self.q.put((ids, cats, rws), timeout=0.2)",
                _cu_build_lines
                + "            while not self._stop.is_set():\n"
                "                try:\n"
                "                    self.q.put((ids, cats, rws, cu_items), timeout=0.2)",
                "g7_loader_put_pwl",
            )
            tr_src = _replace_once(
                tr_src,
                "        ids, cats, rws = self.q.get()\n",
                "        ids, cats, rws, cu_items = self.q.get()\n"
                "        self.last_cu = [(cu_t.to(device, non_blocking=self.pin), mx) for cu_t, mx in cu_items] if cu_items is not None else None\n",
                "g7_loader_get_pwl",
            )
        else:
            tr_src = _replace_once(
                tr_src,
                "            while not self._stop.is_set():\n"
                "                try:\n"
                "                    self.q.put((ids, cats), timeout=0.2)",
                _cu_build_lines
                + "            while not self._stop.is_set():\n"
                "                try:\n"
                "                    self.q.put((ids, cats, cu_items), timeout=0.2)",
                "g7_loader_put_std",
            )
            tr_src = _replace_once(
                tr_src,
                "        ids, cats = self.q.get()\n",
                "        ids, cats, cu_items = self.q.get()\n"
                "        self.last_cu = [(cu_t.to(device, non_blocking=self.pin), mx) for cu_t, mx in cu_items] if cu_items is not None else None\n",
                "g7_loader_get_std",
            )
        tr_src = _replace_once(
            tr_src,
            "        warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0,",
            "        warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, micro=micro, eos_id=eos_id,",
            "g7_warm_loader_kw",
        )
        tr_src = _replace_once(
            tr_src,
            "        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0,",
            "        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, micro=micro, eos_id=eos_id,",
            "g7_main_loader_kw",
        )
        tr_src = _replace_once(
            tr_src,
            "step_1idx: int, zero_lr: bool = False):",
            "step_1idx: int, zero_lr: bool = False, cu_list=None):",
            "g7_run_step_sig",
        )
        tr_src = _replace_once(
            tr_src,
            "                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)",
            "                if cu_list is not None:\n"
            "                    cu, mx = cu_list[m_i]\n"
            "                else:\n"
            "                    cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)",
            "g7_run_step_cu",
        )
        if not (active & {"gutter_indent", "forge_rareid", "repo_pwl"}):
            _pad_cat_val = CAT_PAD if "doc_pack" in active else -1
            _old_bound = (
                f"                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id) | (cat_tgt_2d == {CAT_PAD})"
                if "doc_pack" in active
                else "                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)"
            )
            tr_src = _replace_once(
                tr_src,
                "        def run_step(",
                "        step_prep_ws = ISF.StepPrepWorkspace(\n"
                "            n_micro, micro, T, device,\n"
                "            w_dead_lut, w_ctx_lut, w_src_lut, w_synth_lut, w_copy_lut,\n"
                "            mtp_cat_lut, conj_cat_lut, phi_lut_gpu, args_mask_lut,\n"
                "        )\n\n"
                "        def run_step(",
                "g7_step_prep_ws_init",
            )
            tr_src = _replace_once(
                tr_src,
                "                tgt_2d = torch.roll(ids_2d, -1, dims=1)\n"
                "                cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)\n"
                f"{_old_bound}\n"
                "                boundary[:, -1] = True\n"
                "                valid = (~boundary).reshape(-1)\n"
                "                vf = valid.to(torch.float32)\n"
                "\n"
                "                ids_1d = ids_2d.reshape(-1)\n"
                "                tgt_1d = tgt_2d.reshape(-1)\n"
                "                cat_idx = cat_tgt_2d.reshape(-1).long()\n"
                "\n"
                "                w_m = w_lut_cur.index_select(0, cat_idx) * vf\n"
                "                a_mask_m = args_mask_lut.index_select(0, cat_idx) * vf\n"
                "                w_tot_sum = w_tot_sum + w_m.sum()\n"
                "\n"
                "                if beta_conj_cur > 0.0:\n"
                "                    raw_phi = phi_lut_gpu.index_select(0, tgt_1d)\n"
                "                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid\n"
                "                    conj_m = torch.where(use_conj, raw_phi, -1)\n"
                "                else:\n"
                "                    conj_m = None\n"
                "\n"
                "                idx2 = idx3 = w2_sel = w3_sel = None\n"
                "                if mtp_active:\n"
                "                    N_loc = valid.shape[0]\n"
                "                    if lam2_cur > 0.0 and N_loc >= 2:\n"
                "                        valid2 = valid[:-1] & valid[1:]\n"
                "                        w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)\n"
                "                        k2 = min(mtp_cap_micro, N_loc - 1)\n"
                "                        jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))\n"
                "                        _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)\n"
                "                        w2_sel = w2_cand.index_select(0, idx2)\n"
                "                        w2_tot_sum = w2_tot_sum + w2_sel.sum()\n"
                "                    if lam3_cur > 0.0 and N_loc >= 3:\n"
                "                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]\n"
                "                        w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)\n"
                "                        k3 = min(mtp_cap_micro, N_loc - 2)\n"
                "                        jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))\n"
                "                        _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)\n"
                "                        w3_sel = w3_cand.index_select(0, idx3)\n"
                "                        w3_tot_sum = w3_tot_sum + w3_sel.sum()",
                "                ids_1d, tgt_1d, w_m, a_mask_m, conj_m, w2_cand, w3_cand = step_prep_ws.prep_micro(\n"
                "                    m_i,\n"
                "                    ids_2d,\n"
                "                    cats_2d,\n"
                "                    eos_id=eos_id,\n"
                "                    do_conj=(beta_conj_cur > 0.0),\n"
                "                    do_mtp2=(mtp_active and lam2_cur > 0.0),\n"
                "                    do_mtp3=(mtp_active and lam3_cur > 0.0),\n"
                "                    w_lut_override=w_lut_cur,\n"
                f"                    pad_cat={_pad_cat_val},\n"
                "                )\n"
                "                w_tot_sum = w_tot_sum + w_m.sum()\n"
                "\n"
                "                idx2 = idx3 = w2_sel = w3_sel = None\n"
                "                if mtp_active:\n"
                "                    N_loc = ids_1d.shape[0]\n"
                "                    if w2_cand is not None:\n"
                "                        k2 = min(mtp_cap_micro, N_loc - 1)\n"
                "                        jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))\n"
                "                        _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)\n"
                "                        w2_sel = w2_cand.index_select(0, idx2)\n"
                "                        w2_tot_sum = w2_tot_sum + w2_sel.sum()\n"
                "                    if w3_cand is not None:\n"
                "                        k3 = min(mtp_cap_micro, N_loc - 2)\n"
                "                        jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))\n"
                "                        _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)\n"
                "                        w3_sel = w3_cand.index_select(0, idx3)\n"
                "                        w3_tot_sum = w3_tot_sum + w3_sel.sum()",
                "g7_step_prep_micro_call",
            )
        tr_src = _replace_once(
            tr_src,
            "            args_nll = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())\n"
            "            return loss_step, args_nll, lr_cur / max(1e-12, peak_lr), st",
            "            args_nll = (args_nll_sum / args_cnt_sum.clamp(min=1.0)).detach()\n"
            "            return loss_step, args_nll, lr_cur / max(1e-12, peak_lr), st",
            "g7_defer_args_nll",
        )
        tr_src = _replace_once(
            tr_src,
            "step_1idx=1, zero_lr=True)",
            "step_1idx=1, zero_lr=True, cu_list=warm_loader.last_cu)",
            "g7_warm_call_cu",
        )
        tr_src = _replace_once(
            tr_src,
            "step_1idx=step + 1, zero_lr=False)",
            "step_1idx=step + 1, zero_lr=False, cu_list=loader.last_cu)",
            "g7_main_call_cu",
        )
        tr_src = _replace_once(
            tr_src,
            "                ls = torch.stack(losses).float().mean().item()\n",
            "                ls = torch.stack(losses).float().mean().item()\n"
            "                args_nll = float(args_nll.item())\n",
            "g7_log_args_nll_sync",
        )

    if "piecetau" in active:
        piecetau_helpers = '''
_CAL_ASST_RE = re.compile(r"<\\|start_header_id\\|>assistant<\\|end_header_id\\|>\\n?(.*?<\\|eot_id\\|>)", re.S)
_CAL_THINK_RE = re.compile(r"<think>.*?</think>\\n?", re.S)
_CAL_TOOL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S)
_CAL_ARGS_RE = re.compile(r"<tool_call>\\n\\{\\"name\\": \\"[^\\"]*\\", \\"arguments\\": (.*?)\\}\\n</tool_call>", re.S)
_RE_CAL_REPO_META = re.compile(rb'"(?:repo_key|repo)"\\s*:\\s*"([^"\\\\]{1,200})"')


def _cal_tool_args_spans(text: str) -> list[tuple[int, int]]:
    asst: list[tuple[int, int]] = []
    for m in _CAL_ASST_RE.finditer(text):
        a, b = m.span(1)
        t = _CAL_THINK_RE.match(text, a, b)
        if t:
            a = t.end()
        if b > a:
            asst.append((a, b))
    tc = [t.span() for a, b in asst for t in _CAL_TOOL_RE.finditer(text, a, b)]
    return [m.span(1) for a, b in tc for m in _CAL_ARGS_RE.finditer(text, a, b)]


def _cal_model_output_mask(offsets: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    if not spans or offsets.shape[0] == 0:
        return np.zeros(offsets.shape[0], dtype=bool)
    starts = np.array([a for a, _ in spans], dtype=np.int64)
    ends = np.array([b for _, b in spans], dtype=np.int64)
    last = np.maximum(offsets[:, 1] - 1, offsets[:, 0])
    j = np.searchsorted(starts, last, side="right") - 1
    return (j >= 0) & (last < ends[np.clip(j, 0, None)]) & (offsets[:, 1] > offsets[:, 0])


def _cal_bpb_plan(n: int, L: int, bos_id: int | None, first_id: int) -> list[tuple[int, int, int, bool]]:
    S = max(1, L // 2)
    out: list[tuple[int, int, int, bool]] = []
    lo, prev = 0, 0
    while True:
        hi = min(n, lo + L)
        prepend = (bos_id is not None) and not (lo == 0 and first_id == bos_id)
        out.append((lo, hi, prev, prepend))
        if hi >= n:
            return out
        prev = hi
        lo += S


def _build_piece_class_partitions(ctok: M.CopyTikTok, stream) -> tuple[list[int], list[int]]:
    """Runtime-derived K=6 structural & K=10 <tool_args>-enrichment piece classes from /data/train (0 hardcoded IDs)."""
    V = int(ctok.vocab_size)
    tot_cnt = np.zeros(V, dtype=np.int64)
    arg_cnt = np.zeros(V, dtype=np.int64)
    if stream is not None and len(stream.toks) > 0 and len(stream.cats) > 0:
        n_scan = min(67_108_864, len(stream.toks[0]), len(stream.cats[0]))
        if n_scan > 0:
            seg = np.asarray(stream.toks[0][:n_scan], dtype=np.int64)
            c_seg = np.asarray(stream.cats[0][:n_scan], dtype=np.uint8)
            valid_m = (seg >= 0) & (seg < V)
            if np.any(valid_m):
                tot_cnt = np.bincount(seg[valid_m], minlength=V)
                c_mod = np.where(c_seg < 24, c_seg % 12, c_seg)
                arg_m = valid_m & ((c_mod == 6) | (c_mod == 7))
                if np.any(arg_m):
                    arg_cnt = np.bincount(seg[arg_m], minlength=V)

    nz = tot_cnt[tot_cnt > 0]
    q30 = float(np.quantile(nz, 0.30)) if len(nz) else 10.0
    q33 = float(np.quantile(nz, 0.33)) if len(nz) else 10.0
    q75 = float(np.quantile(nz, 0.75)) if len(nz) else 100.0
    base_rate = float(arg_cnt.sum()) / max(1.0, float(tot_cnt.sum()))
    arg_enrich = (arg_cnt.astype(np.float64) + 2.0 * base_rate) / (tot_cnt.astype(np.float64) + 2.0)

    special_ids = (
        set(int(x) for x in ctok.special_tokens.values())
        | set(int(x) for x in getattr(ctok, "system_bodies", {}).values())
        | {int(ctok.bos_id), int(ctok.eos_id)}
    )
    cls6 = [0] * V
    cls10 = [0] * V
    for v in range(V):
        b = ctok.pb[v]
        if v in special_ids:
            cls6[v] = 0
            cls10[v] = 0
        elif len(b) <= 1:
            cls6[v] = 1
            cls10[v] = 1
        else:
            has_ws_nl = (b[0] in (9, 10, 13, 32)) or (b"\\n" in b)
            is_punct = all((c < 48 or (58 <= c <= 64) or (91 <= c <= 96) or c >= 123) for c in b)
            is_digits = all((48 <= c <= 57) for c in b)
            hi_arg = (base_rate > 1e-6) and (arg_enrich[v] >= 1.25 * base_rate)
            if is_punct:
                cls6[v] = 2
                cls10[v] = 2 if hi_arg else 3
            elif has_ws_nl:
                cls6[v] = 3 if tot_cnt[v] >= q75 else 4
                if is_digits:
                    cls10[v] = 4
                elif tot_cnt[v] >= q75:
                    cls10[v] = 5 if hi_arg else 6
                else:
                    cls10[v] = 7
            else:
                cls6[v] = 5 if tot_cnt[v] < q33 else 4
                if is_digits:
                    cls10[v] = 4
                elif tot_cnt[v] < q30:
                    cls10[v] = 9
                else:
                    cls10[v] = 8
    return cls6, cls10


def _canon_cal_repo_meta(raw_val: str) -> int:
    import hashlib as _hl

    s = raw_val.strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = s.strip("/")
    if "/" not in s:
        return 0
    parts = [p for p in s.split("/") if p]
    if len(parts) < 2:
        return 0
    key = f"{parts[-2]}/{parts[-1]}".encode("utf-8", errors="ignore")
    h = int.from_bytes(_hl.blake2b(key, digest_size=8).digest(), "little")
    return h if h > 0 else 1


def _scan_primary_repo_meta_hashes(train_dir: str, n_primary: int) -> np.ndarray | None:
    """Streams documented JSON metadata headers (`repo_key` / `repo`) before `\\"text\\"` — zero body path regexes."""
    import gzip as _gz
    import subprocess as _sp

    gz_p = ""
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        cand = os.path.join(train_dir, fn)
        if os.path.isfile(cand):
            gz_p = cand
            break
    if not gz_p or n_primary <= 0:
        return None
    out_h = np.zeros(n_primary, dtype=np.uint64)
    decomp = shutil.which("pigz") or shutil.which("gzip")
    proc = None
    try:
        if decomp is not None:
            proc = _sp.Popen([decomp, "-dc", gz_p], stdout=_sp.PIPE, bufsize=1 << 23)
            assert proc.stdout is not None
            it = enumerate(proc.stdout)
        else:
            it = enumerate(_gz.open(gz_p, "rb"))
        for ln_no, raw_ln in it:
            if ln_no >= n_primary:
                break
            t_pos = raw_ln.find(b\'"text"\')
            lim = t_pos if t_pos > 0 else min(len(raw_ln), 1024)
            m = _RE_CAL_REPO_META.search(raw_ln, 0, lim)
            if m is not None:
                try:
                    out_h[ln_no] = np.uint64(_canon_cal_repo_meta(m.group(1).decode("utf-8", errors="ignore")))
                except Exception:
                    pass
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
                except _sp.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return out_h


def _select_unseen_repo_cal_docs(
    data_dir: str,
    tmp_store_dir: str | None,
    seed: int,
    is_cpu_only: bool,
) -> tuple[bool, str, list[tuple[str, int]], dict]:
    """Selects primary /data/train sessions strictly repo-disjoint from trained primary sessions via JSON header metadata."""
    if not tmp_store_dir:
        return False, "no_tmp_store_dir", [], {}
    prim_used_p = os.path.join(tmp_store_dir, "trained_primary_idx.npy")
    want_path = prim_used_p if os.path.isfile(prim_used_p) else os.path.join(tmp_store_dir, "want_00.npy")
    train_dir = os.path.join(data_dir, "train")
    offs_path = os.path.join(train_dir, "offsets.npy")
    toks_path = os.path.join(train_dir, "tokens.bin")
    if not (os.path.isfile(want_path) and os.path.isfile(offs_path) and os.path.isfile(toks_path)):
        return False, "missing_primary_store", [], {}

    trained_arr = np.load(want_path)
    trained_idx = set(int(x) for x in trained_arr.tolist())
    offs = np.load(offs_path, mmap_mode="r")
    n_primary = int(offs.shape[0])
    min_unseen = 12 if is_cpu_only else 64
    if n_primary - len(trained_idx) < min_unseen:
        return False, f"insufficient_unseen_sessions({n_primary - len(trained_idx)})", [], {}

    prim_rhash = _scan_primary_repo_meta_hashes(train_dir, n_primary)
    if prim_rhash is None:
        return False, "missing_sessions_gz", [], {}

    trained_repos: set[int] = set()
    for i in trained_idx:
        if 0 <= i < n_primary:
            rh = int(prim_rhash[i])
            if rh != 0:
                trained_repos.add(rh)

    toks = np.memmap(toks_path, dtype=np.uint32, mode="r")
    dec = DP.SourceDecoder(DP.resolve_tokenizer_json(data_dir))
    rng = np.random.default_rng(20261204 + int(seed))
    order = rng.permutation(n_primary)
    target_docs = 8 if is_cpu_only else 160
    max_per_repo = 1 if is_cpu_only else 2
    max_src_len = 8500 if is_cpu_only else 1_000_000_000

    raw_docs: list[tuple[str, int]] = []
    repo_cnt: dict[int, int] = {}
    for idx in order:
        i = int(idx)
        if i in trained_idx:
            continue
        rh = int(prim_rhash[i])
        if rh == 0 or rh in trained_repos or repo_cnt.get(rh, 0) >= max_per_repo:
            continue
        lo, hi = int(offs[i, 0]), int(offs[i, 1])
        slen = hi - lo
        if slen < 256 or slen > max_src_len:
            continue
        body, has_bos, _ = dec.decode_body(toks, lo, hi)
        txt = ("<|begin_of_text|>" + body) if has_bos else body
        if \'"arguments": \' not in txt or len(_cal_tool_args_spans(txt)) == 0:
            continue
        repo_cnt[rh] = repo_cnt.get(rh, 0) + 1
        raw_docs.append((txt, rh))
        if len(raw_docs) >= target_docs:
            break

    uniq_repos = list(repo_cnt.keys())
    min_repos = 6 if is_cpu_only else 16
    if len(uniq_repos) < min_repos:
        return False, f"insufficient_unseen_repos({len(uniq_repos)})", [], {}

    rng.shuffle(uniq_repos)
    n_fit_repos = max(4, min(len(uniq_repos) - 2, int(round(0.70 * len(uniq_repos)))))
    repo_to_split: dict[int, int] = {}
    for idx_r, rh in enumerate(uniq_repos[:n_fit_repos]):
        repo_to_split[rh] = idx_r % 4
    for idx_r, rh in enumerate(uniq_repos[n_fit_repos:]):
        repo_to_split[rh] = 4 + (idx_r % 2)

    payload = [(txt, repo_to_split[rh]) for txt, rh in raw_docs]
    payload.sort(key=lambda item: len(item[0]), reverse=True)
    stats = {
        "cal_docs": len(payload),
        "unseen_repos": len(uniq_repos),
        "fit_repos": n_fit_repos,
        "select_repos": len(uniq_repos) - n_fit_repos,
        "trained_repos": len(trained_repos),
    }
    return True, "ok", payload, stats


@torch.no_grad()
def _calibrate_folded_piece_tau(
    folded_sd: dict | None,
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    stream,
    tmp_store_dir: str | None,
    data_dir: str,
    mcfg: dict,
    seed: int,
    rank: int,
    world: int,
    use_ddp: bool,
    device: torch.device,
    t_proc0: float,
    hard_wall_s: float,
) -> dict:
    """Fits 4-fold unseen-repo OOF FoldedPieceTau-{6,10} on cal_fit repos, verifies post-BF16-cast split-half
    gains on disjoint cal_select repos, and folds scale_v into rank-0 folded_sd[\'lm_head.weight\'] in-place."""
    t_cal0 = time.perf_counter()
    is_cpu_only = (device.type == "cpu")
    rem_wall = float(hard_wall_s - (t_cal0 - t_proc0))
    min_rem_s = 10.0 if is_cpu_only else 60.0
    can_run_local = int(rem_wall > min_rem_s)
    go_t = torch.tensor([can_run_local if rank == 0 else 0], dtype=torch.int32, device=device)
    if use_ddp and world > 1:
        dist.broadcast(go_t, src=0)
    if not bool(go_t.item()):
        return {"enabled": False, "reason": "low_remaining_budget"}

    prep_obj = [False, "uninitialized", [], [], [], {}]
    if rank == 0:
        try:
            cls6_list, cls10_list = _build_piece_class_partitions(ctok, stream)
            ok_sel, reason_sel, cal_payload, sel_stats = _select_unseen_repo_cal_docs(
                data_dir=data_dir,
                tmp_store_dir=tmp_store_dir,
                seed=seed,
                is_cpu_only=is_cpu_only,
            )
            prep_obj = [ok_sel, reason_sel, cal_payload, cls6_list, cls10_list, sel_stats]
        except Exception as exc:
            prep_obj = [False, f"prep_err:{type(exc).__name__}", [], [], [], {}]
    if use_ddp and world > 1:
        dist.broadcast_object_list(prep_obj, src=0)

    ok_sel, reason_sel, cal_payload, cls6_list, cls10_list, sel_stats = prep_obj
    if not ok_sel:
        return {"enabled": False, "reason": str(reason_sel)}

    if device.type == "cuda":
        torch.cuda.empty_cache()

    for name, p in model.named_parameters():
        if rank == 0:
            assert folded_sd is not None
            buf = folded_sd[name].to(device=device, dtype=p.dtype).contiguous()
        else:
            buf = torch.empty_like(p, device=device)
        if use_ddp and world > 1:
            dist.broadcast(buf, src=0)
        p.data.copy_(buf)
    model.surface_rows = None
    model.head_surface_rows = None
    model.mark_weights_dirty()
    model.eval()
    W_head_fp32 = model.lm_head.weight.detach().float().clone()
    V, D = int(W_head_fp32.shape[0]), int(W_head_fp32.shape[1])
    act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    _cal_hook_map = [
        ("_SLIDE_PRE", "_sliding_attn_pre"),
        ("_FULL_PRE", "_full_attn_pre"),
        ("_ATTN_POST", "_attn_out_and_sconv"),
        ("_MLP_POST", "_mlp_and_sconv"),
        ("_MLP_POST_NORMED", "_mlp_normed_and_sconv"),
        ("_MSG_GATE", "_msg_gate_fn"),
        ("_ATTN_POST_RES", "_attn_out_sconv_res"),
        ("_MLP_POST_RES", "_mlp_normed_sconv_res"),
        ("_ATTN_POST_RES_K", "_attn_out_sconv_res_k"),
        ("_MLP_POST_RES_K", "_mlp_normed_sconv_res_k"),
    ]
    saved_hooks = []
    for attr_fn, eager_fn in _cal_hook_map:
        if hasattr(M, attr_fn) and hasattr(M, eager_fn):
            saved_hooks.append((attr_fn, getattr(M, attr_fn)))
            setattr(M, attr_fn, getattr(M, eager_fn))
    saved_g2_epi = getattr(M, "G2_EPILOGUE", None)
    if saved_g2_epi is not None:
        M.G2_EPILOGUE = False
    try:
        tagger = DP.ToolArgsTokenTagger(ctok)
        bos_id = int(ctok.bos_id)
        eos_id = int(ctok.eos_id)
        bos_t = torch.tensor([bos_id], dtype=torch.long, device=device)
        L_win = (min(max(32768, int(mcfg["seq_len"])), 32768) - 1) if device.type == "cuda" else (min(int(mcfg["seq_len"]), 1024) - 1)

        split_stats_loc = torch.zeros((6, 3), dtype=torch.float64, device=device)
        h_fit_chunks: list[torch.Tensor] = []
        y_fit_chunks: list[torch.Tensor] = []
        f_fit_chunks: list[torch.Tensor] = []
        c_fit_chunks: list[torch.Tensor] = []
        h_sel_chunks: list[torch.Tensor] = []
        y_sel_chunks: list[torch.Tensor] = []
        s_sel_chunks: list[torch.Tensor] = []
        c_sel_chunks: list[torch.Tensor] = []

        my_docs = cal_payload[rank::world]
        for txt, split_code in my_docs:
            ids = ctok.encode(txt)
            n_ids = len(ids)
            if n_ids < 2:
                continue
            offs = np.asarray(ctok.token_offsets(txt), dtype=np.int64).reshape(n_ids, 2)
            args_sp = _cal_tool_args_spans(txt)
            if not args_sp:
                continue
            mask_args = _cal_model_output_mask(offs, args_sp)
            if not mask_args.any():
                continue
            doc_bytes = float(sum(len(txt[a:b].encode("utf-8")) for a, b in args_sp))
            if doc_bytes <= 0.0:
                continue
            cats = tagger.tag_session_slice(np.asarray(ids, dtype=np.uint16), 0, n_ids)
            is_cpy = (cats == 7)

            scored_any = False
            syn_cnt_doc = 0
            cpy_cnt_doc = 0
            for lo, hi, s_prev, prepend in _cal_bpb_plan(n_ids, L_win, bos_id, int(ids[0])):
                off = 1 if prepend else 0
                s_eff = max(s_prev, lo + 1 - off)
                if s_eff >= hi or not mask_args[s_eff:hi].any():
                    continue
                seg = torch.as_tensor(ids[lo:hi], dtype=torch.long, device=device)
                x = torch.cat([bos_t, seg], dim=0) if prepend else seg
                cu, mx = M.doc_boundaries(x.unsqueeze(0), eos_id=eos_id)
                h = model.hidden(x, cu, mx)

                rel = np.flatnonzero(mask_args[s_eff:hi])
                tgt_idx = s_eff + rel
                pred_idx = tgt_idx - lo + off - 1
                p_t = torch.as_tensor(pred_idx, dtype=torch.long, device=device)
                h_sub = h.index_select(0, p_t).detach()
                y_sub = torch.as_tensor([ids[int(k)] for k in tgt_idx], dtype=torch.long, device=device)
                c_np = is_cpy[tgt_idx]
                c_sub = torch.as_tensor(c_np, dtype=torch.bool, device=device)
                k_sub = int(len(rel))
                cpy_k = int(c_np.sum())
                syn_cnt_doc += (k_sub - cpy_k)
                cpy_cnt_doc += cpy_k
                scored_any = True

                if split_code < 4:
                    h_fit_chunks.append(h_sub)
                    y_fit_chunks.append(y_sub)
                    f_fit_chunks.append(torch.full((k_sub,), int(split_code), dtype=torch.long, device=device))
                    c_fit_chunks.append(c_sub)
                else:
                    h_sel_chunks.append(h_sub)
                    y_sel_chunks.append(y_sub)
                    s_sel_chunks.append(torch.full((k_sub,), int(split_code - 4), dtype=torch.long, device=device))
                    c_sel_chunks.append(c_sub)

            if scored_any:
                split_stats_loc[split_code, 0] += doc_bytes
                split_stats_loc[split_code, 1] += float(syn_cnt_doc)
                split_stats_loc[split_code, 2] += float(cpy_cnt_doc)
    finally:
        for attr_fn, orig_fn in saved_hooks:
            setattr(M, attr_fn, orig_fn)
        if saved_g2_epi is not None:
            M.G2_EPILOGUE = saved_g2_epi

    if use_ddp and world > 1:
        dist.all_reduce(split_stats_loc, op=dist.ReduceOp.SUM)
    split_stats = split_stats_loc.cpu()
    if not bool((split_stats[0:4, 0] > 0.0).all().item() and (split_stats[4:6, 0] > 0.0).all().item()):
        return {"enabled": False, "reason": "empty_fold_or_select_split"}

    if h_fit_chunks:
        h_fit = torch.cat(h_fit_chunks, dim=0)
        y_fit = torch.cat(y_fit_chunks, dim=0)
        f_fit = torch.cat(f_fit_chunks, dim=0)
        c_fit = torch.cat(c_fit_chunks, dim=0)
    else:
        h_fit = torch.empty((0, D), dtype=act_dt, device=device)
        y_fit = torch.empty((0,), dtype=torch.long, device=device)
        f_fit = torch.empty((0,), dtype=torch.long, device=device)
        c_fit = torch.empty((0,), dtype=torch.bool, device=device)
    del h_fit_chunks, y_fit_chunks, f_fit_chunks, c_fit_chunks

    if h_sel_chunks:
        h_sel = torch.cat(h_sel_chunks, dim=0)
        y_sel = torch.cat(y_sel_chunks, dim=0)
        s_sel = torch.cat(s_sel_chunks, dim=0)
        c_sel = torch.cat(c_sel_chunks, dim=0)
    else:
        h_sel = torch.empty((0, D), dtype=act_dt, device=device)
        y_sel = torch.empty((0,), dtype=torch.long, device=device)
        s_sel = torch.empty((0,), dtype=torch.long, device=device)
        c_sel = torch.empty((0,), dtype=torch.bool, device=device)
    del h_sel_chunks, y_sel_chunks, s_sel_chunks, c_sel_chunks

    ln2 = math.log(2.0)
    W_base_cast = W_head_fp32.to(act_dt).contiguous()
    n_fit_loc = int(h_fit.shape[0])
    z_fit = torch.empty((n_fit_loc, V), dtype=torch.float32, device=device)
    for i0 in range(0, n_fit_loc, 4096):
        i1 = min(n_fit_loc, i0 + 4096)
        z_fit[i0:i1] = F.linear(h_fit[i0:i1], W_base_cast).float()
    del h_fit

    t_grid = [0.92, 0.95, 0.97, 0.985, 1.0, 1.015, 1.03, 1.05, 1.08, 1.12]
    idx_one = t_grid.index(1.0)
    sc_nll_loc = torch.zeros(len(t_grid), dtype=torch.float64, device=device)
    if n_fit_loc > 0:
        for ti, t_val in enumerate(t_grid):
            inv_t = 1.0 / t_val
            for i0 in range(0, n_fit_loc, 4096):
                i1 = min(n_fit_loc, i0 + 4096)
                sc_nll_loc[ti] += F.cross_entropy(z_fit[i0:i1] * inv_t, y_fit[i0:i1], reduction="sum").double()
    if use_ddp and world > 1:
        dist.all_reduce(sc_nll_loc, op=dist.ReduceOp.SUM)
    fit_bytes_tot = float(split_stats[0:4, 0].sum().item())
    sc_bpbs = [float(sc_nll_loc[ti].item()) / (fit_bytes_tot * ln2) for ti in range(len(t_grid))]
    fit_bpb_raw = sc_bpbs[idx_one]
    best_ti = int(min(range(len(t_grid)), key=lambda k: sc_bpbs[k]))
    t0_best = float(t_grid[best_ti])
    inv_t0 = (1.0 / t0_best) if (fit_bpb_raw - sc_bpbs[best_ti] > 5e-5 and abs(t0_best - 1.0) > 1e-6) else 1.0

    cls6_gpu = torch.tensor(cls6_list, dtype=torch.long, device=device)
    cls10_gpu = torch.tensor(cls10_list, dtype=torch.long, device=device)

    def _eval_fit_folds(alpha_4k: torch.Tensor, cls_gpu: torch.Tensor) -> torch.Tensor:
        out_f = torch.zeros((4, 3), dtype=torch.float64, device=device)
        if n_fit_loc > 0:
            a_f32 = alpha_4k.to(device=device, dtype=torch.float32)
            for fi in range(4):
                m_va = (f_fit == fi)
                idx = torch.nonzero(m_va, as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue
                scale_v = a_f32[fi][cls_gpu]
                for j0 in range(0, int(idx.numel()), 4096):
                    sl = idx[j0 : j0 + 4096]
                    lg = z_fit.index_select(0, sl) * scale_v.unsqueeze(0)
                    yy = y_fit.index_select(0, sl)
                    cc = c_fit.index_select(0, sl)
                    nll_v = F.cross_entropy(lg, yy, reduction="none").double()
                    out_f[fi, 0] += nll_v.sum()
                    m_syn = ~cc
                    if m_syn.any():
                        out_f[fi, 1] += nll_v[m_syn].sum()
                    if cc.any():
                        out_f[fi, 2] += nll_v[cc].sum()
        if use_ddp and world > 1:
            dist.all_reduce(out_f, op=dist.ReduceOp.SUM)
        return out_f.cpu()

    def _solve_oof_newton_4fold(lam: float, K_cur: int, cls_gpu: torch.Tensor, n_iter: int = 6) -> torch.Tensor:
        alphas = torch.full((4, K_cur), float(inv_t0), dtype=torch.float64)
        tgt_fold_loc = torch.zeros((4, K_cur), dtype=torch.float64, device=device)
        for fi in range(4):
            idx_f = torch.nonzero(f_fit == fi, as_tuple=False).squeeze(-1) if n_fit_loc > 0 else torch.empty((0,), dtype=torch.long, device=device)
            if idx_f.numel() > 0:
                zf = z_fit.index_select(0, idx_f)
                yf = y_fit.index_select(0, idx_f)
                zy = zf.gather(1, yf.unsqueeze(1)).squeeze(1).double()
                ycls = cls_gpu.index_select(0, yf)
                tgt_fold_loc[fi].scatter_add_(0, ycls, zy)
        if use_ddp and world > 1:
            dist.all_reduce(tgt_fold_loc, op=dist.ReduceOp.SUM)
        tgt_tot = tgt_fold_loc.sum(dim=0)
        tgt_tr = (tgt_tot.unsqueeze(0) - tgt_fold_loc).cpu()

        fit_b_f = split_stats[0:4, 0]
        fit_b_tr = float(fit_b_f.sum().item()) - fit_b_f
        eye_k = torch.eye(K_cur, dtype=torch.float64)

        for _ in range(n_iter):
            pack = torch.zeros((4, K_cur + K_cur * K_cur), dtype=torch.float64, device=device)
            if n_fit_loc > 0:
                a_dev = alphas.to(device=device, dtype=torch.float32)
                for fi in range(4):
                    idx_tr = torch.nonzero(f_fit != fi, as_tuple=False).squeeze(-1)
                    if idx_tr.numel() == 0:
                        continue
                    scale_v = a_dev[fi][cls_gpu]
                    g_sum = torch.zeros(K_cur, dtype=torch.float64, device=device)
                    H_sum = torch.zeros((K_cur, K_cur), dtype=torch.float64, device=device)
                    for j0 in range(0, int(idx_tr.numel()), 2048):
                        sl = idx_tr[j0 : j0 + 2048]
                        nb = int(sl.numel())
                        z_b = z_fit.index_select(0, sl)
                        probs = torch.softmax(z_b * scale_v.unsqueeze(0), dim=-1)
                        pz = probs * z_b
                        m_f = torch.zeros((nb, K_cur), dtype=torch.float32, device=device)
                        m_f.scatter_add_(1, cls_gpu.unsqueeze(0).expand(nb, -1), pz)
                        m_d = m_f.double()
                        pz2_v = (pz * z_b).sum(dim=0).double()
                        s_v = torch.zeros(K_cur, dtype=torch.float64, device=device)
                        s_v.scatter_add_(0, cls_gpu, pz2_v)
                        g_sum += m_d.sum(dim=0)
                        H_sum += torch.diag(s_v) - (m_d.t() @ m_d)
                    pack[fi, :K_cur] = g_sum
                    pack[fi, K_cur:] = H_sum.reshape(-1)
            if use_ddp and world > 1:
                dist.all_reduce(pack, op=dist.ReduceOp.SUM)
            pack_cpu = pack.cpu()
            for fi in range(4):
                inv_d = 1.0 / max(1e-9, float(fit_b_tr[fi].item()) * ln2)
                g_acc = pack_cpu[fi, :K_cur] - tgt_tr[fi]
                H_acc = pack_cpu[fi, K_cur:].reshape(K_cur, K_cur)
                g_J = inv_d * g_acc + lam * (alphas[fi] - float(inv_t0))
                H_J = inv_d * (0.5 * (H_acc + H_acc.t())) + (lam + 1e-6) * eye_k
                evals, evecs = torch.linalg.eigh(H_J)
                step_nr = evecs @ ((evecs.t() @ g_J) / evals.clamp_min(1e-6))
                max_st = float(step_nr.abs().max().item())
                if max_st > 0.20:
                    step_nr = step_nr * (0.20 / max_st)
                alphas[fi] = (alphas[fi] - step_nr).clamp(min=0.72 * float(inv_t0), max=1.38 * float(inv_t0))
        return alphas

    sc_oof_mat = _eval_fit_folds(torch.full((4, 6), float(inv_t0), dtype=torch.float64), cls6_gpu)
    fit_fold_bpb_sc = [float(sc_oof_mat[fi, 0].item()) / (float(split_stats[fi, 0].item()) * ln2) for fi in range(4)]
    oof_bpb_sc = float(sc_oof_mat[:, 0].sum().item()) / (fit_bytes_tot * ln2)
    oof_syn_sc = float(sc_oof_mat[:, 1].sum().item()) / max(1.0, float(split_stats[0:4, 1].sum().item()))
    oof_cpy_sc = float(sc_oof_mat[:, 2].sum().item()) / max(1.0, float(split_stats[0:4, 2].sum().item()))

    candidates: list[tuple[str, float, torch.Tensor, float]] = []
    if abs(inv_t0 - 1.0) > 1e-6:
        candidates.append(("scalar", 0.0, torch.full((V,), float(inv_t0), dtype=torch.float32, device=device), fit_bpb_raw - oof_bpb_sc))

    nr_iters = 2 if is_cpu_only else 6
    lam_grid = (0.02, 0.30) if is_cpu_only else (0.005, 0.02, 0.08, 0.30, 1.00)
    for K_cur, cls_gpu, min_oof_imp in ((6, cls6_gpu, 5e-5), (10, cls10_gpu, 1e-4)):
        for lam in lam_grid:
            alphas_4k = _solve_oof_newton_4fold(lam, K_cur, cls_gpu, n_iter=nr_iters)
            cand_mat = _eval_fit_folds(alphas_4k, cls_gpu)
            cand_bpb = float(cand_mat[:, 0].sum().item()) / (fit_bytes_tot * ln2)
            cand_syn = float(cand_mat[:, 1].sum().item()) / max(1.0, float(split_stats[0:4, 1].sum().item()))
            cand_cpy = float(cand_mat[:, 2].sum().item()) / max(1.0, float(split_stats[0:4, 2].sum().item()))
            fold_wins = sum(
                1
                for fi in range(4)
                if (float(cand_mat[fi, 0].item()) / (float(split_stats[fi, 0].item()) * ln2)) < fit_fold_bpb_sc[fi]
            )
            if (
                cand_bpb < oof_bpb_sc - min_oof_imp
                and fold_wins >= 3
                and cand_syn <= oof_syn_sc + 1e-3
                and cand_cpy <= oof_cpy_sc + 1e-3
            ):
                alpha_bag = alphas_4k.mean(dim=0).to(device=device, dtype=torch.float32)
                candidates.append((f"piece{K_cur}", float(lam), alpha_bag[cls_gpu], oof_bpb_sc - cand_bpb))

    del z_fit

    n_sel_loc = int(h_sel.shape[0])

    def _eval_select_bf16(scale_v_gpu: torch.Tensor | None) -> tuple[float, float, float, float, float]:
        W_eval = W_base_cast if scale_v_gpu is None else (W_head_fp32 * scale_v_gpu.unsqueeze(1)).to(act_dt).contiguous()
        acc = torch.zeros(4, dtype=torch.float64, device=device)
        if n_sel_loc > 0:
            for j0 in range(0, n_sel_loc, 4096):
                j1 = min(n_sel_loc, j0 + 4096)
                lg = F.linear(h_sel[j0:j1], W_eval).float()
                yy = y_sel[j0:j1]
                ss = s_sel[j0:j1]
                cc = c_sel[j0:j1]
                nll_v = F.cross_entropy(lg, yy, reduction="none").double()
                m_ev = (ss == 0)
                if m_ev.any():
                    acc[0] += nll_v[m_ev].sum()
                m_od = (ss == 1)
                if m_od.any():
                    acc[1] += nll_v[m_od].sum()
                m_sy = ~cc
                if m_sy.any():
                    acc[2] += nll_v[m_sy].sum()
                if cc.any():
                    acc[3] += nll_v[cc].sum()
        if use_ddp and world > 1:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        a_cpu = acc.cpu()
        b_ev = float(split_stats[4, 0].item())
        b_od = float(split_stats[5, 0].item())
        b_all = b_ev + b_od
        syn_toks = max(1.0, float((split_stats[4, 1] + split_stats[5, 1]).item()))
        cpy_toks = max(1.0, float((split_stats[4, 2] + split_stats[5, 2]).item()))
        return (
            float((a_cpu[0] + a_cpu[1]).item()) / (b_all * ln2),
            float(a_cpu[0].item()) / (b_ev * ln2),
            float(a_cpu[1].item()) / (b_od * ln2),
            float(a_cpu[2].item()) / syn_toks,
            float(a_cpu[3].item()) / cpy_toks,
        )

    sel_raw_all, sel_raw_ev, sel_raw_od, sel_raw_syn, sel_raw_cpy = _eval_select_bf16(None)
    min_sel_gain = 1e-5 if is_cpu_only else 1.5e-4
    best_sel_bpb = sel_raw_all
    best_cand = None

    for c_name, c_lam, c_scale_v, c_oof_gain in candidates:
        c_all, c_ev, c_od, c_syn, c_cpy = _eval_select_bf16(c_scale_v)
        if (
            c_all < best_sel_bpb
            and (sel_raw_all - c_all) >= min_sel_gain
            and c_ev < sel_raw_ev
            and c_od < sel_raw_od
            and c_syn <= sel_raw_syn + 1e-3
            and c_cpy <= sel_raw_cpy + 1e-3
        ):
            best_sel_bpb = c_all
            best_cand = (c_name, c_lam, c_scale_v.detach().cpu(), c_oof_gain, c_ev, c_od)

    del h_sel, y_sel, s_sel, c_sel, W_head_fp32, W_base_cast
    if device.type == "cuda":
        torch.cuda.empty_cache()

    win_obj = [False, "none", 0.0, 0.0, sel_raw_all, sel_raw_all, None]
    if rank == 0 and best_cand is not None:
        c_name, c_lam, scale_cpu, c_oof_gain, _, _ = best_cand
        win_obj = [True, c_name, c_lam, c_oof_gain, sel_raw_all, best_sel_bpb, scale_cpu]
    if use_ddp and world > 1:
        dist.broadcast_object_list(win_obj, src=0)

    folded, mode_win, lam_win, oof_gain_win, raw_bpb_out, cal_bpb_out, scale_cpu_win = win_obj
    if rank == 0 and folded and folded_sd is not None and scale_cpu_win is not None:
        folded_sd["lm_head.weight"].mul_(scale_cpu_win.to(dtype=folded_sd["lm_head.weight"].dtype).unsqueeze(1))

    cal_s = round(time.perf_counter() - t_cal0, 3)
    info = {
        "enabled": bool(folded),
        "mode": str(mode_win),
        "lam": round(float(lam_win), 4),
        "T0_fit": round(float(t0_best), 4),
        "oof_gain_bpb": round(float(oof_gain_win), 6),
        "select_raw_bpb": round(float(raw_bpb_out), 6),
        "select_cal_bpb": round(float(cal_bpb_out), 6),
        "select_gain_bpb": round(float(raw_bpb_out - cal_bpb_out), 6),
        "candidates_passed_oof": len(candidates),
        "cal_seconds": cal_s,
        **sel_stats,
    }
    if rank == 0:
        print("PIECE_TAU_CAL", json.dumps(info), flush=True)
    return info
'''
        tr_src = _replace_once(
            tr_src,
            "def save_submission_checkpoint(",
            piecetau_helpers + "\n\ndef save_submission_checkpoint(",
            "piecetau_insert_helpers",
        )
        tr_src = _replace_once(
            tr_src,
            "def save_submission_checkpoint(\n"
            "    out_dir: str,\n"
            "    rank: int,\n"
            "    world: int,\n"
            "    opt: OZ.ShardedInklingMuonH,\n"
            "    mcfg: dict,\n"
            "    meta_dict: dict,\n"
            "):",
            "def save_submission_checkpoint(\n"
            "    out_dir: str,\n"
            "    rank: int,\n"
            "    world: int,\n"
            "    opt: OZ.ShardedInklingMuonH,\n"
            "    mcfg: dict,\n"
            "    meta_dict: dict,\n"
            "    *,\n"
            "    model: M.Inkling2Mini | None = None,\n"
            "    ctok: M.CopyTikTok | None = None,\n"
            "    stream=None,\n"
            "    tmp_store_dir: str | None = None,\n"
            "    data_dir: str | None = None,\n"
            "    seed: int = 0,\n"
            "    use_ddp: bool = False,\n"
            "    device: torch.device | None = None,\n"
            "    t_proc0: float = 0.0,\n"
            "    hard_wall_s: float = 1e9,\n"
            "):",
            "piecetau_save_sig",
        )
        tr_src = _replace_once(
            tr_src,
            "    if rank == 0:\n"
            "        assert folded_sd is not None\n"
            "        os.makedirs(out_dir, exist_ok=True)",
            "    if model is not None and ctok is not None and data_dir is not None and device is not None:\n"
            "        try:\n"
            "            cal_info = _calibrate_folded_piece_tau(\n"
            "                folded_sd=folded_sd,\n"
            "                model=model,\n"
            "                ctok=ctok,\n"
            "                stream=stream,\n"
            "                tmp_store_dir=tmp_store_dir,\n"
            "                data_dir=data_dir,\n"
            "                mcfg=mcfg,\n"
            "                seed=seed,\n"
            "                rank=rank,\n"
            "                world=world,\n"
            "                use_ddp=use_ddp,\n"
            "                device=device,\n"
            "                t_proc0=t_proc0,\n"
            "                hard_wall_s=hard_wall_s,\n"
            "            )\n"
            "        except Exception as exc:\n"
            "            cal_info = {\"enabled\": False, \"reason\": f\"cal_exc:{type(exc).__name__}\"}\n"
            "            if rank == 0:\n"
            "                print(f\"[piece_tau_cal] fallback to unmodified weights ({exc})\", flush=True)\n"
            "        meta_dict[\"piece_tau_cal\"] = cal_info\n"
            "    if rank == 0:\n"
            "        assert folded_sd is not None\n"
            "        os.makedirs(out_dir, exist_ok=True)",
            "piecetau_save_hook",
        )
        tr_src = _replace_once(
            tr_src,
            "        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)",
            "        save_submission_checkpoint(\n"
            "            args.out,\n"
            "            rank,\n"
            "            world,\n"
            "            opt,\n"
            "            mcfg,\n"
            "            meta_end,\n"
            "            model=model,\n"
            "            ctok=ctok,\n"
            "            stream=stream,\n"
            "            tmp_store_dir=tmp_store_dir,\n"
            "            data_dir=args.data,\n"
            "            seed=int(args.seed),\n"
            "            use_ddp=use_ddp,\n"
            "            device=device,\n"
            "            t_proc0=t_proc0,\n"
            "            hard_wall_s=hard_wall_s,\n"
            "        )\n"
            "        meta_end[\"clock_seconds\"] = round(float(clock.total()), 3)\n"
            "        meta_end[\"wall_seconds\"] = round(time.perf_counter() - t_proc0, 3)",
            "piecetau_save_call",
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
