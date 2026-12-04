#!/usr/bin/env python3
"""Group C (`sr-57..68`) Main Line v2 (`130M`) Deterministic Merge & LOO Builder.

Builds `merge_seed{0,1}` and coupled Leave-One-Out (`loo_minus_<X>_seed{0,1}`) submission
directories + `.tar.gz` archives + SHA-256 manifests cleanly on top of `/opt/start/mainline/v1_130m`.

Coupling hazards explicitly handled:
  1. `D4_wincopyfix` (`cat 7 -> 6` on left-cropped windows) executes BEFORE `D5` cropped-prefix
     warmup masking so `<tool_args>` in `[0, T//8)` still receive orphan-copy `7 -> 6` promotion.
  2. `CAT_MASKED` uses a dynamically appended LUT slot (`len(primary_lut)`) rather than hardcoded `9`,
     avoiding any collision with `D4_wincats` (`think_src = 9`) or `w_res0` (`cats 9..17`).
  3. `seed 1` tarballs set `args.seed = 1` immediately after `args = parse()` per `README.md` §3.1.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import tarfile

V1_DIR = "/opt/start/mainline/v1_130m"

# Coupled mechanism families from README.md §5.2
COUPLED_FAMILIES = {
    "session_pool": ["D2b", "D2a_mix", "D1", "D1b", "D_UST", "waterfill_pps", "d_skg", "pretc_think", "w_res0"],
    "win_prefix": ["doc_pack", "D4_wincopyfix", "D5", "D5b"],
    "tok_lex": ["D8", "snake_qfix", "homoconj_bpe", "smem_49k", "lex_idcore", "dirpmi_d4", "emb_slice_adamh", "head_row_eq", "gutter_indent", "K3"],
    "loss_sched": ["O2", "ls_nonargs", "forge_rareid", "d9_hygiene", "d_skg", "pretc_think", "w_res0", "gutter_indent", "K6"],
    "lr_sched": ["O4", "O5", "wsd_decay045"],
    "ckpt_post": ["O1", "O1b", "piecetau", "norm_sphere", "head_row_eq"],
}

KNOWN_FACTORS = {
    "G1", "G2", "G2b", "G3", "G4", "G5", "G6", "G7",
    "O1", "O1b", "O2", "O4", "O5", "wsd_decay045", "piecetau", "norm_sphere", "ls_nonargs", "forge_rareid", "d9_hygiene", "d_skg", "pretc_think", "emb_slice_adamh", "head_row_eq",
    "D2b", "D2a_mix", "D1", "D1b", "D_UST", "waterfill_pps", "w_res0",
    "doc_pack", "D4_wincopyfix", "D5", "D5b", "D8", "snake_qfix", "homoconj_bpe", "smem_49k", "lex_idcore", "dirpmi_d4", "gutter_indent",
    "K1", "K2", "K3", "K4a", "K4b", "K4c", "K5", "K5b", "K6",
}


def _git_show_forum(spec: str) -> str:
    r = subprocess.run(["git", "-C", "/tmp/forum", "show", spec], capture_output=True, text=True, check=True)
    return r.stdout


def _must_replace(src: str, old: str, new: str, label: str) -> str:
    if old not in src:
        raise RuntimeError(f"[{label}] anchor not found:\n{old}")
    if src.count(old) != 1:
        raise RuntimeError(f"[{label}] anchor matched {src.count(old)} times (expected 1):\n{old}")
    return src.replace(old, new, 1)


def build_variant(dst_dir: str, enabled: set[str], seed: int) -> dict:
    unknown = enabled - KNOWN_FACTORS
    if unknown:
        raise ValueError(f"Unknown factor(s): {sorted(unknown)}. Known: {sorted(KNOWN_FACTORS)}")
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(V1_DIR, dst_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # Base files for exact/file-level replacements
    if "G1" in enabled:
        for fn in ("inkling_attn_fused.py", "sr72_attn_gl.py", "sr72_attn_gl2.py"):
            g1_src = _git_show_forum(f"origin/sr-72/wip:sr-72/wip/exp_v2g1_s0/{fn}")
            with open(os.path.join(dst_dir, fn), "w", encoding="utf-8") as f:
                f.write(g1_src)

    dp_bases = [x for x in ("D2b", "D2a_mix", "D1", "D1b", "D_UST", "waterfill_pps", "d_skg", "G3") if x in enabled]
    if len(dp_bases) > 1:
        raise ValueError(f"Mutually exclusive base data_prep.py factors requested together: {dp_bases}")
    if "D5" in enabled and "D5b" in enabled:
        raise ValueError("Choose at most one of D5 (T//8, ao=1) and D5b (T//12, ao=0)")
    if "D2b" in enabled:
        if "w_res0" in enabled:
            raise ValueError("w_res0 + D2b not supported (w_res0 falsified at 0.159918)")
        if "doc_pack" in enabled:
            raise ValueError("D2b + doc_pack require separate Zone-P/Zone-E window packing")
        dp_src = _git_show_forum("origin/sr-43/v2-130m-d2b:sr-43/v2-130m-d2b/data_prep.py")
        with open(os.path.join(dst_dir, "data_prep.py"), "w", encoding="utf-8") as f:
            f.write(dp_src)
    elif "waterfill_pps" in enabled:
        dp_src = _git_show_forum("origin/sr-24/v2-130m-waterfill-pps:sr-24/v2-130m-waterfill-pps/s0/data_prep.py")
        with open(os.path.join(dst_dir, "data_prep.py"), "w", encoding="utf-8") as f:
            f.write(dp_src)
    elif "D2a_mix" in enabled:
        dp_src = _git_show_forum("origin/sr-19/v2-130m-d2a-schema-mix:sr-19/v2_130m_d2a_s0/data_prep.py")
        with open(os.path.join(dst_dir, "data_prep.py"), "w", encoding="utf-8") as f:
            f.write(dp_src)
    elif "D1b" in enabled:
        dp_src = _git_show_forum("origin/sr-19/v2-130m-d1b-target-domain:sr-19/v2_130m_d1b_s0/data_prep.py")
        with open(os.path.join(dst_dir, "data_prep.py"), "w", encoding="utf-8") as f:
            f.write(dp_src)
    elif "D1" in enabled:
        dp_src = _git_show_forum("origin/sr-52/v2-130m-d1-res1:sr-52/v2-130m-d1-res1/recipe/data_prep.py")
        if "w_res0" in enabled:
            raise ValueError("w_res0 + D1 base not yet wired; use D2a_mix + w_res0 or standalone w_res0")
        with open(os.path.join(dst_dir, "data_prep.py"), "w", encoding="utf-8") as f:
            f.write(dp_src)
    elif "D_UST" in enabled:
        dp_src = _git_show_forum("origin/sr-52/v2-130m-ust:sr-52/v2-130m-ust-s1/recipe/data_prep.py")
        with open(os.path.join(dst_dir, "data_prep.py"), "w", encoding="utf-8") as f:
            f.write(dp_src)
    elif "d_skg" in enabled:
        dp_src = _git_show_forum("origin/sr-39/v2-130m-d-skg:sr-39/v2_130m_skg_s0/data_prep.py")
        if "w_res0" in enabled:
            raise ValueError("w_res0 + d_skg base not supported (w_res0 falsified at 0.159918)")
        dp_src = _must_replace(
            dp_src,
            "        if self.use_skg and not self.is_swe_source:\n            return full_cat[c_lo:c_hi].copy()\n",
            "",
            "d_skg:strip_dup_return",
        )
        with open(os.path.join(dst_dir, "data_prep.py"), "w", encoding="utf-8") as f:
            f.write(dp_src)
    elif "w_res0" in enabled:
        dp_src = _git_show_forum("origin/sr-38/v2-130m-wres0:sr-38/v2-130m-wres0/s0/data_prep.py")
        with open(os.path.join(dst_dir, "data_prep.py"), "w", encoding="utf-8") as f:
            f.write(dp_src)
    elif "G3" in enabled:
        dp_src = _git_show_forum("origin/sr-53/v2-130m-g3-dataprep:sr-53/v2-130m-g3-dataprep/data_prep.py")
        with open(os.path.join(dst_dir, "data_prep.py"), "w", encoding="utf-8") as f:
            f.write(dp_src)

    if "G4" in enabled:
        sconv_src = _git_show_forum("origin/sr-53/v2-130m-g4-dynsconv:sr-53/v2-130m-g4-dynsconv/inkling_sconv.py")
        with open(os.path.join(dst_dir, "inkling_sconv.py"), "w", encoding="utf-8") as f:
            f.write(sconv_src)

    if "G5" in enabled:
        ar_src = _git_show_forum("origin/sr-53/v2-130m-g5-attnres:sr-53/v2-130m-g5-attnres/inkling_attnres_v2.py")
        with open(os.path.join(dst_dir, "inkling_attnres_v2.py"), "w", encoding="utf-8") as f:
            f.write(ar_src)

    if "G2b" in enabled:
        lex_base = _git_show_forum("origin/sr-53/v2-130m-g2b-lexical:sr-53/v2-130m-g2b-lexical/lexical.py")
        with open(os.path.join(dst_dir, "lexical.py"), "w", encoding="utf-8") as f:
            f.write(lex_base)

    if "lex_idcore" in enabled:
        lex_p = os.path.join(dst_dir, "lexical.py")
        lsrc = open(lex_p, "r", encoding="utf-8").read()
        lsrc = _must_replace(
            lsrc,
            '_DIGIT_RE = re.compile(rb"[0-9]")\n',
            '_DIGIT_RE = re.compile(rb"[0-9]")\n_TRIM_PUNCT = b".,/:;!?()[]{}<>=\'\\"+-*&|^~@$#`\\r\\n\\t\\\\"\n',
            "lex_idcore:const",
        )
        lsrc = _must_replace(
            lsrc,
            "        else:\n            keys = ((0, c), (1, c), (2, c))\n",
            "        else:\n"
            "            core = norm.strip(_TRIM_PUNCT)\n"
            '            if len(core) >= 2 and _ALNUM_RE.fullmatch(core) and len(core.strip(b"_")) >= 2:\n'
            '                numerical = _DIGIT_RE.sub(b"#", core)\n'
            "                keys = ((0, core), (1, numerical[:3]), (2, numerical[-3:]))\n"
            "            else:\n"
            "                keys = ((0, c), (1, c), (2, c))\n",
            "lex_idcore:strip",
        )
        with open(lex_p, "w", encoding="utf-8") as f:
            f.write(lsrc)

    if "dirpmi_d4" in enabled:
        lex_p = os.path.join(dst_dir, "lexical.py")
        lsrc = open(lex_p, "r", encoding="utf-8").read()
        dirpmi_full = _git_show_forum("origin/sr-46/v2-130m-dirpmi-d4:v2_130m_dirpmi_d4/sub_s0/lexical.py")
        dirpmi_tail = dirpmi_full[dirpmi_full.index("def _svd_from_matvec(") :]
        extra_imps = []
        for imp_ln in ("import time", "import warnings", "import torch.distributed as dist", "import torch.nn.functional as F"):
            if imp_ln not in lsrc:
                extra_imps.append(imp_ln)
        if extra_imps:
            lsrc = _must_replace(lsrc, "import torch\n", "import torch\n" + "\n".join(extra_imps) + "\n", "dirpmi_d4:imports")
        lsrc = lsrc.rstrip() + "\n\n\n" + dirpmi_tail
        with open(lex_p, "w", encoding="utf-8") as f:
            f.write(lsrc)

    if "O1" in enabled and "O1b" in enabled:
        raise ValueError("Choose at most one of O1 (swa_sph05) and O1b (ema_slow_sph075)")
    if "G6" in enabled:
        # Unified G6 optim_zero1.py verified in nanotb/637 (supports avg_kind + emb_slice_adamh per-slice spherical export)
        opt_src = _git_show_forum("origin/sr-68/v2-130m-merge-kit:sr-68/v2-130m-merge-kit/opt_kernels/g6_optim_zero1.py")
        with open(os.path.join(dst_dir, "optim_zero1.py"), "w", encoding="utf-8") as f:
            f.write(opt_src)
    elif "emb_slice_adamh" in enabled and ("O1" in enabled or "O1b" in enabled):
        opt_src = _git_show_forum("origin/sr-68/v2-130m-merge-kit:sr-68/v2-130m-merge-kit/base_fast/optim_zero1.py")
        with open(os.path.join(dst_dir, "optim_zero1.py"), "w", encoding="utf-8") as f:
            f.write(opt_src)
    elif "emb_slice_adamh" in enabled:
        opt_src = _git_show_forum("origin/sr-65/v2-130m-emb-slice-adamh:v2_130m_s0/optim_zero1.py")
        with open(os.path.join(dst_dir, "optim_zero1.py"), "w", encoding="utf-8") as f:
            f.write(opt_src)
    elif "O1" in enabled:
        opt_src = _git_show_forum("origin/sr-27/v2-130m-o1-swa-sph05:sr-27/v2_130m_o1_swa_sph05_s0/optim_zero1.py")
        with open(os.path.join(dst_dir, "optim_zero1.py"), "w", encoding="utf-8") as f:
            f.write(opt_src)
    elif "O1b" in enabled:
        opt_src = _git_show_forum("origin/sr-20/v2-130m-o1b-pema-sph075:sr-20/v2-130m-o1b-pema-sph075/optim_zero1.py")
        with open(os.path.join(dst_dir, "optim_zero1.py"), "w", encoding="utf-8") as f:
            f.write(opt_src)

    if "norm_sphere" in enabled:
        opt_p = os.path.join(dst_dir, "optim_zero1.py")
        osrc = open(opt_p, "r", encoding="utf-8").read()
        osrc = _must_replace(
            osrc,
            "        self.emb = model.embed.weight\n"
            "        self.emb_pn_init = max(1e-10, float(self.emb.detach().double().norm().item()))\n",
            "        self.emb = model.embed.weight\n"
            "        self.emb_pn_init = max(1e-10, float(self.emb.detach().double().norm().item()))\n"
            "        self.final_norm = getattr(model, \"norm\", None)\n"
            "        self.norm_pn_init = (\n"
            "            max(1e-10, float(self.final_norm.detach().double().norm().item()))\n"
            "            if self.final_norm is not None\n"
            "            else 0.0\n"
            "        )\n",
            "norm_sphere:init",
        )
        osrc = _must_replace(
            osrc,
            "        self.h_mu_sh.zero_()\n        self.h_nu_sh.zero_()\n",
            "        if self.final_norm is not None:\n"
            "            self.norm_pn_init = max(1e-10, float(self.final_norm.detach().double().norm().item()))\n"
            "        self.h_mu_sh.zero_()\n        self.h_nu_sh.zero_()\n",
            "norm_sphere:reset",
        )
        osrc = _must_replace(
            osrc,
            "        for p, acc in zip(self.adam_params, adam_src):\n"
            "            p.copy_(acc.to(p.dtype))\n",
            "        for p, acc in zip(self.adam_params, adam_src):\n"
            "            p.copy_(acc.to(p.dtype))\n"
            "        if spherical_ref is not None and self.final_norm is not None:\n"
            "            gn = self.final_norm\n"
            "            gn.mul_((self.norm_pn_init / gn.float().norm().clamp(min=1e-12)).to(gn.dtype))\n",
            "norm_sphere:gather",
        )
        osrc = _must_replace(
            osrc,
            "        self.adam.step()\n",
            "        self.adam.step()\n"
            "        if adam_lr > 0.0 and self.final_norm is not None:\n"
            "            gn = self.final_norm\n"
            "            gn.mul_((self.norm_pn_init / gn.float().norm().clamp(min=1e-12)).to(gn.dtype))\n",
            "norm_sphere:step",
        )
        osrc = _must_replace(
            osrc,
            "            \"emb_pn_init\": float(self.emb_pn_init),\n",
            "            \"emb_pn_init\": float(self.emb_pn_init),\n"
            "            \"norm_pn_init\": float(self.norm_pn_init),\n",
            "norm_sphere:sd_save",
        )
        osrc = _must_replace(
            osrc,
            "        self.emb_pn_init = float(rank_sd[\"emb_pn_init\"])\n",
            "        self.emb_pn_init = float(rank_sd[\"emb_pn_init\"])\n"
            "        self.norm_pn_init = float(rank_sd.get(\"norm_pn_init\", self.norm_pn_init))\n",
            "norm_sphere:sd_load",
        )
        if "            elif pid in adam_map:\n                t_out = adam_map[pid]\n" in osrc:
            osrc = _must_replace(
                osrc,
                "            elif pid in adam_map:\n                t_out = adam_map[pid]\n",
                "            elif pid in adam_map:\n"
                "                t_out = adam_map[pid]\n"
                "                if self.final_norm is not None and pid == id(self.final_norm):\n"
                "                    t_out = t_out.clone()\n"
                "                    t_out.mul_(self.norm_pn_init / float(t_out.float().norm().clamp(min=1e-12).item()))\n",
                "norm_sphere:export_g6",
            )
        else:
            osrc = _must_replace(
                osrc,
                "            elif pid in adam_map:\n                out_sd[name] = adam_map[pid]\n",
                "            elif pid in adam_map:\n"
                "                t_out = adam_map[pid]\n"
                "                if self.final_norm is not None and pid == id(self.final_norm):\n"
                "                    t_out = t_out.clone()\n"
                "                    t_out.mul_(self.norm_pn_init / float(t_out.float().norm().clamp(min=1e-12).item()))\n"
                "                out_sd[name] = t_out\n",
                "norm_sphere:export_v1",
            )
        with open(opt_p, "w", encoding="utf-8") as f:
            f.write(osrc)

    # G2 (#50f2bd4, accepted §3B -5.3 ms/step): official merge-ready Phase 1 + Phase 0 files
    if "G2" in enabled:
        for fn in ("model.py", "inkling_static_sconv.py"):
            g2_src = _git_show_forum(f"origin/sr-71/ml130-g2-merge:sr-71/ml130-g2-merge/{fn}")
            if fn == "inkling_static_sconv.py" and "M.static_sconv_res =" not in g2_src:
                g2_src = _must_replace(
                    g2_src,
                    "def patch(M):\n    \"\"\"Replace `M.static_sconv` before `M.compile_blocks()`.\"\"\"\n    M.static_sconv = static_sconv\n    return M",
                    "def patch(M):\n    \"\"\"Replace `M.static_sconv` and `M.static_sconv_res` before `M.compile_blocks()`.\"\"\"\n    M.static_sconv = static_sconv\n    M.static_sconv_res = static_sconv_res\n    return M",
                    "G2:patch_static_sconv_res",
                )
            elif fn == "model.py" and "w_base.is_inference()" not in g2_src:
                g2_src = _must_replace(
                    g2_src,
                    "        hsr_ver = -1 if (hsr is None or hsr.numel() == 0) else int(hsr._version)\n"
                    "        key = (int(w_base.data_ptr()), int(w_base._version), hsr_ver, dtype, w_base.device)\n",
                    "        hsr_ver = -1 if (hsr is None or hsr.numel() == 0) else (0 if hsr.is_inference() else int(hsr._version))\n"
                    "        wb_ver = 0 if w_base.is_inference() else int(w_base._version)\n"
                    "        key = (int(w_base.data_ptr()), wb_ver, hsr_ver, dtype, w_base.device)\n",
                    "G2:inference_mode_version_guard",
                )
            with open(os.path.join(dst_dir, fn), "w", encoding="utf-8") as f:
                f.write(g2_src)

    # G7 (#5d144c0, zero-sync step orchestration + SM90 doc_meta/micro_prep + compiled SmearGate/TF-MTP)
    if "G7" in enabled:
        isf_src = _git_show_forum("origin/sr-68/v2-130m-merge-kit:sr-68/v2-130m-merge-kit/opt_kernels/inkling_step_fused.py")
        with open(os.path.join(dst_dir, "inkling_step_fused.py"), "w", encoding="utf-8") as f:
            f.write(isf_src)
        mp_path = os.path.join(dst_dir, "model.py")
        msrc = open(mp_path, "r", encoding="utf-8").read()
        msrc = _must_replace(
            msrc,
            "except ImportError:\n    inkling_static_sconv = None\n",
            "except ImportError:\n    inkling_static_sconv = None\n\n"
            "try:\n    import inkling_step_fused as _ISF\nexcept ImportError:\n    _ISF = None\n",
            "G7:model_import",
        )
        msrc = _must_replace(
            msrc,
            "def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):\n"
            "    \"\"\"Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync.\"\"\"\n",
            "def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):\n"
            "    \"\"\"Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync.\"\"\"\n"
            "    if _ISF is not None and _ISF._use_triton(cu_seqlens) and 0 < int(n_tokens) and int(cu_seqlens.numel()) - 1 < (1 << 20):\n"
            "        return _ISF.build_doc_meta_triton(cu_seqlens, n_tokens, n_floor, alpha)\n",
            "G7:model_doc_meta",
        )
        msrc = _must_replace(
            msrc,
            "        hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(act_dt)\n"
            "        if self.smear_proj is not None:\n"
            "            g_sm = 0.20 * torch.sigmoid(\n"
            "                F.linear(hidden_states, self.smear_proj.unsqueeze(0).to(act_dt)).float() + self.smear_bias.float()\n"
            "            )\n"
            "            if hidden_states.shape[0] > 1:\n"
            "                prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))\n"
            "            else:\n"
            "                prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)\n"
            "            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)\n",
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
            "                hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)\n",
            "G7:model_smear",
        )
        with open(mp_path, "w", encoding="utf-8") as f:
            f.write(msrc)

    # Patch data_prep.py for snake_qfix, D8, D4_wincopyfix, D5
    dp_path = os.path.join(dst_dir, "data_prep.py")
    dpsrc = open(dp_path, "r", encoding="utf-8").read()

    if "snake_qfix" in enabled:
        iso_const = (
            "# Bounded snake_case (<=32 chars) + RFC-8259 quote-escape-safe pre-tokenizer regex (sr-35 #e0bfbc8)\n"
            "ISO_SNAKE_QFIX_PAT = (\n"
            "    r'[\\r\\n]+ *\\p{N}{1,6}\\t|'\n"
            "    r'(?:\\\\\\\\[nrt])+[\\t ]*|(?:\\\\[nrt])+[\\t ]*|'\n"
            "    r' ?(?:\\\\\\\\[\"\\'\\\\])+[^\\s\\\\\\p{L}\\p{N}\"_]*| ?(?:\\\\[\"\\'\\\\])+[^\\s\\\\\\p{L}\\p{N}\"_]*|\\\\u[0-9a-fA-F]{4}|'\n"
            "    r'(?:\\'s|\\'t|\\'re|\\'ve|\\'m|\\'ll|\\'d)|'\n"
            "    r'[^\\r\\n\\t\"\\p{L}\\p{N}\\\\_]?_{0,4}[\\p{L}][\\p{L}\\p{N}_]{0,31}|\\p{N}{1,3}|'\n"
            "    r' ?[^\\s\\\\\\p{L}\\p{N}_]+|_+|\\\\+|[\\r\\n]+[\\t ]*|\\t+| +|\\s+'\n"
            ")\n\n\n"
            "def fit_copy_tokenizer("
        )
        dpsrc = _must_replace(dpsrc, "def fit_copy_tokenizer(", iso_const, "snake_qfix:const")
        if "    pat_str: str | None = None,\n" in dpsrc:
            dpsrc = _must_replace(
                dpsrc,
                "    if pat_str is None:\n        pat_str = M.ISO_HOMO_COPY_BPE_PAT\n",
                "    if pat_str is None:\n        pat_str = ISO_SNAKE_QFIX_PAT\n",
                "snake_qfix:g3_default",
            )
        else:
            dpsrc = _must_replace(
                dpsrc,
                "    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,\n",
                "    pat_str: str = ISO_SNAKE_QFIX_PAT,\n",
                "snake_qfix:v1_default",
            )

    if "D2a_mix" in enabled and "w_res0" in enabled:
        # D2a_mix already computes `train_res1_npy` on primary `sk == 0` (`tier == 3`) and filters all `sk >= 1`
        # at FRAC <= 0.1 to `resolved == 1`. Offset primary `resolved <= 0` shards in-place by +9 before mmap open.
        dpsrc = _must_replace(
            dpsrc,
            "    shard_stats = sorted([x for x in all_stats if int(x[\"tid\"]) >= 0], key=lambda x: int(x[\"tid\"]))\n"
            "    target_tokens = int(sum(int(x[\"base_tokens\"]) for x in shard_stats))\n",
            "    shard_stats = sorted([x for x in all_stats if int(x[\"tid\"]) >= 0], key=lambda x: int(x[\"tid\"]))\n"
            "    target_tokens = int(sum(int(x[\"base_tokens\"]) for x in shard_stats))\n"
            "    if rank == 0 and (not is_cpu_only) and has_prim_res_scan and os.path.isfile(train_res1_npy):\n"
            "        _pr1 = np.load(train_res1_npy)\n"
            "        for _st in shard_stats:\n"
            "            if int(_st[\"sk\"]) != 0:\n"
            "                continue\n"
            "            _tid = int(_st[\"tid\"])\n"
            "            _m = np.load(os.path.join(tmp_dir, f\"shard_{_tid:03d}.meta.npy\"))\n"
            "            if len(_m) == 0:\n"
            "                continue\n"
            "            _nt = int(_m[-1, 2])\n"
            "            _u8 = np.memmap(os.path.join(tmp_dir, f\"shard_{_tid:03d}.u8\"), dtype=np.uint8, mode=\"r+\", shape=(_nt,))\n"
            "            for _r in _m:\n"
            "                _li, _si, _ei = int(_r[0]), int(_r[1]), int(_r[2])\n"
            "                if _ei > _si and _li < len(_pr1) and int(_pr1[_li]) == 0:\n"
            "                    _u8[_si:_ei] = _u8[_si:_ei] + np.uint8(9)\n"
            "            _u8.flush()\n"
            "            del _u8\n"
            "    if use_ddp:\n"
            "        dist.barrier()\n",
            "D2a_mix+w_res0:prim_offset",
        )

    if "D8" in enabled:
        dpsrc = _must_replace(
            dpsrc,
            "    for idx in cand_idxs[:128]:\n",
            "    for idx in cand_idxs[:256]:\n",
            "D8:cand256",
        )
        dpsrc = _must_replace(
            dpsrc,
            "            for raw_ln in _sample_gz_lines(gz_p, max_lines=16):\n",
            "            for raw_ln in _sample_gz_lines(gz_p, max_lines=32):\n",
            "D8:lines32",
        )
        dpsrc = _must_replace(
            dpsrc,
            "                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):\n"
            "                    sys_counts[body] += 1\n"
            "                    if len(sys_sample_texts) < 6:\n"
            '                        sys_sample_texts.append(hdr_s + body + eot_s + "\\nhello")\n'
            "    bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]\n\n"
            "    chunks: list[str] = []\n"
            "    for s in texts:\n"
            "        sc = s\n"
            "        for bd in bodies:\n"
            "            if bd in sc:\n"
            '                sc = sc.replace(bd, "\\n")\n',
            "                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):\n"
            "                    sys_counts[body] += 1\n"
            "                    if len(sys_sample_texts) < 8:\n"
            '                        sys_sample_texts.append(hdr_s + body + eot_s + "\\nhello")\n'
            "    bodies = [body for body, n in sys_counts.most_common(16) if n >= 4]\n"
            "    for bd in bodies:\n"
            '        sys_sample_texts.append(M.SYSTEM_HEADER + bd + "<|eot_id|>\\nhello")\n\n'
            "    chunks: list[str] = []\n"
            "    for s in texts:\n"
            "        sc = s\n",
            "D8:sysmacro",
        )
        if "discover_schema_matched_extra_gz(train_dir, tok_json=tok_json)" in dpsrc:
            dpsrc = _must_replace(
                dpsrc,
                "extra_gz_p = [] if is_cpu_only else discover_schema_matched_extra_gz(train_dir, tok_json=tok_json)",
                "extra_gz_p = [] if is_cpu_only else [str(s['gz_path']) for s in discover_all_sources(train_dir, include_extra=True) if s['kind'] == 'gz']",
                "D8:all_sources_d2b",
            )
        else:
            dpsrc = _must_replace(
                dpsrc,
                "extra_gz_p = [] if is_cpu_only else discover_schema_matched_extra_gz(train_dir)",
                "extra_gz_p = [] if is_cpu_only else [str(s['gz_path']) for s in discover_all_sources(train_dir, include_extra=True) if s['kind'] == 'gz']",
                "D8:all_sources",
            )

    if "smem_49k" in enabled:
        dpsrc = _must_replace(
            dpsrc,
            "    target_vocab: int = 32768,\n",
            "    target_vocab: int = 49152,\n",
            "smem_49k:sig",
        )
        dpsrc = _must_replace(
            dpsrc,
            "        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)\n",
            "        vocab_size = min(int(target_vocab), ((nxt + 2047) // 2048) * 2048)\n",
            "smem_49k:align2048",
        )
        if "target_vocab=32768," not in dpsrc:
            raise RuntimeError("[smem_49k:call] target_vocab=32768, not found")
        dpsrc = dpsrc.replace("target_vocab=32768,", "target_vocab=49152,")

    if "homoconj_bpe" in enabled:
        hc_helpers = (
            '_RE_GUTTER_LINE_STR = re.compile(r"([\\r\\n]+) *[0-9]{1,6}\\t")\n'
            '_RE_TC_SPAN_STR = re.compile(r"<tool_call>.*?</tool_call>", re.S)\n\n\n'
            "def _rfc8259_escape_str(s: str) -> str:\n"
            "    return (\n"
            '        s.replace("\\\\", "\\\\\\\\")\n'
            '        .replace(\'"\', \'\\\\"\')\n'
            '        .replace("\\n", "\\\\n")\n'
            '        .replace("\\r", "\\\\r")\n'
            '        .replace("\\t", "\\\\t")\n'
            "    )\n\n\n"
            "def fit_copy_tokenizer("
        )
        dpsrc = _must_replace(dpsrc, "def fit_copy_tokenizer(", hc_helpers, "homoconj_bpe:helpers")
        dpsrc = _must_replace(
            dpsrc,
            "    tc_frac: float = 0.10,\n",
            "    tc_frac: float = 0.60,\n    conj_frac: float = 0.30,\n    rr_tc: bool = True,\n",
            "homoconj_bpe:sig",
        )
        dpsrc = _must_replace(
            dpsrc,
            "    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))\n",
            "    tc_cap = 1.50 if rr_tc else 0.30\n"
            "    tc_budget = int(raw_budget * max(0.0, min(tc_cap, float(tc_frac))))\n"
            "    conj_budget = int(raw_budget * max(0.0, min(1.00, float(conj_frac))))\n",
            "homoconj_bpe:budget",
        )
        dpsrc = _must_replace(
            dpsrc,
            "    tc_bytes = 0\n"
            "    if tc_budget > 0:\n"
            "        for s in texts:\n"
            "            pos_tc = 0\n"
            "            while tc_bytes < tc_budget:\n"
            '                p0 = s.find("<tool_call>", pos_tc)\n'
            "                if p0 < 0:\n"
            "                    break\n"
            '                p1 = s.find("</tool_call>", p0 + 11)\n'
            "                if p1 < 0:\n"
            "                    break\n"
            "                span = s[p0 : p1 + 12]\n"
            "                tc_spans.append(span)\n"
            "                tc_bytes += len(span)\n"
            "                pos_tc = p1 + 12\n"
            "            if tc_bytes >= tc_budget:\n"
            "                break\n",
            "    tc_bytes = 0\n"
            "    if tc_budget > 0:\n"
            "        if rr_tc:\n"
            "            per_doc_tc: list[list[str]] = []\n"
            "            for s in texts:\n"
            "                doc_sp: list[str] = []\n"
            "                pos_tc = 0\n"
            "                while True:\n"
            '                    p0 = s.find("<tool_call>", pos_tc)\n'
            "                    if p0 < 0:\n"
            "                        break\n"
            '                    p1 = s.find("</tool_call>", p0 + 11)\n'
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
            '                    p0 = s.find("<tool_call>", pos_tc)\n'
            "                    if p0 < 0:\n"
            "                        break\n"
            '                    p1 = s.find("</tool_call>", p0 + 11)\n'
            "                    if p1 < 0:\n"
            "                        break\n"
            "                    span = s[p0 : p1 + 12]\n"
            "                    tc_spans.append(span)\n"
            "                    tc_bytes += len(span)\n"
            "                    pos_tc = p1 + 12\n"
            "                if tc_bytes >= tc_budget:\n"
            "                    break\n",
            "homoconj_bpe:rr_tc",
        )
        dpsrc = _must_replace(
            dpsrc,
            "    chunks: list[str] = []\n",
            "    chunks: list[str] = []\n    per_doc_conj: list[list[str]] = []\n",
            "homoconj_bpe:per_doc_conj_init",
        )
        dpsrc = _must_replace(
            dpsrc,
            "        for j in range(0, len(sc), 4096):\n"
            "            chunks.append(sc[j : j + 4096])\n"
            "    for span in tc_spans:\n"
            "        chunks.append(span)\n",
            "        for j in range(0, len(sc), 4096):\n"
            "            chunks.append(sc[j : j + 4096])\n"
            "        if conj_budget > 0:\n"
            '            ctx_only = _RE_TC_SPAN_STR.sub("\\n", sc) if "<tool_call>" in sc else sc\n'
            '            ungut = _RE_GUTTER_LINE_STR.sub(r"\\1", ctx_only)\n'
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
            "            k_cj += 1\n",
            "homoconj_bpe:conj_chunks",
        )
        dpsrc = dpsrc.replace(
            "tc_frac=0.10,\n",
            "tc_frac=0.60,\n            conj_frac=0.30,\n            rr_tc=True,\n",
        )

    # Collision-free category slots above base categories (18 when w_res0 active, else 9)
    if "gutter_indent" in enabled:
        gut_helper = (
            '_RE_GUTTER_BYTES_LOCAL = re.compile(rb"^(?:[\\r\\n]+ *)?[0-9]{1,6}\\t$")\n'
            '_RE_NL_GUTTER_BYTES = re.compile(rb"^[\\r\\n]+ *[0-9]{1,6}\\t$")\n\n\n'
            "def _rfc8259_escape_bytes_local(b: bytes) -> bytes:\n"
            "    out = bytearray()\n"
            "    for ch in b:\n"
            "        if ch == 92:\n"
            '            out.extend(b"\\\\\\\\")\n'
            "        elif ch == 34:\n"
            '            out.extend(b\'\\\\"\')\n'
            "        elif ch == 10:\n"
            '            out.extend(b"\\\\n")\n'
            "        elif ch == 13:\n"
            '            out.extend(b"\\\\r")\n'
            "        elif ch == 9:\n"
            '            out.extend(b"\\\\t")\n'
            "        elif ch == 8:\n"
            '            out.extend(b"\\\\b")\n'
            "        elif ch == 12:\n"
            '            out.extend(b"\\\\f")\n'
            "        elif ch < 32:\n"
            '            out.extend(f"\\\\u{ch:04x}".encode("ascii"))\n'
            "        else:\n"
            "            out.append(ch)\n"
            "    return bytes(out)\n\n\n"
            "def build_gutter_indent_tables(tok, vocab_size: int, base_canon_lut: np.ndarray | None = None):\n"
            "    if base_canon_lut is None:\n"
            "        import model as _M\n"
            "        phi_arr, _, canon_lut, _ = _M.build_transducer_conjugate_tables(tok, vocab_size)\n"
            "        phi_fix = phi_arr.copy()\n"
            "    else:\n"
            "        canon_lut = base_canon_lut\n"
            "        phi_fix = np.full(vocab_size, -1, dtype=np.int64)\n"
            "    canon_fix = canon_lut.copy()\n"
            "    is_nl_gutter = np.zeros(vocab_size, dtype=bool)\n"
            "    is_ws_indent = np.zeros(vocab_size, dtype=bool)\n"
            "    ws_escnl_first = np.full(vocab_size, -1, dtype=np.int64)\n"
            "    ws_canon_first = np.full(vocab_size, -1, dtype=np.int64)\n"
            "    ws_canon_last = np.full(vocab_size, -1, dtype=np.int64)\n"
            "    if not hasattr(tok, \"mergeable_ranks\") or not hasattr(tok, \"special_tokens\"):\n"
            "        return phi_fix, canon_fix, is_nl_gutter, is_ws_indent, ws_escnl_first, ws_canon_first, ws_canon_last\n"
            "    specials_set = set(tok.special_tokens.values())\n"
            "    mr = tok.mergeable_ranks\n"
            "    for b_seq, tid in mr.items():\n"
            "        tid_i = int(tid)\n"
            "        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:\n"
            "            continue\n"
            "        if _RE_GUTTER_BYTES_LOCAL.match(b_seq) is not None:\n"
            "            if _RE_NL_GUTTER_BYTES.match(b_seq) is not None:\n"
            "                is_nl_gutter[tid_i] = True\n"
            "            else:\n"
            "                canon_fix[tid_i] = tid_i\n"
            "                b_esc = _rfc8259_escape_bytes_local(b_seq)\n"
            "                dst = mr.get(b_esc, -1)\n"
            "                phi_fix[tid_i] = (\n"
            "                    int(dst) if (0 <= dst < vocab_size and dst != tid_i and dst not in specials_set) else -1\n"
            "                )\n"
            "        if all(ch in (32, 9) for ch in b_seq):\n"
            "            is_ws_indent[tid_i] = True\n"
            "            esc_str = _rfc8259_escape_bytes_local(b\"\\n\" + b_seq).decode(\"ascii\")\n"
            "            esc_ids = tok._enc.encode_ordinary(esc_str)\n"
            "            if esc_ids:\n"
            "                e0 = int(esc_ids[0])\n"
            "                el = int(esc_ids[-1])\n"
            "                if 0 <= e0 < vocab_size and e0 not in specials_set:\n"
            "                    ws_escnl_first[tid_i] = e0\n"
            "                    ws_canon_first[tid_i] = int(canon_fix[e0])\n"
            "                if 0 <= el < vocab_size and el not in specials_set:\n"
            "                    ws_canon_last[tid_i] = int(canon_fix[el])\n"
            "    return phi_fix, canon_fix, is_nl_gutter, is_ws_indent, ws_escnl_first, ws_canon_first, ws_canon_last\n\n\n"
        )
        dpsrc = _must_replace(dpsrc, "class ToolArgsTokenTagger:", gut_helper + "class ToolArgsTokenTagger:", "gutter_indent:tables_fn")
        if "def tag_full_session(" in dpsrc:
            dpsrc = _must_replace(
                dpsrc,
                "        if canon_lut is None:\n"
                "            import model as M\n"
                "            phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)\n"
                "            self.phi_arr = phi_train\n"
                "            self.bij_lut = bij_lut\n"
                "            self.canon_lut = canon_lut\n"
                "            self.conj_stats = conj_stats\n"
                "        else:\n"
                "            self.phi_arr = None\n"
                "            self.bij_lut = None\n"
                "            self.canon_lut = canon_lut\n"
                "            self.conj_stats = {}\n",
                "        if canon_lut is None:\n"
                "            import model as M\n"
                "            _, bij_lut, base_canon, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)\n"
                "            (\n"
                "                phi_fix,\n"
                "                canon_fix,\n"
                "                self.is_nl_gutter,\n"
                "                self.is_ws_indent,\n"
                "                self.ws_escnl_first,\n"
                "                self.ws_canon_first,\n"
                "                self.ws_canon_last,\n"
                "            ) = build_gutter_indent_tables(tok, tok.vocab_size, base_canon_lut=base_canon)\n"
                "            self.phi_arr = phi_fix\n"
                "            self.bij_lut = bij_lut\n"
                "            self.canon_lut = canon_fix\n"
                "            self.conj_stats = conj_stats\n"
                "        else:\n"
                "            (\n"
                "                phi_fix,\n"
                "                canon_fix,\n"
                "                self.is_nl_gutter,\n"
                "                self.is_ws_indent,\n"
                "                self.ws_escnl_first,\n"
                "                self.ws_canon_first,\n"
                "                self.ws_canon_last,\n"
                "            ) = build_gutter_indent_tables(tok, tok.vocab_size, base_canon_lut=canon_lut)\n"
                "            self.phi_arr = phi_fix\n"
                "            self.bij_lut = None\n"
                "            self.canon_lut = canon_fix\n"
                "            self.conj_stats = {}\n",
                "gutter_indent:g3_tagger_init",
            )
            old_g3_copy = (
                "        if len(arg_pos) > 0 and n_ids >= 2:\n"
                "            canon_ids = self.canon_u32[ids]\n"
                "            i_arg = arg_pos - 1\n"
                "            c0_arg = canon_ids[i_arg]\n"
                "            c1_arg = canon_ids[arg_pos]\n"
                "            arg_keys = (c0_arg << np.uint32(16)) | c1_arg\n"
                "            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)\n"
                "            U = len(uniq_keys)\n\n"
                "            last_i_arg = np.full(U, -1, dtype=np.int64)\n"
                "            np.maximum.at(last_i_arg, inv_arg, i_arg)\n\n"
                "            has_c0 = self._has_c0\n"
                "            has_c1 = self._has_c1\n"
                "            u_c0 = uniq_keys >> np.uint32(16)\n"
                "            u_c1 = uniq_keys & np.uint32(0xFFFF)\n"
                "            has_c0[u_c0] = True\n"
                "            has_c1[u_c1] = True\n"
                "            cand_q = np.flatnonzero(has_c0[canon_ids[:-1]] & has_c1[canon_ids[1:]])\n"
                "            has_c0[u_c0] = False\n"
                "            has_c1[u_c1] = False\n\n"
                "            if len(cand_q) > 0:\n"
                "                cand_bg = (canon_ids[cand_q] << np.uint32(16)) | canon_ids[cand_q + 1]\n"
                "                idx_sub = np.searchsorted(uniq_keys, cand_bg)\n"
                "                hit_sub = (idx_sub < U) & (uniq_keys[np.minimum(idx_sub, U - 1)] == cand_bg)\n"
                "                q_c = cand_q[hit_sub]\n"
                "                u_c = idx_sub[hit_sub]\n"
                "            else:\n"
                "                q_c = cand_q\n"
                "                u_c = cand_q\n"
            )
            new_g3_copy = (
                "        if len(arg_pos) > 0 and n_ids >= 2:\n"
                "            ids64 = np.asarray(ids, dtype=np.int64)\n"
                "            canon_ids = self.canon_lut[ids64]\n"
                "            g_pos = np.flatnonzero(self.is_nl_gutter[ids64[:-1]])\n"
                "            if len(g_pos) > 0:\n"
                "                nxt = ids64[g_pos + 1]\n"
                "                c0_all = self.ws_canon_first[nxt]\n"
                "                cl_all = self.ws_canon_last[nxt]\n"
                "                ok = (c0_all >= 0) & (cl_all >= 0)\n"
                "                if np.any(ok):\n"
                "                    gk = g_pos[ok]\n"
                "                    c0 = c0_all[ok]\n"
                "                    cl = cl_all[ok]\n"
                "                    canon_left = canon_ids.copy()\n"
                "                    canon_right = canon_ids.copy()\n"
                "                    canon_left[gk] = c0\n"
                "                    canon_right[gk] = c0\n"
                "                    canon_left[gk + 1] = cl\n"
                "                    canon_right[gk + 1] = cl\n"
                "                    bg_canon = (canon_right[:-1] << 16) | canon_left[1:]\n"
                "                    same = c0 == cl\n"
                "                    if np.any(same):\n"
                "                        gk_s = gk[same]\n"
                "                        pos_s = gk_s >= 1\n"
                "                        bg_canon[gk_s[pos_s]] = bg_canon[gk_s[pos_s] - 1]\n"
                "                        bg_canon[gk_s[~pos_s]] = -2\n"
                "                else:\n"
                "                    bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]\n"
                "            else:\n"
                "                bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]\n"
                "            i_arg = arg_pos - 1\n"
                "            arg_keys = bg_canon[i_arg]\n"
                "            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)\n"
                "            U = len(uniq_keys)\n\n"
                "            last_i_arg = np.full(U, -1, dtype=np.int64)\n"
                "            np.maximum.at(last_i_arg, inv_arg, i_arg)\n\n"
                "            idx_c = np.searchsorted(uniq_keys, bg_canon)\n"
                "            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)\n"
                "            q_c = np.flatnonzero(hit_c)\n"
                "            u_c = idx_c[q_c]\n"
            )
            dpsrc = _must_replace(dpsrc, old_g3_copy, new_g3_copy, "gutter_indent:g3_bg_canon")
        else:
            dpsrc = _must_replace(
                dpsrc,
                "        phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)\n"
                "        self.phi_arr = phi_train\n"
                "        self.bij_lut = bij_lut\n"
                "        self.canon_lut = canon_lut\n",
                "        _, bij_lut, base_canon, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)\n"
                "        (\n"
                "            phi_fix,\n"
                "            canon_fix,\n"
                "            self.is_nl_gutter,\n"
                "            self.is_ws_indent,\n"
                "            self.ws_escnl_first,\n"
                "            self.ws_canon_first,\n"
                "            self.ws_canon_last,\n"
                "        ) = build_gutter_indent_tables(tok, tok.vocab_size, base_canon_lut=base_canon)\n"
                "        self.phi_arr = phi_fix\n"
                "        self.bij_lut = bij_lut\n"
                "        self.canon_lut = canon_fix\n",
                "gutter_indent:tagger_init",
            )
            dpsrc = _must_replace(
                dpsrc,
                "            canon_ids = self.canon_lut[ids64]\n"
                "            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]\n",
                "            canon_ids = self.canon_lut[ids64]\n"
                "            g_pos = np.flatnonzero(self.is_nl_gutter[ids64[:-1]])\n"
                "            if len(g_pos) > 0:\n"
                "                nxt = ids64[g_pos + 1]\n"
                "                c0_all = self.ws_canon_first[nxt]\n"
                "                cl_all = self.ws_canon_last[nxt]\n"
                "                ok = (c0_all >= 0) & (cl_all >= 0)\n"
                "                if np.any(ok):\n"
                "                    gk = g_pos[ok]\n"
                "                    c0 = c0_all[ok]\n"
                "                    cl = cl_all[ok]\n"
                "                    canon_left = canon_ids.copy()\n"
                "                    canon_right = canon_ids.copy()\n"
                "                    canon_left[gk] = c0\n"
                "                    canon_right[gk] = c0\n"
                "                    canon_left[gk + 1] = cl\n"
                "                    canon_right[gk + 1] = cl\n"
                "                    bg_canon = (canon_right[:-1] << 16) | canon_left[1:]\n"
                "                    same = c0 == cl\n"
                "                    if np.any(same):\n"
                "                        gk_s = gk[same]\n"
                "                        pos_s = gk_s >= 1\n"
                "                        bg_canon[gk_s[pos_s]] = bg_canon[gk_s[pos_s] - 1]\n"
                "                        bg_canon[gk_s[~pos_s]] = -2\n"
                "                else:\n"
                "                    bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]\n"
                "            else:\n"
                "                bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]\n",
                "gutter_indent:bg_canon",
            )

    canon_expr = (
        "build_gutter_indent_tables(ctok, ctok.vocab_size)[1]"
        if "gutter_indent" in enabled
        else "M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)[2]"
    )

    has_w_res0 = "w_res0" in enabled
    has_d9 = "d9_hygiene" in enabled
    if has_w_res0 and has_d9:
        raise ValueError("w_res0 + d9_hygiene not supported (w_res0 falsified at 0.159918)")

    if "pretc_think" in enabled:
        if "def tag_full_session(" in dpsrc:
            dpsrc = _must_replace(
                dpsrc,
                "                if b1 - pos >= 7 and raw_view[pos : pos + 7] == b\"<think>\":\n"
                "                    m_end = th_end_s(raw_view, pos + 7, b1)\n"
                "                    pos = m_end.end() if m_end is not None else b1\n"
                "                if pos > b0:\n"
                "                    think_s.append(b0)\n"
                "                    think_e.append(pos)\n"
                "                if pos < b1:\n"
                "                    m_tc = tc_open_s(raw_view, pos, b1)\n"
                "                    if m_tc is not None:\n"
                "                        tc0 = m_tc.start()\n"
                "                        sc_mask[t_lo:t_hi] = valid_all[t_lo:t_hi] & (last_b_all[t_lo:t_hi] >= pos)\n"
                "                        for m in tool_fi(raw_view, tc0, b1):\n"
                "                            tc_s.append(m.start())\n"
                "                            tc_e.append(m.end())\n",
                "                has_think_tag = (b1 - pos >= 7 and raw_view[pos : pos + 7] == b\"<think>\")\n"
                "                if has_think_tag:\n"
                "                    m_end = th_end_s(raw_view, pos + 7, b1)\n"
                "                    pos = m_end.end() if m_end is not None else b1\n"
                "                think_end = pos\n"
                "                if pos < b1:\n"
                "                    m_tc = tc_open_s(raw_view, pos, b1)\n"
                "                    if m_tc is not None:\n"
                "                        tc0 = m_tc.start()\n"
                "                        sc_mask[t_lo:t_hi] = valid_all[t_lo:t_hi] & (last_b_all[t_lo:t_hi] >= pos)\n"
                "                        first_tc_s = None\n"
                "                        for m in tool_fi(raw_view, tc0, b1):\n"
                "                            if first_tc_s is None:\n"
                "                                first_tc_s = m.start()\n"
                "                            tc_s.append(m.start())\n"
                "                            tc_e.append(m.end())\n"
                "                        if not has_think_tag and first_tc_s is not None and first_tc_s > pos:\n"
                "                            think_end = first_tc_s\n"
                "                if think_end > b0:\n"
                "                    think_s.append(b0)\n"
                "                    think_e.append(think_end)\n"
                "                if pos < b1 and m_tc is not None:\n"
                "                    if True:\n",
                "pretc_think:g3_tag_full",
            )
        else:
            dpsrc = _must_replace(
                dpsrc,
                "                    if b_raw.startswith(b\"<think>\", pos):\n"
                "                        mt = THINK_B.match(b_raw, pos)\n"
                "                        pos = mt.end() if mt else len(b_raw)\n\n"
                "                    body_cat = loc_cat[: len(body_ids)]\n"
                "                    is_think = valid_tok & (last_b < pos)\n"
                "                    body_cat[is_think] = 3\n",
                "                    has_think_tag = b_raw.startswith(b\"<think>\", pos)\n"
                "                    if has_think_tag:\n"
                "                        mt = THINK_B.match(b_raw, pos)\n"
                "                        pos = mt.end() if mt else len(b_raw)\n"
                "                    m_tc0 = None if has_think_tag else TOOL_B.search(b_raw, pos)\n"
                "                    think_end = (\n"
                "                        m_tc0.start()\n"
                "                        if (m_tc0 is not None and m_tc0.start() > pos)\n"
                "                        else pos\n"
                "                    )\n\n"
                "                    body_cat = loc_cat[: len(body_ids)]\n"
                "                    is_think = valid_tok & (last_b < think_end)\n"
                "                    body_cat[is_think] = 3\n",
                "pretc_think:v1_tag_slice",
            )

    if has_d9:
        d9_helper = (
            "def _rolling_8gram_hashes(ids_u64: np.ndarray) -> np.ndarray:\n"
            "    p0 = np.uint64(0x9E3779B97F4A7C15)\n"
            "    p1 = np.uint64(0xBF58476D1CE4E5B9)\n"
            "    p2 = np.uint64(0x94D049BB133111EB)\n"
            "    p3 = np.uint64(0xD6E8FEB86659FD93)\n"
            "    h4 = (\n"
            "        (ids_u64[:-3] * p0)\n"
            "        ^ (ids_u64[1:-2] * p1)\n"
            "        ^ (ids_u64[2:-1] * p2)\n"
            "        ^ (ids_u64[3:] * p3)\n"
            "    )\n"
            "    h4 = h4 ^ (h4 >> np.uint64(31))\n"
            "    return (h4[:-4] * p0) ^ (h4[4:] * p2)\n\n\n"
            "def _find_contiguous_runs(mask: np.ndarray):\n"
            "    if not np.any(mask):\n"
            "        return (), ()\n"
            "    d = np.diff(mask.astype(np.int8), prepend=0, append=0)\n"
            "    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)\n\n\n"
            "def _apply_d9_hygiene_post_c8(\n"
            "    ids_arr: np.ndarray,\n"
            "    cat_slice: np.ndarray,\n"
            "    resp_starts,\n"
            "    resp_ends,\n"
            "    think_starts,\n"
            "    think_ends,\n"
            ") -> None:\n"
            "    for r0, r1 in zip(resp_starts, resp_ends):\n"
            "        r0_i, r1_i = int(r0), int(r1)\n"
            "        if r1_i - r0_i > 3072:\n"
            "            sub = cat_slice[r0_i + 1024 : r1_i - 1024]\n"
            "            sub[sub == 0] = 9\n"
            "    if len(think_starts) > 0:\n"
            "        ids_u64 = None\n"
            "        for r0, r1 in zip(think_starts, think_ends):\n"
            "            r0_i, r1_i = int(r0), int(r1)\n"
            "            if r1_i - r0_i > 2560:\n"
            "                sub_t = cat_slice[r0_i + 2560 : r1_i]\n"
            "                sub_t[sub_t == 3] = 10\n"
            "            r_cap = min(r1_i, r0_i + 2560)\n"
            "            if r_cap - r0_i >= 24:\n"
            "                if ids_u64 is None:\n"
            "                    ids_u64 = np.asarray(ids_arr, dtype=np.uint64)\n"
            "                h8 = _rolling_8gram_hashes(ids_u64[r0_i:r_cap])\n"
            "                n8 = len(h8)\n"
            "                keys8 = (h8 & np.uint64(0xFFFFFFFFFFF00000)) | np.arange(n8, dtype=np.uint64)\n"
            "                keys8.sort(kind=\"quicksort\")\n"
            "                sh8 = keys8 >> np.uint64(20)\n"
            "                sp8 = (keys8 & np.uint64(0xFFFFF)).astype(np.int32)\n"
            "                rep8 = (sh8[1:] == sh8[:-1]) & ((sp8[1:] - sp8[:-1]) <= 512)\n"
            "                if np.any(rep8):\n"
            "                    rep_pos = r0_i + sp8[1:][rep8] + 7\n"
            "                    m_rep = cat_slice[rep_pos] == 3\n"
            "                    if np.any(m_rep):\n"
            "                        cat_slice[rep_pos[m_rep]] = 10\n\n\n"
        )
        dpsrc = _must_replace(dpsrc, "class ToolArgsTokenTagger:", d9_helper + "class ToolArgsTokenTagger:", "d9_hygiene:helpers")
        dpsrc = _must_replace(
            dpsrc,
            "        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)\n",
            "        cat_slice_d9 = full_cat[:n_ids]\n"
            "        resp_starts_d9, resp_ends_d9 = _find_contiguous_runs(cat_slice_d9 == 0)\n"
            "        think_starts_d9, think_ends_d9 = _find_contiguous_runs(cat_slice_d9 == 3) if n_ids >= 24 else ((), ())\n"
            "        arg_pos = np.flatnonzero(cat_slice_d9 == 6)\n",
            "d9_hygiene:pre_c8_runs",
        )
        if "def tag_full_session(" in dpsrc:
            dpsrc = _must_replace(
                dpsrc,
                "        return full_cat\n\n    def tag_session_slice(",
                "        _apply_d9_hygiene_post_c8(ids, cat_slice_d9, resp_starts_d9, resp_ends_d9, think_starts_d9, think_ends_d9)\n"
                "        return full_cat\n\n    def tag_session_slice(",
                "d9_hygiene:g3_post_c8",
            )
        else:
            dpsrc = _must_replace(
                dpsrc,
                "        return full_cat[c_lo:c_hi].copy()\n",
                "        _apply_d9_hygiene_post_c8(\n"
                "            ids_no_eos, cat_slice_d9, resp_starts_d9, resp_ends_d9, think_starts_d9, think_ends_d9\n"
                "        )\n"
                "        return full_cat[c_lo:c_hi].copy()\n",
                "d9_hygiene:v1_post_c8",
            )

    has_d5_any = ("D5" in enabled) or ("D5b" in enabled)
    crop_warm_div = 12 if "D5b" in enabled else 8
    base_cats = 18 if has_w_res0 else (11 if has_d9 else 9)
    next_cat = base_cats
    cat_masked_val = None
    if has_d5_any:
        cat_masked_val = next_cat
        next_cat += 1
    cat_pad_val = None
    if "doc_pack" in enabled:
        cat_pad_val = next_cat
        next_cat += 1
    n_extra_zero_cats = next_cat - base_cats

    if "doc_pack" in enabled:
        # Extract build_packed_plan verbatim from sr-62's branch
        dp_doc_full = _git_show_forum("origin/sr-62/v2-130m-docpack-s0:data_prep.py")
        b0 = dp_doc_full.index("def build_packed_plan(")
        b1 = dp_doc_full.index("class FracInklingStream:")
        packed_plan_fn = dp_doc_full[b0:b1]
        dpsrc = _must_replace(dpsrc, "class FracInklingStream:", packed_plan_fn + "class FracInklingStream:", "doc_pack:plan_fn")

    if "D4_wincopyfix" in enabled or has_d5_any or "doc_pack" in enabled:
        c7_expr = "(seg_cats == 7) | (seg_cats == 16)" if has_w_res0 else "seg_cats == 7"
        retag_helper = ""
        if "D4_wincopyfix" in enabled:
            retag_helper = (
                "def _retag_left_cropped_c7(seg_ids: np.ndarray, seg_cats: np.ndarray, sf: int, canon_lut: np.ndarray) -> None:\n"
                f"    c7_rel = np.flatnonzero({c7_expr})\n"
                "    if len(c7_rel) == 0 or sf < 1:\n"
                "        return\n"
                "    L = len(seg_ids)\n"
                "    c7_pos = c7_rel + sf\n"
                "    valid_m = (c7_pos >= 1) & (c7_pos < L)\n"
                "    if not np.all(valid_m):\n"
                "        c7_rel = c7_rel[valid_m]\n"
                "        c7_pos = c7_pos[valid_m]\n"
                "        if len(c7_rel) == 0:\n"
                "            return\n"
                "    c_ids = np.asarray(canon_lut[seg_ids], dtype=np.int64)\n"
                "    bg = (c_ids[:-1] << 16) | c_ids[1:]\n"
                "    i_arg = c7_pos - 1\n"
                "    arg_keys = bg[i_arg]\n"
                "    u_keys, inv = np.unique(arg_keys, return_inverse=True)\n"
                "    U = len(u_keys)\n"
                "    idx_c = np.searchsorted(u_keys, bg)\n"
                "    hit = (idx_c < U) & (u_keys[np.minimum(idx_c, U - 1)] == bg)\n"
                "    q_c = np.flatnonzero(hit)\n"
                "    first_q = np.full(U, L + 1, dtype=np.int64)\n"
                "    if len(q_c) > 0:\n"
                "        np.minimum.at(first_q, idx_c[q_c], q_c)\n"
                "    seg_cats[c7_rel[first_q[inv] >= i_arg]] -= 1\n\n\n"
            )
            dpsrc = _must_replace(dpsrc, "class FracInklingStream:", retag_helper + "class FracInklingStream:", "win_prefix:helper")

        keep_args_cond = (
            "(c_pre != 6) & (c_pre != 7) & (c_pre != 15) & (c_pre != 16)"
            if has_w_res0
            else "(c_pre != 6) & (c_pre != 7)"
        )
        if "D5" in enabled:
            d5_helper = (
                "def _apply_d5_crop_warm(\n"
                "    seg_ids: np.ndarray,\n"
                "    seg_cats: np.ndarray,\n"
                "    crop_warm: int,\n"
                "    tc_open_id: int | None,\n"
                "    tc_close_id: int | None,\n"
                ") -> None:\n"
                "    warm_hi = min(len(seg_cats), int(crop_warm))\n"
                "    if warm_hi <= 1:\n"
                "        return\n"
                "    c_pre = seg_cats[1:warm_hi]\n"
                f"    c_pre[{keep_args_cond}] = {cat_masked_val}\n"
                "    if tc_open_id is not None and tc_close_id is not None:\n"
                "        sub_t = seg_ids[:warm_hi]\n"
                "        opens = np.flatnonzero(sub_t == tc_open_id)\n"
                "        closes = np.flatnonzero(sub_t == tc_close_id)\n"
                "        first_open = int(opens[0]) if len(opens) > 0 else warm_hi\n"
                "        first_close = int(closes[0]) if len(closes) > 0 else -1\n"
                "        if (first_close >= 0 and first_close < first_open) or len(opens) == 0:\n"
                "            cut = min(warm_hi, (first_close + 1) if first_close >= 0 else warm_hi)\n"
                "            if cut > 1:\n"
                f"                seg_cats[1:cut] = {cat_masked_val}\n\n\n"
            )
            dpsrc = _must_replace(dpsrc, "class FracInklingStream:", d5_helper + "class FracInklingStream:", "d5:helper")
        elif "D5b" in enabled:
            # Exact sr-38 #6465da3 semantics: crop_warm = T // 12 and ao = 0 (all-category cold-start mask)
            d5b_helper = (
                "def _apply_d5_crop_warm(\n"
                "    seg_ids: np.ndarray,\n"
                "    seg_cats: np.ndarray,\n"
                "    crop_warm: int,\n"
                "    tc_open_id: int | None,\n"
                "    tc_close_id: int | None,\n"
                ") -> None:\n"
                "    warm_hi = min(len(seg_cats), int(crop_warm))\n"
                "    if warm_hi <= 1:\n"
                "        return\n"
                f"    seg_cats[1:warm_hi] = {cat_masked_val}\n\n\n"
            )
            dpsrc = _must_replace(dpsrc, "class FracInklingStream:", d5b_helper + "class FracInklingStream:", "d5b:helper")

        if "doc_pack" in enabled:
            c0_idx = dpsrc.index("class FracInklingStream:")
            c1_idx = dpsrc.index("def build_sandbox_frac_store(")
            d4_dp = ""
            if "D4_wincopyfix" in enabled:
                d4_dp = (
                    "            if a > 0 and ln >= 2 and self.canon_lut is not None:\n"
                    "                _retag_left_cropped_c7(\n"
                    "                    out_t[pos : pos + ln], out_c[pos : pos + ln], 1, self.canon_lut\n"
                    "                )\n"
                )
            d5_dp = ""
            if has_d5_any:
                d5_dp = (
                    "            if a > 0 and self.crop_warm > 0:\n"
                    "                _apply_d5_crop_warm(\n"
                    "                    out_t[pos : pos + ln], out_c[pos : pos + ln],\n"
                    "                    self.crop_warm, self.tc_open_id, self.tc_close_id,\n"
                    "                )\n"
                )
            new_cls = (
                "class FracInklingStream:\n"
                '    """Eval-aligned <eos>-isolated CSR packed `InklingStream` over pre-tokenized memmaps."""\n\n'
                "    def __init__(\n"
                "        self,\n"
                "        tok_mmaps: list[np.ndarray],\n"
                "        cat_mmaps: list[np.ndarray],\n"
                "        start: np.ndarray,\n"
                "        length: np.ndarray,\n"
                "        src: np.ndarray,\n"
                "        T: int,\n"
                "        total_universe_sessions: int,\n"
                "        bos_id: int,\n"
                "        eos_id: int,\n"
                "        win_off: np.ndarray,\n"
                "        seg_k: np.ndarray,\n"
                "        seg_a: np.ndarray,\n"
                "        seg_len: np.ndarray,\n"
                "        canon_lut: np.ndarray | None = None,\n"
                "        tc_open_id: int | None = None,\n"
                "        tc_close_id: int | None = None,\n"
                "    ):\n"
                "        self.toks = tok_mmaps\n"
                "        self.cats = cat_mmaps\n"
                "        self.start = start\n"
                "        self.len = length\n"
                "        self.src = src\n"
                "        self.sessions = int(len(self.len))\n"
                "        self.total_universe_sessions = int(total_universe_sessions)\n"
                "        self.tokens = int(np.sum(self.len, dtype=np.int64))\n"
                "        self.T = int(T)\n"
                "        self.bos_id = int(bos_id)\n"
                "        self.eos_id = int(eos_id)\n"
                "        self.win_off = win_off\n"
                "        self.seg_k = seg_k\n"
                "        self.seg_a = seg_a\n"
                "        self.seg_len = seg_len\n"
                "        self.canon_lut = canon_lut\n"
                f"        self.crop_warm = int(T) // {crop_warm_div}\n"
                "        self.tc_open_id = None if tc_open_id is None else int(tc_open_id)\n"
                "        self.tc_close_id = None if tc_close_id is None else int(tc_close_id)\n"
                "        self.n = int(len(self.win_off) - 1)\n"
                "        if self.n <= 0:\n"
                '            raise RuntimeError(f"Stream tokens {self.tokens} < seq_len {self.T}")\n\n'
                "    def window(self, w: int) -> tuple[np.ndarray, np.ndarray]:\n"
                "        p0 = int(self.win_off[w])\n"
                "        p1 = int(self.win_off[w + 1])\n"
                "        out_t = np.empty(self.T, dtype=np.int64)\n"
                "        out_c = np.empty(self.T, dtype=np.uint8)\n"
                "        pos = 0\n"
                "        for p in range(p0, p1):\n"
                "            k = int(self.seg_k[p])\n"
                "            a = int(self.seg_a[p])\n"
                "            ln = int(self.seg_len[p])\n"
                "            s0 = int(self.start[k]) + a\n"
                "            sk = int(self.src[k])\n"
                "            out_t[pos : pos + ln] = self.toks[sk][s0 : s0 + ln]\n"
                "            out_c[pos : pos + ln] = self.cats[sk][s0 : s0 + ln]\n"
                f"{d4_dp}"
                f"{d5_dp}"
                "            pos += ln\n"
                "        if pos < self.T:\n"
                "            if pos > 0 and int(out_t[pos - 1]) != self.eos_id:\n"
                "                out_t[pos] = self.eos_id\n"
                f"                out_c[pos] = {cat_pad_val}\n"
                "                pos += 1\n"
                "            if pos < self.T:\n"
                "                out_t[pos : self.T] = self.bos_id\n"
                f"                out_c[pos : self.T] = {cat_pad_val}\n"
                "        return out_t, out_c\n\n\n"
            )
            dpsrc = dpsrc[:c0_idx] + new_cls + dpsrc[c1_idx:]
            canon_arg = (
                f"        canon_lut={canon_expr},\n"
                if ("D4_wincopyfix" in enabled)
                else ""
            )
            tc_args = (
                '        tc_open_id=ctok.token_to_id("<tool_call>"),\n'
                '        tc_close_id=ctok.token_to_id("</tool_call>"),\n'
                if "D5" in enabled
                else ""
            )
            dpsrc = _must_replace(
                dpsrc,
                "    stream = FracInklingStream(\n"
                "        tok_mmaps=tok_mmaps,\n"
                "        cat_mmaps=cat_mmaps,\n"
                "        start=stream_start,\n"
                "        length=stream_len,\n"
                "        src=stream_src,\n"
                "        T=T,\n"
                "        total_universe_sessions=N_sess,\n"
                "    )",
                "    pack_npz = os.path.join(tmp_dir, \"packed_plan.npz\")\n"
                "    if rank == 0:\n"
                "        win_off, seg_k, seg_a, seg_len, real_kept = build_packed_plan(stream_len, T=T, seed=int(seed))\n"
                "        np.savez(pack_npz, win_off=win_off, seg_k=seg_k, seg_a=seg_a, seg_len=seg_len, real_kept=np.array([real_kept], dtype=np.int64))\n"
                "    if use_ddp:\n"
                "        dist.barrier()\n"
                "    if rank != 0:\n"
                "        with np.load(pack_npz) as z:\n"
                "            win_off = z[\"win_off\"].copy()\n"
                "            seg_k = z[\"seg_k\"].copy()\n"
                "            seg_a = z[\"seg_a\"].copy()\n"
                "            seg_len = z[\"seg_len\"].copy()\n"
                "            real_kept = int(z[\"real_kept\"][0])\n"
                "    stream = FracInklingStream(\n"
                "        tok_mmaps=tok_mmaps,\n"
                "        cat_mmaps=cat_mmaps,\n"
                "        start=stream_start,\n"
                "        length=stream_len,\n"
                "        src=stream_src,\n"
                "        T=T,\n"
                "        total_universe_sessions=N_sess,\n"
                "        bos_id=int(ctok.bos_id),\n"
                "        eos_id=int(ctok.eos_id),\n"
                "        win_off=win_off,\n"
                "        seg_k=seg_k,\n"
                "        seg_a=seg_a,\n"
                "        seg_len=seg_len,\n"
                f"{canon_arg}"
                f"{tc_args}"
                "    )",
                "doc_pack:stream_call",
            )
        else:
            if "        win_order: np.ndarray | None = None,\n" in dpsrc:
                dpsrc = _must_replace(
                    dpsrc,
                    "        T: int,\n"
                    "        total_universe_sessions: int,\n"
                    "        win_order: np.ndarray | None = None,\n"
                    "    ):\n",
                    "        T: int,\n"
                    "        total_universe_sessions: int,\n"
                    "        win_order: np.ndarray | None = None,\n"
                    "        canon_lut: np.ndarray | None = None,\n"
                    "        tc_open_id: int | None = None,\n"
                    "        tc_close_id: int | None = None,\n"
                    "    ):\n"
                    "        self.canon_lut = canon_lut\n"
                    f"        self.crop_warm = int(T) // {crop_warm_div}\n"
                    "        self.tc_open_id = None if tc_open_id is None else int(tc_open_id)\n"
                    "        self.tc_close_id = None if tc_close_id is None else int(tc_close_id)\n",
                    "win_prefix:init_d2b",
                )
            else:
                dpsrc = _must_replace(
                    dpsrc,
                    "        T: int,\n"
                    "        total_universe_sessions: int,\n"
                    "    ):\n",
                    "        T: int,\n"
                    "        total_universe_sessions: int,\n"
                    "        canon_lut: np.ndarray | None = None,\n"
                    "        tc_open_id: int | None = None,\n"
                    "        tc_close_id: int | None = None,\n"
                    "    ):\n"
                    "        self.canon_lut = canon_lut\n"
                    f"        self.crop_warm = int(T) // {crop_warm_div}\n"
                    "        self.tc_open_id = None if tc_open_id is None else int(tc_open_id)\n"
                    "        self.tc_close_id = None if tc_close_id is None else int(tc_close_id)\n",
                    "win_prefix:init",
                )
            old_win = (
                "    def window(self, w: int) -> tuple[np.ndarray, np.ndarray]:\n"
                "        lo, hi = w * self.T, (w + 1) * self.T\n"
                '        k = int(np.searchsorted(self.cum, lo, "right")) - 1\n'
                "        out_t = np.empty(self.T, dtype=np.int64)\n"
                "        out_c = np.empty(self.T, dtype=np.uint8)\n"
                "        pos = lo\n"
                "        while pos < hi:\n"
                "            a = pos - int(self.cum[k])\n"
                "            take = min(int(int(self.len[k]) - a), hi - pos)\n"
                if "int(int(self.len[k])" in dpsrc
                else
                "    def window(self, w: int) -> tuple[np.ndarray, np.ndarray]:\n"
                "        lo, hi = w * self.T, (w + 1) * self.T\n"
                '        k = int(np.searchsorted(self.cum, lo, "right")) - 1\n'
                "        out_t = np.empty(self.T, dtype=np.int64)\n"
                "        out_c = np.empty(self.T, dtype=np.uint8)\n"
                "        pos = lo\n"
                "        while pos < hi:\n"
                "            a = pos - int(self.cum[k])\n"
                "            take = min(int(self.len[k] - a), hi - pos)\n"
                "            s0 = int(self.start[k] + a)\n"
                "            sk = int(self.src[k])\n"
                "            dst0 = pos - lo\n"
                "            out_t[dst0 : dst0 + take] = self.toks[sk][s0 : s0 + take]\n"
                "            out_c[dst0 : dst0 + take] = self.cats[sk][s0 : s0 + take]\n"
                "            pos += take\n"
                "            k += 1\n"
                "        return out_t, out_c\n"
            )
            d4_block = ""
            if "D4_wincopyfix" in enabled:
                d4_block = (
                    "            if a > 0 and take >= 2 and self.canon_lut is not None:\n"
                    "                _retag_left_cropped_c7(\n"
                    "                    out_t[dst0 : dst0 + take], out_c[dst0 : dst0 + take], 1, self.canon_lut\n"
                    "                )\n"
                )
            d5_block = ""
            if has_d5_any:
                d5_block = (
                    "        if first_a > 0 and self.crop_warm > 0:\n"
                    "            _apply_d5_crop_warm(\n"
                    "                out_t[:first_take], out_c[:first_take],\n"
                    "                self.crop_warm, self.tc_open_id, self.tc_close_id,\n"
                    "            )\n"
                )
            new_win = (
                "    def window(self, w: int) -> tuple[np.ndarray, np.ndarray]:\n"
                "        lo, hi = w * self.T, (w + 1) * self.T\n"
                '        k = int(np.searchsorted(self.cum, lo, "right")) - 1\n'
                "        out_t = np.empty(self.T, dtype=np.int64)\n"
                "        out_c = np.empty(self.T, dtype=np.uint8)\n"
                "        pos = lo\n"
                "        first_a = pos - int(self.cum[k])\n"
                "        first_take = min(int(self.len[k] - first_a), hi - pos)\n"
                "        while pos < hi:\n"
                "            a = pos - int(self.cum[k])\n"
                "            take = min(int(self.len[k] - a), hi - pos)\n"
                "            s0 = int(self.start[k] + a)\n"
                "            sk = int(self.src[k])\n"
                "            dst0 = pos - lo\n"
                "            out_t[dst0 : dst0 + take] = self.toks[sk][s0 : s0 + take]\n"
                "            out_c[dst0 : dst0 + take] = self.cats[sk][s0 : s0 + take]\n"
                f"{d4_block}"
                "            pos += take\n"
                "            k += 1\n"
                f"{d5_block}"
                "        return out_t, out_c\n"
            )
            dpsrc = _must_replace(dpsrc, old_win, new_win, "win_prefix:window")
            tc_args = (
                '        tc_open_id=ctok.token_to_id("<tool_call>"),\n'
                '        tc_close_id=ctok.token_to_id("</tool_call>"),\n'
                if "D5" in enabled
                else ""
            )
            if "            win_order=win_order,\n" in dpsrc:
                tc_args_d2b = tc_args.replace("        tc_", "            tc_")
                dpsrc = _must_replace(
                    dpsrc,
                    "            T=T,\n            total_universe_sessions=N_sess,\n            win_order=None,\n        )",
                    "            T=T,\n            total_universe_sessions=N_sess,\n            win_order=None,\n"
                    f"            canon_lut={canon_expr},\n"
                    f"{tc_args_d2b}        )",
                    "win_prefix:stream_call_d2b_fb",
                )
                dpsrc = _must_replace(
                    dpsrc,
                    "            T=T,\n            total_universe_sessions=N_sess,\n            win_order=win_order,\n        )",
                    "            T=T,\n            total_universe_sessions=N_sess,\n            win_order=win_order,\n"
                    f"            canon_lut={canon_expr},\n"
                    f"{tc_args_d2b}        )",
                    "win_prefix:stream_call_d2b_main",
                )
            else:
                dpsrc = _must_replace(
                    dpsrc,
                    "        T=T,\n        total_universe_sessions=N_sess,\n    )",
                    "        T=T,\n        total_universe_sessions=N_sess,\n"
                    f"        canon_lut={canon_expr},\n"
                    f"{tc_args}    )",
                    "win_prefix:stream_call",
                )

    with open(dp_path, "w", encoding="utf-8") as f:
        f.write(dpsrc)

    # Patch train.py for seed, D5 LUTs, O1, O2, K1..K6
    tr_path = os.path.join(dst_dir, "train.py")
    tsrc = open(tr_path, "r", encoding="utf-8").read()

    if seed != 0:
        tsrc = _must_replace(
            tsrc,
            "    args = parse()\n",
            f"    args = parse()\n    args.seed = {int(seed)}\n",
            "seed_override",
        )

    if "D2b" in enabled:
        tsrc = _must_replace(
            tsrc,
            "        self.st = stream\n        self.n = stream.n\n",
            "        self.st = stream\n        self.n = stream.n\n        self.win_order = getattr(stream, \"win_order\", None)\n",
            "D2b:loader_init",
        )
        tsrc = _must_replace(
            tsrc,
            "    def wid(self, i: int) -> int:\n        return (self.a * (i % self.n) + self.b) % self.n\n",
            "    def wid(self, i: int) -> int:\n"
            "        if self.win_order is not None:\n"
            "            return int(self.win_order[i % self.n])\n"
            "        return (self.a * (i % self.n) + self.b) % self.n\n",
            "D2b:loader_wid",
        )

    if "w_res0" in enabled or has_d9 or n_extra_zero_cats > 0:
        pad_f = ", 0.0" * n_extra_zero_cats
        pad_b = ", False" * n_extra_zero_cats
        if "w_res0" in enabled:
            lut_repl = (
                "        w_res0 = 0.16\n"
                f"        w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.11, 0.0, 0.0, 0.20 * w_res0, 0.0, 0.0, 0.0, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.04, 0.28, 0.0, w_reply * w_res0, w_tc_shell * w_res0, 0.0, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, w_res0, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, w_res0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.50 * w_res0, 1.00 * w_res0, 1.00 * w_res0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True, True, False, True, True, False, False, False, False, True{pad_b}], dtype=torch.bool, device=device)\n"
                f"        args_mask_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
            )
        elif has_d9:
            lut_repl = (
                f"        w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_hyg_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.11, 0.20{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True, False, False{pad_b}], dtype=torch.bool, device=device)\n"
            )
        else:
            lut_repl = (
                f"        w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0{pad_f}], dtype=torch.float32, device=device)\n"
                f"        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True{pad_b}], dtype=torch.bool, device=device)\n"
            )
        tsrc = _must_replace(
            tsrc,
            "        w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)\n"
            "        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)\n"
            "        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)\n"
            "        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)\n"
            "        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)\n",
            lut_repl,
            "cat_luts",
        )
        if "w_res0" in enabled:
            tsrc = _must_replace(
                tsrc,
                "                a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf\n",
                "                a_mask_m = args_mask_lut.index_select(0, cat_idx) * vf\n",
                "w_res0:a_mask",
            )
        if has_d9:
            tsrc = _must_replace(
                tsrc,
                "            w_lut_cur = (\n"
                "                af_dead * w_dead_lut\n"
                "                + af_cur * w_ctx_lut\n",
                "            hyg_unmask = min(1.0, max(0.0, (t_frac - 0.75) / 0.10))\n"
                "            w_lut_cur = (\n"
                "                af_dead * w_dead_lut\n"
                "                + (af_dead * hyg_unmask) * w_hyg_lut\n"
                "                + af_cur * w_ctx_lut\n",
                "d9_hygiene:w_lut_cur",
            )
        if "doc_pack" in enabled:
            tsrc = _must_replace(
                tsrc,
                "                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)\n",
                f"                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id) | (cat_tgt_2d == {cat_pad_val})\n",
                "doc_pack:boundary",
            )

    if "O2" in enabled:
        tsrc = _must_replace(
            tsrc,
            "    anneal_start: float = 0.60,\n"
            "    anneal_min: float = 0.15,\n"
            "    mom_cooldown: bool = True,\n",
            "    anneal_start: float = 0.65,\n"
            "    anneal_end: float = 0.90,\n"
            "    anneal_min: float = 0.06,\n"
            "    mom_cooldown: bool = True,\n",
            "O2:wsd_sig",
        )
        tsrc = _must_replace(
            tsrc,
            "    if t_frac <= anneal_start:\n"
            "        af = 1.0\n"
            "    else:\n"
            "        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))\n"
            "        af = 1.0 - (1.0 - anneal_min) * a_prog\n",
            "    if t_frac <= anneal_start:\n"
            "        af = 1.0\n"
            "    elif t_frac >= anneal_end:\n"
            "        af = float(anneal_min)\n"
            "    else:\n"
            "        u = (t_frac - anneal_start) / max(1e-6, anneal_end - anneal_start)\n"
            "        a_prog = 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, u))))\n"
            "        af = 1.0 - (1.0 - float(anneal_min)) * a_prog\n",
            "O2:wsd_body",
        )
        tsrc = _must_replace(
            tsrc,
            "def compute_aux_schedules(t_frac: float, has_conj_vocab: bool, use_mtp: bool, anneal_min: float = 0.15):\n"
            "    anneal_start = 0.60\n"
            "    anneal_min_dead = 0.15\n"
            "    anneal_min_src = max(0.50, float(anneal_min))\n"
            "    stage1_end = 0.12\n"
            "    stage2_end = 0.65\n\n"
            "    if t_frac <= anneal_start:\n"
            "        af_dead = 1.0\n"
            "        af_src = 1.0\n"
            "    else:\n"
            "        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))\n"
            "        af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog\n"
            "        af_src = 1.0 - (1.0 - anneal_min_src) * a_prog\n",
            "def compute_aux_schedules(t_frac: float, has_conj_vocab: bool, use_mtp: bool, anneal_min: float = 0.06):\n"
            "    anneal_start = 0.65\n"
            "    anneal_end = 0.90\n"
            "    anneal_min_dead = 0.05\n"
            "    anneal_min_src = 0.08\n"
            "    stage1_end = 0.12\n"
            "    stage2_end = 0.65\n\n"
            "    if t_frac <= anneal_start:\n"
            "        af_dead = 1.0\n"
            "        af_src = 1.0\n"
            "    elif t_frac >= anneal_end:\n"
            "        af_dead = anneal_min_dead\n"
            "        af_src = anneal_min_src\n"
            "    else:\n"
            "        u = (t_frac - anneal_start) / max(1e-6, anneal_end - anneal_start)\n"
            "        a_prog = 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, u))))\n"
            "        af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog\n"
            "        af_src = 1.0 - (1.0 - anneal_min_src) * a_prog\n",
            "O2:aux_sched",
        )
        tsrc = _must_replace(
            tsrc,
            "        anneal_min = 0.15\n",
            "        anneal_min = 0.06\n",
            "O2:anneal_min_var",
        )

    if "O1" in enabled:
        tsrc = _must_replace(
            tsrc,
            "    mcfg: dict,\n"
            "    meta_dict: dict,\n"
            "):\n"
            '    """Exports Spec 8.2 checkpoint (`model.pt` with folded DualSurface + `config.json`) into `out_dir`."""\n'
            "    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)\n",
            "    mcfg: dict,\n"
            "    meta_dict: dict,\n"
            '    swa_mode: str = "swa_sph05",\n'
            "):\n"
            '    """Exports Spec 8.2 checkpoint (`model.pt` with folded DualSurface + `config.json`) into `out_dir`."""\n'
            "    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False, avg_kind=swa_mode)\n",
            "O1:save_fn",
        )
        tsrc = _must_replace(
            tsrc,
            "        while step < total_steps:\n"
            "            ids_bl, cats_bl = loader.next(device)\n"
            "            clock.start()\n"
            "            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)\n"
            "            go = clock.stop()\n"
            "            step += 1\n",
            "        while step < total_steps:\n"
            "            ids_bl, cats_bl = loader.next(device)\n"
            "            clock.start()\n"
            "            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)\n"
            "            next_step = step + 1\n"
            "            t_frac_cur = min(1.0, max(0.0, (float(next_step) - 0.5) / float(max(1, total_steps))))\n"
            "            if (next_step % 6 == 0 and t_frac_cur >= 0.80) or next_step == total_steps:\n"
            "                opt.update_swa()\n"
            "            go = clock.stop()\n"
            "            step = next_step\n",
            "O1:update_swa",
        )
        tsrc = _must_replace(
            tsrc,
            "        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)\n",
            '        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end, swa_mode="swa_sph05")\n',
            "O1:save_call",
        )
    elif "O1b" in enabled:
        tsrc = _must_replace(
            tsrc,
            "    mcfg: dict,\n"
            "    meta_dict: dict,\n"
            "):\n"
            '    """Exports Spec 8.2 checkpoint (`model.pt` with folded DualSurface + `config.json`) into `out_dir`."""\n'
            "    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)\n",
            "    mcfg: dict,\n"
            "    meta_dict: dict,\n"
            '    avg_kind: str = "ema_slow_sph075",\n'
            "):\n"
            '    """Exports Spec 8.2 checkpoint (`model.pt` with folded DualSurface + `config.json`) into `out_dir`."""\n'
            "    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=True, avg_kind=avg_kind)\n",
            "O1b:save_fn",
        )
        tsrc = _must_replace(
            tsrc,
            "        while step < total_steps:\n"
            "            ids_bl, cats_bl = loader.next(device)\n"
            "            clock.start()\n"
            "            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)\n"
            "            go = clock.stop()\n"
            "            step += 1\n",
            "        while step < total_steps:\n"
            "            ids_bl, cats_bl = loader.next(device)\n"
            "            clock.start()\n"
            "            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)\n"
            "            if total_steps > 0 and ((step + 1) / float(total_steps)) >= 0.78:\n"
            "                if (step + 1) % 4 == 0 or (step + 1) == total_steps:\n"
            "                    opt.update_ema(pema_gamma=2.50)\n"
            "            go = clock.stop()\n"
            "            step += 1\n",
            "O1b:update_ema",
        )
        tsrc = _must_replace(
            tsrc,
            "        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)\n",
            '        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end, avg_kind="ema_slow_sph075")\n',
            "O1b:save_call",
        )

    if "K1" in enabled:
        tsrc = _must_replace(
            tsrc,
            "t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min",
            "t_frac, has_conj_vocab=has_conj_vocab, use_mtp=False, anneal_min=anneal_min",
            "K1:mtp",
        )
    if "K2" in enabled:
        tsrc = _must_replace(
            tsrc,
            "has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)",
            "has_conj_vocab = False",
            "K2:conj",
        )
    if "dirpmi_d4" in enabled:
        tsrc = _must_replace(
            tsrc,
            '    ap.add_argument("--mtp_cap", type=int, default=3072)\n',
            '    ap.add_argument("--mtp_cap", type=int, default=3072)\n'
            '    ap.add_argument("--dirpmi_frac", type=float, default=0.25)\n',
            "dirpmi_d4:arg",
        )
        tsrc = _must_replace(
            tsrc,
            "        surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)\n",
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
            "            priv_frac=float(args.dirpmi_frac),\n"
            "        )\n"
            "        surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)\n",
            "dirpmi_d4:install",
        )
        tsrc = _must_replace(
            tsrc,
            '                "prep": {k: v for k, v in prep_info.items() if k != "tmp_dir"},\n',
            '                "prep": {k: v for k, v in prep_info.items() if k != "tmp_dir"},\n'
            '                "dirpmi": dirpmi_info,\n',
            "dirpmi_d4:meta",
        )

    if "emb_slice_adamh" in enabled:
        tsrc = _must_replace(
            tsrc,
            "            emb_wd=0.04,\n"
            "            muon_wd=0.0,\n"
            "            head_wd=0.0,\n"
            "            head_row_eq=0.15,\n",
            "            emb_wd=0.0,\n"
            "            muon_wd=0.0,\n"
            "            head_wd=0.0,\n"
            "            head_row_eq=0.15,\n"
            "            emb_slice_adamh=True,\n"
            "            emb_slice_row_eq=0.015,\n",
            "emb_slice_adamh:opt_init",
        )

    if "head_row_eq" in enabled:
        tsrc = _must_replace(
            tsrc,
            "            head_row_eq=0.15,\n",
            "            head_row_eq=0.50,\n",
            "head_row_eq:050",
        )

    if "K3" in enabled:
        tsrc = _must_replace(
            tsrc,
            "        surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)\n"
            "        model.surface_rows = surf_rows_all\n"
            "        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)\n"
            "        model.head_surface_rows = surf_rows_all\n"
            "        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)\n",
            "        model.surface_rows = None\n"
            "        model.head_surface_rows = None\n",
            "K3:dualsurface",
        )
    if "K4a" in enabled:
        tsrc = _must_replace(tsrc, "use_smear=True,", "use_smear=False,", "K4a:smear")
    if "K4b" in enabled:
        tsrc = _must_replace(tsrc, "sublayer_scale=True,", "sublayer_scale=False,", "K4b:subscale")
    if "K4c" in enabled:
        tsrc = _must_replace(
            tsrc,
            "n_layers_per_attn_res_block=3,",
            "n_layers_per_attn_res_block=6,",
            "K4c:attnres6",
        )
    if "K5" in enabled and "K5b" in enabled:
        raise ValueError("Choose at most one of K5 (head_drop=0.0) and K5b (head_drop_max=0.06)")
    if "K5" in enabled:
        tsrc = _must_replace(
            tsrc,
            "head_drop = 0.03 * (1.0 if t_frac <= 0.82 else max(0.0, 1.0 - (t_frac - 0.82) / 0.18))",
            "head_drop = 0.0",
            "K5:headdrop",
        )
    elif "K5b" in enabled:
        tsrc = _must_replace(
            tsrc,
            "head_drop = 0.03 * (1.0 if t_frac <= 0.82 else max(0.0, 1.0 - (t_frac - 0.82) / 0.18))",
            "head_drop = 0.06 * (1.0 if t_frac <= 0.82 else max(0.0, 1.0 - (t_frac - 0.82) / 0.18))",
            "K5b:headdrop06",
        )
    if "K6" in enabled:
        if n_extra_zero_cats > 0:
            flat_vals = ", ".join(["1.0"] * base_cats + ["0.0"] * n_extra_zero_cats)
            tsrc = _must_replace(
                tsrc,
                "        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):\n",
                f"        w_flat_lut = torch.tensor([{flat_vals}], dtype=torch.float32, device=device)\n\n"
                "        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):\n",
                "K6:flat_lut_def",
            )
            tsrc = _must_replace(
                tsrc,
                "w_m = w_lut_cur.index_select(0, cat_idx) * vf",
                "w_m = w_flat_lut.index_select(0, cat_idx) * vf",
                "K6:flat_ce_masked",
            )
        else:
            tsrc = _must_replace(tsrc, "w_m = w_lut_cur.index_select(0, cat_idx) * vf", "w_m = vf", "K6:flat_ce")

    if "gutter_indent" in enabled:
        tsrc = _must_replace(
            tsrc,
            "        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)\n",
            "        _, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)\n"
            "        phi_arr, _, is_nl_gutter_arr, is_ws_indent_arr, ws_escnl_arr, _, _ = DP.build_gutter_indent_tables(\n"
            "            ctok, ctok.vocab_size\n"
            "        )\n",
            "gutter_indent:train_tables",
        )
        tsrc = _must_replace(
            tsrc,
            "        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)\n",
            "        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)\n"
            "        is_nl_gutter_gpu = torch.from_numpy(is_nl_gutter_arr).to(device=device, dtype=torch.bool)\n"
            "        is_ws_indent_gpu = torch.from_numpy(is_ws_indent_arr).to(device=device, dtype=torch.bool)\n"
            "        ws_escnl_lut_gpu = torch.from_numpy(ws_escnl_arr).to(device=device, dtype=torch.long)\n",
            "gutter_indent:train_gpu_luts",
        )
        tsrc = _must_replace(
            tsrc,
            "                if beta_conj_cur > 0.0:\n"
            "                    raw_phi = phi_lut_gpu.index_select(0, tgt_1d)\n",
            "                if beta_conj_cur > 0.0:\n"
            "                    raw_phi = phi_lut_gpu.index_select(0, tgt_1d)\n"
            "                    tgt2_2d = torch.roll(tgt_2d, -1, dims=1)\n"
            "                    has_2nd = (~boundary) & (tgt2_2d != eos_id)\n"
            "                    has_2nd[:, -2:] = False\n"
            "                    tgt2_1d = tgt2_2d.reshape(-1)\n"
            "                    gut_ws_m = (\n"
            "                        is_nl_gutter_gpu.index_select(0, tgt_1d)\n"
            "                        & has_2nd.reshape(-1)\n"
            "                        & is_ws_indent_gpu.index_select(0, tgt2_1d)\n"
            "                    )\n"
            "                    raw_phi = torch.where(gut_ws_m, ws_escnl_lut_gpu.index_select(0, tgt2_1d), raw_phi)\n",
            "gutter_indent:raw_phi",
        )

    if "forge_rareid" in enabled and "K6" not in enabled:
        tsrc = _must_replace(tsrc, "import queue\n", "import queue\nimport re\n", "forge_rareid:import_re")
        pad_b_fr = ", False" * n_extra_zero_cats
        if has_w_res0:
            ctx_lut_expr = (
                f"[True, False, True, True, True, False, False, False, False, "
                f"True, False, True, False, False, False, False, False, False{pad_b_fr}]"
            )
        elif has_d9:
            ctx_lut_expr = f"[True, False, True, True, True, False, False, False, False, False, False{pad_b_fr}]"
        else:
            ctx_lut_expr = f"[True, False, True, True, True, False, False, False, False{pad_b_fr}]"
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
            f"        ctx_floor_cat_lut = torch.tensor({ctx_lut_expr}, dtype=torch.bool, device=device)\n"
        )
        tsrc = _must_replace(
            tsrc,
            "        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):\n",
            forge_setup + "\n        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):\n",
            "forge_rareid:setup",
        )
        tsrc = _must_replace(
            tsrc,
            "                w_m = w_lut_cur.index_select(0, cat_idx) * vf\n",
            "                w_m = w_lut_cur.index_select(0, cat_idx) * vf\n"
            "                is_ctx_m = ctx_floor_cat_lut.index_select(0, cat_idx) & valid\n"
            "                is_rare_ctx_m = is_ctx_m & rare_ident_gpu.index_select(0, tgt_1d)\n"
            "                w_m_boost = torch.where(is_rare_ctx_m, torch.maximum(w_m, (0.42 * af_src) * vf), w_m)\n"
            "                ctx_orig = torch.where(is_ctx_m, w_m, 0.0).sum()\n"
            "                ctx_new = torch.where(is_ctx_m, w_m_boost, 0.0).sum()\n"
            "                ctx_scale = torch.where(ctx_new > 1e-8, ctx_orig / ctx_new.clamp(min=1e-8), torch.ones_like(ctx_orig))\n"
            "                w_m = torch.where(is_ctx_m, w_m_boost * ctx_scale, w_m)\n",
            "forge_rareid:step_w",
        )

    if "G2b" in enabled:
        tsrc = _must_replace(
            tsrc,
            "            emb_det = None\n"
            "            if mtp_active:\n"
            "                emb_det = model.embed.weight.detach()\n"
            "                if model.surface_rows is not None and model.surface_rows.numel() > 0:\n"
            "                    emb_det = LEX.compose_vocab(emb_det, model.surface_rows)\n",
            "            emb_det = model.embed.weight.detach() if mtp_active else None\n"
            "            surf_rows_mtp = model.surface_rows if mtp_active else None\n",
            "G2b:mtp_prep",
        )
        tsrc = _must_replace(
            tsrc,
            "                        e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))\n",
            "                        e1_2 = LEX.gather_mtp(tgt_1d, idx2, 0, emb_det, surf_rows_mtp)\n",
            "G2b:mtp2",
        )
        tsrc = _must_replace(
            tsrc,
            "                        e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))\n"
            "                        e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))\n",
            "                        e1_3 = LEX.gather_mtp(tgt_1d, idx3, 0, emb_det, surf_rows_mtp)\n"
            "                        e2_3 = LEX.gather_mtp(tgt_1d, idx3, 1, emb_det, surf_rows_mtp)\n",
            "G2b:mtp3",
        )

    if "ls_nonargs" in enabled:
        ls_cls = (
            "class _NonArgsLinearLS(torch.autograd.Function):\n"
            "    @staticmethod\n"
            "    def forward(\n"
            "        ctx, h, W_bf16, tgt, w, a_mask, w_mean, min_denom: float,\n"
            "        ws: CK.DenseBF16CEWorkspace, ls_gW_buf: torch.Tensor,\n"
            "        conj_tgt, beta_conj: float, ls_val: float,\n"
            "    ):\n"
            "        V, D = W_bf16.shape\n"
            "        N = h.shape[0]\n"
            "        chunk = ws.chunk\n"
            "        inv_w = 1.0 / w_mean.clamp(min=min_denom)\n"
            "        ls_scale = float(ls_val) * inv_w\n"
            "        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0\n"
            "        W_f = W_bf16.detach().float()\n"
            "        W_mean = W_f.mean(dim=0)\n"
            "        gh_ls = torch.empty_like(h)\n"
            "        ls_gW_buf.zero_()\n"
            "        h_sum = torch.zeros((D,), dtype=torch.float32, device=h.device)\n"
            "        loss_ls = torch.zeros((), dtype=torch.float32, device=h.device)\n"
            "        for i in range(0, N, chunk):\n"
            "            m = min(chunk, N - i)\n"
            "            wc = w[i:i + m]\n"
            "            ac = a_mask[i:i + m]\n"
            "            tc = tgt[i:i + m]\n"
            "            sc = torch.where((wc > 0.0) & (ac <= 0.0), wc * ls_scale, 0.0)\n"
            "            tc_safe = tc.clamp(min=0, max=V - 1)\n"
            "            W_q = W_f.index_select(0, tc_safe)\n"
            "            if b_conj_val > 0.0:\n"
            "                ctc = conj_tgt[i:i + m]\n"
            "                has_c = (ctc >= 0) & (ctc < V) & (ctc != tc)\n"
            "                ct_safe = ctc.clamp(min=0, max=V - 1)\n"
            "                bc = torch.where(has_c, b_conj_val, 0.0)\n"
            "                W_q = (1.0 - bc).unsqueeze(1) * W_q + bc.unsqueeze(1) * W_f.index_select(0, ct_safe)\n"
            "            else:\n"
            "                bc = None\n"
            "                ct_safe = None\n"
            "            W_diff = W_q - W_mean.unsqueeze(0)\n"
            "            hc_f = h[i:i + m].detach().float()\n"
            "            loss_ls = loss_ls + (sc * (hc_f * W_diff).sum(dim=-1)).sum()\n"
            "            gh_ls[i:i + m].copy_((sc.unsqueeze(1) * W_diff).to(h.dtype))\n"
            "            sh = sc.unsqueeze(1) * hc_f\n"
            "            h_sum.add_(sh.sum(dim=0))\n"
            "            if bc is not None:\n"
            "                ls_gW_buf.index_add_(0, tc_safe, (1.0 - bc).unsqueeze(1) * sh)\n"
            "                ls_gW_buf.index_add_(0, ct_safe, bc.unsqueeze(1) * sh)\n"
            "            else:\n"
            "                ls_gW_buf.index_add_(0, tc_safe, sh)\n"
            "        ls_gW_buf.sub_((h_sum * (1.0 / float(V))).unsqueeze(0))\n"
            "        if ws.surf_rows is not None:\n"
            "            LEX.scatter_surface_grad_(ls_gW_buf, ws.surf_rows, ws.surf_tmp)\n"
            "        ws.gW_fp32.add_(ls_gW_buf)\n"
            "        ctx.save_for_backward(gh_ls)\n"
            "        return loss_ls\n\n"
            "    @staticmethod\n"
            "    def backward(ctx, go):\n"
            "        (gh_ls,) = ctx.saved_tensors\n"
            "        return (\n"
            "            gh_ls * go.to(gh_ls.dtype),\n"
            "            None, None, None, None, None, None, None, None, None, None, None,\n"
            "        )\n\n\n"
            "def save_submission_checkpoint("
        )
        tsrc = _must_replace(tsrc, "def save_submission_checkpoint(", ls_cls, "ls_nonargs:cls")
        tsrc = _must_replace(
            tsrc,
            "        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None\n",
            "        ls_nonargs = 0.10\n"
            "        ls_gW_buf = torch.empty((ctok.vocab_size, mcfg[\"hidden\"]), dtype=torch.float32, device=device)\n"
            "        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None\n",
            "ls_nonargs:buf",
        )
        tsrc = _must_replace(
            tsrc,
            "                if n_micro == 1:\n",
            "                if ls_nonargs <= 0.0 and n_micro == 1:\n",
            "ls_nonargs:cond",
        )
        tsrc = _must_replace(
            tsrc,
            "                    gW_acc.add_(ce_ws.gW_fp32_pad)\n"
            "                    if is_last:\n"
            "                        if world > 1 and dist.get_backend() != \"gloo\":\n"
            "                            head_works.append(\n"
            "                                dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)\n"
            "                            )\n"
            "                        elif world > 1:\n"
            "                            head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))\n"
            "                        else:\n"
            "                            opt.g_head_sh.copy_(gW_acc[: opt.g_head_sh.shape[0]])\n",
            "                    if ls_nonargs > 0.0:\n"
            "                        loss_m = loss_m + _NonArgsLinearLS.apply(\n"
            "                            h, opt.head_act, tgt_1d, w_m, a_mask_m,\n"
            "                            w_stats[0], 1.0, ce_ws, ls_gW_buf, conj_m, beta_conj_cur, ls_nonargs,\n"
            "                        )\n"
            "                    src_pad = ce_ws.gW_fp32_pad\n"
            "                    if n_micro > 1:\n"
            "                        gW_acc.add_(src_pad)\n"
            "                        src_pad = gW_acc\n"
            "                    if is_last:\n"
            "                        if world > 1 and dist.get_backend() != \"gloo\":\n"
            "                            head_works.append(\n"
            "                                dist.reduce_scatter_tensor(opt.g_head_sh, src_pad, op=dist.ReduceOp.AVG, async_op=True)\n"
            "                            )\n"
            "                        elif world > 1:\n"
            "                            head_works.append(dist.all_reduce(src_pad, op=dist.ReduceOp.AVG, async_op=True))\n"
            "                        else:\n"
            "                            opt.g_head_sh.copy_(src_pad[: opt.g_head_sh.shape[0]])\n",
            "ls_nonargs:apply",
        )

    if "O4" in enabled:
        tsrc = _must_replace(
            tsrc,
            'ap.add_argument("--lr_mult", type=float, default=0.90)',
            'ap.add_argument("--lr_mult", type=float, default=0.72)',
            "O4:lr_mult",
        )

    if "O5" in enabled:
        tsrc = _must_replace(
            tsrc,
            "wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)",
            "wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * math.sqrt(cd_prog))",
            "O5:1msqrt",
        )

    if "wsd_decay045" in enabled:
        tsrc = _must_replace(
            tsrc,
            "    wsd_decay: float = 0.78,\n",
            "    wsd_decay: float = 0.45,\n",
            "wsd_decay045:decay",
        )

    if "piecetau" in enabled:
        if "import re\n" not in tsrc:
            tsrc = _must_replace(tsrc, "import queue\n", "import queue\nimport re\n", "piecetau:import_re")
        pt_full = _git_show_forum("origin/sr-46/v2-130m-piecetau:v2_130m_piecetau/sub_s0/train.py")
        p0 = pt_full.index("_CAL_ASST_RE =")
        p1 = pt_full.index("def save_submission_checkpoint(")
        pt_helpers = pt_full[p0:p1]
        pt_helpers = _must_replace(
            pt_helpers,
            "    M._MSG_GATE = M._msg_gate_fn\n    try:\n",
            "    M._MSG_GATE = M._msg_gate_fn\n"
            "    saved_g2_ep = getattr(M, \"G2_EPILOGUE\", False)\n"
            "    if hasattr(M, \"G2_EPILOGUE\"):\n"
            "        M.G2_EPILOGUE = False\n"
            "    try:\n",
            "piecetau:g2_disable_cal",
        )
        pt_helpers = _must_replace(
            pt_helpers,
            "        ) = saved_fns\n",
            "        ) = saved_fns\n"
            "        if hasattr(M, \"G2_EPILOGUE\"):\n"
            "            M.G2_EPILOGUE = saved_g2_ep\n",
            "piecetau:g2_restore_cal",
        )
        tsrc = _must_replace(tsrc, "def save_submission_checkpoint(", pt_helpers + "def save_submission_checkpoint(", "piecetau:helpers")
        tsrc = _must_replace(
            tsrc,
            "):\n    \"\"\"Exports Spec 8.2 checkpoint",
            "    **pt_kwargs,\n):\n    \"\"\"Exports Spec 8.2 checkpoint",
            "piecetau:save_sig",
        )
        tsrc = _must_replace(
            tsrc,
            "    if rank == 0:\n        assert folded_sd is not None\n",
            "    if pt_kwargs.get(\"model\") is not None and pt_kwargs.get(\"ctok\") is not None and pt_kwargs.get(\"data_dir\") is not None and pt_kwargs.get(\"device\") is not None:\n"
            "        try:\n"
            "            cal_info = _calibrate_folded_piece_tau(\n"
            "                folded_sd=folded_sd,\n"
            "                model=pt_kwargs[\"model\"],\n"
            "                ctok=pt_kwargs[\"ctok\"],\n"
            "                stream=pt_kwargs.get(\"stream\"),\n"
            "                tmp_store_dir=pt_kwargs.get(\"tmp_store_dir\"),\n"
            "                data_dir=pt_kwargs[\"data_dir\"],\n"
            "                mcfg=mcfg,\n"
            "                seed=int(pt_kwargs.get(\"seed\", 0)),\n"
            "                rank=rank,\n"
            "                world=world,\n"
            "                use_ddp=bool(pt_kwargs.get(\"use_ddp\", False)),\n"
            "                device=pt_kwargs[\"device\"],\n"
            "                t_proc0=float(pt_kwargs.get(\"t_proc0\", 0.0)),\n"
            "                hard_wall_s=float(pt_kwargs.get(\"hard_wall_s\", 1e9)),\n"
            "            )\n"
            "        except Exception as exc:\n"
            "            cal_info = {\"enabled\": False, \"reason\": f\"cal_exc:{type(exc).__name__}\"}\n"
            "            if rank == 0:\n"
            "                print(f\"[piece_tau_cal] fallback to unmodified weights ({exc})\", flush=True)\n"
            "        meta_dict[\"piece_tau_cal\"] = cal_info\n"
            "    if rank == 0:\n        assert folded_sd is not None\n",
            "piecetau:save_body",
        )
        tsrc = _must_replace(
            tsrc,
            "save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end",
            "save_submission_checkpoint(\n"
            "            args.out, rank, world, opt, mcfg, meta_end,\n"
            "            model=model, ctok=ctok, stream=stream, tmp_store_dir=tmp_store_dir,\n"
            "            data_dir=args.data, seed=int(args.seed), use_ddp=use_ddp,\n"
            "            device=device, t_proc0=t_proc0, hard_wall_s=hard_wall_s",
            "piecetau:save_call",
        )

    if "G7" in enabled:
        tsrc = _must_replace(
            tsrc,
            "import inkling_static_sconv\n",
            "import inkling_static_sconv\nimport inkling_step_fused as ISF\n",
            "G7:train_import",
        )
        tsrc = _must_replace(
            tsrc,
            "    def __init__(self, stream: DP.FracInklingStream, B: int, rank: int, world: int, data_seed: int, start_step: int, pin: bool = True):\n",
            "    def __init__(self, stream: DP.FracInklingStream, B: int, rank: int, world: int, data_seed: int, start_step: int, pin: bool = True, micro: int = 0, eos_id: int = -1):\n",
            "G7:loader_sig",
        )
        tsrc = _must_replace(
            tsrc,
            "        self.pin = bool(pin)\n",
            "        self.pin = bool(pin)\n        self.micro = int(micro)\n        self.eos_id = int(eos_id)\n",
            "G7:loader_attrs",
        )
        tsrc = _must_replace(
            tsrc,
            "    def _run(self, start_s: int):\n"
            "        s = start_s\n"
            "        while not self._stop.is_set():\n"
            "            pairs = [self.st.window(self.wid(s * self.B + j)) for j in range(self.lo, self.lo + self.bl)]\n"
            "            ids = torch.from_numpy(np.stack([p[0] for p in pairs]))\n"
            "            cats = torch.from_numpy(np.stack([p[1] for p in pairs]))\n"
            "            if self.pin:\n"
            "                ids = ids.pin_memory()\n"
            "                cats = cats.pin_memory()\n"
            "            while not self._stop.is_set():\n"
            "                try:\n"
            "                    self.q.put((ids, cats), timeout=0.2)\n",
            "    def _run(self, start_s: int):\n"
            "        s = start_s\n"
            "        do_cu = (self.micro > 0 and self.eos_id >= 0)\n"
            "        n_m = (self.bl // self.micro) if do_cu else 0\n"
            "        while not self._stop.is_set():\n"
            "            pairs = [self.st.window(self.wid(s * self.B + j)) for j in range(self.lo, self.lo + self.bl)]\n"
            "            ids_np = np.stack([p[0] for p in pairs])\n"
            "            cats_np = np.stack([p[1] for p in pairs])\n"
            "            ids = torch.from_numpy(ids_np)\n"
            "            cats = torch.from_numpy(cats_np)\n"
            "            cu_items = None\n"
            "            if do_cu:\n"
            "                cu_items = []\n"
            "                for m_i in range(n_m):\n"
            "                    cu_np, mx = ISF.cu_seqlens_and_max_np(ids_np[m_i * self.micro : (m_i + 1) * self.micro], self.eos_id)\n"
            "                    cu_t = torch.from_numpy(cu_np)\n"
            "                    if self.pin:\n"
            "                        cu_t = cu_t.pin_memory()\n"
            "                    cu_items.append((cu_t, mx))\n"
            "            if self.pin:\n"
            "                ids = ids.pin_memory()\n"
            "                cats = cats.pin_memory()\n"
            "            while not self._stop.is_set():\n"
            "                try:\n"
            "                    self.q.put((ids, cats, cu_items), timeout=0.2)\n",
            "G7:loader_run",
        )
        tsrc = _must_replace(
            tsrc,
            "    def next(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:\n"
            "        ids, cats = self.q.get()\n"
            "        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin)\n",
            "    def next(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:\n"
            "        ids, cats, _ = self.q.get()\n"
            "        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin)\n\n"
            "    def next_with_cu(self, device: torch.device):\n"
            "        ids, cats, cu_items = self.q.get()\n"
            "        cu_gpu = ([(cu_t.to(device, non_blocking=self.pin), mx) for cu_t, mx in cu_items] if cu_items is not None else None)\n"
            "        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin), cu_gpu\n",
            "G7:loader_next",
        )
        tsrc = _must_replace(
            tsrc,
            "    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:\n"
            "        dt = h_sel.dtype\n",
            "    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:\n"
            "        if torch.is_grad_enabled() and h_sel.is_cuda:\n"
            "            if len(e_toks) == 1:\n"
            "                return ISF.run_mtp_head2(self, h_sel, e_toks[0])\n"
            "            if len(e_toks) == 2:\n"
            "                return ISF.run_mtp_head3(self, h_sel, e_toks[0], e_toks[1])\n"
            "        dt = h_sel.dtype\n",
            "G7:mtp_fwd",
        )
        tsrc = _must_replace(
            tsrc,
            "        inkling_ckpt.patch(M)\n",
            "        inkling_ckpt.patch(M)\n        ISF.patch(M)\n",
            "G7:isf_patch",
        )
        tsrc = _must_replace(
            tsrc,
            "            OZ.compile_optim_helpers()\n",
            "            OZ.compile_optim_helpers()\n            ISF.compile_step_helpers()\n",
            "G7:isf_compile",
        )
        tsrc = _must_replace(
            tsrc,
            "        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):\n",
            "        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False, cu_list=None):\n",
            "G7:run_step_sig",
        )
        use_ws_g7 = not ("forge_rareid" in enabled or "w_res0" in enabled or "gutter_indent" in enabled)
        if use_ws_g7:
            hyg_kw = "w_hyg_lut" if has_d9 else "None"
            if "K6" in enabled:
                flat_vals_g7 = ", ".join(["1.0"] * base_cats + ["0.0"] * n_extra_zero_cats)
                flat_setup_g7 = f"        _g7_flat_lut = torch.tensor([{flat_vals_g7}], dtype=torch.float32, device=device)\n"
                flat_kw = "_g7_flat_lut"
            else:
                flat_setup_g7 = ""
                flat_kw = "None"
            ws_init_g7 = (
                f"{flat_setup_g7}"
                "        step_prep_ws = ISF.StepPrepWorkspace(\n"
                "            n_micro, micro, T, device,\n"
                "            w_dead_lut, w_ctx_lut, w_src_lut, w_synth_lut, w_copy_lut,\n"
                f"            mtp_cat_lut, conj_cat_lut, phi_lut_gpu, w_hyg_lut={hyg_kw}, w_flat_lut={flat_kw},\n"
                "        )\n\n"
            )
            tsrc = _must_replace(
                tsrc,
                "        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False, cu_list=None):\n",
                ws_init_g7 + "        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False, cu_list=None):\n",
                "G7:ws_init",
            )
            pad_cat_g7 = cat_pad_val if "doc_pack" in enabled else -1
            flat_bool_g7 = "True" if "K6" in enabled else "False"
            hyg_expr_g7 = "min(1.0, max(0.0, (t_frac - 0.75) / 0.10))" if has_d9 else "0.0"
            m0 = tsrc.index("            mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)\n")
            w0 = tsrc.rfind("            hyg_unmask =", 0, m0) if has_d9 else tsrc.rfind("            w_lut_cur = (\n", 0, m0)
            m1_anchor = "                        w3_tot_sum = w3_tot_sum + w3_sel.sum()\n"
            m1 = tsrc.index(m1_anchor, m0) + len(m1_anchor)
            g7_micro_loop = (
                f"            step_prep_ws.update_w_lut(af_dead, af_cur, af_src, w6_cur, w7_cur, hyg_unmask={hyg_expr_g7}, flat_ce={flat_bool_g7})\n\n"
                "            mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)\n"
                "            micro_inputs = []\n"
                "            w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)\n"
                "            w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)\n"
                "            w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)\n\n"
                "            for m_i in range(n_micro):\n"
                "                ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]\n"
                "                cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]\n"
                "                cu, mx = cu_list[m_i] if cu_list is not None else M.doc_boundaries(ids_2d, eos_id=eos_id)\n"
                "                ids_1d, tgt_1d, w_m, a_mask_m, conj_m, w2_cand, w3_cand = step_prep_ws.prep_micro(\n"
                "                    m_i, ids_2d, cats_2d, eos_id=eos_id,\n"
                "                    do_conj=(beta_conj_cur > 0.0),\n"
                "                    do_mtp2=(mtp_active and lam2_cur > 0.0),\n"
                "                    do_mtp3=(mtp_active and lam3_cur > 0.0),\n"
                f"                    pad_cat={pad_cat_g7},\n"
                "                )\n"
                "                w_tot_sum = w_tot_sum + w_m.sum()\n"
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
                "                        w3_tot_sum = w3_tot_sum + w3_sel.sum()\n"
            )
            tsrc = tsrc[:w0] + g7_micro_loop + tsrc[m1:]
        else:
            tsrc = _must_replace(
                tsrc,
                "                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)\n",
                "                cu, mx = cu_list[m_i] if cu_list is not None else M.doc_boundaries(ids_2d, eos_id=eos_id)\n",
                "G7:cu_fallback",
            )
        tsrc = _must_replace(
            tsrc,
            "            args_nll = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())\n"
            "            return loss_step, args_nll, lr_cur / max(1e-12, peak_lr), st\n",
            "            args_nll_t = (args_nll_sum / args_cnt_sum.clamp(min=1.0)).detach()\n"
            "            return loss_step, args_nll_t, lr_cur / max(1e-12, peak_lr), st\n",
            "G7:defer_args_nll",
        )
        tsrc = _must_replace(
            tsrc,
            "            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)\n"
            "            b_ids, b_cats = warm_loader.next(device)\n"
            "            warm_loader.stop()\n"
            "            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)\n",
            "            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True, micro=micro, eos_id=eos_id)\n"
            "            b_ids, b_cats, b_cus = warm_loader.next_with_cu(device)\n"
            "            warm_loader.stop()\n"
            "            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True, cu_list=b_cus)\n",
            "G7:warm_loader",
        )
        tsrc = _must_replace(
            tsrc,
            "        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == \"cuda\"))\n",
            "        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == \"cuda\"), micro=micro, eos_id=eos_id)\n",
            "G7:main_loader",
        )
        tsrc = _must_replace(
            tsrc,
            "            ids_bl, cats_bl = loader.next(device)\n"
            "            clock.start()\n"
            "            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)\n",
            "            ids_bl, cats_bl, cu_list = loader.next_with_cu(device)\n"
            "            clock.start()\n"
            "            loss, args_nll_t, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False, cu_list=cu_list)\n",
            "G7:main_step",
        )
        tsrc = _must_replace(
            tsrc,
            "            if step % args.log_every == 0 or step <= 3 or step == total_steps or not go:\n"
            "                ls = torch.stack(losses).float().mean().item()\n",
            "            if step % args.log_every == 0 or step <= 3 or step == total_steps or not go:\n"
            "                ls = torch.stack(losses).float().mean().item()\n"
            "                args_nll = float(args_nll_t.item())\n",
            "G7:log_args_nll",
        )

    with open(tr_path, "w", encoding="utf-8") as f:
        f.write(tsrc)

    # Pack .tar.gz and verify unmodified files
    tar_path = dst_dir.rstrip("/") + ".tar.gz"
    changed_files = []
    for fn in sorted(os.listdir(dst_dir)):
        if fn == "__pycache__" or fn.endswith(".pyc"):
            continue
        p_new = os.path.join(dst_dir, fn)
        p_ref = os.path.join(V1_DIR, fn)
        if not os.path.isfile(p_ref) or open(p_new, "rb").read() != open(p_ref, "rb").read():
            changed_files.append(fn)

    with tarfile.open(tar_path, "w:gz") as tf:
        for fn in sorted(os.listdir(dst_dir)):
            if fn == "__pycache__" or fn.endswith(".pyc"):
                continue
            tf.add(os.path.join(dst_dir, fn), arcname=fn)

    sha = hashlib.sha256(open(tar_path, "rb").read()).hexdigest()
    return {
        "dir": dst_dir,
        "tar": tar_path,
        "sha256": sha,
        "size_kib": round(os.path.getsize(tar_path) / 1024.0, 1),
        "changed_files": changed_files,
        "enabled": sorted(enabled),
        "seed": seed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enable", required=True, help="Comma-separated candidate IDs (e.g., O1,O2,D4_wincopyfix,D5,D8,snake_qfix,G2,G3)")
    ap.add_argument("--out-root", default="/workspace/v2_130m_builds")
    ap.add_argument("--with-loo", action="store_true", help="Also build Leave-One-Out tarballs for coupled families with >=2 items")
    args = ap.parse_args()

    enabled = {x.strip() for x in args.enable.split(",") if x.strip()}
    os.makedirs(args.out_root, exist_ok=True)

    manifests = []
    for s in (0, 1):
        m = build_variant(os.path.join(args.out_root, f"merge_seed{s}"), enabled, seed=s)
        manifests.append(("MERGE", m))

    if args.with_loo:
        coupled_active = []
        seen_loo: dict[str, list[str]] = {}
        for fam, members in COUPLED_FAMILIES.items():
            act = [x for x in members if x in enabled]
            if len(act) >= 2:
                for x in act:
                    if x not in seen_loo:
                        seen_loo[x] = []
                        coupled_active.append(x)
                    seen_loo[x].append(fam)
        for x in coupled_active:
            fams_str = ",".join(seen_loo[x])
            sub_en = enabled - {x}
            for s in (0, 1):
                m = build_variant(os.path.join(args.out_root, f"loo_minus_{x}_seed{s}"), sub_en, seed=s)
                manifests.append((f"LOO(-{x} [{fams_str}])", m))

    print("=== Group C Main Line v2 (130M) Build Manifest ===")
    for tag, m in manifests:
        print(
            f"  {tag:<26s} seed={m['seed']} | {m['size_kib']:5.1f} KiB | sha256={m['sha256'][:16]}... "
            f"| changed={m['changed_files']} | {m['tar']}"
        )


if __name__ == "__main__":
    main()
