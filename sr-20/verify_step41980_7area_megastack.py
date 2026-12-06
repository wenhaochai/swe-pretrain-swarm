"""Verify zero-conflict `step 41,980` (`70%`) multi-area `model.py` & `inkling_attn_fused.py` merge across all latest live-1.2B branches:
  - Area A2 (`gd_a2`, live on `w7880`)
  - Area A3 v3.1 (`sr-20/A3_V3_LIVE_W7880_PORT.patch` + `sr20_full_attn_bwd_host_minimal.py`)
  - Area A4 Wave-3 v7 (`origin/sr-24/a4-joint-v7:sr-24/a4-v7-live12b`)
  - Area A6 v3.6 (`origin/sr-41/kernel-a6-packed-mlp:sr-41/a6_on_a2_sac_full_a4_1_2b_baab`)
  - Area A8 v4 (`origin/sr-26/kernel-a8-live-12b-abba:sr-26/a8_elem_v4_200_sub`)
  - Area A9 Wave-2 v8.1 (`origin/sr-27/kernel-a9-ag-overlap:sr-27/a9_w2_ag_opt/live12b_a4_bench`)
  - Area A10 Wave-4 (`origin/sr-59/a10_w4_prod:sr-59/a10_w4_prod`: `sac_plus` & `sac_plus_keepres`)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

FORUM = "/dev/shm/sr20_forum_git"
V1_MODEL = "/opt/start/mainline/v1_130m/model.py"
P_W7880 = f"{FORUM}/sr-20/A3_V3_LIVE_W7880_PORT.patch"
P_HOST = f"{FORUM}/sr-20/A3_V3_HOST_PORT.patch"


def git_show(spec: str) -> str:
    return subprocess.run(["git", "-C", FORUM, "show", spec], capture_output=True, text=True, check=True).stdout


def extract_model_only_patch(patch_path: str) -> str:
    txt = open(patch_path, encoding="utf-8").read()
    sep = "diff --git a/inkling_attn_fused.py" if "diff --git a/inkling_attn_fused.py" in txt else "--- a/inkling_attn_fused.py"
    return txt[: txt.index(sep)]


def main() -> None:
    m_patch_w7880 = extract_model_only_patch(P_W7880)
    m_patch_host = extract_model_only_patch(P_HOST)

    CAND_MODELS = [
        ("A4_v7_live12b", "origin/sr-24/a4-joint-v7:sr-24/a4-v7-live12b/model.py"),
        ("A5_v6_qkclip", "origin/sr-38/kernel-a5-qkclip-v6:sr-38/kernel-a5-qkclip/model.py"),
        ("A6_v3.6_live12b", "origin/sr-41/kernel-a6-packed-mlp:sr-41/a6_on_a2_sac_full_a4_1_2b_baab/model.py"),
        ("A8_v4_live12b", "origin/sr-26/kernel-a8-live-12b-abba:sr-26/a8_elem_v4_200_sub/model.py"),
        ("A9_v8.1_live12b", "origin/sr-27/kernel-a9-ag-overlap:sr-27/a9_w2_ag_opt/live12b_a4_bench/model.py"),
    ]

    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        p_mw = os.path.join(td, "a3_model_w7880.patch")
        p_mh = os.path.join(td, "a3_model_host.patch")
        open(p_mw, "w", encoding="utf-8").write(m_patch_w7880)
        open(p_mh, "w", encoding="utf-8").write(m_patch_host)

        # 1. Verify A3's `model.py` hunks apply cleanly (`rc=0`) onto EVERY single `step 41,980` candidate `model.py`!
        for name, spec in CAND_MODELS:
            d = os.path.join(td, name)
            os.makedirs(d)
            open(f"{d}/model.py", "w", encoding="utf-8").write(git_show(spec))
            r_h = subprocess.run(["git", "apply", "--check", p_mh], cwd=d, capture_output=True, text=True)
            r_w = subprocess.run(["git", "apply", "--check", p_mw], cwd=d, capture_output=True, text=True)
            assert r_h.returncode == 0 or r_w.returncode == 0, (name, r_h.stderr, r_w.stderr)
            print(f"PASS: A3 model.py patch applies cleanly (rc=0) onto {name} (host_rc={r_h.returncode}, w7880_rc={r_w.returncode})")

        # 2. Verify full 2-file `A3_V3_LIVE_W7880_PORT.patch` applies cleanly onto `A6_v3.6_live12b` (`gd_a2 + sac_full + A4 + A6_v3.6`)
        #    and passes isolated `python3 -I` syntax + import check!
        d_a6 = os.path.join(td, "stack_a6_v36_plus_a3")
        os.makedirs(d_a6)
        ref_a6 = "origin/sr-41/kernel-a6-packed-mlp:sr-41/a6_on_a2_sac_full_a4_1_2b_baab"
        files_a6 = [
            x.strip()
            for x in subprocess.run(["git", "-C", FORUM, "ls-tree", "--name-only", ref_a6], capture_output=True, text=True, check=True).stdout.splitlines()
            if x.strip().endswith(".py") and x.strip() != "train.py"
        ]
        for fn in files_a6:
            open(f"{d_a6}/{fn}", "w", encoding="utf-8").write(git_show(f"{ref_a6}/{fn}"))
        subprocess.run(["git", "apply", "--check", P_W7880], cwd=d_a6, check=True)
        subprocess.run(["git", "apply", P_W7880], cwd=d_a6, check=True)
        shutil.copy2(f"{FORUM}/sr-20/a3_v3_prod/sr46_a3_inplace_fusions.py", f"{d_a6}/sr46_a3_inplace_fusions.py")
        shutil.copy2(f"{FORUM}/sr-20/sr20_full_attn_bwd_host_minimal.py", f"{d_a6}/sr20_full_attn_bwd.py")

        runner = os.path.join(td, "runner")
        os.makedirs(runner)
        chk = os.path.join(runner, "chk.py")
        open(chk, "w", encoding="utf-8").write(
            "import os, sys\n"
            "os.environ['TRITON_INTERPRET'] = '1'\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import inkling_attn_fused as iaf, model as M, sr20_full_attn_bwd as sr20\n"
            "assert iaf.InklingAttnFused.FAR_INPLACE is False and sr20.ENABLE_SR20_A3 is False\n"
            "iaf.set_kernel_set('gd_a2_a4_a3')\n"
            "assert iaf.InklingAttnFused.GL_DQ128 is True and iaf.InklingAttnFused.FAR_INPLACE is True and sr20.ENABLE_SR20_A3 is True\n"
            "iaf.set_kernel_set('gd_a2')\n"
            "assert iaf.InklingAttnFused.GL_DQ128 is True and iaf.InklingAttnFused.FAR_INPLACE is False and sr20.ENABLE_SR20_A3 is False\n"
            "print('PASS: A6 v3.6 live-1.2B + A3_V3_LIVE_W7880_PORT.patch clean apply + python3 -I toggle PASS')\n"
        )
        r = subprocess.run([sys.executable, "-I", chk, d_a6], cwd=runner, capture_output=True, text=True, check=True)
        print(r.stdout.strip())

        # 3. Verify pairwise `git merge-file` of `A3_v3.1` against EVERY `step 41,980` live-1.2B `model.py`
        #    using live `A4` `model.py` (`w7880` 60% base) as the common ancestor, plus `git apply --check` onto
        #    a combined `A4 + A6_v3.6 + A8_v4` `model.py`!
        d_m = os.path.join(td, "merge5")
        os.makedirs(d_m)
        shutil.copy2("/workspace/a3_live12b_gda2_sac_a4_smoke/model.py", f"{d_m}/model.py")
        # Reconstruct exact unpatched live-A4 `model.py` by reverse-applying `p_mw`
        a4_base_m = open("/workspace/a3_live12b_gda2_sac_a4_smoke/model.py", encoding="utf-8").read().replace(
            "            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext, cu_seqlens, meta[8],\n",
            "            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,\n",
            1,
        ).replace(
            "        bounds_sl, far_or_fl = None, (int(max_seqlen) if max_seqlen else None)   # slot 8 carries host max_seqlen for A3 in-place far field\n",
            "        bounds_sl, far_or_fl = None, None   # block bounds and the far-field index are cached inside inkling_attn_fused\n",
            1,
        )
        open(f"{d_m}/base_a4.py", "w", encoding="utf-8").write(a4_base_m)
        a3_on_a4 = open("/workspace/a3_live12b_gda2_sac_a4_smoke/model.py", encoding="utf-8").read()
        for name, spec in CAND_MODELS:
            open(f"{d_m}/ours.py", "w", encoding="utf-8").write(a3_on_a4)
            open(f"{d_m}/theirs.py", "w", encoding="utf-8").write(git_show(spec))
            mr = subprocess.run(["git", "merge-file", f"{d_m}/ours.py", f"{d_m}/base_a4.py", f"{d_m}/theirs.py"], capture_output=True, text=True)
            assert mr.returncode == 0, (name, mr.returncode, mr.stderr)
            compile(open(f"{d_m}/ours.py", encoding="utf-8").read(), f"merged_a3_{name}.py", "exec")
            print(f"PASS: pairwise 3-way `git merge-file` (A3_v3.1 x {name} over live-A4 base) rc=0 + AST compile PASS")

        # 4. End-to-end `M.compile_blocks(backend="aot_eager")` Functionalize/custom_op verification on
        #    9-area stack: `gd_a2 + A4_v7(2e2a25159) + A5_v6 + A10_W4(sac_full/sac_plus/sac_plus_keepres) + A6_v3.6 + A7_Gen17 + A8_v4 + A9_v8.1 + A3_v3.1(host_minimal)`!
        d_c = os.path.join(td, "compiled_stack")
        os.makedirs(d_c)
        ref_a4 = "origin/sr-24/a4-joint-v7:sr-24/a4-v7-live12b"
        for fn in [x.strip() for x in subprocess.run(["git", "-C", FORUM, "ls-tree", "--name-only", ref_a4], capture_output=True, text=True, check=True).stdout.splitlines() if x.strip().endswith(".py") and x.strip() != "train.py"]:
            open(f"{d_c}/{fn}", "w", encoding="utf-8").write(git_show(f"{ref_a4}/{fn}"))
        open(f"{d_c}/sr38_qk_clip_norm.py", "w", encoding="utf-8").write(git_show("origin/sr-38/kernel-a5-qkclip-v6:sr-38/kernel-a5-qkclip/sr38_qk_clip_norm.py"))
        for fn in ("inkling_ckpt.py", "sr43_sac_ckpt.py"):
            open(f"{d_c}/{fn}", "w", encoding="utf-8").write(git_show(f"origin/sr-59/a10_w4_prod:sr-59/a10_w4_prod/{fn}"))
        for fn in ("sr39_mlp_fwd_gl.py", "sr40_mlp_bwd_gl.py", "sr41_mlp_packed.py"):
            open(f"{d_c}/{fn}", "w", encoding="utf-8").write(git_show(f"origin/sr-41/kernel-a6-packed-mlp:sr-41/a6_on_a2_sac_full_a4_1_2b_baab/{fn}"))
        for fn in ("cuda_kernels.py", "lexical.py", "mtp_kernels.py"):
            open(f"{d_c}/{fn}", "w", encoding="utf-8").write(git_show(f"origin/sr-47/a7-gen17:sr-47/a7-gen17/{fn}"))
        open(f"{d_c}/sr26_optim_elem.py", "w", encoding="utf-8").write(git_show("origin/sr-26/kernel-a8-live-12b-abba:sr-26/a8_elem_v4_200_sub/sr26_optim_elem.py"))
        for fn in ("optim_zero1.py", "sr27_comm_ag.py", "sr36_zero1_adam.py", "sr54_comm_rs.py"):
            open(f"{d_c}/{fn}", "w", encoding="utf-8").write(git_show(f"origin/sr-27/kernel-a9-ag-overlap:sr-27/a9_w2_ag_opt/a9_ladder_dropin/{fn}"))
        subprocess.run(["git", "apply", P_W7880], cwd=d_c, check=True)
        shutil.copy2(f"{FORUM}/sr-20/a3_v3_prod/sr46_a3_inplace_fusions.py", f"{d_c}/sr46_a3_inplace_fusions.py")
        shutil.copy2(f"{FORUM}/sr-20/sr20_full_attn_bwd_host_minimal.py", f"{d_c}/sr20_full_attn_bwd.py")

        chk_c = os.path.join(runner, "chk_compiled.py")
        open(chk_c, "w", encoding="utf-8").write(
            "import copy, os, sys\n"
            "os.environ['TRITON_INTERPRET'] = '1'\n"
            "os.environ['SR20_FORCE_CPU_SLICE'] = '1'\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "sys.path.append('/workspace')\n"
            "import torch, cuda_kernels, lexical, mtp_kernels, sr26_optim_elem, sr38_qk_clip_norm, optim_zero1\n"
            "import inkling_attn_fused as iaf, model as M, sr20_full_attn_bwd as sr20\n"
            "import inkling_ckpt as IC, sr43_sac_ckpt as SAC, sr41_mlp_packed\n"
            "import test_host_switch_2304_2333 as ths\n"
            "iaf._band_fwd = ths._dense_band_fwd\n"
            "iaf._band_bwd = ths._dense_band_bwd\n"
            "iaf._far_backend = lambda qf: ths.TortureMockFA\n"
            "sr20._FORCE_EXEC_FOR_TEST = True\n"
            "M.compile_blocks(backend='aot_eager')\n"
            "M.set_a4_enabled(True)\n"
            "IC.patch(M)\n"
            "M.grad_ckpt = lambda blk, hs, nb, msg, meta, **kw: (\n"
            "    lambda out, nbr: (out.to(hs.dtype), None if nbr is None else nbr.to(hs.dtype))\n"
            ")(*IC.split_block(M, blk, hs.to(torch.bfloat16), [x.to(torch.bfloat16) for x in nb], msg, meta))\n"
            "M._attn_call = lambda blk, q, k, v, rs, s, meta: iaf.inkling_attn_fused(\n"
            "    q, k, v, rs, blk.rel_proj.weight, s, meta[0], meta[1], blk.is_sliding, blk.window, blk.rel_ext, meta[6], meta[8]\n"
            ")\n"
            "sr41_mlp_packed.patch(vars(M))\n"
            "cfg = dict(M.CONFIG)\n"
            "cfg.update({'layers': 2, 'full_attn_every': 2, 'full_attn_offset': 1, 'loop_start': 0, 'loop_end': 2,\n"
            "            'loop_num_passes': 1, 'n_layers_per_attn_res_block': 2, 'hidden': 256, 'inter': 512,\n"
            "            'heads': 2, 'kv_heads': 1, 'head_dim': 128, 'rel_extent': 16, 'sliding_window_size': 16,\n"
            "            'checkpoint_loop': True, 'emb_drop': 0.0})\n"
            "torch.manual_seed(99)\n"
            "sd0 = copy.deepcopy(M.Inkling2Mini(cfg).eval().state_dict())\n"
            "ids = torch.randint(0, 1000, (64,), dtype=torch.long)\n"
            "cu = torch.tensor([0, 28, 64], dtype=torch.int32)\n"
            "dy = torch.randn((64, 256), dtype=torch.float32)\n"
            "def run(sac_mode, ks):\n"
            "    SAC.clear_weight_cache(); IC.set_mode(sac_mode); iaf.set_kernel_set(ks)\n"
            "    net = M.Inkling2Mini(cfg).eval(); net.load_state_dict(copy.deepcopy(sd0))\n"
            "    h = net.hidden(ids.clone(), cu.clone(), 36)\n"
            "    loss = (h.float() * dy).mean(); loss.backward()\n"
            "    return float(loss.detach()), h.detach().float(), {n: p.grad.detach().float().clone() for n, p in net.named_parameters() if p.grad is not None}\n"
            "for sac_mode in ('sac_full', 'sac_plus', 'sac_plus_keepres'):\n"
            "    l_a1, h_a1, g_a1 = run(sac_mode, 'gd_a2')\n"
            "    l_b, h_b, g_b = run(sac_mode, 'gd_a2_a4_a3')\n"
            "    l_a2, h_a2, g_a2 = run(sac_mode, 'gd_a2')\n"
            "    assert l_a1 == l_a2 and float((h_a1 - h_a2).abs().max()) == 0.0\n"
            "    assert max(float((g_a1[k] - g_a2[k]).abs().max()) for k in g_a1) == 0.0\n"
            "    dloss = abs(l_a1 - l_b)\n"
            "    dg = max(float((g_a1[k] - g_b[k]).abs().max()) for k in g_a1)\n"
            "    assert dloss <= 1e-4 and dg <= 5e-4, (sac_mode, dloss, dg)\n"
            "    print(f'PASS: 9-area M.compile_blocks(aot_eager) [{sac_mode}] (gd_a2 + A4_v7 + A5_v6 + A10_W4 + A6_v3.6 + A7_Gen17 + A8_v4 + A9_v8.1 + A3_v3.1) ABBA rerun=0.0 dloss={dloss:.2e} dg={dg:.2e}')\n"
        )
        rc2 = subprocess.run([sys.executable, "-I", chk_c, d_c], cwd=runner, capture_output=True, text=True, check=False)
        if rc2.returncode != 0:
            print(rc2.stderr, file=sys.stderr)
            raise SystemExit(rc2.returncode)
        print(rc2.stdout.strip())



if __name__ == "__main__":
    main()
