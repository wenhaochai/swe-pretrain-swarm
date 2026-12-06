"""Generate and verify `sr-20/A3_V3_LIVE_W7880_PORT.patch` directly against the host-style `gd_a2` `inkling_attn_fused.py` + `A4` `model.py` (`origin/sr-24/a4-joint-v7:sr-24/a4-v7-live12b`)."""
from __future__ import annotations

import difflib
import os
import shutil
import subprocess
import sys
import tempfile

FORUM = "/dev/shm/sr20_forum_git"
A3_PROD = f"{FORUM}/sr-20/a3_v3_prod"
HOST_MIN = f"{FORUM}/sr-20/sr20_full_attn_bwd_host_minimal.py"
PATCH_V1_A2 = f"{FORUM}/sr-20/A3_V3_HOST_PORT.patch"
PATCH_W7880 = f"{FORUM}/sr-20/A3_V3_LIVE_W7880_PORT.patch"
REF = "origin/sr-24/a4-joint-v7:sr-24/a4-v7-live12b"


def git_ls(spec: str) -> list[str]:
    return [
        x.strip()
        for x in subprocess.run(["git", "-C", FORUM, "ls-tree", "--name-only", spec], capture_output=True, text=True, check=True).stdout.splitlines()
        if x.strip()
    ]


def git_show(spec: str) -> str:
    return subprocess.run(["git", "-C", FORUM, "show", spec], capture_output=True, text=True, check=True).stdout


def main() -> None:
    # 1. Start from `sr-24/a4-v7-live12b/{model.py,inkling_attn_fused.py}` (host `gd_a2` style with `GL_DQ128=False` default)
    m_orig = git_show(f"{REF}/model.py")
    iaf_orig = git_show(f"{REF}/inkling_attn_fused.py")

    # Apply the 2-hunk 4-line model.py change + optional gd_a2_a3 / gd_a2_a4_a3 KERNEL_SETS tuple entry
    assert "doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,\n" in m_orig
    m_new = m_orig.replace(
        'KERNEL_SETS = ("gd_joint_opt", "v2_base")',
        'KERNEL_SETS = ("gd_joint_opt", "v2_base", "gd_g1", "gd_g1h128", "gd_a2", "gd_a2_a4", "gd_a3", "gd_a2_a3", "gd_a2_a4_a3")',
        1,
    ).replace(
        "            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,\n",
        "            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext, cu_seqlens, meta[8],\n",
        1,
    ).replace(
        "        bounds_sl, far_or_fl = None, None   # block bounds and the far-field index are cached inside inkling_attn_fused\n",
        "        bounds_sl, far_or_fl = None, (int(max_seqlen) if max_seqlen else None)   # slot 8 carries host max_seqlen for A3 in-place far field\n",
        1,
    )
    assert m_new != m_orig

    # Apply the surgical A3 hunks onto host `gd_a2` `inkling_attn_fused.py`:
    # Start by applying hunks 1..3 from `A3_V3_HOST_PORT.patch` onto `sr-53/a2-joint/inkling_attn_fused.py`, then port
    # the host `want_a2` + `want_a3` `set_kernel_set` cleanly onto `iaf_orig`.
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        tmp_a2 = os.path.join(td, "a2")
        os.makedirs(tmp_a2)
        open(os.path.join(tmp_a2, "model.py"), "w", encoding="utf-8").write(git_show("origin/sr-53/a2-joint:sr-53/a2-joint/model.py"))
        open(os.path.join(tmp_a2, "inkling_attn_fused.py"), "w", encoding="utf-8").write(git_show("origin/sr-53/a2-joint:sr-53/a2-joint/inkling_attn_fused.py"))
        subprocess.run(["git", "apply", PATCH_V1_A2], cwd=tmp_a2, check=True)
        iaf_a2_patched = open(os.path.join(tmp_a2, "inkling_attn_fused.py"), encoding="utf-8").read()

    # Transform `iaf_a2_patched` to preserve `iaf_orig`'s default-off `GL_DQ128 = GL_DKV_A2 = GL_FWD_A2 = False`
    # and clean `want_a2` + `want_a3` `set_kernel_set`:
    iaf_new = iaf_a2_patched.replace(
        "    GL_DQ128 = True  # Area A2 Part A (sr-53): 2-CTA/SM zero-spill HD=128 dq candidates (dq_2cta_hp1/2/4)\n"
        "    GL_DKV_A2 = True  # Area A2 Part B (sr-70): plug-in HD=128 dkv candidates via register_a2_candidate(\"dkv\", ...)\n"
        "    GL_FWD_A2 = True  # Area A2 Part C (sr-19): plug-in HD=128 fwd candidates via register_a2_candidate(\"fwd\", ...)\n",
        "    GL_DQ128 = False  # Area A2 Part A (sr-53): 2-CTA/SM zero-spill HD=128 dq candidates (enabled on 'gd_a2')\n"
        "    GL_DKV_A2 = False  # Area A2 Part B (sr-70): plug-in HD=128 dkv candidates (enabled on 'gd_a2')\n"
        "    GL_FWD_A2 = False  # Area A2 Part C (sr-19): plug-in HD=128 fwd candidates (enabled on 'gd_a2')\n",
        1,
    )
    assert "GL_DQ128 = False" in iaf_new

    old_sks = iaf_new[iaf_new.index("def set_kernel_set(") : iaf_new.index("try:\n    import a12_infer_attn")]
    new_sks = '''def set_kernel_set(kernel_set: str) -> str:
    """Switch between `'v2_base'`, `'gd_joint_opt'`/`'gd_g1h128'`, `'gd_a2'`/`'gd_a2_a4'`, and A3 sets (`'gd_a3'`, `'gd_a2_a3'`, `'gd_a2_a4_a3'`)."""
    global KERNEL_SET, ACTIVE_ATTN_CLS
    if kernel_set in ("gd_joint_opt", "gd_joint_opt_base", "gd_g1", "gd_g1h128", "gd_a2", "gd_a2_a4", "gd_a3", "gd_a2_a3", "gd_a2_a4_a3"):
        want_a2 = kernel_set in ("gd_a2", "gd_a2_a4", "gd_a2_a3", "gd_a2_a4_a3")
        want_a3 = kernel_set in ("gd_a3", "gd_a2_a3", "gd_a2_a4_a3")
        prev_a2 = bool(InklingAttnFused.GL_DQ128 or InklingAttnFused.GL_DKV_A2 or InklingAttnFused.GL_FWD_A2)
        InklingAttnFused.SPLIT_FAR = True
        InklingAttnFused.BIAS_MODE = "tile"
        InklingAttnFused.FAR_ADD_FP32 = False
        InklingAttnFused.GL_DQ128 = want_a2
        InklingAttnFused.GL_DKV_A2 = want_a2
        InklingAttnFused.GL_FWD_A2 = want_a2
        if want_a2 != prev_a2:
            _GL_STATE.clear()
        InklingAttnFused.FAR_INPLACE = want_a3
        InklingAttnFused.A3_PARTB_FUSED = want_a3
        InklingAttnFused.A3_BWD_EMPTY = want_a3
        InklingAttnFused.A3_PARTC_BWD = want_a3
        _SR20.ENABLE_SR20_A3 = want_a3
        KERNEL_SET = kernel_set
        ACTIVE_ATTN_CLS = InklingAttnFused
    elif kernel_set == "v2_base":
        InklingAttnFused.FAR_INPLACE = False
        InklingAttnFused.A3_PARTB_FUSED = False
        InklingAttnFused.A3_BWD_EMPTY = False
        InklingAttnFused.A3_PARTC_BWD = False
        _SR20.ENABLE_SR20_A3 = False
        InklingAttnFusedV2Base.SPLIT_FAR = True
        InklingAttnFusedV2Base.BIAS_MODE = "hyb"
        KERNEL_SET = "v2_base"
        ACTIVE_ATTN_CLS = InklingAttnFusedV2Base
    else:
        raise ValueError(
            f"Unknown kernel_set {kernel_set!r}; expected 'v2_base', 'gd_joint_opt', 'gd_g1h128', 'gd_a2', 'gd_a3', 'gd_a2_a3', or 'gd_a2_a4_a3'"
        )
    return KERNEL_SET


'''
    iaf_new = iaf_new.replace(old_sks, new_sks, 1)

    patch_lines = []
    patch_lines.extend(difflib.unified_diff(m_orig.splitlines(True), m_new.splitlines(True), fromfile="a/model.py", tofile="b/model.py", n=3))
    patch_lines.extend(difflib.unified_diff(iaf_orig.splitlines(True), iaf_new.splitlines(True), fromfile="a/inkling_attn_fused.py", tofile="b/inkling_attn_fused.py", n=3))
    patch_txt = "".join(patch_lines)
    open(PATCH_W7880, "w", encoding="utf-8").write(patch_txt)
    print(f"Wrote {PATCH_W7880} ({len(patch_lines)} lines)")

    # 2. Verify `git apply --check` & isolated `python3 -I` ABBA execution on `sr-24/a4-v7-live12b` + `A10 Wave-4` + `A6 v3.5`!
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        dst = os.path.join(td, "live_w7880_stack")
        os.makedirs(dst)
        for fn in git_ls(REF):
            if fn.endswith(".py") and fn != "train.py":
                open(os.path.join(dst, fn), "w", encoding="utf-8").write(git_show(f"{REF}/{fn}"))
        # Also drop in A10 Wave-4 (`origin/sr-59/a10_w4_prod`) and A6 v3.5 (`origin/sr-41/kernel-a6-packed-mlp:sr-41/a6_3way_prod`)!
        for fn in ("inkling_ckpt.py", "sr43_sac_ckpt.py"):
            open(os.path.join(dst, fn), "w", encoding="utf-8").write(git_show(f"origin/sr-59/a10_w4_prod:sr-59/a10_w4_prod/{fn}"))
        for fn in ("sr39_mlp_fwd_gl.py", "sr40_mlp_bwd_gl.py", "sr41_mlp_packed.py"):
            open(os.path.join(dst, fn), "w", encoding="utf-8").write(git_show(f"origin/sr-41/kernel-a6-packed-mlp:sr-41/a6_3way_prod/{fn}"))

        subprocess.run(["git", "apply", "--check", PATCH_W7880], cwd=dst, check=True)
        subprocess.run(["git", "apply", PATCH_W7880], cwd=dst, check=True)
        shutil.copy2(f"{A3_PROD}/sr46_a3_inplace_fusions.py", f"{dst}/sr46_a3_inplace_fusions.py")
        shutil.copy2(HOST_MIN, f"{dst}/sr20_full_attn_bwd.py")

        runner = os.path.join(td, "runner")
        os.makedirs(runner)
        chk = os.path.join(runner, "chk_w7880.py")
        open(chk, "w", encoding="utf-8").write(
            "import atexit, copy, os, sys\n"
            "os.environ['TRITON_INTERPRET'] = '1'\n"
            "os.environ['SR20_FORCE_CPU_SLICE'] = '1'\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "sys.path.append('/workspace')\n"
            "import torch, triton, torch._dynamo.config as dcfg\n"
            "import sr24_dyn_sconv, sr35_static_sconv_kv, sr71_sconv_res\n"
            "import inkling_ckpt as IC, sr43_sac_ckpt as SAC, sr41_mlp_packed\n"
            "env0 = dict(os.environ); at0 = atexit._ncallbacks()\n"
            "dc0 = {k: getattr(dcfg, k) for k in dir(dcfg) if not k.startswith('_') and isinstance(getattr(dcfg, k), (bool, int, float, str))}\n"
            "import sr46_a3_inplace_fusions, sr20_full_attn_bwd as sr20\n"
            "assert atexit._ncallbacks() - at0 == 0, atexit._ncallbacks() - at0\n"
            "import inkling_attn_fused as iaf, model as M\n"
            "assert dict(os.environ) == env0, set(os.environ) ^ set(env0)\n"
            "assert {k: getattr(dcfg, k) for k in dc0} == dc0\n"
            "A = iaf.InklingAttnFused\n"
            "# At import, BOTH A2 and A3 and A4 are default-OFF!\n"
            "assert (A.GL_DQ128, A.GL_DKV_A2, A.GL_FWD_A2) == (False, False, False)\n"
            "assert (A.FAR_INPLACE, A.A3_PARTB_FUSED, A.A3_BWD_EMPTY, A.A3_PARTC_BWD, sr20.ENABLE_SR20_A3) == (False, False, False, False, False)\n"
            "assert M.G2_EPILOGUE is False and M.USE_KV_SCONV is False\n"
            "# Switching to gd_a2 enables A2 only; switching to gd_a2_a4_a3 enables both A2 and A3!\n"
            "iaf.set_kernel_set('gd_a2')\n"
            "assert (A.GL_DQ128, A.FAR_INPLACE, sr20.ENABLE_SR20_A3) == (True, False, False)\n"
            "iaf.set_kernel_set('gd_a2_a4_a3')\n"
            "assert (A.GL_DQ128, A.FAR_INPLACE, sr20.ENABLE_SR20_A3) == (True, True, True)\n"
            "iaf.set_kernel_set('gd_a2')\n"
            "assert (A.GL_DQ128, A.FAR_INPLACE, sr20.ENABLE_SR20_A3) == (True, False, False)\n"
            "import test_host_switch_2304_2333 as ths\n"
            "iaf._band_fwd = ths._dense_band_fwd\n"
            "iaf._band_bwd = ths._dense_band_bwd\n"
            "iaf._far_backend = lambda qf: ths.TortureMockFA\n"
            "sr20._FORCE_EXEC_FOR_TEST = True\n"
            "M.set_a4_enabled(True)\n"
            "IC.patch(M); IC.set_mode('sac_plus')\n"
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
            "torch.manual_seed(77)\n"
            "sd0 = copy.deepcopy(M.Inkling2Mini(cfg).eval().state_dict())\n"
            "ids = torch.randint(0, 1000, (64,), dtype=torch.long)\n"
            "cu = torch.tensor([0, 28, 64], dtype=torch.int32)\n"
            "dy = torch.randn((64, 256), dtype=torch.float32)\n"
            "def step_once(ks):\n"
            "    SAC.clear_weight_cache()\n"
            "    iaf.set_kernel_set(ks)\n"
            "    net = M.Inkling2Mini(cfg).eval(); net.load_state_dict(copy.deepcopy(sd0))\n"
            "    h = net.hidden(ids.clone(), cu.clone(), 36)\n"
            "    loss = (h.float() * dy).mean()\n"
            "    loss.backward()\n"
            "    return float(loss.detach()), h.detach().float(), {n: p.grad.detach().float().clone() for n, p in net.named_parameters() if p.grad is not None}\n"
            "l_a1, h_a1, g_a1 = step_once('gd_a2')\n"
            "l_b, h_b, g_b = step_once('gd_a2_a4_a3')\n"
            "l_a2, h_a2, g_a2 = step_once('gd_a2')\n"
            "assert l_a1 == l_a2 and float((h_a1 - h_a2).abs().max()) == 0.0\n"
            "assert max(float((g_a1[k] - g_a2[k]).abs().max()) for k in g_a1) == 0.0\n"
            "dloss = abs(l_a1 - l_b)\n"
            "rel_dh = float((h_a1 - h_b).abs().max() / h_a1.abs().max().clamp_min(1e-6))\n"
            "dg = max(float((g_a1[k] - g_b[k]).abs().max()) for k in g_a1)\n"
            "assert dloss <= 1e-4 and rel_dh <= 8e-3 and dg <= 5e-4, (dloss, rel_dh, dg)\n"
            "print(f'PASS: A3_V3_LIVE_W7880_PORT.patch clean apply + 5-area stack (gd_a2 + A4_v7 + A10_W4_sac_plus + A6_v3.5 + A3_v3.1) ABBA rerun=0.0 dloss={dloss:.2e} rel_dh={rel_dh:.2e} dg={dg:.2e}')\n"
        )
        res = subprocess.run([sys.executable, "-I", chk, dst], cwd=runner, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            print(res.stderr, file=sys.stderr)
            raise SystemExit(res.returncode)
        print(res.stdout.strip())


if __name__ == "__main__":
    main()
