"""Verify `sr-20/A3_V3_HOST_PORT.patch` across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`):
  1. Rule 12(e) exact `state_dict()` keys, shapes, and dtypes (`290, 290, 574, 432`) vs stock `v1_130m`.
  2. O(1) deterministic Hopper fwd & bwd plan dispatch across `130m`, `300m`, `520m`, `1_2b` x `(single, s0m0, s0m1, s0m2)`.
  3. Suffix-mutation `causal_check == 0.0` (including mutated suffix EOS `cu_seqlens` + poisoned `_a11_preseed`) under `no_grad()` & `inference_mode()` across all 4 head/GQA geometries with `gd_a2_a3` active.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

V1_DIR = "/opt/start/mainline/v1_130m"
FORUM = "/dev/shm/sr20_forum_git"
A3_PROD = "/dev/shm/sr20_forum_git/sr-20/a3_v3_prod"
PATCH_OUT = "/dev/shm/sr20_forum_git/sr-20/A3_V3_HOST_PORT.patch"


def git_show(spec: str) -> str:
    return subprocess.run(["git", "-C", FORUM, "show", spec], capture_output=True, text=True, check=True).stdout


def git_ls(spec: str) -> list[str]:
    out = subprocess.run(["git", "-C", FORUM, "ls-tree", "--name-only", spec], capture_output=True, text=True, check=True).stdout
    return [x.strip() for x in out.splitlines() if x.strip()]


def main() -> None:
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        patched = os.path.join(td, "patched_all4")
        os.makedirs(patched, exist_ok=False)
        for fn in os.listdir(V1_DIR):
            p = os.path.join(V1_DIR, fn)
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(patched, fn))
        for fn in git_ls("origin/sr-53/a2-joint:sr-53/a2-joint"):
            if fn.endswith(".py") and fn not in ("train.py", "hd128_a2_verify.py"):
                with open(os.path.join(patched, fn), "w", encoding="utf-8") as f:
                    f.write(git_show(f"origin/sr-53/a2-joint:sr-53/a2-joint/{fn}"))
        subprocess.run(["git", "apply", "--check", PATCH_OUT], cwd=patched, check=True)
        subprocess.run(["git", "apply", PATCH_OUT], cwd=patched, check=True)
        for fn in ("sr46_a3_inplace_fusions.py", "sr20_full_attn_bwd.py"):
            shutil.copy2(os.path.join(A3_PROD, fn), os.path.join(patched, fn))

        runner = os.path.join(td, "runner")
        os.makedirs(runner, exist_ok=False)
        chk = os.path.join(runner, "chk_all4.py")
        with open(chk, "w", encoding="utf-8") as f:
            f.write(
                "import importlib.util, os, sys\n"
                "os.environ['TRITON_INTERPRET'] = '1'\n"
                "os.environ['SR20_FORCE_CPU_SLICE'] = '1'\n"
                "patched_dir, v1_dir = sys.argv[1], sys.argv[2]\n"
                "sys.path.insert(0, patched_dir)\n"
                "sys.path.append('/workspace')\n"
                "import torch\n"
                "import inkling_attn_fused as iaf, model as M, sr20_full_attn_bwd as sr20\n"
                "import test_host_switch_2304_2333 as ths\n"
                "\n"
                "# 1. Rule 12(e) state_dict keys/shapes/dtypes across all 4 ladder shapes\n"
                "spec_v1 = importlib.util.spec_from_file_location('v1_model_ref', os.path.join(v1_dir, 'model.py'))\n"
                "M_v1 = importlib.util.module_from_spec(spec_v1)\n"
                "spec_v1.loader.exec_module(M_v1)\n"
                "SHAPES = {\n"
                "    '130m': (dict(layers=12, loop_start=4, loop_end=8, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, checkpoint_loop=False), 290),\n"
                "    '300m': (dict(layers=12, loop_start=4, loop_end=8, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, checkpoint_loop=False), 290),\n"
                "    '520m': (dict(layers=24, loop_start=8, loop_end=16, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, checkpoint_loop=False), 574),\n"
                "    '1_2b': (dict(layers=18, loop_start=6, loop_end=12, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, checkpoint_loop=True), 432),\n"
                "}\n"
                "for sz, (ov, exp_n) in SHAPES.items():\n"
                "    c1 = dict(M_v1.CONFIG); c1.update(ov)\n"
                "    c2 = dict(M.CONFIG); c2.update(ov)\n"
                "    with torch.device('meta'):\n"
                "        sd1 = M_v1.Inkling2Mini(c1).state_dict()\n"
                "        sd2 = M.Inkling2Mini(c2).state_dict()\n"
                "    assert len(sd2) == exp_n, (sz, len(sd2), exp_n)\n"
                "    assert list(sd1.keys()) == list(sd2.keys()), sz\n"
                "    assert [(v.shape, v.dtype) for v in sd1.values()] == [(v.shape, v.dtype) for v in sd2.values()], sz\n"
                "print('PASS: Rule 12(e) exact state_dict keys/shapes/dtypes across 130m(290), 300m(290), 520m(574), 1_2b(432)')\n"
                "\n"
                "# 2. O(1) deterministic Hopper fwd & bwd plan dispatch across all 4 ladder shapes\n"
                "class _MockQ:\n"
                "    is_cuda = True\n"
                "    dtype = torch.bfloat16\n"
                "    device = torch.device('cpu')\n"
                "    def __init__(self, shape):\n"
                "        self.shape = shape\n"
                "orig_hop = sr20._is_hopper_dev\n"
                "sr20._is_hopper_dev = lambda _d: True\n"
                "sr20._FWD_PLAN_CACHE.clear(); sr20._BWD_PLAN_CACHE.clear()\n"
                "t0 = torch.zeros(1)\n"
                "for sz, (ov, _) in SHAPES.items():\n"
                "    H, KV, HD = ov['heads'], ov['kv_heads'], ov['head_dim']\n"
                "    q_m, k_m = _MockQ((32768, H, HD)), _MockQ((32768, KV, HD))\n"
                "    fp_s = sr20._pick_inplace_fwd_plan(object(), None, (), q_m, k_m, k_m, t0, t0, t0, None, 31744, -1, 1024, None, True, partb_fused=True, need_bwd=True)\n"
                "    fp_ng = sr20._pick_inplace_fwd_plan(object(), None, (), q_m, k_m, k_m, t0, t0, t0, None, 31744, -1, 1024, None, True, partb_fused=True, need_bwd=False)\n"
                "    bp_s = sr20._pick_inplace_bwd_plan(object(), None, (), q_m, q_m, k_m, k_m, q_m, t0, t0, t0, t0, 31744, -1, 1024, True, partb_fused=True)\n"
                "    bp_m1 = sr20._pick_inplace_bwd_plan(object(), None, (), q_m, q_m, k_m, k_m, q_m, t0, t0, t0, t0, 8192, -1, 1024, False, partb_fused=True)\n"
                "    bp_m2 = sr20._pick_inplace_bwd_plan(object(), None, (), q_m, q_m, k_m, k_m, q_m, t0, t0, t0, t0, 20000, -1, 1024, False, partb_fused=True)\n"
                "    assert fp_ng == (False, 0, 'varlen_b1')\n"
                "    exp_fp_s = (False, 0, 'b1_4d' if (HD <= 64 and (H // KV) != 3) else 'varlen_b1')\n"
                "    exp_bp_s = (False, 0, 'b1_4d' if HD >= 128 else 'varlen_b1')\n"
                "    exp_bp_m1 = (False, 0, 'varlen_b1') if HD >= 128 else (True, 0 if (132 % H == 0) else 8, 'varlen_b1')\n"
                "    assert fp_s == exp_fp_s and bp_s == exp_bp_s and bp_m1 == exp_bp_m1 and bp_m2 == (False, 0, 'varlen_b1'), (sz, fp_s, bp_s, bp_m1, bp_m2)\n"
                "sr20._is_hopper_dev = orig_hop\n"
                "print('PASS: O(1) Hopper fwd & bwd plan dispatch exact across 130m, 300m, 520m, 1_2b')\n"
                "\n"
                "# 3. Suffix-mutation + poisoned _a11_preseed causal_check == 0.0 under no_grad & inference_mode across all 4 geometries\n"
                "iaf._band_fwd = ths._dense_band_fwd\n"
                "iaf._band_bwd = ths._dense_band_bwd\n"
                "iaf._far_backend = lambda qf: ths.TortureMockFA\n"
                "sr20._FORCE_EXEC_FOR_TEST = True\n"
                "M.configure_kernel_set('gd_a2_a3')\n"
                "for sz, (ov, _) in SHAPES.items():\n"
                "    H, KV, HD = ov['heads'], ov['kv_heads'], ov['head_dim']\n"
                "    torch.manual_seed(91)\n"
                "    N, p_cut, rel_ext = 64, 28, 16\n"
                "    q1 = torch.randn((N, H, HD), dtype=torch.bfloat16)\n"
                "    k1 = torch.randn((N, KV, HD), dtype=torch.bfloat16)\n"
                "    v1 = torch.randn((N, KV, HD), dtype=torch.bfloat16)\n"
                "    r1 = torch.randn((N, H, 16), dtype=torch.bfloat16)\n"
                "    P = torch.randn((rel_ext, 16), dtype=torch.float32)\n"
                "    s1 = torch.randn((N, H), dtype=torch.float32)\n"
                "    cu1 = torch.tensor([0, N], dtype=torch.int32)\n"
                "    ds1, de1, *_ = M.build_doc_meta(cu1, N, 1024, 0.5)\n"
                "    q2, k2, v2, r2, s2 = q1.clone(), k1.clone(), v1.clone(), r1.clone(), s1.clone()\n"
                "    q2[p_cut:] = torch.randn_like(q2[p_cut:])\n"
                "    k2[p_cut:] = torch.randn_like(k2[p_cut:])\n"
                "    v2[p_cut:] = torch.randn_like(v2[p_cut:])\n"
                "    r2[p_cut:] = torch.randn_like(r2[p_cut:])\n"
                "    s2[p_cut:] = torch.randn_like(s2[p_cut:])\n"
                "    cu2 = torch.tensor([0, 36, 50, N], dtype=torch.int32)\n"
                "    cu2._a11_preseed = {'N': N, 'rel_ext': rel_ext, 'mx': 36, 'far_mx': 20, 'tot': 20}\n"
                "    ds2, de2, *_ = M.build_doc_meta(cu2, N, 1024, 0.5)\n"
                "    for ctx_fn in (torch.no_grad, torch.inference_mode):\n"
                "        with ctx_fn():\n"
                "            o1 = iaf.inkling_attn_fused(q1, k1, v1, r1, P, s1, ds1, de1, False, 32, rel_ext, cu1, N)\n"
                "            o2 = iaf.inkling_attn_fused(q2, k2, v2, r2, P, s2, ds2, de2, False, 32, rel_ext, cu2, 36)\n"
                "            diff = float((o1[:p_cut].float() - o2[:p_cut].float()).abs().max())\n"
                "            assert diff == 0.0, (sz, ctx_fn, diff)\n"
                "print('PASS: causal_check == 0.0 (mutated suffix tokens + EOS + poisoned _a11_preseed) across all 4 geometries')\n"
            )
        p_chk = subprocess.run([sys.executable, "-I", chk, patched, V1_DIR], cwd=runner, capture_output=True, text=True, check=False)
        if p_chk.returncode != 0:
            print(p_chk.stderr, file=sys.stderr)
            raise SystemExit(p_chk.returncode)
        print(p_chk.stdout.strip())


if __name__ == "__main__":
    main()
