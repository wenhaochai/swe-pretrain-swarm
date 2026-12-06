"""Verify `sr-20/sr20_full_attn_bwd_host_minimal.py` is a `0.0-ULP` drop-in replacement for `sr-20/a3_v3_prod/sr20_full_attn_bwd.py`."""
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
HOST_MIN = "/dev/shm/sr20_forum_git/sr-20/sr20_full_attn_bwd_host_minimal.py"


def git_show(spec: str) -> str:
    return subprocess.run(["git", "-C", FORUM, "show", spec], capture_output=True, text=True, check=True).stdout


def git_ls(spec: str) -> list[str]:
    out = subprocess.run(["git", "-C", FORUM, "ls-tree", "--name-only", spec], capture_output=True, text=True, check=True).stdout
    return [x.strip() for x in out.splitlines() if x.strip()]


def build_dir(dst: str, partc_src: str) -> None:
    os.makedirs(dst, exist_ok=False)
    for fn in os.listdir(V1_DIR):
        p = os.path.join(V1_DIR, fn)
        if os.path.isfile(p):
            shutil.copy2(p, os.path.join(dst, fn))
    for fn in git_ls("origin/sr-53/a2-joint:sr-53/a2-joint"):
        if fn.endswith(".py") and fn not in ("train.py", "hd128_a2_verify.py"):
            with open(os.path.join(dst, fn), "w", encoding="utf-8") as f:
                f.write(git_show(f"origin/sr-53/a2-joint:sr-53/a2-joint/{fn}"))
    subprocess.run(["git", "apply", "--check", PATCH_OUT], cwd=dst, check=True)
    subprocess.run(["git", "apply", PATCH_OUT], cwd=dst, check=True)
    shutil.copy2(os.path.join(A3_PROD, "sr46_a3_inplace_fusions.py"), os.path.join(dst, "sr46_a3_inplace_fusions.py"))
    shutil.copy2(partc_src, os.path.join(dst, "sr20_full_attn_bwd.py"))


def main() -> None:
    n_lines_prod = sum(1 for _ in open(os.path.join(A3_PROD, "sr20_full_attn_bwd.py"), encoding="utf-8"))
    n_lines_min = sum(1 for _ in open(HOST_MIN, encoding="utf-8"))
    print(f"Line count: prod={n_lines_prod} -> host_minimal={n_lines_min} (-{100.0*(1 - n_lines_min/n_lines_prod):.1f}%)")

    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        dir_prod = os.path.join(td, "prod")
        dir_min = os.path.join(td, "host_min")
        build_dir(dir_prod, os.path.join(A3_PROD, "sr20_full_attn_bwd.py"))
        build_dir(dir_min, HOST_MIN)

        # 1. Run official preflight.py on host_minimal workspace (activating gd_a2_a3 for preflight torture tests!)
        dir_min_pf = os.path.join(td, "host_min_pf")
        shutil.copytree(dir_min, dir_min_pf)
        iaf_pf = os.path.join(dir_min_pf, "inkling_attn_fused.py")
        txt_pf = open(iaf_pf, encoding="utf-8").read()
        # Enable the 4 flags + ENABLE_SR20_A3 in preflight copy so preflight tests active A3 v3.1 + host_minimal Part C
        for flag in ("FAR_INPLACE", "A3_PARTB_FUSED", "A3_BWD_EMPTY", "A3_PARTC_BWD"):
            txt_pf = txt_pf.replace(f"{flag} = False", f"{flag} = True", 1)
        open(iaf_pf, "w", encoding="utf-8").write(txt_pf)
        sr20_pf = os.path.join(dir_min_pf, "sr20_full_attn_bwd.py")
        open(sr20_pf, "w", encoding="utf-8").write(
            open(sr20_pf, encoding="utf-8").read().replace("ENABLE_SR20_A3: bool = False", "ENABLE_SR20_A3: bool = True", 1)
        )
        env_pf = dict(os.environ)
        env_pf["TMPDIR"] = "/dev/shm"
        pf = subprocess.run([sys.executable, "-I", "/opt/start/tools/preflight.py", "--nanotb-root", "/dev/shm/sr20_task_compat", dir_min_pf], env=env_pf, capture_output=True, text=True, check=False)
        if pf.returncode != 0:
            print(pf.stdout)
            print(pf.stderr, file=sys.stderr)
            raise SystemExit(pf.returncode)
        print("PASS: preflight.py 10/10 on gd_a2 + A3_V3_HOST_PORT.patch + sr20_full_attn_bwd_host_minimal.py")

        # 1b. Also verify drop-in compatibility with @sr-46's `origin/sr-46/a3-inplace-partb:sr-46/a3_host_port/` (`FA3_DETERMINISTIC` + `set_a3_enabled`)
        dir_sr46 = os.path.join(td, "sr46_host_port_with_min")
        os.makedirs(dir_sr46, exist_ok=False)
        for fn in os.listdir(V1_DIR):
            p = os.path.join(V1_DIR, fn)
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(dir_sr46, fn))
        for fn in git_ls("origin/sr-53/a2-joint:sr-53/a2-joint"):
            if fn.endswith(".py") and fn not in ("train.py", "hd128_a2_verify.py"):
                open(os.path.join(dir_sr46, fn), "w", encoding="utf-8").write(git_show(f"origin/sr-53/a2-joint:sr-53/a2-joint/{fn}"))
        for fn in ("inkling_sconv.py", "inkling_static_sconv.py", "sr35_static_sconv_kv.py"):
            shutil.copy2(os.path.join("/workspace/a3_live12b_gda2_sac_a4_smoke", fn), os.path.join(dir_sr46, fn))
        for fn in ("model.py", "inkling_attn_fused.py", "sr46_a3_inplace_fusions.py"):
            open(os.path.join(dir_sr46, fn), "w", encoding="utf-8").write(git_show(f"origin/sr-46/a3-inplace-partb:sr-46/a3_host_port/{fn}"))
        shutil.copy2(HOST_MIN, os.path.join(dir_sr46, "sr20_full_attn_bwd.py"))

        # 2. Head-to-head 0.0-ULP equivalence across all 4 geometries (single-doc & multi-doc, fwd+bwd, plan dispatch, causal_check)
        runner = os.path.join(td, "runner")
        os.makedirs(runner, exist_ok=False)
        worker = os.path.join(runner, "run_one.py")
        with open(worker, "w", encoding="utf-8") as f:
            f.write(
                "import atexit, os, sys\n"
                "os.environ['TRITON_INTERPRET'] = '1'\n"
                "os.environ['SR20_FORCE_CPU_SLICE'] = '1'\n"
                "target_dir, out_pt = sys.argv[1], sys.argv[2]\n"
                "sys.path.insert(0, target_dir)\n"
                "sys.path.append('/workspace')\n"
                "import torch, torch._dynamo.config as dcfg\n"
                "env0 = dict(os.environ)\n"
                "at0 = atexit._ncallbacks()\n"
                "dc0 = {k: getattr(dcfg, k) for k in dir(dcfg) if not k.startswith('_') and isinstance(getattr(dcfg, k), (bool, int, float, str))}\n"
                "import sr46_a3_inplace_fusions, sr20_full_attn_bwd as sr20\n"
                "assert dict(os.environ) == env0\n"
                "assert atexit._ncallbacks() - at0 == 0\n"
                "assert {k: getattr(dcfg, k) for k in dc0} == dc0\n"
                "import inkling_attn_fused as iaf, model as M\n"
                "import test_host_switch_2304_2333 as ths\n"
                "iaf._band_fwd = ths._dense_band_fwd\n"
                "iaf._band_bwd = ths._dense_band_bwd\n"
                "iaf._far_backend = lambda qf: ths.TortureMockFA\n"
                "sr20._FORCE_EXEC_FOR_TEST = True\n"
                "M.configure_kernel_set('gd_a2_a3')\n"
                "GEOMS = [('130m', 8, 2, 64), ('300m', 12, 4, 64), ('520m', 16, 4, 64), ('1_2b', 16, 4, 128)]\n"
                "class _MQ:\n"
                "    is_cuda = True; dtype = torch.bfloat16; device = torch.device('cpu')\n"
                "    def __init__(self, s): self.shape = s\n"
                "orig_hop = sr20._is_hopper_dev; sr20._is_hopper_dev = lambda _d: True\n"
                "t0 = torch.zeros(1)\n"
                "plans = {}\n"
                "for sz, H, KV, HD in GEOMS:\n"
                "    qm, km = _MQ((32768, H, HD)), _MQ((32768, KV, HD))\n"
                "    plans[sz] = [\n"
                "        sr20._pick_inplace_fwd_plan(object(), None, (), qm, km, km, t0, t0, t0, None, 31744, -1, 1024, None, True, partb_fused=True, need_bwd=True),\n"
                "        sr20._pick_inplace_fwd_plan(object(), None, (), qm, km, km, t0, t0, t0, None, 31744, -1, 1024, None, True, partb_fused=True, need_bwd=False),\n"
                "        sr20._pick_inplace_fwd_plan(object(), None, (), qm, km, km, t0, t0, t0, None, 8192, -1, 1024, None, False, partb_fused=True, need_bwd=True),\n"
                "        sr20._pick_inplace_bwd_plan(object(), None, (), qm, qm, km, km, qm, t0, t0, t0, t0, 31744, -1, 1024, True, partb_fused=True),\n"
                "        sr20._pick_inplace_bwd_plan(object(), None, (), qm, qm, km, km, qm, t0, t0, t0, t0, 2048, -1, 1024, False, partb_fused=True),\n"
                "        sr20._pick_inplace_bwd_plan(object(), None, (), qm, qm, km, km, qm, t0, t0, t0, t0, 8192, -1, 1024, False, partb_fused=True),\n"
                "        sr20._pick_inplace_bwd_plan(object(), None, (), qm, qm, km, km, qm, t0, t0, t0, t0, 20000, -1, 1024, False, partb_fused=True),\n"
                "    ]\n"
                "sr20._is_hopper_dev = orig_hop\n"
                "results = {'plans': plans, 'tensors': {}}\n"
                "for sz, H, KV, HD in GEOMS:\n"
                "    for case, cu_list, mx in [('single', [0, 64], 64), ('multi', [0, 22, 48, 64], 26)]:\n"
                "        torch.manual_seed(137)\n"
                "        N, rel_ext = 64, 16\n"
                "        q = torch.randn((N, H, HD), dtype=torch.bfloat16, requires_grad=True)\n"
                "        k = torch.randn((N, KV, HD), dtype=torch.bfloat16, requires_grad=True)\n"
                "        v = torch.randn((N, KV, HD), dtype=torch.bfloat16, requires_grad=True)\n"
                "        r = torch.randn((N, H, 16), dtype=torch.bfloat16, requires_grad=True)\n"
                "        P = torch.randn((rel_ext, 16), dtype=torch.float32, requires_grad=True)\n"
                "        s = torch.randn((N, H), dtype=torch.float32, requires_grad=True)\n"
                "        dy = torch.randn((N, H, HD), dtype=torch.bfloat16)\n"
                "        cu = torch.tensor(cu_list, dtype=torch.int32)\n"
                "        ds, de, *_ = M.build_doc_meta(cu, N, 1024, 0.5)\n"
                "        out = iaf.inkling_attn_fused(q, k, v, r, P, s, ds, de, False, 32, rel_ext, cu, mx)\n"
                "        out.backward(dy)\n"
                "        results['tensors'][f'{sz}_{case}'] = [x.detach().float() for x in (out, q.grad, k.grad, v.grad, r.grad, P.grad, s.grad)]\n"
                "        assert len(sr20._BWD_SCRATCH) == 0\n"
                "if hasattr(sr20, 'FA3_DETERMINISTIC'):\n"
                "    seen_det = []\n"
                "    class _DetSpyFA(ths.TortureMockFA):\n"
                "        @staticmethod\n"
                "        def _flash_attn_backward(*a):\n"
                "            seen_det.append(bool(a[20]))\n"
                "            return ths.TortureMockFA._flash_attn_backward(*a)\n"
                "    iaf._far_backend = lambda qf: _DetSpyFA\n"
                "    for det_val in (False, True, False):\n"
                "        sr20.FA3_DETERMINISTIC = det_val\n"
                "        for cu_l, mx_v in ([0, 64], 64), ([0, 22, 48, 64], 26):\n"
                "            q = torch.randn((64, 16, 128), dtype=torch.bfloat16, requires_grad=True)\n"
                "            k = torch.randn((64, 4, 128), dtype=torch.bfloat16, requires_grad=True)\n"
                "            v = torch.randn((64, 4, 128), dtype=torch.bfloat16, requires_grad=True)\n"
                "            r = torch.randn((64, 16, 16), dtype=torch.bfloat16, requires_grad=True)\n"
                "            P = torch.randn((16, 16), dtype=torch.float32, requires_grad=True)\n"
                "            s = torch.randn((64, 16), dtype=torch.float32, requires_grad=True)\n"
                "            cu = torch.tensor(cu_l, dtype=torch.int32)\n"
                "            ds, de, *_ = M.build_doc_meta(cu, 64, 1024, 0.5)\n"
                "            iaf.inkling_attn_fused(q, k, v, r, P, s, ds, de, False, 32, 16, cu, mx_v).sum().backward()\n"
                "    assert seen_det == [False, False, True, True, False, False], seen_det\n"
                "torch.save(results, out_pt)\n"
            )

        pt_prod = os.path.join(td, "prod.pt")
        pt_min = os.path.join(td, "min.pt")
        pt_sr46 = os.path.join(td, "sr46.pt")
        for d, pt in ((dir_prod, pt_prod), (dir_min, pt_min), (dir_sr46, pt_sr46)):
            r = subprocess.run([sys.executable, "-I", worker, d, pt], cwd=runner, capture_output=True, text=True, check=False)
            if r.returncode != 0:
                print(r.stderr, file=sys.stderr)
                raise SystemExit(r.returncode)

        import torch
        rp = torch.load(pt_prod, weights_only=False)
        rm = torch.load(pt_min, weights_only=False)
        r46 = torch.load(pt_sr46, weights_only=False)
        assert rp["plans"] == rm["plans"] == r46["plans"], (rp["plans"], rm["plans"], r46["plans"])
        max_diff = 0.0
        for k in rp["tensors"]:
            for tp, tm, t46 in zip(rp["tensors"][k], rm["tensors"][k], r46["tensors"][k]):
                max_diff = max(max_diff, float((tp - tm).abs().max()), float((tp - t46).abs().max()))
        assert max_diff == 0.0, f"Expected 0.0 ULP diff, got {max_diff}"
        print(f"PASS: 0.0-ULP fwd + bwd + Hopper plan exactness across 130m/300m/520m/1_2b x (single, multi) on BOTH sr-20 & sr-46 host ports: max_diff={max_diff:.2e}")


if __name__ == "__main__":
    main()
