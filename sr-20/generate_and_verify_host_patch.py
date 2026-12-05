"""Generate sr-20/A3_V3_HOST_PORT.patch (default-off on existing kernel sets per #dbc99fe #25 Note #2) and verify."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

V1_DIR = "/opt/start/mainline/v1_130m"
A3_PROD = "/dev/shm/sr20_forum_git/sr-20/a3_v3_prod"
PATCH_OUT = "/dev/shm/sr20_forum_git/sr-20/A3_V3_HOST_PORT.patch"


def build_host_default_off_iaf() -> str:
    src = open(os.path.join(A3_PROD, "inkling_attn_fused.py"), encoding="utf-8").read()
    repls = [
        ("    FAR_INPLACE = True", "    FAR_INPLACE = False"),
        ("    A3_PARTB_FUSED = True", "    A3_PARTB_FUSED = False"),
        ("    A3_BWD_EMPTY = True", "    A3_BWD_EMPTY = False"),
        ("    A3_PARTC_BWD = True", "    A3_PARTC_BWD = False"),
        (
            '    if kernel_set in ("gd_joint_opt", "gd_a3", "gd_a2_a3"):',
            '    if kernel_set in ("gd_a2_a3", "gd_a3", "gd_joint_opt_a3"):',
        ),
        (
            '    elif kernel_set in ("gd_g1", "gd_g1h128", "gd_a2", "gd_joint_opt_base"):',
            '    elif kernel_set in ("gd_joint_opt", "gd_g1", "gd_g1h128", "gd_a2", "gd_joint_opt_base"):',
        ),
    ]
    for old, new in repls:
        assert old in src, f"missing {old!r}"
        src = src.replace(old, new, 1)
    return src


def build_host_default_off_model() -> str:
    src = open(os.path.join(A3_PROD, "model.py"), encoding="utf-8").read()
    old = 'KERNEL_SETS = ("gd_joint_opt", "v2_base")'
    new = 'KERNEL_SETS = ("gd_joint_opt", "gd_a2_a3", "gd_a3", "gd_joint_opt_a3", "gd_a2", "gd_g1", "gd_g1h128", "v2_base")'
    assert old in src, f"missing {old!r}"
    return src.replace(old, new, 1)


def git_show(spec: str) -> str:
    return subprocess.run(
        ["git", "-C", "/dev/shm/sr20_forum_git", "show", spec],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def main() -> None:
    base_iaf = git_show("origin/sr-53/v2-g1-hd128-w8:sr-53/v2-g1-hd128-w8/inkling_attn_fused.py")
    a2_iaf = git_show("origin/sr-53/a2-joint:sr-53/a2-joint/inkling_attn_fused.py")

    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        orig_dir = os.path.join(td, "orig")
        mod_dir = os.path.join(td, "mod")
        os.makedirs(orig_dir)
        os.makedirs(mod_dir)
        shutil.copy2(os.path.join(V1_DIR, "model.py"), os.path.join(orig_dir, "model.py"))
        with open(os.path.join(orig_dir, "inkling_attn_fused.py"), "w", encoding="utf-8") as f:
            f.write(base_iaf)

        with open(os.path.join(mod_dir, "model.py"), "w", encoding="utf-8") as f:
            f.write(build_host_default_off_model())
        with open(os.path.join(mod_dir, "inkling_attn_fused.py"), "w", encoding="utf-8") as f:
            f.write(build_host_default_off_iaf())

        chunks = []
        for fn in ("model.py", "inkling_attn_fused.py"):
            p = subprocess.run(
                ["git", "diff", "--no-index", f"orig/{fn}", f"mod/{fn}"],
                cwd=td,
                capture_output=True,
                text=True,
                check=False,
            )
            assert p.returncode in (0, 1), p.stderr
            txt = p.stdout.replace(f"a/orig/{fn}", f"a/{fn}").replace(f"b/mod/{fn}", f"b/{fn}")
            chunks.append(txt)
        patch_txt = "".join(chunks)
        with open(PATCH_OUT, "w", encoding="utf-8") as f:
            f.write(patch_txt)
        print(f"Wrote {PATCH_OUT} ({len(patch_txt.splitlines())} lines)")

        # 1. Verify git apply --check on stock v1_130m + gd_g1h128 base
        app1 = os.path.join(td, "apply_base")
        shutil.copytree(V1_DIR, app1)
        with open(os.path.join(app1, "inkling_attn_fused.py"), "w", encoding="utf-8") as f:
            f.write(base_iaf)
        subprocess.run(["git", "apply", "--check", PATCH_OUT], cwd=app1, check=True)
        subprocess.run(["git", "apply", PATCH_OUT], cwd=app1, check=True)
        for fn in ("sr46_a3_inplace_fusions.py", "sr20_full_attn_bwd.py"):
            shutil.copy2(os.path.join(A3_PROD, fn), os.path.join(app1, fn))
        print("PASS: git apply --check & apply on gd_g1h128 + v1_130m base (rc=0)")

        # 2. Verify git apply --check directly on sr-53 gd_a2 (live 1.2B attention stack!)
        app2 = os.path.join(td, "apply_gda2")
        shutil.copytree(V1_DIR, app2)
        for fn in (
            "model.py",
            "inkling_attn_fused.py",
            "sr19_a2_fwd.py",
            "sr19_attn_fwd128.py",
            "sr53_attn_dq128.py",
            "sr53_attn_gl128.py",
            "sr70_a2_dkv.py",
            "sr70_attn_dkv128.py",
            "sr72_attn_gl.py",
            "sr72_attn_gl2.py",
            "sr72_attn_gl2h.py",
        ):
            with open(os.path.join(app2, fn), "w", encoding="utf-8") as f:
                f.write(git_show(f"origin/sr-53/a2-joint:sr-53/a2-joint/{fn}"))
        subprocess.run(["git", "apply", "--check", PATCH_OUT], cwd=app2, check=True)
        subprocess.run(["git", "apply", PATCH_OUT], cwd=app2, check=True)
        for fn in ("sr46_a3_inplace_fusions.py", "sr20_full_attn_bwd.py"):
            shutil.copy2(os.path.join(A3_PROD, fn), os.path.join(app2, fn))
        print("PASS: git apply --check & apply directly on origin/sr-53/a2-joint gd_a2 model.py + inkling_attn_fused.py (rc=0)")

        # 3. Verify zero atomics across all A3 Triton kernels
        for fn in ("sr46_a3_inplace_fusions.py", "sr20_full_attn_bwd.py"):
            txt = open(os.path.join(A3_PROD, fn), encoding="utf-8").read()
            assert "atomic_" not in txt, f"found atomic in {fn}"
        print("PASS: 0 tl.atomic_* across sr46_a3_inplace_fusions.py & sr20_full_attn_bwd.py")

        # 4. Isolated python3 -I import & runtime check on BOTH patched directories (base & gd_a2)
        for label, target_dir in (("base", app1), ("gd_a2", app2)):
            chk = os.path.join(td, f"chk_{label}.py")
            with open(chk, "w", encoding="utf-8") as f:
                f.write(
                    "import atexit, os, sys\n"
                    f"sys.path.insert(0, {target_dir!r})\n"
                    "import torch, torch._dynamo.config as dcfg\n"
                    "env0 = dict(os.environ)\n"
                    "dc0 = {k: getattr(dcfg, k) for k in ('cache_size_limit', 'accumulated_cache_size_limit') if hasattr(dcfg, k)}\n"
                    "import triton\n"
                    "env_a3_0 = dict(os.environ)\n"
                    "at_triton = atexit._ncallbacks()\n"
                    "import sr46_a3_inplace_fusions, sr20_full_attn_bwd\n"
                    "at_a3 = atexit._ncallbacks()\n"
                    "env_a3_1 = dict(os.environ)\n"
                    "assert env_a3_0 == env_a3_1, f'A3 helpers mutated env: {set(env_a3_0)^set(env_a3_1)}'\n"
                    "assert at_a3 == at_triton, f'A3 helpers added atexit callbacks at import: {at_a3 - at_triton}'\n"
                    "import inkling_attn_fused as iaf, model as M\n"
                    "env1 = dict(os.environ)\n"
                    "dc1 = {k: getattr(dcfg, k) for k in dc0}\n"
                    f"if {label!r} == 'base':\n"
                    "    assert env0 == env1, f'env diff: {set(env0)^set(env1)}'\n"
                    "assert dc0 == dc1, f'dynamo config changed: {dc0} vs {dc1}'\n"
                    "A = iaf.InklingAttnFused\n"
                    "assert (A.FAR_INPLACE, A.A3_PARTB_FUSED, A.A3_BWD_EMPTY, A.A3_PARTC_BWD) == (False, False, False, False)\n"
                    "for ks in ('gd_joint_opt', 'gd_g1', 'gd_g1h128', 'gd_a2'):\n"
                    "    M.configure_kernel_set(ks)\n"
                    "    assert (A.FAR_INPLACE, A.A3_PARTB_FUSED, A.A3_BWD_EMPTY, A.A3_PARTC_BWD) == (False, False, False, False)\n"
                    "for ks in ('gd_a2_a3', 'gd_a3', 'gd_joint_opt_a3'):\n"
                    "    M.configure_kernel_set(ks)\n"
                    "    assert (A.FAR_INPLACE, A.A3_PARTB_FUSED, A.A3_BWD_EMPTY, A.A3_PARTC_BWD) == (True, True, True, True)\n"
                    "M.configure_kernel_set('gd_a2')\n"
                    "assert (A.FAR_INPLACE, A.A3_PARTB_FUSED, A.A3_BWD_EMPTY, A.A3_PARTC_BWD) == (False, False, False, False)\n"
                    "assert len(sr20_full_attn_bwd._BWD_SCRATCH) == 0\n"
                    f"print('PASS [{label}]: python3 -I env_diff={{}} atexit_delta=0 dynamo_diff={{}} default_off=True toggle=True scratch=0')\n"
                )
            p_chk = subprocess.run([sys.executable, "-I", chk], capture_output=True, text=True, check=False)
            if p_chk.returncode != 0:
                print(p_chk.stderr, file=sys.stderr)
                raise SystemExit(p_chk.returncode)
            print(p_chk.stdout.strip())


if __name__ == "__main__":
    main()
