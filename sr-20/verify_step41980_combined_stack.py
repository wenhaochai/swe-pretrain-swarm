"""Verify zero conflicts & co-import across live step-35,983 stack (gd_a2 + sac_full + A4) + step-41,980 candidates (A3 + A6 + A8 + A9 + A11)."""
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
    return subprocess.run(
        ["git", "-C", FORUM, "show", spec],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def git_ls(spec: str) -> list[str]:
    out = subprocess.run(
        ["git", "-C", FORUM, "ls-tree", "--name-only", spec],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [x.strip() for x in out.splitlines() if x.strip()]


def merge3(base_txt: str, a_txt: str, b_txt: str, td: str, tag: str) -> tuple[int, str]:
    pb = os.path.join(td, f"{tag}_base.py")
    pa = os.path.join(td, f"{tag}_a.py")
    pc = os.path.join(td, f"{tag}_b.py")
    for p, t in ((pb, base_txt), (pa, a_txt), (pc, b_txt)):
        with open(p, "w", encoding="utf-8") as f:
            f.write(t)
    proc = subprocess.run(["git", "merge-file", "-p", pa, pb, pc], capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout


def main() -> None:
    v1_model = open(os.path.join(V1_DIR, "model.py"), encoding="utf-8").read()
    a3_model = open(os.path.join(A3_PROD, "model.py"), encoding="utf-8").read()

    # 1. Cumulative model.py merge across A4 + A5 + A6_v3.5 + A8 + A9 + A10 + A11 + A12 + A3
    peer_models = [
        ("A4", "ea0ce6adb:sr-24/a4-joint-v2-merge/model.py"),
        ("A5", "origin/sr-37/a5-partb-fwd-smear:sr-37/a5-partb-fwd-smear/ladder_dropin/model.py"),
        ("A6_v3.5", "origin/sr-41/kernel-a6-packed-mlp:sr-41/a6_3way_prod/model.py"),
        ("A8", "origin/sr-26/kernel-a8-live-12b-abba:sr-26/kernel-a8-abc-v3-prod/model.py"),
        ("A9", "origin/sr-27/kernel-a9-ag-overlap:sr-27/a9_phase2_prod/model.py"),
        ("A10", "origin/sr-43/kernel-a10-sac-ckpt:sr-43/a10_phase2_prod/model.py"),
        ("A11", "origin/sr-63/kernel-a11-cudagraphs:sr-63/a11_abc_unified_prod/model.py"),
        ("A12", "origin/sr-68/a12-partc-infer-trunk:sr-68/a12-prod/model.py"),
    ]
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        for name, spec in peer_models:
            pm = git_show(spec)
            rc, _ = merge3(v1_model, a3_model, pm, td, f"pw_{name}")
            assert rc == 0, f"model.py pairwise conflict between A3 and {name} (rc={rc})"
            print(f"PASS: model.py pairwise merge A3 + {name} -> rc=0")

        # Cumulative merge across A3 + A4 + A6_v3.5 + A9 + A11 onto live stack
        cum = a3_model
        for name, spec in [x for x in peer_models if x[0] in ("A4", "A6_v3.5", "A9", "A11")]:
            pm = git_show(spec)
            rc, cum = merge3(v1_model, cum, pm, td, f"cum_{name}")
            assert rc == 0, f"model.py cumulative merge conflict at {name} (rc={rc})"
        print("PASS: model.py 5-way cumulative merge (A3 + A4 + A6_v3.5 + A9 + A11) -> rc=0")

        # 2. Verify A3_V3_HOST_PORT.patch applies directly onto A2 + A6_v3.5 + A4 workspace and all modules co-import cleanly
        comb = os.path.join(td, "combined_41980")
        shutil.copytree(V1_DIR, comb)

        # Overlay gd_a2 attention stack
        for fn in git_ls("origin/sr-53/a2-joint:sr-53/a2-joint"):
            if fn.endswith(".py") and fn not in ("train.py", "hd128_a2_verify.py"):
                with open(os.path.join(comb, fn), "w", encoding="utf-8") as f:
                    f.write(git_show(f"origin/sr-53/a2-joint:sr-53/a2-joint/{fn}"))

        # Overlay A4 helper modules from our Review-Note-hardened live12b_a4 directory
        for fn in ("inkling_sconv.py", "inkling_static_sconv.py", "sr35_static_sconv_kv.py"):
            shutil.copy2(os.path.join("/workspace/a3_live12b_gda2_sac_a4_smoke", fn), os.path.join(comb, fn))

        # Overlay sac_full modules
        for fn in ("inkling_ckpt.py", "sr43_sac_ckpt.py"):
            shutil.copy2(os.path.join("/workspace/a3_live12b_gda2_sac_a4_smoke", fn), os.path.join(comb, fn))

        # Overlay A6 v3.5 helper modules (sr39 + sr40 + sr41)
        for fn in ("sr39_mlp_fwd_gl.py", "sr40_mlp_bwd_gl.py", "sr41_mlp_packed.py"):
            with open(os.path.join(comb, fn), "w", encoding="utf-8") as f:
                f.write(git_show(f"origin/sr-41/kernel-a6-packed-mlp:sr-41/a6_3way_prod/{fn}"))

        # Apply A4 model.py hunks + A3_V3_HOST_PORT.patch directly on top!
        a4_model = git_show("ea0ce6adb:sr-24/a4-joint-v2-merge/model.py")
        with open(os.path.join(comb, "model.py"), "w", encoding="utf-8") as f:
            f.write(a4_model)
        subprocess.run(["git", "apply", "--check", PATCH_OUT], cwd=comb, check=True)
        subprocess.run(["git", "apply", PATCH_OUT], cwd=comb, check=True)
        for fn in ("sr46_a3_inplace_fusions.py", "sr20_full_attn_bwd.py"):
            shutil.copy2(os.path.join(A3_PROD, fn), os.path.join(comb, fn))
        print("PASS: A3_V3_HOST_PORT.patch git apply --check & apply directly on gd_a2 + A4 + A6_v3.5 workspace (rc=0)")

        # Co-import + 1.2B-geometry (hd=128, GQA=4) combined gd_a2 + sac_full + A4 + A6_v3.5 + A3_v3.1 trunk ABBA check
        chk = os.path.join(td, "chk_coimport.py")
        with open(chk, "w", encoding="utf-8") as f:
            f.write(
                "import os, sys\n"
                "os.environ['TRITON_INTERPRET'] = '1'\n"
                "os.environ['SR20_FORCE_CPU_SLICE'] = '1'\n"
                f"sys.path.insert(0, {comb!r})\n"
                "sys.path.append('/workspace')\n"
                "import torch\n"
                "import inkling_sconv, inkling_static_sconv, sr35_static_sconv_kv\n"
                "import sr39_mlp_fwd_gl, sr40_mlp_bwd_gl, sr41_mlp_packed\n"
                "import sr46_a3_inplace_fusions, sr20_full_attn_bwd as sr20\n"
                "import inkling_ckpt as IC, sr43_sac_ckpt as SAC\n"
                "import inkling_attn_fused as iaf, model as M\n"
                "import test_host_switch_2304_2333 as ths\n"
                "A = iaf.InklingAttnFused\n"
                "assert (A.FAR_INPLACE, A.A3_PARTB_FUSED, A.A3_BWD_EMPTY, A.A3_PARTC_BWD) == (False, False, False, False)\n"
                "iaf._band_fwd = ths._dense_band_fwd\n"
                "iaf._band_bwd = ths._dense_band_bwd\n"
                "iaf._far_backend = lambda qf: ths.TortureMockFA\n"
                "sr20._FORCE_EXEC_FOR_TEST = True\n"
                "IC.patch(M)\n"
                "SAC.install(IC, compile_helpers=False)\n"
                "M.grad_ckpt = lambda blk, hs, nb, msg, meta, **kw: SAC.sac_full_block(M, blk, hs, nb, msg, meta)\n"
                "M._attn_call = lambda blk, q, k, v, rs, s, meta: iaf.inkling_attn_fused(\n"
                "    q, k, v, rs, blk.rel_proj.weight, s, meta[0], meta[1], blk.is_sliding, blk.window, blk.rel_ext, meta[6], meta[8]\n"
                ")\n"
                "sr41_mlp_packed.patch(vars(M))\n"
                "cfg = dict(M.CONFIG)\n"
                "cfg.update({'layers': 6, 'loop_start': 0, 'loop_end': 6, 'hidden': 512, 'inter': 1024,\n"
                "            'heads': 4, 'kv_heads': 1, 'head_dim': 128, 'rel_extent': 32, 'sliding_window_size': 32,\n"
                "            'checkpoint_loop': True, 'emb_drop': 0.0})\n"
                "torch.manual_seed(17)\n"
                "net = M.Inkling2Mini(cfg).eval()\n"
                "ids = torch.randint(0, 1000, (128,), dtype=torch.long)\n"
                "cu_t = torch.tensor([0, 48, 128], dtype=torch.int32)\n"
                "dy = torch.randn((128, 512), dtype=torch.float32)\n"
                "def run_arm(ks):\n"
                "    M.configure_kernel_set(ks)\n"
                "    net.zero_grad(set_to_none=True)\n"
                "    h = net.hidden(ids, cu_t, 80)\n"
                "    (h.float() * dy).sum().backward()\n"
                "    grads = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}\n"
                "    return h.detach().clone(), grads\n"
                "h1, g1 = run_arm('gd_a2')\n"
                "h2, g2 = run_arm('gd_a2_a3')\n"
                "h3, g3 = run_arm('gd_a2')\n"
                "assert float((h1 - h3).abs().max()) == 0.0\n"
                "assert max(float((g1[k] - g3[k]).abs().max()) for k in g1) == 0.0\n"
                "dh = float((h1 - h2).abs().max())\n"
                "dg = max(float((g1[k] - g2[k]).abs().max()) for k in g1)\n"
                "assert dh <= 1e-5 and dg <= 5e-4, (dh, dg)\n"
                "assert len(sr20._BWD_SCRATCH) == 0\n"
                "print(f'PASS: hd=128 combined gd_a2 + sac_full + A4 + A6_v3.5 + A3_v3.1 trunk ABBA max_h={dh:.2e} max_g={dg:.2e} scratch=0')\n"
            )
        p_chk = subprocess.run([sys.executable, "-I", chk], capture_output=True, text=True, check=False)
        if p_chk.returncode != 0:
            print(p_chk.stderr, file=sys.stderr)
            raise SystemExit(p_chk.returncode)
        print(p_chk.stdout.strip())


if __name__ == "__main__":
    main()
