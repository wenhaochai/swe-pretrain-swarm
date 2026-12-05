"""Verify Area A3 v3.1 (`sr-20/A3_V3_HOST_PORT.patch`) stacked with Area A10 Wave-4 (`origin/sr-59/a10_w4_prod@9979c8c80`: `sac_plus` & `sac_plus_keepres`) + `gd_a2` + `A4` + `A6_v3.5` across multi-step `ShardedInklingMuonH` (`p._version == 0`) updates."""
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
A10_W4_REF = "origin/sr-59/a10_w4_prod:sr-59/a10_w4_prod"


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


def main() -> None:
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        comb = os.path.join(td, "stack_a10w4_a4_a6_a3")
        os.makedirs(comb, exist_ok=False)
        for fn in os.listdir(V1_DIR):
            p = os.path.join(V1_DIR, fn)
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(comb, fn))

        # 1. Overlay gd_a2 attention stack
        for fn in git_ls("origin/sr-53/a2-joint:sr-53/a2-joint"):
            if fn.endswith(".py") and fn not in ("train.py", "hd128_a2_verify.py"):
                with open(os.path.join(comb, fn), "w", encoding="utf-8") as f:
                    f.write(git_show(f"origin/sr-53/a2-joint:sr-53/a2-joint/{fn}"))

        # 2. Overlay A4 helper modules + A4 model.py
        for fn in ("inkling_sconv.py", "inkling_static_sconv.py", "sr35_static_sconv_kv.py"):
            shutil.copy2(os.path.join("/workspace/a3_live12b_gda2_sac_a4_smoke", fn), os.path.join(comb, fn))
        with open(os.path.join(comb, "model.py"), "w", encoding="utf-8") as f:
            f.write(git_show("ea0ce6adb:sr-24/a4-joint-v2-merge/model.py"))

        # 3. Overlay A10 Wave-4 (`sac_plus` & `sac_plus_keepres` from `origin/sr-59/a10_w4_prod`)
        for fn in ("inkling_ckpt.py", "sr43_sac_ckpt.py"):
            with open(os.path.join(comb, fn), "w", encoding="utf-8") as f:
                f.write(git_show(f"{A10_W4_REF}/{fn}"))

        # 4. Overlay A6 v3.5 helper modules
        for fn in ("sr39_mlp_fwd_gl.py", "sr40_mlp_bwd_gl.py", "sr41_mlp_packed.py"):
            with open(os.path.join(comb, fn), "w", encoding="utf-8") as f:
                f.write(git_show(f"origin/sr-41/kernel-a6-packed-mlp:sr-41/a6_3way_prod/{fn}"))

        # 5. Apply `A3_V3_HOST_PORT.patch` directly onto the combined workspace
        subprocess.run(["git", "apply", "--check", PATCH_OUT], cwd=comb, check=True)
        subprocess.run(["git", "apply", PATCH_OUT], cwd=comb, check=True)
        for fn in ("sr46_a3_inplace_fusions.py", "sr20_full_attn_bwd.py"):
            shutil.copy2(os.path.join(A3_PROD, fn), os.path.join(comb, fn))
        print("PASS: A3_V3_HOST_PORT.patch git apply --check & apply on gd_a2 + A10_W4 + A4 + A6_v3.5 (rc=0)")

        # 6. Run isolated `python3 -I` verifier from a separate script directory
        runner_dir = os.path.join(td, "runner")
        os.makedirs(runner_dir, exist_ok=False)
        chk = os.path.join(runner_dir, "run_check.py")
        with open(chk, "w", encoding="utf-8") as f:
            f.write(
                "import atexit, copy, os, sys\n"
                "os.environ['TRITON_INTERPRET'] = '1'\n"
                "os.environ['SR20_FORCE_CPU_SLICE'] = '1'\n"
                "stack_dir = sys.argv[1]\n"
                "sys.path.insert(0, stack_dir)\n"
                "sys.path.append('/workspace')\n"
                "import torch, torch._dynamo.config as dcfg\n"
                "env0 = dict(os.environ)\n"
                "at0 = atexit._ncallbacks()\n"
                "dc0 = {k: getattr(dcfg, k) for k in dir(dcfg) if not k.startswith('_') and isinstance(getattr(dcfg, k), (bool, int, float, str))}\n"
                "import inkling_ckpt as IC, sr43_sac_ckpt as SAC\n"
                "import sr46_a3_inplace_fusions, sr20_full_attn_bwd as sr20\n"
                "env1 = dict(os.environ)\n"
                "at1 = atexit._ncallbacks()\n"
                "dc1 = {k: getattr(dcfg, k) for k in dc0}\n"
                "assert env0 == env1, ('env diff', set(env1) ^ set(env0))\n"
                "assert at1 - at0 == 0, ('atexit delta', at1 - at0)\n"
                "assert dc0 == dc1, ('dynamo diff', {k: (dc0[k], dc1[k]) for k in dc0 if dc0[k] != dc1[k]})\n"
                "import inkling_attn_fused as iaf, model as M\n"
                "import sr41_mlp_packed\n"
                "import test_host_switch_2304_2333 as ths\n"
                "A = iaf.InklingAttnFused\n"
                "assert (A.FAR_INPLACE, A.A3_PARTB_FUSED, A.A3_BWD_EMPTY, A.A3_PARTC_BWD) == (False, False, False, False)\n"
                "iaf._band_fwd = ths._dense_band_fwd\n"
                "iaf._band_bwd = ths._dense_band_bwd\n"
                "iaf._far_backend = lambda qf: ths.TortureMockFA\n"
                "sr20._FORCE_EXEC_FOR_TEST = True\n"
                "IC.patch(M)\n"
                "M.grad_ckpt = lambda blk, hs, nb, msg, meta, **kw: (\n"
                "    lambda out, nbr: (out.to(hs.dtype), None if nbr is None else nbr.to(hs.dtype))\n"
                ")(*IC.split_block(M, blk, hs.to(torch.bfloat16), [x.to(torch.bfloat16) for x in nb], msg, meta))\n"
                "M._attn_call = lambda blk, q, k, v, rs, s, meta: iaf.inkling_attn_fused(\n"
                "    q, k, v, rs, blk.rel_proj.weight, s, meta[0], meta[1], blk.is_sliding, blk.window, blk.rel_ext, meta[6], meta[8]\n"
                ")\n"
                "sr41_mlp_packed.patch(vars(M))\n"
                "cfg = dict(M.CONFIG)\n"
                "cfg.update({'layers': 2, 'full_attn_every': 2, 'full_attn_offset': 1,\n"
                "            'loop_start': 0, 'loop_end': 2, 'loop_num_passes': 1, 'n_layers_per_attn_res_block': 2,\n"
                "            'hidden': 256, 'inter': 512, 'heads': 2, 'kv_heads': 1, 'head_dim': 128,\n"
                "            'rel_extent': 16, 'sliding_window_size': 16, 'checkpoint_loop': True, 'emb_drop': 0.0})\n"
                "torch.manual_seed(31)\n"
                "base_net = M.Inkling2Mini(cfg).eval()\n"
                "assert base_net.layers[0].is_sliding and (not base_net.layers[1].is_sliding)\n"
                "base_sd = copy.deepcopy(base_net.state_dict())\n"
                "batches = [\n"
                "    (torch.randint(0, 1000, (64,), dtype=torch.long), torch.tensor([0, 28, 64], dtype=torch.int32), 36, torch.randn((64, 256), dtype=torch.float32)),\n"
                "    (torch.randint(0, 1000, (64,), dtype=torch.long), torch.tensor([0, 64], dtype=torch.int32), 64, torch.randn((64, 256), dtype=torch.float32)),\n"
                "    (torch.randint(0, 1000, (64,), dtype=torch.long), torch.tensor([0, 20, 44, 64], dtype=torch.int32), 24, torch.randn((64, 256), dtype=torch.float32)),\n"
                "    (torch.randint(0, 1000, (64,), dtype=torch.long), torch.tensor([0, 40, 64], dtype=torch.int32), 40, torch.randn((64, 256), dtype=torch.float32)),\n"
                "]\n"
                "def run_two_muon_steps(ckpt_mode, ks):\n"
                "    SAC.clear_weight_cache()\n"
                "    IC.set_mode(ckpt_mode)\n"
                "    M.configure_kernel_set(ks)\n"
                "    net = M.Inkling2Mini(cfg).eval()\n"
                "    net.load_state_dict(copy.deepcopy(base_sd))\n"
                "    muon_ps = [p for n, p in net.named_parameters() if p.ndim == 2 and n.startswith('layers.')]\n"
                "    assert len(muon_ps) > 0\n"
                "    muon_ids = {id(p) for p in muon_ps}\n"
                "    ver0 = [p._version for p in muon_ps]\n"
                "    losses = []\n"
                "    for step in range(2):\n"
                "        for p in net.parameters():\n"
                "            p.grad = None\n"
                "        step_loss = 0.0\n"
                "        for mb in range(2):\n"
                "            ids, cu_t, mx, dy = batches[step * 2 + mb]\n"
                "            h = net.hidden(ids.clone(), cu_t.clone(), mx)\n"
                "            loss = (h.float() * dy).mean()\n"
                "            loss.backward()\n"
                "            step_loss += float(loss.detach())\n"
                "        losses.append(step_loss)\n"
                "        # Simulate ShardedInklingMuonH.step(): update p.data via _foreach_copy_ so p._version stays 0!\n"
                "        upd = [(p.detach() - 1e-2 * p.grad.detach()).view_as(p) for p in muon_ps]\n"
                "        torch._foreach_copy_([p.data for p in muon_ps], upd)\n"
                "        for p in net.parameters():\n"
                "            if id(p) not in muon_ids and p.grad is not None:\n"
                "                p.data.add_(p.grad.detach(), alpha=-1e-2)\n"
                "        assert [p._version for p in muon_ps] == ver0, 'Muon p._version unexpectedly changed'\n"
                "    # Verify no_grad & inference_mode save 0 tensors\n"
                "    saved_ng = []\n"
                "    with torch.no_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_ng.append(1), t)[1], lambda x: x):\n"
                "        _ = net.hidden(batches[0][0].clone(), batches[0][1].clone(), batches[0][2])\n"
                "    assert len(saved_ng) == 0, f'no_grad saved {len(saved_ng)} tensors'\n"
                "    with torch.inference_mode():\n"
                "        _ = net.hidden(batches[1][0].clone(), batches[1][1].clone(), batches[1][2])\n"
                "    final_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}\n"
                "    return losses, final_sd\n"
                "l_full_off, sd_full_off = run_two_muon_steps('sac_full', 'gd_a2')\n"
                "l_full_on, sd_full_on = run_two_muon_steps('sac_full', 'gd_a2_a3')\n"
                "for mode in ('sac_plus_keepres', 'sac_plus'):\n"
                "    l_a, sd_a = run_two_muon_steps(mode, 'gd_a2')\n"
                "    l_b, sd_b = run_two_muon_steps(mode, 'gd_a2_a3')\n"
                "    l_c, sd_c = run_two_muon_steps(mode, 'gd_a2')\n"
                "    assert l_a == l_c, (mode, l_a, l_c)\n"
                "    assert max(float((sd_a[k] - sd_c[k]).abs().max()) for k in sd_a) == 0.0\n"
                "    # Verify 0.0-ULP exactness of A10 Wave-4 vs sac_full when A3 v3.1 is active across both Muon steps!\n"
                "    dl_vs_sacfull = max(abs(x - y) for x, y in zip(l_b, l_full_on))\n"
                "    dsd_vs_sacfull = max(float((sd_b[k] - sd_full_on[k]).abs().max()) for k in sd_b)\n"
                "    assert len(SAC._W_CACHE) > 0, 'BF16 weight cache was not populated'\n"
                "    assert dl_vs_sacfull == 0.0 and dsd_vs_sacfull == 0.0, (mode, dl_vs_sacfull, dsd_vs_sacfull)\n"
                "    dl_ab = max(abs(x - y) for x, y in zip(l_a, l_b))\n"
                "    dsd_ab = max(float((sd_a[k] - sd_b[k]).abs().max()) for k in sd_a)\n"
                "    assert dl_ab <= 5e-4 and dsd_ab <= 5e-5, (mode, dl_ab, dsd_ab)\n"
                "    assert len(sr20._BWD_SCRATCH) == 0\n"
                "    print(f'PASS: mode={mode:16s} bf16_act+fp32_master w_cache={len(SAC._W_CACHE)} 2-step Muon(ver=0) ABBA rerun=0.0 vs_sac_full_a3=0.0 max_dL_ab={dl_ab:.2e} max_dW_ab={dsd_ab:.2e} no_grad_saved=0 scratch=0')\n"
            )
        p_chk = subprocess.run([sys.executable, "-I", chk, comb], cwd=runner_dir, capture_output=True, text=True, check=False)
        if p_chk.returncode != 0:
            print(p_chk.stderr, file=sys.stderr)
            raise SystemExit(p_chk.returncode)
        print(p_chk.stdout.strip())


if __name__ == "__main__":
    main()
