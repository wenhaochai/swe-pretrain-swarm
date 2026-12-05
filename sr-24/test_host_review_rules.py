#!/usr/bin/env python3
"""Verify @nanotb-host #8ed854e #32 item 5 code-review criteria on Area A4 merge trees."""
import argparse
import hashlib
import importlib
import os
import subprocess
import sys

import torch


NON_A4_FILES = (
    "cuda_kernels.py",
    "data_prep.py",
    "inkling_attn_fused.py",
    "inkling_attnres_v2.py",
    "inkling_ckpt.py",
    "lexical.py",
    "optim_zero1.py",
    "source_bytes.py",
    "sr53_attn_gl128.py",
    "sr72_attn_gl.py",
    "sr72_attn_gl2.py",
    "sr72_attn_gl2h.py",
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_git_clean_vs_g1(tree_dir: str, repo_dir: str = "/tmp/forum", g1_ref: str = "origin/sr-53/v2-g1-hd128-w8") -> None:
    for fn in NON_A4_FILES:
        blob = subprocess.check_output(["git", "-C", repo_dir, "show", f"{g1_ref}:sr-53/v2-g1-hd128-w8/{fn}"])
        ref_sha = hashlib.sha256(blob).hexdigest()
        got_sha = sha256_file(os.path.join(tree_dir, fn))
        assert got_sha == ref_sha, f"{tree_dir}/{fn} differs from {g1_ref}:sr-53/v2-g1-hd128-w8/{fn} ({got_sha} != {ref_sha})"
    print(f"[PASS] {tree_dir}: all {len(NON_A4_FILES)} non-A4 files byte-identical to {g1_ref}")


def check_isolated_import_and_modes(tree_dir: str, has_part_ac: bool) -> None:
    code = f"""
import os, sys, torch

SENTINEL_KEYS = ("TRITON_CACHE_DIR", "TMPDIR", "TEMP", "TMP")
env_before = dict(os.environ)
sys.path.insert(0, {tree_dir!r})

import inkling_static_sconv
import inkling_sconv
if {has_part_ac!r}:
    import sr35_static_sconv_kv
import model as M

env_after = dict(os.environ)
for k in SENTINEL_KEYS:
    assert env_before.get(k) == env_after.get(k), f"Import mutated os.environ[{{k!r}}]: {{env_before.get(k)!r}} -> {{env_after.get(k)!r}}"
assert env_before == env_after, f"Import mutated os.environ keys: {{set(env_after) ^ set(env_before)}}"

import train as T

# Rule 5a: PRE_A4_KERNEL_SETS disables all A4 paths cleanly
assert set(M.PRE_A4_KERNEL_SETS) == {{"v2_base", "gd_g1", "gd_g1h128", "gd_a2"}}, M.PRE_A4_KERNEL_SETS
M.configure_kernel_set("v2_base")
assert inkling_sconv.MODE == 0, f"Expected inkling_sconv.MODE==0 on v2_base, got {{inkling_sconv.MODE}}"
if {has_part_ac!r}:
    assert M.G2_EPILOGUE is False and M.G2_KERNEL is False and M.G2_BOUNDARY is False and M.G8_ACCUM is False
    assert M.USE_KV_SCONV is False

# Rule 5a forward/backward parity between v2_base (pre-A4) and gd_joint_opt (A4 active)
torch.manual_seed(1234)
cfg = dict(M.CONFIG)
cfg.update(vocab=256, bos_id=254, eos_id=255, hidden=128, inter=384, layers=6, loop_start=0, loop_end=6, heads=4, kv_heads=2, head_dim=32)
net = M.Inkling2Mini(cfg).to(torch.float32)
ids = torch.randint(0, 250, (2, 24), dtype=torch.long)
ids[0, 9] = 255
ids[1, 15] = 255
cu, mx = M.doc_boundaries(ids, eos_id=255)
ids_flat = ids.reshape(-1)
gy_h = torch.randn(48, 128, dtype=torch.float32)

M.configure_kernel_set("v2_base")
net.zero_grad(set_to_none=True)
h_pre = net.hidden(ids_flat, cu_seqlens=cu, max_seqlen=mx)
(h_pre.float() * gy_h).sum().backward()
grads_pre = {{k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}}

M.configure_kernel_set("gd_joint_opt")
assert inkling_sconv.MODE == 1
if {has_part_ac!r}:
    assert M.G2_EPILOGUE is True and M.G2_KERNEL is True and M.USE_KV_SCONV is True
net.zero_grad(set_to_none=True)
h_a4 = net.hidden(ids_flat, cu_seqlens=cu, max_seqlen=mx)
(h_a4.float() * gy_h).sum().backward()
max_h = (h_a4.float() - h_pre.float()).abs().max().item()
assert max_h < 1e-4, f"max |dHidden| between v2_base and gd_joint_opt = {{max_h}}"
for k, g0 in grads_pre.items():
    dg = (net.get_parameter(k).grad.float() - g0.float()).abs().max().item()
    assert dg < 5e-4, f"grad mismatch on {{k}}: {{dg}}"

# inference_mode safety
with torch.inference_mode():
    out_inf = net.hidden(ids_flat, cu_seqlens=cu, max_seqlen=mx)
    assert out_inf.shape == (48, 128)

# Rule 5c: Variant launchers raise visibly on unsupported shapes/impls
x_bad = torch.randn(16, 60, dtype=torch.bfloat16)  # hd = 30 (unsupported)
d_bad = torch.randn(16, 8, dtype=torch.bfloat16)
sw_bad = torch.randn(4, 1, 60, dtype=torch.float32)
s1 = torch.ones(15, 1, dtype=torch.float32)
s2 = torch.ones(14, 1, dtype=torch.float32)
s3 = torch.ones(13, 1, dtype=torch.float32)
for fn_call in (
    lambda: inkling_sconv._triton_fwd_launch(x_bad, d_bad, sw_bad, s1, s2, s3, 2),
    lambda: inkling_sconv._triton_bwd_launch(x_bad, x_bad, d_bad, sw_bad, s1, s2, s3, 2),
    lambda: inkling_sconv._triton_kv_fwd_launch(x_bad, d_bad, sw_bad, x_bad, d_bad, sw_bad, s1, s2, s3, 2),
    lambda: inkling_sconv._triton_fwd_launch(torch.randn(16, 128, dtype=torch.bfloat16), d_bad, torch.randn(4, 1, 128), s1, s2, s3, 2, cfg="bogus_variant"),
):
    try:
        fn_call()
        raise AssertionError("Expected ValueError on unsupported shape or variant")
    except ValueError:
        pass

try:
    inkling_static_sconv._bwd_launch(x_bad, x_bad, sw_bad.reshape(4, 60), s1, s2, s3, x_bad, 1, 1, 1, 16, 60, 1.0, False, variant="bogus_bwd")
    raise AssertionError("Expected ValueError/KeyError on bogus static_sconv BWD_VARIANT")
except (ValueError,) if {has_part_ac!r} else (ValueError, KeyError):
    pass

inkling_sconv.FWD_IMPL[(2, 64)] = "bogus_fwd"
try:
    inkling_sconv._default_fwd_cfg(16, 2, 64, paired=False)
    raise AssertionError("Expected ValueError on bogus FWD_IMPL")
except ValueError:
    pass
finally:
    inkling_sconv.FWD_IMPL.pop((2, 64), None)

if {has_part_ac!r}:
    k100 = torch.randn(16, 100, dtype=torch.bfloat16)
    w100 = torch.randn(4, 100, dtype=torch.float32)
    o100 = torch.empty_like(k100)
    for fn_ac in (
        lambda: sr35_static_sconv_kv._launch_fwd_kv(k100, k100, w100, w100, s1, s2, s3, o100, o100, "split_u4_r64_c64w2"),
        lambda: sr35_static_sconv_kv._launch_fwd_kv(torch.randn(16, 128, dtype=torch.bfloat16), torch.randn(16, 128, dtype=torch.bfloat16), torch.randn(4, 128), torch.randn(4, 128), s1, s2, s3, torch.empty(16, 128, dtype=torch.bfloat16), torch.empty(16, 128, dtype=torch.bfloat16), "bogus_kv"),
        lambda: inkling_static_sconv._res_bwd_launch(torch.randn(16, 128), torch.randn(16, 128, dtype=torch.bfloat16), torch.randn(16, 128, dtype=torch.bfloat16), torch.randn(4, 1, 128), s1, s2, s3, torch.ones(128), variant="bogus_res"),
    ):
        try:
            fn_ac()
            raise AssertionError("Expected ValueError on unsupported Part A/C shape or variant")
        except ValueError:
            pass

print("[PASS] Isolated import, PRE_A4_KERNEL_SETS parity, inference_mode, and explicit ValueError checks OK:", {tree_dir!r})
"""
    subprocess.check_call([sys.executable, "-I", "-c", code])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=[
        "/workspace/a4_joint_v3_merge",
        "/workspace/a4_joint_v4_merge",
        "/workspace/a4_joint_v5_merge",
        "/workspace/a4_dyn_sconv_v5_merge",
    ])
    args = ap.parse_args()
    for d in args.dirs:
        has_ac = os.path.exists(os.path.join(d, "sr35_static_sconv_kv.py"))
        check_git_clean_vs_g1(d)
        check_isolated_import_and_modes(d, has_part_ac=has_ac)
    print("ALL HOST CODE-REVIEW (#8ed854e #32) CHECKS PASSED.")


if __name__ == "__main__":
    main()
