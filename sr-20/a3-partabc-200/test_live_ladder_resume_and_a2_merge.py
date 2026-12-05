"""Verify live-ladder segment-boundary checkpoint resume (v1_130m -> a3_v3_prod -> a2+a3_v3) and A2 + A3 v3 merged tree."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def build_a2_plus_a3v3(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    repo = "/dev/shm/sr20_forum_git"
    a3_dir = Path("/workspace/a3_v3_prod")

    for p in a3_dir.iterdir():
        if p.is_file() and p.suffix in (".py", ".json"):
            shutil.copy2(p, dst / p.name)

    a2_extra = [
        "sr19_a2_fwd.py",
        "sr19_attn_fwd128.py",
        "sr53_attn_dq128.py",
        "sr53_attn_gl128.py",
        "sr70_a2_dkv.py",
        "sr70_attn_dkv128.py",
    ]
    for fn in a2_extra:
        blob = subprocess.check_output(
            ["git", "-C", repo, "show", f"origin/sr-53/a2-joint:sr-53/a2-joint/{fn}"]
        )
        (dst / fn).write_bytes(blob)

    tmp = Path("/dev/shm/sr20_a2_a3_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    base_iaf = subprocess.check_output(
        ["git", "-C", repo, "show", "origin/sr-53/v2-g1-hd128-w8:sr-53/v2-g1-hd128-w8/inkling_attn_fused.py"]
    )
    a2_iaf = subprocess.check_output(
        ["git", "-C", repo, "show", "origin/sr-53/a2-joint:sr-53/a2-joint/inkling_attn_fused.py"]
    )
    (tmp / "base_iaf.py").write_bytes(base_iaf)
    (tmp / "a2_iaf.py").write_bytes(a2_iaf)
    shutil.copy2(a3_dir / "inkling_attn_fused.py", dst / "inkling_attn_fused.py")
    rc = subprocess.call(
        [
            "git",
            "merge-file",
            str(dst / "inkling_attn_fused.py"),
            str(tmp / "base_iaf.py"),
            str(tmp / "a2_iaf.py"),
        ]
    )
    assert rc == 0, f"git merge-file failed on inkling_attn_fused.py: rc={rc}"

    model_src = (dst / "model.py").read_text()
    assert "TRITON_CACHE_DIR" not in model_src and "TMPDIR" not in model_src
    shutil.rmtree(tmp, ignore_errors=True)
    print("[PASS] Built merged A2 + A3 v3 tree at", dst, "(git merge-file rc=0, 0 env mutations)")


def run_segment_resume_one(label: str, hidden: int, heads: int, kv_heads: int, head_dim: int, act_ckpt: int, cand_dir: str) -> None:
    worker = Path("/dev/shm/sr20_resume_worker.py")
    worker.write_text(
        f"""
import copy, sys, torch

def load_pkg(d):
    for k in list(sys.modules):
        if k == "model" or k.startswith(("inkling_", "sr19_", "sr20_", "sr46_", "sr53_", "sr70_", "sr72_", "lexical", "cuda_kernels")):
            sys.modules.pop(k, None)
    sys.path.insert(0, d)
    try:
        import model as m
        return m
    finally:
        sys.path.remove(d)

def make_cfg(m):
    return dict(
        m.CONFIG,
        vocab=256, bos_id=1, eos_id=2, eot_id=3,
        layers=6, hidden={hidden}, inter={hidden*2},
        heads={heads}, kv_heads={kv_heads}, head_dim={head_dim},
        seq_len=128, sliding_window_size=32, d_rel=16, rel_extent=32,
        sconv_kernel_size=4, loop_start=3, loop_end=6, loop_num_passes=1,
        n_layers_per_attn_res_block=3, checkpoint_loop=bool({act_ckpt}),
        full_attn_every=6, full_attn_offset=3,
        use_split_band=True, use_smear=True, indep_head=True,
        sublayer_scale=True, attn_out_scale_init=2.0, mlp_out_scale_init=0.5, emb_drop=0.0,
    )

m_base = load_pkg("/opt/start/mainline/v1_130m")
torch.manual_seed(2026)
mod_ref = m_base.Inkling2Mini(make_cfg(m_base)).to(torch.float32)
opt_ref = torch.optim.AdamW(mod_ref.parameters(), lr=3e-4)

torch.manual_seed(99)
batches = []
for _ in range(4):
    ids = torch.randint(4, 250, (2, 128), dtype=torch.long)
    ids[0, 63] = 1
    ids[1, 47] = 1
    ids[1, 95] = 1
    tgt = torch.randint(4, 250, (2, 128), dtype=torch.long)
    batches.append((ids, tgt))

def fwd_loss(m_pkg, net, ids, tgt):
    cu, mx = m_pkg.doc_boundaries(ids, eos_id=2)
    h = net.hidden(ids.reshape(-1), cu, mx)
    logits = torch.nn.functional.linear(h, net.lm_head.weight)
    return torch.nn.functional.cross_entropy(logits, tgt.view(-1)), logits

losses_ref = []
for s in range(2):
    opt_ref.zero_grad(set_to_none=True)
    loss, _ = fwd_loss(m_base, mod_ref, batches[s][0], batches[s][1])
    loss.backward()
    opt_ref.step()
    losses_ref.append(float(loss.detach()))

ckpt = {{"model": copy.deepcopy(mod_ref.state_dict()), "opt": copy.deepcopy(opt_ref.state_dict())}}

for s in range(2, 4):
    opt_ref.zero_grad(set_to_none=True)
    loss, _ = fwd_loss(m_base, mod_ref, batches[s][0], batches[s][1])
    loss.backward()
    opt_ref.step()
    losses_ref.append(float(loss.detach()))

m_cand = load_pkg({cand_dir!r})
mod_cand = m_cand.Inkling2Mini(make_cfg(m_cand)).to(torch.float32)
assert list(mod_cand.state_dict().keys()) == list(ckpt["model"].keys())
mod_cand.load_state_dict(ckpt["model"], strict=True)
opt_cand = torch.optim.AdamW(mod_cand.parameters(), lr=3e-4)
opt_cand.load_state_dict(ckpt["opt"])

losses_cand = losses_ref[:2] + []
for s in range(2, 4):
    opt_cand.zero_grad(set_to_none=True)
    loss, _ = fwd_loss(m_cand, mod_cand, batches[s][0], batches[s][1])
    loss.backward()
    opt_cand.step()
    losses_cand.append(float(loss.detach()))

max_dloss = max(abs(a - b) for a, b in zip(losses_ref, losses_cand))
max_param_diff = max(float((mod_ref.state_dict()[k] - mod_cand.state_dict()[k]).abs().max()) for k in ckpt["model"])
with torch.inference_mode():
    mod_ref.eval()
    mod_cand.eval()
    _, log_ref = fwd_loss(m_base, mod_ref, batches[0][0], batches[0][1])
    _, log_cand = fwd_loss(m_cand, mod_cand, batches[0][0], batches[0][1])
    infer_diff = float((log_ref - log_cand).abs().max())

assert max_dloss == 0.0, f"max_dloss={{max_dloss}}"
assert max_param_diff == 0.0, f"max_param_diff={{max_param_diff}}"
assert infer_diff == 0.0, f"infer_diff={{infer_diff}}"
print(f"[PASS] Segment-boundary resume v1_130m -> {{ {cand_dir!r} }} ({label}): max_dloss={{max_dloss}}, max_param_diff={{max_param_diff}}, infer_diff={{infer_diff}}")
""",
        encoding="utf-8",
    )
    try:
        subprocess.run([sys.executable, "-I", str(worker)], check=True)
    finally:
        worker.unlink(missing_ok=True)


def main() -> None:
    merged = Path("/dev/shm/sr20_a2_plus_a3v3")
    build_a2_plus_a3v3(merged)
    run_segment_resume_one("hd64_gqa2", 128, 2, 1, 64, 0, "/workspace/a3_v3_prod")
    run_segment_resume_one("hd128_gqa4_ckpt1_1_2b_like", 512, 4, 1, 128, 1, "/workspace/a3_v3_prod")
    run_segment_resume_one("hd128_gqa4_ckpt1_a2_plus_a3v3", 512, 4, 1, 128, 1, str(merged))
    subprocess.run([sys.executable, "-I", "/workspace/test_causal_multidoc_fa3.py", str(merged)], check=True)
    env = dict(os.environ, TMPDIR="/dev/shm")
    subprocess.run(
        [
            sys.executable,
            "/opt/start/tools/preflight.py",
            "--nanotb-root",
            "/dev/shm/sr20_task_compat",
            "--train-args",
            "--seq_len 256 --layers 2 --hidden 512 --inter 1024 --heads 4 --kv_heads 1 --head_dim 128 --batch 2 --micro 1 --compile 0",
            str(merged),
        ],
        env=env,
        check=True,
    )
    shutil.rmtree(merged, ignore_errors=True)
    print("ALL_LIVE_LADDER_RESUME_AND_A2_MERGE_CHECKS_OK")


if __name__ == "__main__":
    main()
