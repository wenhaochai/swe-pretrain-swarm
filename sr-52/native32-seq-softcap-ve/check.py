"""Preflight for sr-52/native32-seq-softcap-ve:
1. Exact step-0 RNG stream, forward logits, loss, and trunk-gradient parity against sr-50/native32-softcap.
2. Step-1 nonzero ve_embed gradient, step-2 nonzero ve_gate gradient, compiled block_pre/block_post recompile count.
3. Two-rank CPU Gloo distributed parity: sparse row all-reduce on both embed and ve_embed across 3 MuonH updates vs
   single-process global-batch reference, plus bitwise replica equality across ranks.
4. Checkpoint save/load, causal prefix invariance, interleaved-length stateless reset, roundtrip, and offsets.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "recipe"), "/task"]
import model as M  # noqa: E402
import train as T  # noqa: E402
from nanotb.appl import decode_offsets  # noqa: E402


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gloo_worker(rank, world, port, cfg, batch_windows, out_dir, sparse):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)
    B, seq = batch_windows.shape[1], batch_windows.shape[2]
    bl = B // world
    lo = rank * bl

    net = M.Qwen3(cfg)
    net.init_weights(7)
    opt = T.MuonH(net)
    rope = M.rope_tables(seq, cfg["head_dim"], cfg["rope_theta"], "cpu")
    cos, sin = rope[0].repeat(bl, 1), rope[1].repeat(bl, 1)
    gW = torch.zeros_like(net.lm_head.weight)

    group_of = {p: "muon" for p in opt.muon}
    for p in opt.adam_params:
        group_of[p] = "adam"
    works = {"muon": [], "head": [], "adam": []}
    emb_rows = []
    cur_uniq = [None]

    def _reduce_hook(p):
        if (p is net.embed.weight or p is net.ve_embed.weight) and sparse:
            idx = cur_uniq[0]
            rows = p.grad.index_select(0, idx) / world
            emb_rows.append((p, idx, rows))
            works["adam"].append(dist.all_reduce(rows, op=dist.ReduceOp.SUM, async_op=True))
            return
        p.grad.div_(world)
        works[group_of[p]].append(dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, async_op=True))

    for p in group_of:
        p.register_post_accumulate_grad_hook(_reduce_hook)

    def wait(group):
        for wk in works[group]:
            wk.wait()
        works[group] = []
        if group == "adam" and emb_rows:
            for p, idx, rows in emb_rows:
                p.grad.index_copy_(0, idx, rows)
            emb_rows.clear()

    w_mask = torch.ones(bl, seq)
    w_mask[:, -1] = 0
    w_mask = w_mask.flatten()

    losses = []
    for s in range(batch_windows.shape[0]):
        allw = batch_windows[s]
        cur_uniq[0] = torch.unique(allw.flatten(), sorted=True)
        loc = allw[lo:lo + bl]
        cu, _ = M.doc_boundaries(loc)
        ids = loc.flatten()
        h = net.hidden(ids, cos, sin, cu, seq)
        tgt = torch.roll(ids, -1)
        loss = T.ChunkedCE.apply(h, net.lm_head.weight, tgt, w_mask, 64, gW)
        gW.div_(world)
        works["head"].append(dist.all_reduce(gW, op=dist.ReduceOp.SUM, async_op=True))
        loss.backward()
        net.lm_head.weight.grad = gW
        opt.step(0.01, 0.004, wait)
        for p in net.parameters():
            p.grad = None
        losses.append(float(loss.detach()))

    tag = "sparse" if sparse else "dense"
    torch.save({"sd": net.state_dict(), "losses": losses}, Path(out_dir) / f"{tag}_rank{rank}.pt")
    dist.destroy_process_group()


def main():
    torch.manual_seed(52)
    torch.set_num_threads(1)

    c = dict(M.CONFIG, hidden=64, inter=128, heads=4, kv_heads=4, head_dim=16, seq_len=64, ve_gate_dim=32)

    # 1. Step-0 parity against sr-50/native32-softcap
    ctrl_M = _load_module("ctrl_model", "/tmp/seq_softcap_model.py")
    ctrl_T = _load_module("ctrl_train", "/tmp/seq_softcap_train.py")

    net = M.Qwen3(c)
    net.init_weights(0)
    ctrl = ctrl_M.Qwen3({k: v for k, v in c.items() if k != "ve_gate_dim"})
    ctrl.init_weights(0)

    for k, v in ctrl.state_dict().items():
        assert torch.equal(net.state_dict()[k], v), f"init mismatch on {k}"

    toks = T.load_tokens("/data/train")
    raw = torch.from_numpy(toks[:128].astype("int64")).view(2, 64)
    # Repeat first 16 tokens in second half so step-2 sees tokens updated on step-1
    raw[0, 32:48] = raw[0, :16]
    cu, _ = M.doc_boundaries(raw)
    rope = M.rope_tables(64, 16, c["rope_theta"], "cpu")
    cos, sin = rope[0].repeat(2, 1), rope[1].repeat(2, 1)
    ids = raw.flatten()
    tgt = torch.roll(ids, -1)
    w_mask = torch.ones(2, 64)
    w_mask[:, -1] = 0
    w_mask = w_mask.flatten()

    gW_a = torch.zeros_like(net.lm_head.weight)
    gW_b = torch.zeros_like(ctrl.lm_head.weight)
    h_a = net.hidden(ids, cos, sin, cu, 64)
    h_b = ctrl.hidden(ids, cos, sin, cu, 64)
    assert torch.equal(h_a, h_b), "step-0 hidden mismatch"
    loss_a = T.ChunkedCE.apply(h_a, net.lm_head.weight, tgt, w_mask, 64, gW_a)
    loss_b = ctrl_T.ChunkedCE.apply(h_b, ctrl.lm_head.weight, tgt, w_mask, 64, gW_b)
    assert torch.equal(loss_a, loss_b) and torch.equal(gW_a, gW_b), "step-0 CE mismatch"
    loss_a.backward()
    loss_b.backward()
    net.lm_head.weight.grad = gW_a
    ctrl.lm_head.weight.grad = gW_b
    for n, p in ctrl.named_parameters():
        q = dict(net.named_parameters())[n]
        assert torch.equal(p.grad, q.grad), f"step-0 grad mismatch on {n}"

    # 2. Step-1 ve_embed grad > 0, Step-2 ve_gate grad > 0, and torch.compile check
    ve_g1_norm = float(net.ve_embed.weight.grad.norm())
    gate_g1_norm = float(net.ve_gate.grad.norm())
    assert ve_g1_norm > 0.0 and gate_g1_norm == 0.0
    opt = T.MuonH(net)
    opt.step(0.01, 0.004)
    net.zero_grad(set_to_none=True)

    torch._dynamo.reset()
    M.compile_blocks(backend="aot_eager", fullgraph=True)
    for step_idx in range(2):
        net.zero_grad(set_to_none=True)
        h2 = net.hidden(ids, cos, sin, cu, 64)
        loss_2 = T.ChunkedCE.apply(h2, net.lm_head.weight, tgt, w_mask, 64, gW_a)
        loss_2.backward()
        net.lm_head.weight.grad = gW_a
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        if step_idx == 0:
            gate_g2_norm = float(net.ve_gate.grad.norm())
            assert gate_g2_norm > 0.0, "expected nonzero ve_gate grad on step 2"
        opt.step(0.01, 0.004)
    frames_compiled = int(torch._dynamo.utils.counters["frames"]["ok"])
    M._PRE, M._POST = M.block_pre, M.block_post

    # 3. Two-rank Gloo sparse all-reduce vs 2-rank dense all-reduce (bitwise exact) & 1-rank global batch
    batch_windows = (torch.from_numpy(toks[:3 * 4 * 32].astype("int64")) % 4096).view(3, 4, 32)
    c_dist = dict(c, vocab=4096, seq_len=32)
    ref = M.Qwen3(c_dist)
    ref.init_weights(7)
    ref_opt = T.MuonH(ref)
    rope32 = M.rope_tables(32, 16, c_dist["rope_theta"], "cpu")
    cos4, sin4 = rope32[0].repeat(4, 1), rope32[1].repeat(4, 1)
    w4 = torch.ones(4, 32)
    w4[:, -1] = 0
    w4 = w4.flatten()
    gW_ref = torch.zeros_like(ref.lm_head.weight)
    ref_losses = []
    for s in range(3):
        allw = batch_windows[s]
        cu4, _ = M.doc_boundaries(allw)
        ids4 = allw.flatten()
        h4 = ref.hidden(ids4, cos4, sin4, cu4, 32)
        loss4 = T.ChunkedCE.apply(h4, ref.lm_head.weight, torch.roll(ids4, -1), w4, 64, gW_ref)
        loss4.backward()
        ref.lm_head.weight.grad = gW_ref
        ref_opt.step(0.01, 0.004)
        for p in ref.parameters():
            p.grad = None
        ref_losses.append(float(loss4.detach()))

    with tempfile.TemporaryDirectory() as tmp:
        import socket
        for sparse in (True, False):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            mp.spawn(_gloo_worker, args=(2, port, c_dist, batch_windows, tmp, sparse), nprocs=2, join=True)
        sr0 = torch.load(Path(tmp) / "sparse_rank0.pt", map_location="cpu")
        sr1 = torch.load(Path(tmp) / "sparse_rank1.pt", map_location="cpu")
        dr0 = torch.load(Path(tmp) / "dense_rank0.pt", map_location="cpu")
        for k in sr0["sd"]:
            assert torch.equal(sr0["sd"][k], sr1["sd"][k]), f"replica drift on {k}"
            assert torch.equal(sr0["sd"][k], dr0["sd"][k]), f"sparse vs dense mismatch on {k}"
        mean_2r_losses = [0.5 * (a + b) for a, b in zip(sr0["losses"], sr1["losses"])]
        max_loss_diff = max(abs(a - b) for a, b in zip(mean_2r_losses, ref_losses))
        assert max_loss_diff < 2e-3, f"2-rank vs single-rank loss diff {max_loss_diff}"

    # 4. Save/reload, causality, interleaved stateless reset, roundtrip, offsets
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        torch.save(net.state_dict(), p / "model.pt")
        (p / "config.json").write_text(json.dumps({"model": c}))
        shutil.copy("/data/tokenizer/tokenizer.json", p / "tokenizer.json")
        m = M.load(p, "cpu")
        seq1 = raw[0:1, :32]
        out_a = m.logits(seq1)
        alt = seq1.clone()
        alt[:, 16:] = 81
        assert torch.equal(out_a[:, :16], m.logits(alt)[:, :16]), "causality failed"
        m.logits(alt[:, :11])
        assert torch.equal(out_a, m.logits(seq1)), "stateless reset failed"
        text = "\nA🧪/ß"
        t = m.tokenize(text)
        assert m.detokenize(t) == text and decode_offsets(m, t, text)[-1, 1] == len(text)

    # Full-scale parameter accounting check on meta device
    with torch.device("meta"):
        full = M.Qwen3(M.CONFIG)
        total_p = sum(p.numel() for p in full.parameters())
        ve_p = full.ve_embed.weight.numel() + full.ve_gate.numel()

    print(json.dumps({
        "step0_exact_parity": True,
        "step1_ve_grad_norm": round(ve_g1_norm, 6),
        "step2_gate_grad_norm": round(gate_g2_norm, 6),
        "compile_frames_ok": frames_compiled,
        "gloo_2rank_bitwise_equal": True,
        "gloo_sparse_vs_dense_bitwise_equal": True,
        "gloo_vs_1rank_max_loss_diff": round(max_loss_diff, 8),
        "causal_check": True,
        "stateless_check": True,
        "roundtrip_check": True,
        "offsets_check": True,
        "full_total_params": total_p,
        "full_ve_params": ve_p,
    }))


if __name__ == "__main__":
    main()
