"""Comprehensive 8-rank verification of Wave-2 Part B v8.0 (`split_b0_ag`) in `/workspace/a9_part_b_v8_wip`."""
from __future__ import annotations

import copy
import os
import pathlib
import re
import socket
import subprocess
import sys

os.environ["TRITON_INTERPRET"] = "1"
os.environ.pop("NANOTB_CPU_BF16_TEST", None)

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

V8_DIR = "/workspace/a9_part_b_v8_wip"


def check_static_and_import_hygiene():
    src = (pathlib.Path(V8_DIR) / "sr27_comm_ag.py").read_text()
    forbidden = [
        r"\btl\.atomic_",
        r"torch\._dynamo\.config\s*\.\s*\w+\s*=",
        r"torch\._inductor\.config\s*\.\s*\w+\s*=",
        r"torch\.library\.",
        r"TRITON_CACHE_DIR",
        r"allow_tf32\s*=",
    ]
    hits = [pat for pat in forbidden if re.search(pat, src)]
    assert not hits, f"Forbidden patterns found in sr27_comm_ag.py: {hits}"

    code = (
        "import os, sys; sys.path.insert(0, '/workspace/a9_part_b_v8_wip'); "
        "import torch._dynamo; "
        "e0 = dict(os.environ); d0 = {k: getattr(torch._dynamo.config, k) for k in dir(torch._dynamo.config) if not k.startswith('_')}; "
        "import sr27_comm_ag; "
        "e1 = dict(os.environ); d1 = {k: getattr(torch._dynamo.config, k) for k in dir(torch._dynamo.config) if not k.startswith('_')}; "
        "assert e0 == e1, f'ENV DIFF: {set(e1) ^ set(e0)}'; "
        "assert d0 == d1, 'DYNAMO DIFF'; "
        "print('IMPORT_HYGIENE_OK')"
    )
    out = subprocess.check_output(["python3", "-I", "-B", "-c", code], text=True)
    assert "IMPORT_HYGIENE_OK" in out, out
    print("IMPORT_AND_STATIC_HYGIENE_OK")


def check_4shape_ksplit():
    sys.path.insert(0, V8_DIR)
    import sr54_comm_rs

    shapes = [
        ("130m", 12, 768, 2048, 8),
        ("300m", 14, 1536, 4096, 8),
        ("520m", 18, 2048, 5952, 8),
        ("1.2b", 18, 2960, 7880, 8),
    ]
    for name, L, D, I, world in shapes:
        layers = nn.ModuleList()
        for _ in range(L):
            blk = nn.Module()
            blk.attn = nn.Linear(D, D, bias=False)
            blk.gate_proj = nn.Linear(D, I, bias=False)
            blk.up_proj = nn.Linear(D, I, bias=False)
            blk.down_proj = nn.Linear(I, D, bias=False)
            layers.append(blk)
        mdl = nn.Module()
        mdl.layers = layers
        muon_params = []
        is_tr = []
        for blk in layers:
            for m_name in ("attn", "gate_proj", "up_proj", "down_proj"):
                p = getattr(blk, m_name).weight
                tr = p.shape[0] < p.shape[1]
                muon_params.append(p)
                is_tr.append(tr)
        groups = {}
        for oi, p in enumerate(muon_params):
            k = (p.shape[1], p.shape[0]) if is_tr[oi] else (p.shape[0], p.shape[1])
            groups.setdefault(k, []).append(oi)
        mlp_key = (I, D)
        lpb = sr54_comm_rs.default_layers_per_bucket(L)
        bal = sr54_comm_rs.compute_bucket_balanced_layout(mdl, muon_params, groups, world, lpb)
        p_idx = bal["padded_idx"][mlp_key]
        per_k = len(p_idx) // world
        p2s = bal["param_to_slot"]
        later_ids = {id(p) for blk in layers[1:] for p in blk.parameters()}
        l0_ois = [oi for oi in groups[mlp_key] if id(muon_params[oi]) not in later_ids]
        k_sp = max((p2s[oi][1] % per_k) for oi in l0_ois) + 1
        full_mb = (world * per_k * I * D * 2) / (1024 * 1024)
        l0_mb = (world * k_sp * I * D * 2) / (1024 * 1024)
        assert k_sp == 1, f"{name}: expected k_sp=1, got {k_sp}"
        assert 0 < k_sp < per_k, f"{name}: k_sp={k_sp}, per_k={per_k}"
        print(
            f"SHAPE {name}: per_k={per_k}, k_sp={k_sp}, "
            f"full_b0_ag={full_mb:.1f} MiB -> l0_ag={l0_mb:.1f} MiB ({full_mb / l0_mb:.2f}x smaller)"
        )


def _mlp_post_normed(h_mlp, wg, wu, wd, x):
    return x + F.linear(F.silu(F.linear(h_mlp, wg)) * F.linear(h_mlp, wu), wd)


_MLP_POST_NORMED = _mlp_post_normed


class _DummyStream:
    def wait_stream(self, _other):
        pass

    def wait_event(self, _ev):
        pass


class _DummyStreamCtx:
    def __init__(self, _s):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class _DummyEvent:
    def __init__(self, **_kw):
        pass

    def record(self, _s=None):
        pass


class _Block(nn.Module):
    def __init__(self, d: int, inter: int):
        super().__init__()
        self.qkv = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, 32, bias=False)
        self.smear_proj = nn.Linear(16, d, bias=False)
        self.norm1 = nn.Parameter(torch.ones(d))
        self.mlp_res_query = nn.Parameter(torch.zeros(d))
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cb = self.__dict__.get("_sr27_ag_cb", None)
        if cb is not None:
            cb()
        h = x * self.norm1
        kv = F.linear(h, self.kv_proj.weight).repeat(1, 2)
        sm = F.linear(h[:, :16], self.smear_proj.weight)
        x = x + 0.1 * (F.linear(torch.tanh(F.linear(h, self.qkv.weight)), self.o_proj.weight) + kv + sm)
        h_mlp = x + 0.0 * self.mlp_res_query
        return _MLP_POST_NORMED(h_mlp, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight, x)


class _ToyInkling(nn.Module):
    def __init__(self, vocab: int = 96, d: int = 64, inter: int = 192, n_layers: int = 6):
        super().__init__()
        self.c = {"loop_num_passes": 1}
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_Block(d, inter) for _ in range(n_layers)])
        self.norm_f = nn.Parameter(torch.ones(d))
        self.lm_head = nn.Linear(d, vocab, bias=False)
        rows = torch.arange(vocab, dtype=torch.long).unsqueeze(1).repeat(1, 3)
        for idx in range(72, vocab):
            rows[idx, 0] = idx - 48
            rows[idx, 1] = idx - 32
            rows[idx, 2] = idx - 16
        self.surface_rows = rows
        self.head_surface_rows = rows.clone()
        self._ws_dirty = True

    def hidden(self, ids: torch.Tensor, num_passes=None) -> torch.Tensor:
        x = self.embed.weight.index_select(0, ids)
        for blk in self.layers:
            x = blk(x)
        return x * self.norm_f


def _step_opt(opt, mdl, ids: torch.Tensor, step_idx: int):
    opt.zero_grads()
    h = mdl.hidden(ids)
    opt._ag_engine.finish_all()
    trace = list(opt._ag_engine.last_hook_trace)
    logits = h.float() @ opt.head_act.float().t()
    loss = logits.square().mean()
    loss.backward()
    V = opt.head_vocab
    gW = torch.zeros_like(opt.head_act_pad, dtype=torch.float32)
    gW[:V] = (2.0 * logits.detach().t() @ h.detach().float()) / float(logits.numel())
    hw = [dist.all_reduce(gW, op=dist.ReduceOp.AVG, async_op=True)]
    opt.step(0.015, 0.006, gW, hw, mom_cd_frac=0.05 * step_idx, batch_mult=1.0)
    return loss, trace


def _worker(rank: int, world: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["OTINK_A9_ATTN_FIRST_MIN_MB"] = "0.0"
    os.environ["OTINK_A9_SPLIT_B0_AG"] = "1"
    dist.init_process_group("gloo", rank=rank, world_size=world)

    sys.path.insert(0, V8_DIR)
    import optim_zero1 as OZ
    LEX = OZ.LEX

    _Block.forward.__globals__["_MLP_POST_NORMED"] = _mlp_post_normed

    ag_calls = []
    deferred_rest_state = {"defer": False, "pending_fn": None}

    def _sim_all_gather_into_tensor(out_t: torch.Tensor, in_t: torch.Tensor, group=None, async_op: bool = False):
        ag_calls.append((tuple(out_t.shape), tuple(in_t.shape), int(out_t.data_ptr())))
        ws = dist.get_world_size(group) if group is not None else world
        chunks = [c.view_as(in_t) for c in out_t.chunk(ws, dim=0)]
        if deferred_rest_state["defer"] and out_t.ndim == 3 and set(out_t.shape[1:]) == {64, 192} and out_t.shape[0] > world:
            saved_in = in_t.clone()
            out_t.fill_(float("nan"))

            def _finish():
                dist.all_gather(chunks, saved_in.contiguous(), group=group)

            deferred_rest_state["pending_fn"] = _finish

            class _W:
                def wait(self):
                    pass

            return _W() if async_op else None

        dist.all_gather(chunks, in_t.contiguous(), group=group)

        class _W2:
            def wait(self):
                pass

        return _W2() if async_op else None

    orig_ag_into = dist.all_gather_into_tensor
    orig_cur_stream = torch.cuda.current_stream
    orig_stream_cls = torch.cuda.Stream
    orig_stream_ctx = torch.cuda.stream
    orig_event_cls = torch.cuda.Event
    orig_capturing = torch.cuda.is_current_stream_capturing

    dist.all_gather_into_tensor = _sim_all_gather_into_tensor
    torch.cuda.current_stream = lambda _d=None: _DummyStream()
    torch.cuda.Stream = lambda **_kw: _DummyStream()
    torch.cuda.stream = _DummyStreamCtx
    torch.cuda.Event = _DummyEvent
    torch.cuda.is_current_stream_capturing = lambda *_a, **_kw: False

    try:
        torch.manual_seed(2026)
        m_stock = _ToyInkling()
        LEX.zero_non_owner_(m_stock.embed.weight.data, m_stock.surface_rows)
        LEX.zero_non_owner_(m_stock.lm_head.weight.data, m_stock.head_surface_rows)
        m_v8 = copy.deepcopy(m_stock)

        opt_stock = OZ.ShardedInklingMuonH(
            m_stock,
            rank=rank,
            world=world,
            rs_overlap=False,
            rs_bucket_balance=False,
            ag_overlap=False,
            zero1_adam=False,
            act_dtype=torch.bfloat16,
        )
        opt_v8 = OZ.ShardedInklingMuonH(
            m_v8,
            rank=rank,
            world=world,
            rs_overlap=False,
            rs_bucket_balance=True,
            ag_overlap=True,
            zero1_adam=False,
            act_dtype=torch.bfloat16,
        )

        def _enable_sim_cuda_async(eng_obj):
            eng_obj.use_cuda = True
            eng_obj._cpu_triton_interpret = True
            eng_obj._async_resources_ready = False
            eng_obj._ensure_async_resources()
            orig_rpr = eng_obj.run_post_rs_phase

            def _wrapped_rpr(**kw):
                kw["is_gloo"] = False
                return orig_rpr(**kw)

            eng_obj.run_post_rs_phase = _wrapped_rpr
            orig_wb0r = eng_obj.wait_b0_rest

            def _hooked_wb0r():
                if deferred_rest_state["pending_fn"] is not None:
                    fn = deferred_rest_state["pending_fn"]
                    deferred_rest_state["pending_fn"] = None
                    fn()
                    eng_obj.bucket0_rest.launch(True)
                orig_wb0r()

            eng_obj.wait_b0_rest = _hooked_wb0r

        eng = opt_v8._ag_engine
        _enable_sim_cuda_async(eng)

        key0 = eng.b0_keys[0]
        assert set(key0) == {64, 192}, key0
        assert eng._use_split_b0_ag is True, "Expected _use_split_b0_ag=True"
        assert eng._b0_k_split == 1, f"Expected k_split=1, got {eng._b0_k_split}"
        w0_ptr = int(opt_v8.w_act_tot[key0].data_ptr())
        assert int(eng._b0_split_l0_dst.data_ptr()) == w0_ptr, "Zero-alloc view check failed"

        # Test A1: warmup() before step 1 preserves exact initial weights & versions
        vers_before = [int(p._version) for p in opt_v8.muon_params]
        snap_before = [p.detach().clone() for p in opt_v8.muon_params]
        eng.warmup()
        vers_after = [int(p._version) for p in opt_v8.muon_params]
        assert vers_before == vers_after, "warmup() mutated _version!"
        max_w_drift = max((a - b).abs().max().item() for a, b in zip(snap_before, opt_v8.muon_params))
        assert max_w_drift == 0.0, f"warmup() drifted weights by {max_w_drift}"

        losses_s, losses_v = [], []
        for s in range(1, 5):
            ids = torch.randint(0, 96, (24,), generator=torch.Generator().manual_seed(9000 + s * 31 + rank))
            ls, _ = _step_opt(opt_stock, m_stock, ids, s)
            opt_stock.update_ema(0.9, 0.99)
            opt_stock.update_swa(include_late=True)

            deferred_rest_state["defer"] = True
            ag_calls.clear()
            lv, trace_v = _step_opt(opt_v8, m_v8, ids, s)
            assert not torch.isnan(lv), f"NaN loss at step {s}!"
            opt_v8.update_ema(0.9, 0.99)
            opt_v8.update_swa(include_late=True)
            deferred_rest_state["defer"] = False

            b0_ags = [c for c in ag_calls if c[0][1:] == key0]
            assert len(b0_ags) == 2, f"Expected 2 split b0 AGs, got {b0_ags}"
            assert b0_ags[0][0] == (8, *key0) and b0_ags[0][1] == (1, *key0), b0_ags
            assert b0_ags[1][0] == (16, *key0) and b0_ags[1][1] == (2, *key0), b0_ags
            if s >= 2:
                assert trace_v == ["blk0_entry", "blk0_pre_mlp", "blk1_entry", "head_wait"], trace_v

            losses_s.append(float(ls.item()))
            losses_v.append(float(lv.item()))

        max_dl = max(abs(a - b) for a, b in zip(losses_s, losses_v))
        assert max_dl < 1e-6, f"4-step parity max_dl={max_dl}"

        # Test A2: warmup() mid-training right after split_b0_ag step!
        assert eng._b0_split_layout_active is True
        eng.finish_all()
        snap_mid = [p.detach().clone() for p in opt_v8.muon_params]
        eng.warmup()
        max_mid_drift = max((a - b).abs().max().item() for a, b in zip(snap_mid, opt_v8.muon_params))
        assert max_mid_drift == 0.0, f"Mid-training warmup() drifted weights by {max_mid_drift}"

        # Run step 5 so _b0_split_layout_active is True again!
        ids5 = torch.randint(0, 96, (24,), generator=torch.Generator().manual_seed(9999 + rank))
        _step_opt(opt_stock, m_stock, ids5, 5)
        _step_opt(opt_v8, m_v8, ids5, 5)
        assert eng._b0_split_layout_active is True

        # Test C: Direct load_rank_state_dict onto LIVE _b0_split_layout_active=True optimizer WITHOUT rank_state_dict()!
        stock_sd = opt_stock.rank_state_dict()
        obj_s = [stock_sd if rank == 0 else None]
        dist.broadcast_object_list(obj_s, src=0)
        shared_s = obj_s[0]

        m_direct = copy.deepcopy(m_v8)
        opt_direct = OZ.ShardedInklingMuonH(
            m_direct,
            rank=rank,
            world=world,
            rs_overlap=False,
            rs_bucket_balance=True,
            ag_overlap=True,
            zero1_adam=False,
            act_dtype=torch.bfloat16,
        )
        _enable_sim_cuda_async(opt_direct._ag_engine)
        _step_opt(opt_direct, m_direct, ids5, 5)
        assert opt_direct._ag_engine._b0_split_layout_active is True

        opt_direct.load_rank_state_dict(stock_sd, shared_s)
        assert opt_direct._ag_engine._b0_split_layout_active is False
        ids6 = torch.randint(0, 96, (24,), generator=torch.Generator().manual_seed(7777 + rank))
        l_dir = (m_direct.hidden(ids6).float() @ opt_direct.head_act.float().t()).square().mean()
        l_stk = (m_stock.hidden(ids6).float() @ opt_stock.head_act.float().t()).square().mean()
        dl_direct = abs(float(l_dir.item()) - float(l_stk.item()))
        assert dl_direct < 1e-6, f"Direct load_rank_state_dict without rank_state_dict failed: dl={dl_direct}"

        # Test B: rank_state_dict() on _b0_split_layout_active=True opt_v8 -> load into Stock!
        v8_sd = opt_v8.rank_state_dict()
        assert eng._b0_split_layout_active is False
        obj_v = [v8_sd if rank == 0 else None]
        dist.broadcast_object_list(obj_v, src=0)
        shared_v = obj_v[0]
        opt_stock.load_rank_state_dict(v8_sd, shared_v)
        eng.finish_all()
        l_v8 = (m_v8.hidden(ids6).float() @ opt_v8.head_act.float().t()).square().mean()
        l_stk2 = (m_stock.hidden(ids6).float() @ opt_stock.head_act.float().t()).square().mean()
        dl_rev = abs(float(l_v8.item()) - float(l_stk2.item()))
        assert dl_rev < 1e-6, f"Reverse v8 -> Stock hot-swap failed: dl_rev={dl_rev}"

        # Test D + E: Largest-First switch + reset_from_model()!
        eng.step_has_sync_barrier = True
        _step_opt(opt_v8, m_v8, ids6, 6)
        assert eng._b0_split_layout_active is False
        eng.finish_all()
        eng.step_has_sync_barrier = False
        opt_v8.reset_from_model()

        if rank == 0:
            print(
                f"8RANK_PART_B_V8_ALL_PASS: max_dl={max_dl:.3e}, dl_direct={dl_direct:.3e}, "
                f"dl_rev={dl_rev:.3e}"
            )
    finally:
        dist.all_gather_into_tensor = orig_ag_into
        torch.cuda.current_stream = orig_cur_stream
        torch.cuda.Stream = orig_stream_cls
        torch.cuda.stream = orig_stream_ctx
        torch.cuda.Event = orig_event_cls
        torch.cuda.is_current_stream_capturing = orig_capturing
        dist.destroy_process_group()


if __name__ == "__main__":
    check_static_and_import_hygiene()
    check_4shape_ksplit()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(8, port), nprocs=8, join=True)
