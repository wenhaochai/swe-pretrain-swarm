"""Multi-rank (`world=8` Gloo) FP32 + BF16 Parity, SWA/EMA, `inference_mode`,
and 3-Way `rank_state_dict()` <-> `load_rank_state_dict()` Cross-Compatibility Test for `sr36_zero1_adam.py`.
"""
import copy
import importlib.util
import os
import sys
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, "/workspace/a9_zero1_adam")
import lexical as LEX  # noqa: E402


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, lin_dtype: torch.dtype):
        super().__init__()
        self.ln = nn.Parameter(torch.ones(hidden))
        self.gate_3d = nn.Parameter(torch.randn(2, 2, hidden // 4) * 0.02)
        self.q_proj = nn.Linear(hidden, hidden, bias=False, dtype=lin_dtype)
        self.up_proj = nn.Linear(hidden, inter, bias=False, dtype=lin_dtype)
        self.down_proj = nn.Linear(inter, hidden, bias=False, dtype=lin_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = self.q_proj.weight.dtype
        xn = (x.float() * self.ln + self.gate_3d.mean()).to(dt)
        return x + self.down_proj(nn.functional.silu(self.up_proj(self.q_proj(xn)))).float()


class TinyHybridModel(nn.Module):
    """Exercises `LEX.embed` 4-channel `DualSurface`, `model.layers` 2D Muon trunk, `non_2d`, and `lm_head`."""

    def __init__(self, vocab: int, hidden: int, inter: int, lin_dtype: torch.dtype = torch.float32, use_surface: bool = True):
        super().__init__()
        self.vocab_size = vocab
        self.hidden_dim = hidden
        self.lin_dtype = lin_dtype
        self.embed = nn.Embedding(vocab, hidden)
        self.embed.weight.data.normal_(0.0, 0.02)
        self.layers = nn.ModuleList([_TinyBlock(hidden, inter, lin_dtype) for _ in range(3)])
        self.final_ln = nn.Parameter(torch.ones(hidden))
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.float32)
        self.lm_head.weight.data.normal_(0.0, 0.02)
        self._ws_dirty = True

        if use_surface:
            sr = torch.arange(vocab, dtype=torch.long).unsqueeze(1).repeat(1, 3)
            for v in range(min(32, vocab)):
                sr[v, 0] = (v * 3 + 1) % vocab
                sr[v, 1] = (v * 5 + 2) % vocab
                sr[v, 2] = (v * 7 + 3) % vocab
            self.register_buffer("surface_rows", sr)
            self.register_buffer("head_surface_rows", sr.clone())
        else:
            self.surface_rows = None
            self.head_surface_rows = None

    def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
        h = LEX.embed(ids, self.embed.weight, self.surface_rows).float()
        for blk in self.layers:
            h = blk(h)
        return (h * self.final_ln).to(self.lin_dtype)


def _run_synthetic_step(model, opt, rank: int, world: int, step_idx: int, n_micro: int, lr: float, adam_lr: float):
    V = model.vocab_size
    opt.zero_grads()
    gW_acc = torch.zeros((opt.head_vocab_pad, model.hidden_dim), dtype=torch.float32)
    loss_acc = 0.0
    for m_i in range(n_micro):
        g = torch.Generator()
        g.manual_seed(10000 * step_idx + 100 * m_i + rank)
        ids = torch.randint(0, V, (4, 16), generator=g)
        tgt = torch.randint(0, V, (4 * 16,), generator=g)
        h = model.forward_hidden(ids).reshape(-1, model.hidden_dim)
        logits = h.float() @ opt.head_act.float().t()
        loss = nn.functional.cross_entropy(logits, tgt) / float(n_micro)
        loss_acc += float(loss.detach().item())
        g_logits = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        g_h = (g_logits @ opt.head_act.float()).to(h.dtype)
        g_w = g_logits.t() @ h.float()
        gW_acc[:V].add_(g_w)
        if m_i == n_micro - 1 and hasattr(opt, "begin_backward_comm"):
            opt.begin_backward_comm()
        h.backward(g_h)

    if world > 1:
        dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG)
    st = opt.step(lr=lr, adam_lr=adam_lr, gW_full_or_pad=gW_acc, head_works_list=[], mom_cd_frac=0.1, batch_mult=1.0)
    st["loss"] = loss_acc
    return st


def _assert_close_models(m_ref, m_new, tag: str, atol: float = 1e-6):
    bad = []
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_new.named_parameters()):
        assert n1 == n2
        diff = (p1.detach().float() - p2.detach().float()).abs().max().item()
        if diff > atol:
            bad.append((n1, str(p1.dtype), diff))
    assert not bad, f"[{tag}] params > {atol}: {bad}"


def _worker(rank: int, world: int, init_file: str):
    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        OZ_ref = _load_mod("oz_ref", "/opt/start/mainline/v1_130m/optim_zero1.py")
        OZ_new = _load_mod("oz_new", "/workspace/a9_zero1_adam/optim_zero1.py")

        # 1. Pure FP32 (`NANOTB_CPU_BF16_TEST=0`, Rule 12(a) `<= 1e-6` exact math) + BF16 (`Rule 12(b)`)
        for bf16_mode, vocab, emb_wd, n_micro, bucket_mb in [
            ("0", 256, 0.04, 1, 0.0),    # Pure FP32, exact V%8==0, AdamW 2-group
            ("0", 256, 0.04, 3, 0.02),   # Pure FP32, micro=3, MuonBucketCoalescer multi-bucket
            ("0", 250, 0.00, 2, 0.02),   # Pure FP32, padded V%8!=0, Adam 1-group + MuonBucketCoalescer
            ("1", 256, 0.04, 3, 0.02),   # BF16 trunk, micro=3, MuonBucketCoalescer multi-bucket
        ]:
            os.environ["NANOTB_CPU_BF16_TEST"] = bf16_mode
            os.environ["OTINK_COMM_BUCKET_MB"] = str(bucket_mb)
            lin_dt = torch.bfloat16 if bf16_mode == "1" else torch.float32
            param_tol = 2e-3 if bf16_mode == "1" else 1e-6
            stat_tol = 5e-4 if bf16_mode == "1" else 1e-5
            torch.manual_seed(777)
            m_ref = TinyHybridModel(vocab=vocab, hidden=64, inter=96, lin_dtype=lin_dt, use_surface=True)
            m_new = copy.deepcopy(m_ref)

            opt_ref = OZ_ref.ShardedInklingMuonH(
                m_ref, rank=rank, world=world, max_grad_norm=0.5, emb_wd=emb_wd, head_row_eq=0.015
            )
            opt_new = OZ_new.ShardedInklingMuonH(
                m_new, rank=rank, world=world, max_grad_norm=0.5, emb_wd=emb_wd, head_row_eq=0.015
            )

            for s in range(1, 6):
                st_r = _run_synthetic_step(m_ref, opt_ref, rank, world, s, n_micro=n_micro, lr=0.02, adam_lr=0.003)
                st_n = _run_synthetic_step(m_new, opt_new, rank, world, s, n_micro=n_micro, lr=0.02, adam_lr=0.003)
                d_loss = abs(st_r["loss"] - st_n["loss"])
                assert d_loss <= (1e-6 if s == 1 or bf16_mode == "0" else 1e-4), f"loss diff step {s}: {d_loss}"
                for k in ("gnorm_emb", "gnorm_adam", "gnorm_head", "gnorm_muon"):
                    dr = abs(float(st_r[k].item()) - float(st_n[k].item()))
                    assert dr <= (1e-5 if s == 1 else stat_tol), f"stat {k} mismatch at step {s}: {dr}"
                _assert_close_models(
                    m_ref, m_new,
                    f"bf16={bf16_mode},V={vocab},wd={emb_wd},mc={n_micro},bk={bucket_mb},s={s}",
                    atol=(1e-6 if s == 1 else param_tol),
                )
                if s >= 2:
                    opt_ref.update_swa(include_late=(s >= 4))
                    opt_new.update_swa(include_late=(s >= 4))
                    opt_ref.update_ema(pema_gamma=1.5)
                    opt_new.update_ema(pema_gamma=1.5)

            for kind in ("swa", "swa_sph05", "swa_late", "ema_slow_sph075", "blend_swa_final"):
                assert opt_ref.sync_avg_to_model(kind) == opt_new.sync_avg_to_model(kind)
                _assert_close_models(m_ref, m_new, f"avg:{kind}", atol=param_tol)
            opt_ref.restore_final_to_model()
            opt_new.restore_final_to_model()
            _assert_close_models(m_ref, m_new, "restore_final", atol=param_tol)

            fe_ref = opt_ref.export_folded_eval_state_dict(use_ema_slow=True)
            fe_new = opt_new.export_folded_eval_state_dict(use_ema_slow=True)
            if rank == 0:
                assert set(fe_ref.keys()) == set(fe_new.keys())
                for k in fe_ref:
                    d = (fe_ref[k].float() - fe_new[k].float()).abs().max().item()
                    assert d <= param_tol, f"folded_eval {k} diff={d}"

        # 2. 3-way `rank_state_dict()` <-> `load_rank_state_dict()` cross-compatibility (`Rule 12(e)`) in pure FP32 (`<= 1e-6`)
        os.environ["NANOTB_CPU_BF16_TEST"] = "0"
        os.environ["OTINK_COMM_BUCKET_MB"] = "0.0"
        torch.manual_seed(999)
        base_init = TinyHybridModel(vocab=256, hidden=64, inter=96, lin_dtype=torch.float32, use_surface=True)

        m_cont = copy.deepcopy(base_init)
        opt_cont = OZ_ref.ShardedInklingMuonH(
            m_cont, rank=rank, world=world, max_grad_norm=0.5, emb_wd=0.04, head_row_eq=0.015
        )
        for s in range(1, 7):
            _run_synthetic_step(m_cont, opt_cont, rank, world, s, n_micro=2, lr=0.02, adam_lr=0.003)
            opt_cont.update_swa(include_late=True)
            opt_cont.update_ema()

        m_a = copy.deepcopy(base_init)
        opt_a = OZ_ref.ShardedInklingMuonH(
            m_a, rank=rank, world=world, max_grad_norm=0.5, emb_wd=0.04, head_row_eq=0.015
        )
        m_b = copy.deepcopy(base_init)
        opt_b = OZ_new.ShardedInklingMuonH(
            m_b, rank=rank, world=world, max_grad_norm=0.5, emb_wd=0.04, head_row_eq=0.015
        )
        for s in range(1, 4):
            _run_synthetic_step(m_a, opt_a, rank, world, s, n_micro=2, lr=0.02, adam_lr=0.003)
            opt_a.update_swa(include_late=True)
            opt_a.update_ema()
            _run_synthetic_step(m_b, opt_b, rank, world, s, n_micro=2, lr=0.02, adam_lr=0.003)
            opt_b.update_swa(include_late=True)
            opt_b.update_ema()

        rsd_a = opt_a.rank_state_dict()
        rsd_b = opt_b.rank_state_dict()
        assert set(rsd_a.keys()) == set(rsd_b.keys()), f"rank {rank} key mismatch: {set(rsd_a) ^ set(rsd_b)}"
        for kk in ("swa_n", "swa_late_n", "ema_n"):
            assert rsd_a[kk] == rsd_b[kk], f"rank {rank} {kk}: {rsd_a[kk]} vs {rsd_b[kk]}"
        for kk in ("P_sh", "swa_P_sh", "ema_slow_P_sh"):
            for gk in rsd_a[kk]:
                dd = (rsd_a[kk][gk] - rsd_b[kk][gk]).abs().max().item()
                assert dd <= 1e-6, f"rank {rank} rsd[{kk}][{gk}] diff={dd}"
        for kk in ("head_sh", "swa_head_sh", "ema_slow_head_sh"):
            dd = (rsd_a[kk] - rsd_b[kk]).abs().max().item()
            assert dd <= 1e-6, f"rank {rank} rsd[{kk}] diff={dd}"
        if rank == 0:
            assert set(rsd_a["adam_state"]["state"].keys()) == set(rsd_b["adam_state"]["state"].keys())
            for idx_k in rsd_a["adam_state"]["state"]:
                for t_k in ("exp_avg", "exp_avg_sq"):
                    da = rsd_a["adam_state"]["state"][idx_k][t_k]
                    db = rsd_b["adam_state"]["state"][idx_k][t_k]
                    assert da.shape == db.shape
                    assert (da - db).abs().max().item() <= 1e-6

        obj_list = [rsd_a if rank == 0 else None, rsd_b if rank == 0 else None]
        dist.broadcast_object_list(obj_list, src=0)
        shared_a, shared_b = obj_list[0], obj_list[1]

        m_v1_to_sr36 = copy.deepcopy(base_init)
        m_v1_to_sr36.load_state_dict(m_a.state_dict())
        opt_v1_to_sr36 = OZ_new.ShardedInklingMuonH(
            m_v1_to_sr36, rank=rank, world=world, max_grad_norm=0.5, emb_wd=0.04, head_row_eq=0.015
        )
        opt_v1_to_sr36.load_rank_state_dict(copy.deepcopy(rsd_a), copy.deepcopy(shared_a))

        m_sr36_to_v1 = copy.deepcopy(base_init)
        m_sr36_to_v1.load_state_dict(m_b.state_dict())
        opt_sr36_to_v1 = OZ_ref.ShardedInklingMuonH(
            m_sr36_to_v1, rank=rank, world=world, max_grad_norm=0.5, emb_wd=0.04, head_row_eq=0.015
        )
        opt_sr36_to_v1.load_rank_state_dict(copy.deepcopy(rsd_b), copy.deepcopy(shared_b))

        m_sr36_to_sr36 = copy.deepcopy(base_init)
        m_sr36_to_sr36.load_state_dict(m_b.state_dict())
        opt_sr36_to_sr36 = OZ_new.ShardedInklingMuonH(
            m_sr36_to_sr36, rank=rank, world=world, max_grad_norm=0.5, emb_wd=0.04, head_row_eq=0.015
        )
        opt_sr36_to_sr36.load_rank_state_dict(copy.deepcopy(rsd_b), copy.deepcopy(shared_b))

        for s in range(4, 7):
            for m_x, o_x in [
                (m_v1_to_sr36, opt_v1_to_sr36),
                (m_sr36_to_v1, opt_sr36_to_v1),
                (m_sr36_to_sr36, opt_sr36_to_sr36),
            ]:
                _run_synthetic_step(m_x, o_x, rank, world, s, n_micro=2, lr=0.02, adam_lr=0.003)
                o_x.update_swa(include_late=True)
                o_x.update_ema()

        _assert_close_models(m_cont, m_v1_to_sr36, "handoff:v1->sr36")
        _assert_close_models(m_cont, m_sr36_to_v1, "handoff:sr36->v1")
        _assert_close_models(m_cont, m_sr36_to_sr36, "handoff:sr36->sr36")

        for kind in ("swa_sph05", "ema_slow_sph075"):
            opt_cont.sync_avg_to_model(kind)
            opt_v1_to_sr36.sync_avg_to_model(kind)
            opt_sr36_to_v1.sync_avg_to_model(kind)
            opt_sr36_to_sr36.sync_avg_to_model(kind)
            _assert_close_models(m_cont, m_v1_to_sr36, f"handoff-avg:{kind}:v1->sr36")
            _assert_close_models(m_cont, m_sr36_to_v1, f"handoff-avg:{kind}:sr36->v1")
            _assert_close_models(m_cont, m_sr36_to_sr36, f"handoff-avg:{kind}:sr36->sr36")
            opt_cont.restore_final_to_model()
            opt_v1_to_sr36.restore_final_to_model()
            opt_sr36_to_v1.restore_final_to_model()
            opt_sr36_to_sr36.restore_final_to_model()

        if rank == 0:
            print(f"[PASS] world={world}: exact FP32 + BF16 parity, SWA/EMA, bucket coalescer, and 3-way checkpoint handoff!")
    finally:
        dist.destroy_process_group()


def test_inference_mode_by_path():
    M = _load_mod("submission_model_isolated", "/workspace/a9_zero1_adam/model.py")
    cfg = dict(
        M.CONFIG,
        vocab=512,
        bos_id=1,
        eos_id=2,
        eot_id=3,
        layers=3,
        hidden=128,
        inter=192,
        heads=4,
        kv_heads=2,
        head_dim=32,
        seq_len=64,
        loop_start=1,
        loop_end=3,
    )
    m = M.Inkling2Mini(cfg).eval()
    wrapper = M._M(m, None, torch.device("cpu"), context=64).eval()
    with torch.inference_mode():
        ids = torch.randint(0, 512, (2, 64))
        out = wrapper.logits(ids)
        assert out.shape == (2, 64, 512) and torch.isfinite(out).all()
    print("[PASS] model.py imported by path & _M.logits() under torch.inference_mode()!")


if __name__ == "__main__":
    test_inference_mode_by_path()
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        init_f = os.path.join(td, "pg_init")
        mp.spawn(_worker, args=(8, init_f), nprocs=8, join=True)
