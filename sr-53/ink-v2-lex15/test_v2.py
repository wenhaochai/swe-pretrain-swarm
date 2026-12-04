"""SM90 PTX compile audit, Triton CPU-interpreter unit/grad_modes suite, and 2-rank Gloo training parity."""
import copy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


def verify_sm90_ptx():
    """Compile all 5 Triton kernels offline for H100 SM90 (must run without TRITON_INTERPRET)."""
    code = r"""
import importlib.util
import triton
from triton.backends.compiler import GPUTarget

spec = importlib.util.spec_from_file_location("lex_p", r"__PATCHED__")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
target = GPUTarget("cuda", 90, 64)

specs = [
    ("embed_fwd_fp32", mod._lex_embed_fwd_kernel,
     {"IDS_ptr": "*i64", "W_ptr": "*fp32", "R_ptr": "*i64", "OUT_ptr": "*fp32",
      "oct_w": "i32", "stride_wv": "i32", "stride_rv": "i32", "stride_rc": "i32", "stride_on": "i32"},
     {"BLOCK_D": 128}),
    ("embed_fwd_bf16", mod._lex_embed_fwd_kernel,
     {"IDS_ptr": "*i64", "W_ptr": "*bf16", "R_ptr": "*i64", "OUT_ptr": "*bf16",
      "oct_w": "i32", "stride_wv": "i32", "stride_rv": "i32", "stride_rc": "i32", "stride_on": "i32"},
     {"BLOCK_D": 128}),
    ("compose_fp32", mod._lex_compose_vocab_kernel,
     {"W_ptr": "*fp32", "R_ptr": "*i64", "OUT_ptr": "*fp32",
      "oct_w": "i32", "stride_wv": "i32", "stride_rv": "i32", "stride_rc": "i32", "stride_ov": "i32"},
     {"BLOCK_D": 128}),
    ("compose_bf16", mod._lex_compose_vocab_kernel,
     {"W_ptr": "*bf16", "R_ptr": "*i64", "OUT_ptr": "*bf16",
      "oct_w": "i32", "stride_wv": "i32", "stride_rv": "i32", "stride_rc": "i32", "stride_ov": "i32"},
     {"BLOCK_D": 128}),
    ("fold_fp32", mod._lex_fold_inplace_kernel,
     {"W_ptr": "*fp32", "R_ptr": "*i64",
      "oct_w": "i32", "stride_wv": "i32", "stride_rv": "i32", "stride_rc": "i32"},
     {"BLOCK_D": 128}),
    ("csr_scatter_grad", mod._lex_csr_scatter_grad_kernel,
     {"GW_ptr": "*fp32", "MEMBERS_ptr": "*i32", "CHK_OWNER_ptr": "*i32",
      "CHK_START_ptr": "*i32", "CHK_CNT_ptr": "*i32", "CHK_FLAGS_ptr": "*i32",
      "oct_w": "i32", "stride_gv": "i32"},
     {"BLOCK_D": 128}),
    ("scatter_ids_bwd_fp32", mod._lex_scatter_ids_bwd_kernel,
     {"DOUT_ptr": "*fp32", "IDS_ptr": "*i64", "DW_ptr": "*fp32",
      "N": "i32", "D": "i32", "stride_dn": "i32", "stride_wv": "i32"},
     {"GROUP_N": 8, "BLOCK_D": 256}),
    ("scatter_ids_bwd_bf16", mod._lex_scatter_ids_bwd_kernel,
     {"DOUT_ptr": "*bf16", "IDS_ptr": "*i64", "DW_ptr": "*fp32",
      "N": "i32", "D": "i32", "stride_dn": "i32", "stride_wv": "i32"},
     {"GROUP_N": 8, "BLOCK_D": 256}),
]

for name, fn, sig, cexpr in specs:
    src = triton.compiler.ASTSource(fn=fn, signature=sig, constexprs=cexpr)
    cc = triton.compile(src, target=target)
    ptx = cc.asm["ptx"]
    local_lines = [ln for ln in ptx.splitlines() if ".local" in ln]
    assert not local_lines, f"{name} spilled to local memory: {local_lines[:3]}"
print(f"PASS SM90 offline compile: {len(specs)} kernel specializations, 0 local spills")
""".replace("__PATCHED__", str(HERE / "lexical_patched.py"))
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    subprocess.run([sys.executable, "-I", "-c", code], env=env, check=True)


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_unit_and_grad_modes(source: Path):
    ref = load_mod("lex_ref", source / "lexical.py")
    pat = load_mod("lex_pat", HERE / "lexical_patched.py")

    # Build a 96-token vocabulary with singleton, small-cluster, and >64 multi-chunk mega-clusters
    pieces = [b"<pad>", b"<bos>", b"<eos>"]
    for i in range(72):
        pieces.append(f"num{i:03d}end".encode())  # 72 tokens sharing 'num' prefix and 'end' suffix (>64 chunks!)
    for i in range(12):
        pieces.append(f" Word_{i // 3}".encode() if i % 2 else f"word_{i // 3}".encode())
    while len(pieces) < 96:
        pieces.append(f"p_{len(pieces)}!".encode())

    rows_r = ref.surface_rows(pieces, None, specials=(0, 1, 2))
    rows_p = pat.surface_rows(pieces, None, specials=(0, 1, 2))
    assert torch.equal(rows_r, rows_p)

    meta = pat._get_rows_meta(rows_p, 96)
    assert meta.in_bounds and meta.is_idempotent and not meta.is_identity and meta.num_chunks >= 8
    assert int((meta.chk_flags >> 3).sum().item()) >= 4, "must exercise multi-chunk atomic_add path"

    for d in (64, 128):
        torch.manual_seed(100 + d)
        w0 = torch.randn(96, d, dtype=torch.float32)
        pat.zero_non_owner_(w0, rows_p)
        w_ref = w0.clone()
        ref.zero_non_owner_(w_ref, rows_r)
        assert torch.equal(w0, w_ref)

        # 1. compose_vocab forward + backward + inference_mode + no_grad
        c_ref = ref.compose_vocab(w0, rows_r)
        c_pat = pat.compose_vocab(w0, rows_p)
        assert torch.equal(c_ref, c_pat), "compose_vocab must be 0.0 ULP bit-identical"

        with torch.no_grad():
            assert torch.equal(c_ref, pat.compose_vocab(w0, rows_p))
        with torch.inference_mode():
            w_inf = w0.clone()
            r_inf = rows_p.clone()
            assert torch.equal(c_ref, pat.compose_vocab(w0, rows_p))
            assert torch.equal(c_ref, pat.compose_vocab(w_inf, r_inf))

        w_a = w0.clone().requires_grad_(True)
        w_b = w0.clone().requires_grad_(True)
        g_c = torch.randn_like(w0)
        (ref.compose_vocab(w_a, rows_r) * g_c).sum().backward()
        (pat.compose_vocab(w_b, rows_p) * g_c).sum().backward()
        assert (w_a.grad - w_b.grad).abs().max().item() < 1e-5

        # 2. fold_surface_rows_ bit-exact check (3-col surface_rows, 4-col preflight surf_pf, and non-idempotent fallback)
        f_ref = ref.fold_surface_rows_(w0.clone(), rows_r)
        f_pat = pat.fold_surface_rows_(w0.clone(), rows_p)
        assert torch.equal(f_ref, f_pat), "fold_surface_rows_ must be 0.0 ULP bit-identical"

        surf_pf = torch.arange(96, dtype=torch.long).unsqueeze(1).repeat(1, 4)
        assert torch.equal(ref.fold_surface_rows_(w0.clone(), surf_pf), pat.fold_surface_rows_(w0.clone(), surf_pf))

        non_idem = torch.randint(0, 96, (96, 3), dtype=torch.long)
        assert torch.equal(ref.fold_surface_rows_(w0.clone(), non_idem), pat.fold_surface_rows_(w0.clone(), non_idem))

        # 3. scatter_surface_grad_ parity (idempotent mega-clusters, 4-col identity, non-idempotent)
        g0 = torch.randn(96, d, dtype=torch.float32)
        sg_ref = ref.scatter_surface_grad_(g0.clone(), rows_r)
        sg_pat = pat.scatter_surface_grad_(g0.clone(), rows_p)
        assert (sg_ref - sg_pat).abs().max().item() < 1e-5
        assert torch.equal(ref.scatter_surface_grad_(g0.clone(), surf_pf), pat.scatter_surface_grad_(g0.clone(), surf_pf))
        assert (ref.scatter_surface_grad_(g0.clone(), non_idem) - pat.scatter_surface_grad_(g0.clone(), non_idem)).abs().max().item() < 1e-5

        # 4. embed forward (bit-exact) + backward + inference_mode (#ee56b27!) + non-contiguous ids + int32
        ids_2d = torch.randint(0, 96, (4, 18), dtype=torch.long)
        ids_2d[0, 3:14] = 42  # exercise RLE coalescing across GROUP_N boundaries
        ids_nc = ids_2d[:, ::2]  # non-contiguous view

        for ids_case in (ids_2d.view(-1), ids_2d, ids_nc, ids_2d.to(torch.int32)):
            e_ref = ref.embed(ids_case, w0, rows_r)
            e_pat = pat.embed(ids_case, w0, rows_p)
            assert torch.equal(e_ref, e_pat), "embed forward must be 0.0 ULP bit-identical"

            with torch.no_grad():
                assert torch.equal(e_ref, pat.embed(ids_case, w0, rows_p))
            with torch.inference_mode():
                ids_inf = ids_case.clone()
                w_inf = w0.clone()
                r_inf = rows_p.clone()
                assert torch.equal(e_ref, pat.embed(ids_case, w0, rows_p))
                assert torch.equal(e_ref, pat.embed(ids_inf, w_inf, r_inf))

            wa = w0.clone().requires_grad_(True)
            wb = w0.clone().requires_grad_(True)
            dout = torch.randn(*ids_case.shape, d)
            (ref.embed(ids_case, wa, rows_r) * dout).sum().backward()
            (pat.embed(ids_case, wb, rows_p) * dout).sum().backward()
            diff = (wa.grad - wb.grad).abs().max().item()
            assert diff < 1e-4, f"embed bwd max diff too large: {diff}"

        # 4-col preflight surf_pf in embed forward + backward
        wa = w0.clone().requires_grad_(True)
        wb = w0.clone().requires_grad_(True)
        ids_flat = ids_2d.view(-1)
        dout = torch.randn(ids_flat.numel(), d)
        y_a = ref.embed(ids_flat, wa, surf_pf)
        y_b = pat.embed(ids_flat, wb, surf_pf)
        assert torch.equal(y_a, y_b)
        (y_a * dout).sum().backward()
        (y_b * dout).sum().backward()
        assert (wa.grad - wb.grad).abs().max().item() < 1e-5

    print("PASS Triton CPU-interpreter unit + grad_modes + #ee56b27 inference_mode + [V,4] surf_pf suite")


def close_tree(a, b, atol=5e-5, rtol=1.6e-2):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return sum(close_tree(x, b[k], atol, rtol) for k, x in a.items())
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        return sum(close_tree(x, y, atol, rtol) for x, y in zip(a, b))
    if isinstance(a, (float, int)):
        assert abs(float(a) - float(b)) <= atol + rtol * abs(float(a)), (a, b)
        return 1
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    if a.dtype == torch.bfloat16:
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1.6e-2)
    elif a.is_floating_point():
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    else:
        assert torch.equal(a, b)
    return 1


def worker(rank: int, source: Path, store: str):
    os.environ["NANOTB_CPU_BF16_TEST"] = "1"
    os.environ["NANOTB_LEX_TRITON_CPU_TEST"] = "1"
    os.environ["TRITON_INTERPRET"] = "1"
    torch.set_num_threads(1)

    sys.path[:0] = [str(source)]
    import lexical as lex_stock
    import model as M
    import optim_zero1 as O
    import cuda_kernels as CK

    lex_triton = load_mod("lex_triton_worker", HERE / "lexical_patched.py")

    dist.init_process_group("gloo", init_method="file://" + store, rank=rank, world_size=2)
    try:
        cfg = dict(
            M.CONFIG,
            hidden=64,
            inter=192,
            heads=4,
            kv_heads=1,
            head_dim=16,
            layers=12,
            loop_start=3,
            loop_end=12,
            vocab=128,
            bos_id=126,
            eos_id=127,
            d_rel=8,
            rel_extent=17,
            sliding_window_size=16,
            seq_len=32,
        )
        pieces = [f"num{i:03d}".encode() if i < 90 else f"tok_{i}".encode() for i in range(128)]
        surf = lex_stock.surface_rows(pieces, None, specials=(126, 127))

        base = M.Inkling2Mini(cfg)
        base.init_weights(53)
        base.surface_rows = surf.clone()
        base.head_surface_rows = surf.clone()
        lex_stock.zero_non_owner_(base.embed.weight.data, base.surface_rows)
        lex_stock.zero_non_owner_(base.lm_head.weight.data, base.head_surface_rows)

        models = [base, copy.deepcopy(base)]
        mods = [lex_stock, lex_triton]

        def set_lex(lx):
            M.LEX = lx
            O.LEX = lx
            CK.LEX = lx

        opts = []
        for lx, m in zip(mods, models):
            set_lex(lx)
            opts.append(O.ShardedInklingMuonH(m, rank, 2))

        ids = (torch.arange(32) + 3 * rank) % 128
        ids[11] = 127
        cu = torch.tensor([0, 12, 32], dtype=torch.int32)
        count = 0

        for step in range(3):
            obs = []
            for lx, m, o in zip(mods, models, opts):
                set_lex(lx)
                m.train()
                o.zero_grads()
                m.lm_head.weight.grad = None
                m.c["checkpoint_loop"] = False
                torch.manual_seed(500 + 10 * step + rank)
                h = m.hidden(ids, cu, 20)
                w_comp = lx.compose_vocab(m.lm_head.weight, m.head_surface_rows)
                loss = F.cross_entropy(F.linear(h.float(), w_comp), ids.roll(-1))
                loss.backward()
                head_g = m.lm_head.weight.grad.clone()
                dist.all_reduce(head_g)
                head_g /= 2
                stats = o.step(0.01, 0.001, head_g, [], fball_radius_scale=0.9)
                o.update_swa(include_late=True)
                o.update_ema()
                obs.append((h.detach(), loss.detach(), stats))
            count += close_tree(*obs) + close_tree(*(m.state_dict() for m in models))

        # Test unfolded inference_mode M.logits AND folded save-time M.logits
        logits_unfolded = []
        logits_folded = []
        for lx, m, o in zip(mods, models, opts):
            set_lex(lx)
            o.sync_fp32_to_model()
            sc_u = M._M(m.eval(), None, "cpu", 32)
            with torch.inference_mode():
                logits_unfolded.append(sc_u.logits(ids[None]))
            with torch.no_grad():
                lx.fold_surface_rows_(m.embed.weight.data, m.surface_rows)
                m.surface_rows = None
                lx.fold_surface_rows_(m.lm_head.weight.data, m.head_surface_rows)
                m.head_surface_rows = None
                m.mark_weights_dirty()
            sc_f = M._M(m.eval(), None, "cpu", 32)
            with torch.inference_mode():
                logits_folded.append(sc_f.logits(ids[None]))

        count += close_tree(*logits_unfolded)
        count += close_tree(*logits_folded)
        # Unfolded vs folded within Triton arm must be 0.0 ULP bit-exact!
        assert torch.equal(logits_unfolded[1], logits_folded[1]), "compile-away fold must be 0.0 ULP exact!"
        if rank == 0:
            print(f"PASS two Gloo ranks 12L v2 + DualSurface + inference_mode + compile-away fold ({count} checks)")
    finally:
        dist.destroy_process_group()


def worker_entry(rank: int, source: Path, store: str):
    import traceback
    try:
        worker(rank, source, store)
    except BaseException:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    src_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path("/opt/start/data_ref")
    verify_sm90_ptx()
    os.environ["NANOTB_LEX_TRITON_CPU_TEST"] = "1"
    os.environ["TRITON_INTERPRET"] = "1"
    run_unit_and_grad_modes(src_dir)
    with tempfile.TemporaryDirectory() as d:
        torch.multiprocessing.spawn(worker_entry, args=(src_dir, str(Path(d) / "store")), nprocs=2)
