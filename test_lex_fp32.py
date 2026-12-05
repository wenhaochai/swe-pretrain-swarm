"""FP32 & BF16 exactness + Zipfian boundary + inference_mode + SM90 offline compile suite for `lexical.py`."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ.setdefault("NANOTB_LEX_TRITON_CPU_TEST", "1")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/a7_p2_lex")
import lexical as LEX


def _make_realistic_pieces(v: int) -> tuple[list[bytes], np.ndarray, tuple[int, ...]]:
    rng = np.random.default_rng(20261204)
    stems = [b"def", b"return", b"import", b"class", b"self", b"value", b"index", b"token", b"result", b"error"]
    suffixes = [b"", b"s", b"ed", b"ing", b"_id", b"_1", b"_2", b"123", b"456", b"_out"]
    prefixes = [b"", b" ", b"  ", b"_", b"get_", b"set_"]
    punct = [b"\n", b" ", b",", b'"', b"{", b"}", b"(", b")", b":", b";", b"=", b"<|eot_id|>"]
    pieces: list[bytes] = []
    for i in range(v):
        if i < len(punct):
            pieces.append(punct[i])
        else:
            pr = prefixes[int(rng.integers(0, len(prefixes)))]
            st = stems[int(rng.integers(0, len(stems)))]
            su = suffixes[int(rng.integers(0, len(suffixes)))]
            if rng.random() < 0.35:
                st = st.upper()
            pieces.append(pr + st + su + f"_{i % 37}".encode())
    canon = np.arange(v, dtype=np.int64)
    for i in range(20, v):
        if i % 7 == 0:
            canon[i] = i - 7
    return pieces, canon, (0, 11)


def _make_zipf_ids(n: int, v: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, v + 1, dtype=np.float64)
    probs = 1.0 / (ranks ** 1.18)
    probs /= probs.sum()
    arr = rng.choice(v, size=n, replace=True, p=probs).astype(np.int64)
    return torch.from_numpy(arr)


def test_all_shapes_and_edges():
    print("[1] Testing realistic DualSurface across ladder widths D in {64, 128, 512, 768, 1024, 2048}...")
    v = 512
    pieces, canon, specials = _make_realistic_pieces(v)
    rows = LEX.surface_rows(pieces, canon, specials=specials)
    meta = LEX._get_rows_meta(rows)
    assert meta.is_idempotent, "surface_rows must be idempotent per channel"
    print(f"    V={v}: non_self_rows={meta.non_self_rows.numel()}/{v}, all_members={meta.all_members.numel()}")

    for d in (64, 128, 512, 768, 1024, 2048):
        torch.manual_seed(1000 + d)
        n = 337  # non-multiple of GROUP_N=32 to exercise partial tail + straddling boundaries
        ids = _make_zipf_ids(n, v, seed=42 + d)
        # Force explicit GROUP_N=32 boundary straddling runs:
        ids[30:35] = 3
        ids[63:66] = 7
        ids[96:160] = 1  # > 2 full CTAs of hot token 1

        w_base = torch.randn((v, d), dtype=torch.float32)
        LEX.zero_non_owner_(w_base, rows)

        # 1a. Forward & backward vs FP32 eager reference
        w_ref = w_base.clone().requires_grad_(True)
        w_tri = w_base.clone().requires_grad_(True)
        dout = torch.randn((n, d), dtype=torch.float32)

        y_ref = LEX.embed_eager(ids.view(1, n), w_ref, rows)
        y_tri = LEX.embed(ids.view(1, n), w_tri, rows)
        fwd_diff = (y_tri - y_ref).abs().max().item()
        assert fwd_diff == 0.0, f"D={d} embed fwd not bit-exact: {fwd_diff}"

        (y_ref * dout.view(1, n, d)).sum().backward()
        (y_tri * dout.view(1, n, d)).sum().backward()
        bwd_max = (w_tri.grad - w_ref.grad).abs().max().item()
        bwd_rel = bwd_max / max(1e-8, w_ref.grad.abs().max().item())
        assert bwd_rel < 1e-6, f"D={d} embed bwd rel err too high: max={bwd_max} rel={bwd_rel}"

        # 1b. compose_vocab & fold_surface_rows_ (FP32 and BF16)
        comp_ref = LEX.compose_vocab_eager(w_base, rows)
        comp_tri = LEX.compose_vocab(w_base, rows)
        assert torch.equal(comp_tri, comp_ref), f"D={d} compose_vocab mismatch"

        for dt in (torch.float32, torch.bfloat16):
            w_f_ref = w_base.to(dt).clone()
            w_f_tri = w_base.to(dt).clone()
            LEX.fold_surface_rows_eager_(w_f_ref, rows)
            LEX.fold_surface_rows_(w_f_tri, rows)
            assert torch.equal(w_f_tri, w_f_ref), f"D={d} dt={dt} fold_surface_rows_ not bit-exact"

            # Verify embed == F.embedding on folded weights!
            emb_folded = F.embedding(ids, w_f_tri)
            emb_surf = LEX.embed_eager(ids, w_base.to(dt), rows)
            assert torch.equal(emb_folded, emb_surf), f"D={d} dt={dt} fold <-> embed identity broken"

        # 1c. scatter_surface_grad_ (including padded view stride check like ce_ws.gW_fp32_pad[:V])
        gw_pad_ref = torch.randn((v + 16, d), dtype=torch.float32)
        gw_pad_tri = gw_pad_ref.clone()
        LEX.scatter_surface_grad_eager_(gw_pad_ref[:v], rows)
        LEX.scatter_surface_grad_(gw_pad_tri[:v], rows)
        sg_max = (gw_pad_tri[:v] - gw_pad_ref[:v]).abs().max().item()
        sg_rel = sg_max / max(1e-8, gw_pad_ref[:v].abs().max().item())
        assert sg_rel < 1e-6, f"D={d} scatter_surface_grad_ mismatch: max={sg_max} rel={sg_rel}"
        assert torch.equal(gw_pad_tri[v:], gw_pad_ref[v:]), f"D={d} scatter_surface_grad_ touched pad rows"

        # 1d. gather_mtp single & multi-offset (0, 1) + detached autograd check
        tgt = _make_zipf_ids(n + 4, v, seed=99 + d)
        pos = torch.tensor([0, 5, 17, 31, 32, 64, 128, n - 1], dtype=torch.long)
        e1_ref = LEX.gather_mtp_eager(tgt, pos, 0, w_tri, rows)
        e1_tri = LEX.gather_mtp(tgt, pos, 0, w_tri, rows)
        assert not e1_tri.requires_grad, "gather_mtp must detach weight"
        assert torch.equal(e1_tri, e1_ref), f"D={d} gather_mtp single offset not bit-exact"

        e3_ref0, e3_ref1 = LEX.gather_mtp_eager(tgt, pos, (0, 1), w_tri, rows)
        e3_tri0, e3_tri1 = LEX.gather_mtp(tgt, pos, (0, 1), w_tri, rows)
        assert not e3_tri0.requires_grad and not e3_tri1.requires_grad
        assert torch.equal(e3_tri0, e3_ref0) and torch.equal(e3_tri1, e3_ref1), f"D={d} gather_mtp (0,1) mismatch"

        # Empty positions edge case
        empty_pos = torch.empty((0,), dtype=torch.long)
        em0, em1 = LEX.gather_mtp(tgt, empty_pos, (0, 1), w_tri, rows)
        assert em0.shape == (0, d) and em1.shape == (0, d)

        # 1e. torch.inference_mode() safety (with fresh inference tensor rows!)
        with torch.inference_mode():
            rows_inf = rows.clone()
            w_inf = w_base.clone()
            y_inf = LEX.embed(ids, w_inf, rows_inf)
            c_inf = LEX.compose_vocab(w_inf, rows_inf)
            assert torch.equal(y_inf, y_ref.squeeze(0))
            assert torch.equal(c_inf, comp_ref)
            LEX.fold_surface_rows_(w_inf, rows_inf)
            assert torch.equal(w_inf, comp_ref)

        print(f"    D={d:4d}: fwd_diff=0.0  bwd_max={bwd_max:.2e} (rel={bwd_rel:.2e})  sg_max={sg_max:.2e}  PASS")

    # 2. PACK_MODE == 2 (64-bit packed key path when V > 32768)
    print("[2] Testing PACK_MODE=2 (64-bit packed key path, V=33000 > 32768)...")
    v_big, d_big, n_big = 33000, 64, 99
    rows_big = torch.arange(v_big, dtype=torch.long).unsqueeze(1).repeat(1, 3)
    rows_big[100:200, 0] = 50
    rows_big[100:200, 1] = 60
    rows_big[100:200, 2] = 70
    ids_big = torch.randint(0, v_big, (n_big,), dtype=torch.long)
    ids_big[10:45] = 150
    w_big_ref = torch.randn((v_big, d_big), dtype=torch.float32, requires_grad=True)
    w_big_tri = w_big_ref.detach().clone().requires_grad_(True)
    dout_big = torch.randn((n_big, d_big), dtype=torch.float32)
    y_b_ref = LEX.embed_eager(ids_big, w_big_ref, rows_big)
    y_b_tri = LEX.embed(ids_big, w_big_tri, rows_big)
    assert torch.equal(y_b_tri, y_b_ref)
    (y_b_ref * dout_big).sum().backward()
    (y_b_tri * dout_big).sum().backward()
    assert (w_big_tri.grad - w_big_ref.grad).abs().max().item() < 1e-5
    print("    PACK_MODE=2 (V=33000) PASS")

    # 3. Non-idempotent synthetic `rows` safety fallback
    print("[3] Testing non-idempotent synthetic `rows` fallback...")
    rows_non_idemp = rows.clone()
    rows_non_idemp[0, 0] = 1
    rows_non_idemp[1, 0] = 2  # chain 0 -> 1 -> 2 (not idempotent!)
    assert not LEX._get_rows_meta(rows_non_idemp).is_idempotent
    w_ni_1 = torch.randn((v, 64), dtype=torch.float32)
    w_ni_2 = w_ni_1.clone()
    LEX.fold_surface_rows_eager_(w_ni_1, rows_non_idemp)
    LEX.fold_surface_rows_(w_ni_2, rows_non_idemp)
    assert torch.equal(w_ni_1, w_ni_2)
    print("    Non-idempotent fallback PASS")

    # 4. torch.compile(backend="aot_eager") compatibility
    print("[4] Testing torch.compile(backend='aot_eager') compatibility...")
    def _compiled_fn(ids_x, w_x, r_x):
        e = LEX.embed(ids_x, w_x, r_x)
        return (e * 2.0).sum()

    c_fn = torch.compile(_compiled_fn, backend="aot_eager")
    w_c1 = w_base[:, :64].clone().requires_grad_(True)
    w_c2 = w_base[:, :64].clone().requires_grad_(True)
    ids_c = _make_zipf_ids(70, v, seed=7)
    loss_1 = _compiled_fn(ids_c, w_c1, rows)
    loss_2 = c_fn(ids_c, w_c2, rows)
    loss_1.backward()
    loss_2.backward()
    assert (loss_1 - loss_2).abs().item() < 1e-5
    assert (w_c1.grad - w_c2.grad).abs().max().item() < 1e-5
    print("    torch.compile(aot_eager) PASS")


if __name__ == "__main__":
    test_all_shapes_and_edges()
    print("ALL TESTS PASSED!")
