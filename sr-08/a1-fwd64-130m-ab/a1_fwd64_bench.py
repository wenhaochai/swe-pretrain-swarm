"""sr-08 [KERNEL][A1] Part C: FP32 reference unit tests + 130M/300M/520M standalone op benchmark."""
import json
import os
import statistics
import time

import torch
import torch.distributed as dist

import inkling_attn_fused as IAF
import model as M
import sr08_attn_fwd64 as A1F


def _make_docs(n_tok: int, doc_lens, device):
    cu = [0]
    pos = 0
    i = 0
    while pos < n_tok:
        d = min(doc_lens[i % len(doc_lens)], n_tok - pos)
        pos += d
        cu.append(pos)
        i += 1
    cu_t = torch.tensor(cu, dtype=torch.int32, device=device)
    ds = torch.empty(n_tok, dtype=torch.int32, device=device)
    de = torch.empty(n_tok, dtype=torch.int32, device=device)
    for a, b in zip(cu[:-1], cu[1:]):
        ds[a:b] = a
        de[a:b] = b
    return ds, de, cu_t


def _rel_err(a: torch.Tensor, b: torch.Tensor):
    af, bf = a.detach().float(), b.detach().float()
    rms = float(((af - bf).norm() / bf.norm().clamp_min(1e-12)).item())
    mx = float(((af - bf).abs().max() / bf.abs().max().clamp_min(1e-12)).item())
    return rms, mx


def run_fp32_ref_unit_test(device: torch.device) -> dict:
    """Rule 12(a): FP32 reference fwd+bwd parity + torch.inference_mode() stateless parity."""
    results = {}
    for label, n_tok, h, kv, is_sliding, window in (
        ("gqa4_slide_oddN", 293, 8, 2, True, 128),
        ("gqa3_slide_oddN", 317, 12, 4, True, 128),
        ("gqa4_full_split", 1600, 8, 2, False, 1024),
        ("gqa3_full_split", 1600, 12, 4, False, 1024),
    ):
        g = torch.Generator(device=device).manual_seed(1234)
        hd, dr, rel_ext = 64, 16, 1024
        ds, de, cu = _make_docs(n_tok, [97, 520, 1200], device)
        q32 = torch.randn((n_tok, h, hd), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        k32 = torch.randn((n_tok, kv, hd), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        v32 = torch.randn((n_tok, kv, hd), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        r32 = torch.randn((n_tok, h, dr), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        # Scale P so relative bias has realistic std ~ 2.0 (catches any skew/lag bug immediately)
        p32 = (torch.randn((rel_ext, dr), generator=g, device=device, dtype=torch.float32) * 0.5).detach().requires_grad_(True)
        s32 = torch.randn((n_tok, h), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        do32 = torch.randn((n_tok, h, hd), generator=g, device=device, dtype=torch.float32)

        out_ref = M.inkling_attn_ref(q32, k32, v32, r32, p32, s32, cu, is_sliding, window, rel_ext)
        (out_ref.float() * do32).sum().backward()
        ref_grads = (q32.grad, k32.grad, v32.grad, r32.grad, p32.grad, s32.grad)

        if device.type == "cuda":
            qb = q32.detach().to(torch.bfloat16).requires_grad_(True)
            kb = k32.detach().to(torch.bfloat16).requires_grad_(True)
            vb = v32.detach().to(torch.bfloat16).requires_grad_(True)
            rb = r32.detach().to(torch.bfloat16).requires_grad_(True)
            pb = p32.detach().clone().requires_grad_(True)
            sb = s32.detach().clone().requires_grad_(True)
            out_ker = IAF.inkling_attn_fused(qb, kb, vb, rb, pb, sb, ds, de, is_sliding, window, rel_ext)
            (out_ker.float() * do32).sum().backward()
            ker_grads = (qb.grad, kb.grad, vb.grad, rb.grad, pb.grad, sb.grad)

            o_rms, o_mx = _rel_err(out_ker, out_ref)
            g_errs = {
                gn: _rel_err(kg, rg)
                for gn, kg, rg in zip(("dq", "dk", "dv", "dr", "dP", "dsinks"), ker_grads, ref_grads)
            }
            assert o_rms < 2e-2 and o_mx < 1e-1, f"{label} fwd vs fp32 ref failed: {o_rms} {o_mx}"
            for gn, (gr, gm) in g_errs.items():
                assert gr < 3e-2 and gm < 1.5e-1, f"{label} {gn} vs fp32 ref failed: {gr} {gm}"

            with torch.inference_mode():
                qi = qb.detach().clone()
                ki = kb.detach().clone()
                vi = vb.detach().clone()
                ri = rb.detach().clone()
                pi = pb.detach().clone()
                si = sb.detach().clone()
                out_inf = IAF.inkling_attn_fused(qi, ki, vi, ri, pi, si, ds, de, is_sliding, window, rel_ext)
            inf_diff = int((out_inf != out_ker.detach()).sum().item())
            assert inf_diff == 0, f"{label} inference_mode mismatch: {inf_diff} elements differ"
            results[label] = {
                "out_vs_fp32_rms": round(o_rms, 6),
                "dq_vs_fp32_rms": round(g_errs["dq"][0], 6),
                "dk_vs_fp32_rms": round(g_errs["dk"][0], 6),
                "dr_vs_fp32_rms": round(g_errs["dr"][0], 6),
                "dP_vs_fp32_rms": round(g_errs["dP"][0], 6),
                "inf_exact_mismatch_elems": inf_diff,
            }
        else:
            results[label] = {"fp32_ref_norm": round(float(out_ref.norm().item()), 4)}
    return results


def _bench_shape(shape_name: str, n_tok: int, h: int, kv: int, device: torch.device) -> dict:
    hd, dr, rel_ext = 64, 16, 1024
    g = torch.Generator(device=device).manual_seed(2026 + h)
    ds, de, _ = _make_docs(n_tok, [2048, 6144, 16384, 32768], device)
    q = torch.randn((n_tok, h, hd), generator=g, device=device, dtype=torch.bfloat16)
    k = torch.randn((n_tok, kv, hd), generator=g, device=device, dtype=torch.bfloat16)
    v = torch.randn((n_tok, kv, hd), generator=g, device=device, dtype=torch.bfloat16)
    r = torch.randn((n_tok, h, dr), generator=g, device=device, dtype=torch.bfloat16)
    p = (torch.randn((rel_ext, dr), generator=g, device=device, dtype=torch.float32) * 0.5).contiguous()
    pb = p.to(torch.bfloat16).contiguous()
    sinks_f = torch.randn((n_tok, h), generator=g, device=device, dtype=torch.float32)

    out_rep = {}
    for tag, is_sliding, window in (("slide1024", True, 1024), ("full_band", False, 1024)):
        b_sl = True if IAF.InklingAttnFused.SPLIT_FAR else is_sliding
        b_win = rel_ext if (IAF.InklingAttnFused.SPLIT_FAR and (not is_sliding or window > rel_ext)) else window
        if tag == "full_band":
            # Also benchmark true unsplit causal band (`is_sliding=False`) directly
            b_sl, b_win = False, 1024
        kv_lo, _ = IAF._block_bounds(ds, de, n_tok, b_sl, b_win, 64, 64)
        o_v3, l_v3 = IAF._band_fwd_v3(q, k, v, r, p, sinks_f, ds, de, b_sl, b_win, rel_ext)
        o_gl2, l_gl2 = IAF._band_fwd_gl2(q, k, v, r, p, sinks_f, ds, de, b_sl, b_win, rel_ext)

        fns = [
            ("v3", lambda: IAF._band_fwd_v3(q, k, v, r, p, sinks_f, ds, de, b_sl, b_win, rel_ext)),
            ("gl2", lambda: IAF._band_fwd_gl2(q, k, v, r, p, sinks_f, ds, de, b_sl, b_win, rel_ext)),
        ]
        parity = {}
        for vname, fn in A1F.get_variant_runners(h // kv):
            o_c, l_c = fn(q, k, v, r, pb, sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, True)
            o_inf, l_inf = fn(q, k, v, r, pb, sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, False)
            assert l_inf is None and int((o_inf != o_c).sum().item()) == 0, f"{vname} need_lse=False mismatch!"
            bit_out = int((o_c != o_gl2).sum().item())
            ro, mo = _rel_err(o_c, o_v3)
            rl, ml = _rel_err(l_c, l_v3)
            assert ro < 2e-2 and mo < 1e-1 and rl < 2e-2 and ml < 1e-1, f"{vname} vs v3 mismatch: {ro}/{mo}"
            parity[vname] = {"diff_elems_vs_gl2": bit_out, "rms_vs_v3": round(ro, 6), "max_vs_v3": round(mo, 6)}
            fns.append((vname, lambda f=fn: f(q, k, v, r, pb, sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, True)))
            fns.append((vname + "_nolse", lambda f=fn: f(q, k, v, r, pb, sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, False)))

        # Warmup
        for _, fn in fns:
            for _ in range(3):
                fn()
        torch.cuda.synchronize(device)

        # Interleaved 7 rounds x 20 reps
        samples = {nm: [] for nm, _ in fns}
        rounds, reps = 7, 20
        for r_idx in range(rounds):
            order = fns if (r_idx % 2 == 0) else list(reversed(fns))
            for nm, fn in order:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(reps):
                    fn()
                e1.record()
                e1.synchronize()
                samples[nm].append(e0.elapsed_time(e1) / reps)

        med = {nm: round(float(statistics.median(vs)), 4) for nm, vs in samples.items()}
        gl2_ms = med["gl2"]
        best_sr08 = min((v, k) for k, v in med.items() if k.startswith("sr08_") and not k.endswith("_nolse"))
        best_nolse = min((v, k) for k, v in med.items() if k.endswith("_nolse"))
        out_rep[tag] = {
            "median_ms": med,
            "best_train": best_sr08[1],
            "best_train_ms": best_sr08[0],
            "gl2_ms": gl2_ms,
            "speedup_vs_gl2": round(gl2_ms / max(best_sr08[0], 1e-9), 4),
            "best_infer_nolse": best_nolse[1],
            "best_infer_ms": best_nolse[0],
            "infer_speedup_vs_gl2": round(gl2_ms / max(best_nolse[0], 1e-9), 4),
            "parity": parity,
        }
    return {"shape": shape_name, "N": n_tok, "H": h, "KV": kv, "GQA": h // kv, "results": out_rep}


def run_gpu_smoke_bench(rank: int, world: int, device: torch.device, out_dir: str) -> None:
    t0 = time.perf_counter()
    fp32_res = run_fp32_ref_unit_test(device) if rank == 0 else None
    tasks = [
        ("130M", 65536, 8, 2),
        ("300M", 65536, 12, 4),
        ("520M", 32768, 16, 4),
    ]
    local_benches = []
    for idx, (sname, n_tok, h, kv) in enumerate(tasks):
        if (world >= 3 and rank == idx) or (world < 3 and rank == 0):
            with torch.no_grad():
                local_benches.append(_bench_shape(sname, n_tok, h, kv, device))
    # Clear auto-tuner state so actual training run starts clean
    IAF._GL_STATE.clear()
    A1F._SR08_PICK.clear()
    torch.cuda.empty_cache()

    if world > 1 and dist.is_initialized():
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, local_benches)
        all_benches = [item for sub in gathered if sub for item in sub]
    else:
        all_benches = local_benches

    if rank == 0:
        wall_s = round(time.perf_counter() - t0, 2)
        payload = {"wall_s": wall_s, "fp32_unit_test": fp32_res, "shapes": all_benches}
        print("[sr08 a1_bench] FP32_UNIT_TEST " + json.dumps(fp32_res), flush=True)
        for sh in all_benches:
            sl = sh["results"]["slide1024"]
            fb = sh["results"]["full_band"]
            print(
                f"[sr08 a1_bench] {sh['shape']} (N={sh['N']}, H={sh['H']}/{sh['KV']}): "
                f"slide1024 gl2={sl['gl2_ms']:.3f}ms -> {sl['best_train']}={sl['best_train_ms']:.3f}ms "
                f"({sl['speedup_vs_gl2']:.3f}x; nolse={sl['best_infer_ms']:.3f}ms {sl['infer_speedup_vs_gl2']:.3f}x) | "
                f"full_band gl2={fb['gl2_ms']:.3f}ms -> {fb['best_train']}={fb['best_train_ms']:.3f}ms "
                f"({fb['speedup_vs_gl2']:.3f}x) | all={json.dumps(sl['median_ms'])}",
                flush=True,
            )
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a1_fwd64_op_bench.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
