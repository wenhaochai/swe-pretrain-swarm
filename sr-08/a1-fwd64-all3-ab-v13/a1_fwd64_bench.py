"""sr-08 [KERNEL][A1] Part C (v13): Isolated pre-PG subprocess FP32 unit tests + 8-GPU parallel H100 op benchmark."""
import argparse
import atexit
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

_pid_jit_root = f"/tmp/nanotb_a1_{os.getuid()}_p{os.getpid()}"
for _sub in ("tmp", "triton", "inductor", "torch_ext", "nv_cache"):
    os.makedirs(os.path.join(_pid_jit_root, _sub), mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = f"{_pid_jit_root}/tmp"
os.environ["TEMP"] = f"{_pid_jit_root}/tmp"
os.environ["TMP"] = f"{_pid_jit_root}/tmp"
tempfile.tempdir = f"{_pid_jit_root}/tmp"
os.environ["TRITON_CACHE_DIR"] = f"{_pid_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_pid_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_pid_jit_root}/torch_ext"
os.environ["CUDA_CACHE_PATH"] = f"{_pid_jit_root}/nv_cache"
atexit.register(shutil.rmtree, _pid_jit_root, True)

import torch
import torch.distributed as dist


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
    import inkling_attn_fused as IAF
    import model as M
    import sr08_attn_fwd64 as A1F

    IAF._GL_STATE.clear()
    A1F._SR08_PICK.clear()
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

            # Direct check on every group runner (WS in unit_ws, 2-CTA/W8/W4 in unit_nonws) on odd-N & split-far
            ws_direct = {}
            tma_errs = []
            want_ws = os.environ.get("SR08_WS") == "1"
            b_sl = True if IAF.InklingAttnFused.SPLIT_FAR else is_sliding
            b_win = rel_ext if (IAF.InklingAttnFused.SPLIT_FAR and (not is_sliding or window > rel_ext)) else window
            kv_lo, _ = IAF._block_bounds(ds, de, n_tok, b_sl, b_win, 64, 64)
            p32_d = pb.detach().contiguous()
            pb16 = p32_d.to(torch.bfloat16).contiguous()
            pb_rev_chk = A1F._prep_pb_rev_bf16(p32_d)
            assert torch.equal(pb_rev_chk, p32_d.flip(0).to(torch.bfloat16).contiguous()), f"{label} _prep_pb_rev_bf16 mismatch"
            o_gl2, l_gl2 = IAF._band_fwd_gl2(qb.detach(), kb.detach(), vb.detach(), rb.detach(), pb.detach(), sb.detach().float(), ds, de, b_sl, b_win, rel_ext)
            for vname, fn in A1F.get_variant_runners(h // kv, include_ws=want_ws, include_exp2=True, bench_all=False):
                if ("_ws_" in vname) == want_ws:
                    try:
                        o_w, l_w = fn(qb.detach(), kb.detach(), vb.detach(), rb.detach(), pb16, sb.detach().float(), ds, kv_lo, b_sl, b_win, rel_ext, True)
                        with torch.inference_mode():
                            o_wi, l_wi = fn(qb.detach().clone(), kb.detach().clone(), vb.detach().clone(), rb.detach().clone(), pb16.clone(), sb.detach().float().clone(), ds, kv_lo, b_sl, b_win, rel_ext, False)
                        assert l_wi is None and int((o_wi != o_w).sum().item()) == 0, f"{vname} nolse/inference_mode mismatch on {label}"
                        rev_fn = getattr(fn, "_sr08_rev_fn", None)
                        if rev_fn is not None:
                            o_wr, l_wr = rev_fn(qb.detach(), kb.detach(), vb.detach(), rb.detach(), A1F._prep_pb_rev_bf16(p32_d), sb.detach().float(), ds, kv_lo, b_sl, b_win, rel_ext, True)
                            assert torch.equal(o_wr, o_w) and torch.equal(l_wr, l_w), f"{vname} rev_fn mismatch on {label}"
                            with torch.inference_mode():
                                o_wri, l_wri = rev_fn(qb.detach().clone(), kb.detach().clone(), vb.detach().clone(), rb.detach().clone(), A1F._prep_pb_rev_bf16(p32_d.clone()), sb.detach().float().clone(), ds, kv_lo, b_sl, b_win, rel_ext, False)
                            assert l_wri is None and torch.equal(o_wri, o_w), f"{vname} rev_fn nolse/inference_mode mismatch on {label}"
                        pers_fn = getattr(fn, "_sr08_pers_fn", None)
                        if pers_fn is not None:
                            o_wp, l_wp = pers_fn(qb.detach(), kb.detach(), vb.detach(), rb.detach(), A1F._prep_pb_rev_bf16(p32_d), sb.detach().float(), ds, kv_lo, b_sl, b_win, rel_ext, True)
                            assert torch.equal(o_wp, o_w) and torch.equal(l_wp, l_w), f"{vname} pers_fn multi-wave mismatch on {label}"
                            with torch.inference_mode():
                                o_wpi, l_wpi = pers_fn(qb.detach().clone(), kb.detach().clone(), vb.detach().clone(), rb.detach().clone(), A1F._prep_pb_rev_bf16(p32_d.clone()), sb.detach().float().clone(), ds, kv_lo, b_sl, b_win, rel_ext, False)
                            assert l_wpi is None and torch.equal(o_wpi, o_w), f"{vname} pers_fn nolse/inference_mode mismatch on {label}"
                        bit_w = int((o_w != o_gl2).sum().item())
                        rw, mw = _rel_err(o_w, o_gl2)
                        rlw, mlw = _rel_err(l_w, l_gl2)
                        assert rw < 5e-3 and mw < 3e-2 and rlw < 5e-3 and mlw < 3e-2, f"{vname} parity failed on {label}: {rw}/{mw} lse={rlw}/{mlw}"
                        cg_ok = None
                        if n_tok >= 512:
                            s_cap = torch.cuda.Stream()
                            q_cg = qb.detach().clone()
                            k_cg = kb.detach().clone()
                            v_cg = vb.detach().clone()
                            r_cg = rb.detach().clone()
                            p_cg = pb16.clone()
                            p_cg32 = p32_d.clone()
                            sk_cg = sb.detach().float().clone()
                            s_cap.wait_stream(torch.cuda.current_stream())
                            with torch.cuda.stream(s_cap):
                                if rev_fn is not None:
                                    _ = rev_fn(q_cg, k_cg, v_cg, r_cg, A1F._prep_pb_rev_bf16(p_cg32), sk_cg, ds, kv_lo, b_sl, b_win, rel_ext, True)
                                else:
                                    _ = fn(q_cg, k_cg, v_cg, r_cg, p_cg, sk_cg, ds, kv_lo, b_sl, b_win, rel_ext, True)
                            torch.cuda.current_stream().wait_stream(s_cap)
                            cg = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(cg, stream=s_cap):
                                if rev_fn is not None:
                                    o_cg, l_cg = rev_fn(q_cg, k_cg, v_cg, r_cg, A1F._prep_pb_rev_bf16(p_cg32), sk_cg, ds, kv_lo, b_sl, b_win, rel_ext, True)
                                else:
                                    o_cg, l_cg = fn(q_cg, k_cg, v_cg, r_cg, p_cg, sk_cg, ds, kv_lo, b_sl, b_win, rel_ext, True)
                            for _ in range(5):
                                cg.replay()
                                torch.cuda.current_stream().wait_stream(s_cap)
                                assert torch.equal(o_cg, o_w) and torch.equal(l_cg, l_w), f"{vname} CUDAGraph replay mismatch on {label}"
                            cg_ok = True
                        ws_direct[vname] = {"diff_elems_vs_gl2": bit_w, "rms_vs_gl2": round(rw, 6), "max_vs_gl2": round(mw, 6), "cudagraph_ok": cg_ok}
                    except Exception as exc:
                        if "_tma_" in vname:
                            tma_errs.append(f"{label}:{vname}:{type(exc).__name__}:{str(exc)[:200]}")
                        else:
                            raise

            results[label] = {
                "out_vs_fp32_rms": round(o_rms, 6),
                "dq_vs_fp32_rms": round(g_errs["dq"][0], 6),
                "dk_vs_fp32_rms": round(g_errs["dk"][0], 6),
                "dr_vs_fp32_rms": round(g_errs["dr"][0], 6),
                "dP_vs_fp32_rms": round(g_errs["dP"][0], 6),
                "inf_exact_mismatch_elems": inf_diff,
                "ws_direct": ws_direct,
                "tma_errs": tma_errs,
            }
        else:
            results[label] = {"fp32_ref_norm": round(float(out_ref.norm().item()), 4)}
    return results


def _bench_shape_group(shape_name: str, n_tok: int, h: int, kv: int, group: str, device: torch.device) -> dict:
    import inkling_attn_fused as IAF
    import sr08_attn_fwd64 as A1F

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
        b_sl = False if tag == "full_band" else (True if IAF.InklingAttnFused.SPLIT_FAR else is_sliding)
        b_win = 1024 if tag == "full_band" else (rel_ext if (IAF.InklingAttnFused.SPLIT_FAR and (not is_sliding or window > rel_ext)) else window)
        kv_lo, _ = IAF._block_bounds(ds, de, n_tok, b_sl, b_win, 64, 64)
        o_v3, l_v3 = IAF._band_fwd_v3(q, k, v, r, p, sinks_f, ds, de, b_sl, b_win, rel_ext)
        o_gl2, l_gl2 = IAF._band_fwd_gl2(q, k, v, r, p, sinks_f, ds, de, b_sl, b_win, rel_ext)

        fns = [("gl2", lambda: IAF._band_fwd_gl2(q, k, v, r, p, sinks_f, ds, de, b_sl, b_win, rel_ext))]
        if group == "nonws":
            fns.insert(0, ("v3", lambda: IAF._band_fwd_v3(q, k, v, r, p, sinks_f, ds, de, b_sl, b_win, rel_ext)))
            cands = A1F.get_variant_runners(h // kv, include_ws=False, include_exp2=True, include_tma=True, bench_all=False)
        else:
            cands = [(nm, fn) for nm, fn in A1F.get_variant_runners(h // kv, include_ws=True, include_exp2=True, include_tma=True, bench_all=False) if "_ws_" in nm]

        parity = {}
        tma_errs = []
        for vname, fn in cands:
            try:
                o_c, l_c = fn(q, k, v, r, pb, sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, True)
                o_inf, l_inf = fn(q, k, v, r, pb, sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, False)
                assert l_inf is None and torch.equal(o_inf, o_c), f"{vname} need_lse=False mismatch!"
                rev_fn = getattr(fn, "_sr08_rev_fn", None)
                if rev_fn is not None:
                    o_rv, l_rv = rev_fn(q, k, v, r, A1F._prep_pb_rev_bf16(p), sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, True)
                    o_rv_nl, l_rv_nl = rev_fn(q, k, v, r, A1F._prep_pb_rev_bf16(p), sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, False)
                    assert torch.equal(o_rv, o_c) and torch.equal(l_rv, l_c), f"{vname} rev_fn mismatch on {shape_name}/{tag}!"
                    assert l_rv_nl is None and torch.equal(o_rv_nl, o_c), f"{vname} rev_fn need_lse=False mismatch on {shape_name}/{tag}!"
                det_bad = 0
                for _ in range(100):
                    if rev_fn is not None:
                        o_r, l_r = rev_fn(q, k, v, r, A1F._prep_pb_rev_bf16(p), sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, True)
                    else:
                        o_r, l_r = fn(q, k, v, r, pb, sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, True)
                    if not torch.equal(o_r, o_c) or not torch.equal(l_r, l_c):
                        det_bad += 1
                assert det_bad == 0, f"{vname} non-deterministic on {shape_name}/{tag}: det_bad={det_bad}/100"
                bit_out = int((o_c != o_gl2).sum().item())
                ro, mo = _rel_err(o_c, o_v3)
                rl, ml = _rel_err(l_c, l_v3)
                rg, mg = _rel_err(o_c, o_gl2)
                assert ro < 2e-2 and mo < 1e-1 and rl < 2e-2 and ml < 1e-1, f"{vname} vs v3 mismatch: {ro}/{mo}"
                assert rg < 5e-3 and mg < 3e-2, f"{vname} vs gl2 mismatch: {rg}/{mg}"
                parity[vname] = {"diff_elems_vs_gl2": bit_out, "det_bad_100": det_bad, "rms_vs_gl2": round(rg, 6), "rms_vs_v3": round(ro, 6)}
                if rev_fn is not None:
                    fns.append((vname, lambda rf=rev_fn: rf(q, k, v, r, A1F._prep_pb_rev_bf16(p), sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, True)))
                    fns.append((vname + "_nolse", lambda rf=rev_fn: rf(q, k, v, r, A1F._prep_pb_rev_bf16(p), sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, False)))
                else:
                    fns.append((vname, lambda f=fn: f(q, k, v, r, pb, sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, True)))
                    fns.append((vname + "_nolse", lambda f=fn: f(q, k, v, r, pb, sinks_f, ds, kv_lo, b_sl, b_win, rel_ext, False)))
            except Exception as exc:
                if "_tma_" in vname:
                    tma_errs.append(f"{shape_name}:{tag}:{vname}:{type(exc).__name__}:{str(exc)[:200]}")
                else:
                    raise

        for _, fn in fns:
            for _ in range(3):
                fn()
        torch.cuda.synchronize(device)

        samples = {nm: [] for nm, _ in fns}
        rounds, reps = 5, 16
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
        out_rep[tag] = {"median_ms": med, "parity": parity, "tma_errs": tma_errs}
    return {"shape": shape_name, "N": n_tok, "H": h, "KV": kv, "GQA": h // kv, "group": group, "results": out_rep}


def _run_subproc(mode: str, gpu: int, extra_args=(), env_overrides=None, timeout_s: int = 60) -> dict:
    env = dict(os.environ)
    if env_overrides:
        env.update(env_overrides)
    cmd = [sys.executable, os.path.abspath(__file__), "--child-mode", mode, "--gpu", str(gpu), *map(str, extra_args)]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            return {"ok": False, "rc": proc.returncode, "stderr": proc.stderr[-2500:], "stdout": proc.stdout[-1200:]}
        for ln in reversed(proc.stdout.splitlines()):
            if ln.startswith("SR08_CHILD_JSON "):
                return {"ok": True, "data": json.loads(ln[len("SR08_CHILD_JSON "):])}
        return {"ok": False, "rc": 0, "error": "missing SR08_CHILD_JSON", "stdout": proc.stdout[-1200:]}
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}


def _merge_shape_groups(nonws: dict, ws: dict | None) -> dict:
    merged = {"shape": nonws["shape"], "N": nonws["N"], "H": nonws["H"], "KV": nonws["KV"], "GQA": nonws["GQA"], "results": {}}
    for tag in ("slide1024", "full_band"):
        med = dict(nonws["results"][tag]["median_ms"])
        par = dict(nonws["results"][tag]["parity"])
        if ws and ws.get("ok") and "data" in ws:
            ws_res = ws["data"]["results"][tag]
            gl2_base = med["gl2"]
            gl2_ws = ws_res["median_ms"]["gl2"]
            scale = gl2_base / max(gl2_ws, 1e-9)
            for k, v in ws_res["median_ms"].items():
                if k != "gl2":
                    med[k] = round(v * scale, 4)
            par.update(ws_res["parity"])
        gl2_ms = med["gl2"]
        best_train = min((v, k) for k, v in med.items() if k.startswith("sr08_") and not k.endswith("_nolse"))
        best_nolse = min((v, k) for k, v in med.items() if k.endswith("_nolse"))
        merged["results"][tag] = {
            "median_ms": med,
            "best_train": best_train[1],
            "best_train_ms": best_train[0],
            "gl2_ms": gl2_ms,
            "speedup_vs_gl2": round(gl2_ms / max(best_train[0], 1e-9), 4),
            "best_infer_nolse": best_nolse[1],
            "best_infer_ms": best_nolse[0],
            "infer_speedup_vs_gl2": round(gl2_ms / max(best_nolse[0], 1e-9), 4),
            "parity": par,
        }
    return merged


def run_pre_pg_bench(rank: int, world: int, local_gpu: int, out_dir: str) -> dict:
    """Run 8 isolated child subprocesses in parallel (1 per GPU on world=8) BEFORE parent touches CUDA or NCCL."""
    t0 = time.perf_counter()
    payload = {"rank": rank, "tasks": {}, "ws_errors": []}
    all_tasks = [
        ("unit_nonws", "unit", (), {"SR08_WS": "0", "SR08_EXP2": "1"}),
        ("unit_ws", "unit", (), {"SR08_WS": "1", "SR08_EXP2": "1"}),
        ("bench_130M_nonws", "bench", ("130M", 65536, 8, 2, "nonws"), {"SR08_WS": "0", "SR08_EXP2": "1"}),
        ("bench_130M_ws", "bench", ("130M", 65536, 8, 2, "ws"), {"SR08_WS": "1", "SR08_EXP2": "1"}),
        ("bench_300M_nonws", "bench", ("300M", 65536, 12, 4, "nonws"), {"SR08_WS": "0", "SR08_EXP2": "1"}),
        ("bench_300M_ws", "bench", ("300M", 65536, 12, 4, "ws"), {"SR08_WS": "1", "SR08_EXP2": "1"}),
        ("bench_520M_nonws", "bench", ("520M", 32768, 16, 4, "nonws"), {"SR08_WS": "0", "SR08_EXP2": "1"}),
        ("bench_520M_ws", "bench", ("520M", 32768, 16, 4, "ws"), {"SR08_WS": "1", "SR08_EXP2": "1"}),
    ]
    eff_world = max(1, int(world))
    try:
        for idx, (tkey, mode, extra, env_ov) in enumerate(all_tasks):
            if idx % eff_world == rank:
                res = _run_subproc(mode, local_gpu, extra, env_overrides=env_ov, timeout_s=240)
                payload["tasks"][tkey] = res
                if not res.get("ok"):
                    payload["ws_errors"].append({"stage": tkey, "rank": rank, "detail": res})
    except Exception:
        payload["ws_errors"].append({"stage": f"parent_rank_{rank}", "detail": traceback.format_exc()[-1500:]})
    payload["wall_s"] = round(time.perf_counter() - t0, 2)
    return payload


def finalize_post_pg_bench(local_payload: dict, rank: int, world: int, out_dir: str) -> bool:
    """Gather isolated pre-PG subprocess results across ranks and decide SR08_WS activation uniformly."""
    all_payloads = [local_payload]
    if world > 1 and dist.is_initialized():
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, local_payload)
        all_payloads = [p for p in gathered if p is not None]

    merged_tasks = {}
    for p in all_payloads:
        merged_tasks.update(p.get("tasks", {}))
    ws_errors = [err for p in all_payloads for err in p.get("ws_errors", [])]

    unit_nonws = merged_tasks.get("unit_nonws")
    unit_ws = merged_tasks.get("unit_ws")
    unit_ws_ok = bool(unit_ws and unit_ws.get("ok"))

    all_shapes = []
    for sname in ("130M", "300M", "520M"):
        nonws = merged_tasks.get(f"bench_{sname}_nonws")
        ws = merged_tasks.get(f"bench_{sname}_ws")
        if nonws and nonws.get("ok"):
            all_shapes.append(_merge_shape_groups(nonws["data"], ws))

    tma_errors = []
    for tval in (unit_nonws, unit_ws):
        if tval and tval.get("ok") and isinstance(tval.get("data"), dict):
            for lval in tval["data"].values():
                if isinstance(lval, dict):
                    tma_errors.extend(lval.get("tma_errs", []))
    for sname in ("130M", "300M", "520M"):
        for gkey in (f"bench_{sname}_nonws", f"bench_{sname}_ws"):
            gval = merged_tasks.get(gkey)
            if gval and gval.get("ok") and isinstance(gval.get("data"), dict):
                for tag_res in gval["data"].get("results", {}).values():
                    tma_errors.extend(tag_res.get("tma_errs", []))

    ws_all_ok = unit_ws_ok and (len(ws_errors) == 0) and (len(all_shapes) == 3)
    tma_all_ok = len(tma_errors) == 0
    os.environ["SR08_WS"] = "1" if ws_all_ok else "0"
    os.environ["SR08_TMA"] = "1" if tma_all_ok else "0"

    if rank == 0:
        max_wall = max((p.get("wall_s", 0.0) for p in all_payloads), default=0.0)
        summary_lines = [
            f"[sr08 a1_bench] PRE_PG wall={max_wall:.2f}s SR08_WS={os.environ['SR08_WS']} SR08_TMA={os.environ['SR08_TMA']} "
            f"unit_nonws_ok={bool(unit_nonws and unit_nonws.get('ok'))} unit_ws_ok={unit_ws_ok} tma_errs={len(tma_errors)}"
        ]
        print(summary_lines[0], flush=True)
        if tma_errors:
            for terr in tma_errors:
                ln = "[sr08 a1_bench] TMA_ERROR " + str(terr)
                summary_lines.append(ln)
                print(ln, flush=True)
        if ws_errors:
            for werr in ws_errors:
                ln = "[sr08 a1_bench] WS_ERROR " + json.dumps(werr)
                summary_lines.append(ln)
                print(ln, flush=True)
        if unit_ws and unit_ws.get("ok"):
            print("[sr08 a1_bench] FP32_UNIT_WS " + json.dumps(unit_ws["data"]), flush=True)
        elif unit_nonws and unit_nonws.get("ok"):
            print("[sr08 a1_bench] FP32_UNIT_NONWS " + json.dumps(unit_nonws["data"]), flush=True)
        for sh in all_shapes:
            sl = sh["results"]["slide1024"]
            fb = sh["results"]["full_band"]
            ln = (
                f"[sr08 a1_bench] {sh['shape']} (N={sh['N']}, H={sh['H']}/{sh['KV']}): "
                f"slide1024 gl2={sl['gl2_ms']:.3f}ms -> {sl['best_train']}={sl['best_train_ms']:.3f}ms "
                f"({sl['speedup_vs_gl2']:.3f}x; nolse={sl['best_infer_ms']:.3f}ms {sl['infer_speedup_vs_gl2']:.3f}x) | "
                f"full_band gl2={fb['gl2_ms']:.3f}ms -> {fb['best_train']}={fb['best_train_ms']:.3f}ms "
                f"({fb['speedup_vs_gl2']:.3f}x) | all_sl={json.dumps(sl['median_ms'])}"
            )
            summary_lines.append(ln)
            print(ln + f" | par_sl={json.dumps(sl['parity'])}", flush=True)

        def _reprint_at_exit():
            for ln in summary_lines:
                print(ln.replace("[sr08 a1_bench]", "[sr08 a1_bench_end]"), flush=True)

        atexit.register(_reprint_at_exit)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a1_fwd64_op_bench.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "wall_s": max_wall,
                    "sr08_ws_enabled": ws_all_ok,
                    "sr08_tma_enabled": tma_all_ok,
                    "unit_nonws": unit_nonws,
                    "unit_ws": unit_ws,
                    "ws_errors": ws_errors,
                    "tma_errors": tma_errors,
                    "shapes": all_shapes,
                },
                f,
                indent=2,
            )
    return ws_all_ok


def _child_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child-mode", required=True, choices=("unit", "bench"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("rest", nargs="*")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        dev = torch.device("cuda", args.gpu)
    else:
        dev = torch.device("cpu")

    if args.child_mode == "unit":
        res = run_fp32_ref_unit_test(dev)
    else:
        sname, n_tok, h, kv, group = args.rest[0], int(args.rest[1]), int(args.rest[2]), int(args.rest[3]), args.rest[4]
        with torch.no_grad():
            res = _bench_shape_group(sname, n_tok, h, kv, group, dev)
    print("SR08_CHILD_JSON " + json.dumps(res), flush=True)


if __name__ == "__main__":
    _child_main()
