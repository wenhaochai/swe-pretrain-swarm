"""sr-53 G1-hd128 pre-clock smoke verification & H100 benchmark suite.

Runs on rank 0 during `"smoke": true` before `clock.init()`:
  1. fp32-reference unit tests (`N=2048`, sliding + full) across all 4 ladder GQA shapes:
     - 130M (`H=8,  KV=2, hd=64`)
     - 300M (`H=12, KV=4, hd=64`)
     - 520M (`H=16, KV=4, hd=64`)
     - 1.2B (`H=16, KV=4, hd=128`) + `torch.inference_mode()` forward check
  2. Per-op `_gl_check` (`GL_REPS=20`) at `1.2B` (`H=16, KV=4, hd=128`, `N=32768` & `N=65536` mixed docs),
     reporting exact H100 ms & max relative error for `v3, gl, gl2, gl2h, gl2s, gl2h_tf, gl2p_tf, dq_w8, dkv_w8`.
  3. End-to-end `InklingAttnFused` fwd+bwd (`v3` vs `G1-hd128`, `FAR_BACKEND='fa3'`) at `1.2B`:
     - `N=32768` mixed docs (sliding & full; exact 1.2B `B=32, micro=1` per-GPU batch)
     - `N=65536` mixed docs (sliding & full; `micro=2` comparison)
     - `N=32768` single-doc (full)
Re-emits `[hd128 summary] ...` at process exit so all numbers appear at the end of `log_tail`.
"""
import atexit
import json
import os
import time

import torch

import inkling_attn_fused as F

DR, REL, WIN = 16, 1024, 1024
_SUMMARY_LINES: list[str] = []


def _emit(tag: str, payload: dict) -> None:
    line = f"[hd128:{tag}] " + json.dumps(payload, separators=(",", ":"))
    _SUMMARY_LINES.append(line)
    print(line, flush=True)


def _atexit_summary() -> None:
    if _SUMMARY_LINES:
        for ln in _SUMMARY_LINES:
            print("[hd128 summary] " + ln, flush=True)


atexit.register(_atexit_summary)


def _docs(n: int, mode: str, dev: torch.device, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ds = torch.empty(n, dtype=torch.int32)
    de = torch.empty(n, dtype=torch.int32)
    for s0 in range(0, n, 32768):
        e0 = min(n, s0 + 32768)
        if mode == "one":
            cuts = [s0, e0]
        else:
            cuts = [s0]
            while cuts[-1] < e0:
                ln = int(torch.empty(1).log_normal_(7.9, 1.0, generator=g).clamp(64, 32768).item())
                cuts.append(min(e0, cuts[-1] + ln))
        for a, b in zip(cuts[:-1], cuts[1:]):
            ds[a:b], de[a:b] = a, b
    return ds.to(dev), de.to(dev)


def _inputs(n: int, H: int, KV: int, HD: int, mode: str, dev: torch.device, seed: int = 0):
    g = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)  # noqa: E731
    q = rn(n, H, HD).to(torch.bfloat16)
    k = rn(n, KV, HD).to(torch.bfloat16)
    v = rn(n, KV, HD).to(torch.bfloat16)
    rs = (rn(n, H, DR) * 0.5).to(torch.bfloat16)
    pw = rn(REL, DR) * 0.5
    sinks = rn(n, H) * 0.5
    ds, de = _docs(n, mode, dev, seed)
    return q, k, v, rs, pw, sinks, ds, de


def _ref_attn(q, k, v, rs, pw, sinks, ds, is_sliding: bool, window: int):
    n, H, HD = q.shape
    KV = k.shape[1]
    rep = H // KV
    idx = torch.arange(n, device=q.device)
    sc = torch.einsum("qhd,khd->hqk", q.float(), k.float().repeat_interleave(rep, 1)) * (HD ** -0.5)
    dist = idx[:, None] - idx[None, :]
    rl = (rs.float() @ pw.float().t()).permute(1, 0, 2)
    pb = rl.gather(-1, dist.clamp(0, REL - 1).unsqueeze(0).expand(H, n, n)).masked_fill((dist < 0) | (dist >= REL), 0.0)
    sc = sc + pb
    bad = (dist < 0) | (idx[None, :] < ds.long()[:, None])
    if is_sliding:
        bad = bad | (dist >= window)
    sc = sc.masked_fill(bad.unsqueeze(0), float("-inf"))
    p = torch.softmax(torch.cat([sc, sinks.float().t().unsqueeze(-1)], -1), -1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", p, v.float().repeat_interleave(rep, 1))


def _set_gl(on: bool) -> None:
    A = F.InklingAttnFused
    A.GL_FWD = A.GL_DQ = A.GL_DKV = on
    F._GL_STATE.clear()


def _run_apply(t, is_sliding: bool, window: int):
    q, k, v, rs, pw, sinks, ds, de = t
    xs = [x.detach().clone().requires_grad_(True) for x in (q, k, v, rs, pw, sinks)]
    out = F.InklingAttnFused.apply(*xs, ds, de, is_sliding, window, REL)
    return out, xs


def _compact_gl(msg: str) -> str:
    parts = msg.split(" | ")
    head = parts[0].split()
    res = [head[1], "v3=" + parts[0].split("v3=")[-1]]
    tail = parts[-1].split(" -> ")
    parts[-1] = tail[0]
    for c in parts[1:]:
        w = c.split()
        if len(w) > 1 and w[1] in ("OK", "MISMATCH"):
            mx = max(float(x.split("/")[1]) for x in w[2:-1]) if len(w) > 3 else -1.0
            res.append(f"{w[0]}={w[-1][3:]}{'' if w[1] == 'OK' else '!MISMATCH'}({mx:.1e})")
        else:
            res.append(f"{w[0]}=ERR:{' '.join(w[1:])[:60]}")
    return " ".join(res) + "->" + (tail[1] if len(tail) > 1 else "?")


def run_smoke_checks(device: torch.device, out_dir: str) -> None:
    t0 = time.perf_counter()
    A = F.InklingAttnFused
    orig_reps, orig_far = A.GL_REPS, A.FAR_BACKEND
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    report: dict = {}
    try:
        # 1. fp32-reference unit tests across all 4 ladder GQA shapes (N=2048, sliding + full)
        A.GL_REPS = 3
        A.FAR_BACKEND = "fa3"
        fp32_out = {}
        for label, H, KV, HD in (
            ("130M_8_2_hd64", 8, 2, 64),
            ("300M_12_4_hd64", 12, 4, 64),
            ("520M_16_4_hd64", 16, 4, 64),
            ("1_2B_16_4_hd128", 16, 4, 128),
        ):
            t = _inputs(2048, H, KV, HD, "mixed", device, seed=3)
            q, k, v, rs, pw, sinks, ds, de = t
            g = torch.Generator(device=device).manual_seed(4)
            dout = torch.randn(q.shape, generator=g, device=device)
            xs = [x.detach().float().clone().requires_grad_(True) for x in (q, k, v, rs, pw, sinks)]
            shape_res = {}
            for is_sl, win in ((True, WIN), (False, 2048)):
                ref = _ref_attn(*xs, ds, is_sl, win if is_sl else (1 << 30))
                ref_g = torch.autograd.grad((ref * dout).sum(), xs)
                mode_res = {}
                for on in (False, True):
                    _set_gl(on)
                    out, ys = _run_apply(t, is_sl, win)
                    gr = torch.autograd.grad((out.float() * dout).sum(), ys)
                    errs = [F._cmp(a, b)[0] for a, b in zip([out] + list(gr), [ref] + list(ref_g))]
                    mx_rms = max(errs)
                    assert mx_rms < 2e-2, f"fp32 mismatch {label} sl={is_sl} gl={on}: {errs}"
                    mode_res["gl" if on else "v3"] = round(mx_rms, 6)
                shape_res["sl" if is_sl else "full"] = mode_res
            if HD == 128:
                # Explicit torch.inference_mode() check on fresh inference tensors
                with torch.inference_mode():
                    qi, ki, vi, rsi, pwi, si = (x.detach().clone() for x in (q, k, v, rs, pw, sinks))
                    dsi, dei = ds.clone(), de.clone()
                    _set_gl(False)
                    o_v3 = F.inkling_attn_fused(qi, ki, vi, rsi, pwi, si, dsi, dei, False, 2048, REL)
                    _set_gl(True)
                    o_gl = F.inkling_attn_fused(qi, ki, vi, rsi, pwi, si, dsi, dei, False, 2048, REL)
                    inf_rms = F._cmp(o_gl, o_v3)[0]
                assert inf_rms < 1e-2, f"inference_mode mismatch: {inf_rms}"
                shape_res["inf_rms"] = round(inf_rms, 6)
            fp32_out[label] = shape_res
            del t, q, k, v, rs, pw, sinks, ds, de, dout, xs
        _emit("fp32", fp32_out)
        report["fp32"] = fp32_out

        # 2. Per-op _gl_check (GL_REPS=20) at 1.2B (H=16, KV=4, hd=128) for N=32768 mixed, N=65536 mixed, N=32768 one-doc
        A.GL_REPS = 20
        for tag_ops, n_ops, dmode in (("32768", 32768, "mixed"), ("65536", 65536, "mixed"), ("32768_one", 32768, "one")):
            F._GL_REPORT.clear()
            _set_gl(True)
            t = _inputs(n_ops, 16, 4, 128, dmode, device, seed=0)
            q, k, v, rs, pw, sinks, ds, de = t
            r = rs.contiguous()
            P = pw.float().contiguous()
            fa = (q, k, v, r, P, sinks.float().contiguous(), ds, de, True, WIN, REL)
            F._gl_check("fwd", fa)
            out_v3, lse_v3 = F._band_fwd_v3(*fa)
            g = torch.Generator(device=device).manual_seed(2)
            do = torch.randn(q.shape, generator=g, device=device).to(q.dtype)
            delta = (do.float() * out_v3.float()).sum(-1).contiguous()
            ba = (do, q, k, v, r, P, lse_v3, delta, ds, de, True, WIN, REL)
            if dmode == "mixed":
                F._gl_check("dq", ba)
            F._gl_check("dkv", ba)
            del out_v3, lse_v3, do, delta, ba
            comp = [_compact_gl(m) for m in F._GL_REPORT]
            _emit(f"ops_{tag_ops}", {"N": n_ops, "mode": dmode, "ops": comp})
            report[f"ops_{tag_ops}"] = comp
            del t, q, k, v, rs, pw, sinks, ds, de, r, P, fa

        # 2b. Direct non-SPLIT_FAR (is_sliding=False, not ALL_BAND) dkv check at N=4096 mixed
        F._GL_REPORT.clear()
        _set_gl(True)
        t_fl = _inputs(4096, 16, 4, 128, "mixed", device, seed=11)
        q_fl, k_fl, v_fl, rs_fl, pw_fl, sinks_fl, ds_fl, de_fl = t_fl
        r_fl = rs_fl.contiguous()
        P_fl = pw_fl.float().contiguous()
        fa_fl = (q_fl, k_fl, v_fl, r_fl, P_fl, sinks_fl.float().contiguous(), ds_fl, de_fl, False, 4096, REL)
        out_fl_v3, lse_fl_v3 = F._band_fwd_v3(*fa_fl)
        g_fl = torch.Generator(device=device).manual_seed(12)
        do_fl = torch.randn(q_fl.shape, generator=g_fl, device=device).to(q_fl.dtype)
        delta_fl = (do_fl.float() * out_fl_v3.float()).sum(-1).contiguous()
        ba_fl = (do_fl, q_fl, k_fl, v_fl, r_fl, P_fl, lse_fl_v3, delta_fl, ds_fl, de_fl, False, 4096, REL)
        F._gl_check("dkv", ba_fl)
        comp_fl = [_compact_gl(m) for m in F._GL_REPORT]
        _emit("ops_4096_full_band", {"N": 4096, "mode": "mixed_full", "ops": comp_fl})
        report["ops_4096_full_band"] = comp_fl
        del t_fl, q_fl, k_fl, v_fl, rs_fl, pw_fl, sinks_fl, ds_fl, de_fl, r_fl, P_fl, fa_fl, out_fl_v3, lse_fl_v3, do_fl, delta_fl, ba_fl

        # 3. End-to-end InklingAttnFused fwd+bwd at 1.2B (H=16, KV=4, hd=128)
        A.GL_REPS = 5
        e2e_out = {}
        for n_e2e, doc_mode, modes in (
            (32768, "mixed", ((True, WIN, "sl"), (False, 32768, "full"))),
            (65536, "mixed", ((True, WIN, "sl"), (False, 65536, "full"))),
            (32768, "one", ((False, 32768, "full"),)),
        ):
            t = _inputs(n_e2e, 16, 4, 128, doc_mode, device, seed=0)
            g = torch.Generator(device=device).manual_seed(1)
            dout = torch.randn(t[0].shape, generator=g, device=device).to(torch.bfloat16)
            for is_sl, win, mtag in modes:
                res, grads = {}, {}
                for on in (False, True):
                    _set_gl(on)
                    out, xs = _run_apply(t, is_sl, win)
                    out.backward(dout)
                    grads[on] = [out.detach()] + [x.grad.detach() for x in xs]
                    torch.cuda.synchronize()
                    best_fw = best_bw = 1e9
                    reps = 8
                    for _ in range(3):
                        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                        fw = bw = 0.0
                        for _ in range(reps):
                            e0.record()
                            out, xs = _run_apply(t, is_sl, win)
                            e1.record()
                            out.backward(dout)
                            e2.record()
                            e2.synchronize()
                            fw += e0.elapsed_time(e1)
                            bw += e1.elapsed_time(e2)
                        best_fw = min(best_fw, fw / reps)
                        best_bw = min(best_bw, bw / reps)
                    res["gl" if on else "v3"] = [round(best_fw, 3), round(best_bw, 3), round(best_fw + best_bw, 3)]
                picked = sorted({fn.__name__ for fn in F._GL_STATE.values()})
                mx_rms = max(F._cmp(a, b)[0] for a, b in zip(grads[True], grads[False]))
                sp = round(res["v3"][2] / max(1e-6, res["gl"][2]), 3)
                kname = f"N{n_e2e}_{doc_mode}_{mtag}"
                e2e_out[kname] = {"v3": res["v3"], "gl": res["gl"], "sp": sp, "picked": picked, "rms": round(mx_rms, 6)}
                del grads
            del t, dout
        _emit("e2e_1_2b", {"elapsed_s": round(time.perf_counter() - t0, 2), **e2e_out})
        report["e2e_1_2b"] = e2e_out

        # 4. torch.inference_mode() forward-only scoring benchmark at 1.2B (gl2h_tf baseline vs sr-19 auto-picked)
        inf_out = {}
        with torch.inference_mode():
            for n_inf, doc_mode, modes in (
                (32768, "mixed", ((True, WIN, "sl"), (False, 32768, "full"))),
                (65536, "mixed", ((True, WIN, "sl"), (False, 65536, "full"))),
                (32768, "one", ((True, WIN, "sl"), (False, 32768, "full"))),
            ):
                t = _inputs(n_inf, 16, 4, 128, doc_mode, device, seed=7)
                q, k, v, rs, pw, sinks, ds, de = t
                for is_sl, win, mtag in modes:
                    _set_gl(True)
                    o_pick = F.inkling_attn_fused(q, k, v, rs, pw, sinks, ds, de, is_sl, win, REL)
                    picked_fn = F._GL_STATE.get(("fwd", True, REL if not is_sl else win, REL, (16, 128), 4))
                    if is_sl and getattr(picked_fn, "_supports_skip_lse", False):
                        o_with_lse, _ = picked_fn(
                            q.contiguous(), k.contiguous(), v.contiguous(), rs.to(q.dtype).contiguous(),
                            pw.float().contiguous(), sinks.float().contiguous(), ds, de, True, win, REL, need_lse=True
                        )
                        assert torch.equal(o_pick, o_with_lse), "need_lse=False must produce bitwise-identical out"
                        del o_with_lse
                    ms_pick = round(F._ms(lambda: F.inkling_attn_fused(q, k, v, rs, pw, sinks, ds, de, is_sl, win, REL), 15), 3)
                    F._GL_STATE[("fwd", True, REL if not is_sl else win, REL, (16, 128), 4)] = F._band_fwd_gl2h_tf
                    o_base = F.inkling_attn_fused(q, k, v, rs, pw, sinks, ds, de, is_sl, win, REL)
                    ms_base = round(F._ms(lambda: F.inkling_attn_fused(q, k, v, rs, pw, sinks, ds, de, is_sl, win, REL), 15), 3)
                    rms = round(F._cmp(o_pick, o_base)[0], 6)
                    assert rms < 2e-2, f"inference_mode fwd mismatch N={n_inf} {doc_mode} {mtag}: {rms}"
                    inf_out[f"N{n_inf}_{doc_mode}_{mtag}"] = {
                        "gl2h_tf_ms": ms_base,
                        "sr19_ms": ms_pick,
                        "sp": round(ms_base / max(1e-6, ms_pick), 3),
                        "picked": getattr(picked_fn, "__name__", "?"),
                        "rms": rms,
                    }
                del t, q, k, v, rs, pw, sinks, ds, de
        _emit("inf_1_2b", inf_out)
        report["inf_1_2b"] = inf_out

        # 5. Secondary hd=128 GQA shapes (Part C + dkv: GQA=2, GQA=8, GQA=1 MHA) fp32 fwd+bwd unit + _gl_check("fwd","dkv")
        A.GL_REPS = 10
        sec_out = {}
        for slabel, sH, sKV in (("hd128_gqa2_16_8", 16, 8), ("hd128_gqa8_16_2", 16, 2), ("hd128_mha_16_16", 16, 16)):
            t = _inputs(2048, sH, sKV, 128, "mixed", device, seed=5)
            q, k, v, rs, pw, sinks, ds, de = t
            g_sec = torch.Generator(device=device).manual_seed(8)
            dout_s = torch.randn(q.shape, generator=g_sec, device=device)
            xs_s = [x.detach().float().clone().requires_grad_(True) for x in (q, k, v, rs, pw, sinks)]
            bwd_errs = {}
            for is_sl_s, win_s, stag in ((True, WIN, "sl"), (False, 2048, "fl")):
                ref_s = _ref_attn(*xs_s, ds, is_sl_s, win_s if is_sl_s else (1 << 30))
                ref_gs = torch.autograd.grad((ref_s * dout_s).sum(), xs_s)
                _set_gl(True)
                out_s, ys_s = _run_apply(t, is_sl_s, win_s)
                gr_s = torch.autograd.grad((out_s.float() * dout_s).sum(), ys_s)
                mx_s = max(F._cmp(a, b)[0] for a, b in zip([out_s] + list(gr_s), [ref_s] + list(ref_gs)))
                assert mx_s < 2e-2, f"secondary {slabel} fwd+bwd mismatch {stag}: {mx_s}"
                bwd_errs[stag] = round(mx_s, 6)
            with torch.inference_mode():
                _set_gl(True)
                o_sl = F.inkling_attn_fused(q, k, v, rs, pw, sinks, ds, de, True, WIN, REL)
                o_fl = F.inkling_attn_fused(q, k, v, rs, pw, sinks, ds, de, False, 2048, REL)
            ref_sl_f = _ref_attn(q.float(), k.float(), v.float(), rs.float(), pw.float(), sinks.float(), ds, True, WIN)
            ref_fl_f = _ref_attn(q.float(), k.float(), v.float(), rs.float(), pw.float(), sinks.float(), ds, False, 1 << 30)
            rms_sl = F._cmp(o_sl, ref_sl_f)[0]
            rms_fl = F._cmp(o_fl, ref_fl_f)[0]
            assert max(rms_sl, rms_fl) < 2e-2, f"secondary {slabel} inf mismatch: sl={rms_sl} fl={rms_fl}"
            del t, q, k, v, rs, pw, sinks, ds, de, dout_s, xs_s, ref_sl_f, ref_fl_f, o_sl, o_fl
            F._GL_REPORT.clear()
            _set_gl(True)
            t16 = _inputs(16384, sH, sKV, 128, "mixed", device, seed=6)
            q, k, v, rs, pw, sinks, ds, de = t16
            r16 = rs.contiguous()
            P16 = pw.float().contiguous()
            fa16 = (q, k, v, r16, P16, sinks.float().contiguous(), ds, de, True, WIN, REL)
            F._gl_check("fwd", fa16)
            out16_v3, lse16_v3 = F._band_fwd_v3(*fa16)
            g16 = torch.Generator(device=device).manual_seed(9)
            do16 = torch.randn(q.shape, generator=g16, device=device).to(q.dtype)
            del16 = (do16.float() * out16_v3.float()).sum(-1).contiguous()
            ba16 = (do16, q, k, v, r16, P16, lse16_v3, del16, ds, de, True, WIN, REL)
            F._gl_check("dkv", ba16)
            sec_out[slabel] = {
                "bwd_max_rms": bwd_errs,
                "inf_rms_sl": round(rms_sl, 6),
                "inf_rms_fl": round(rms_fl, 6),
                "ops_16k": [_compact_gl(m) for m in F._GL_REPORT],
            }
            del t16, q, k, v, rs, pw, sinks, ds, de, r16, P16, fa16, out16_v3, lse16_v3, do16, del16, ba16
        _emit("sec_hd128", sec_out)
        report["sec_hd128"] = sec_out

        # 6. Standalone plugin entrypoint contract check (@nanotb-host #32 item 3: ValueError on unsupported GQA=3 + GQA=4 parity)
        import sr19_attn_fwd128 as SF128
        import sr19_attn_dkv128 as SDKV128
        t_st = _inputs(512, 12, 4, 128, "mixed", device, seed=19)  # GQA=3 unsupported
        q3, k3, v3t, rs3, pw3, sk3, ds3, de3 = t_st
        r3, P3 = rs3.contiguous(), pw3.float().contiguous()
        for fn_bad in (
            SF128.launch_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4,
            SF128.launch_fwd_sr19_qshfl_2pass_gqa4_w4,
        ):
            try:
                fn_bad(q3, k3, v3t, r3, P3, sk3.float().contiguous(), ds3, de3, True, WIN, REL, F._block_bounds)
                raise AssertionError(f"{fn_bad.__name__} failed to raise ValueError on GQA=3")
            except ValueError:
                pass
        for fn_dkv_bad in (
            SDKV128.launch_dkv_sr19_ov_pipe2_pk,
            SDKV128.launch_dkv_sr19_ws12_pk,
            SDKV128.launch_dkv_sr19_ws12_rm64_pk,
        ):
            try:
                fn_dkv_bad(q3, q3, k3, v3t, r3, P3, sk3.float().contiguous(), sk3.float().contiguous(),
                           ds3, de3, True, WIN, REL, F._block_bounds)
                raise AssertionError(f"{fn_dkv_bad.__name__} failed to raise ValueError on GQA=3")
            except ValueError:
                pass
        del t_st, q3, k3, v3t, rs3, pw3, sk3, ds3, de3, r3, P3

        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "hd128_verify.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        A.GL_REPS = orig_reps
        A.FAR_BACKEND = orig_far
        _set_gl(True)
        F._GL_REPORT.clear()
        F._BOUNDS_CACHE.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
