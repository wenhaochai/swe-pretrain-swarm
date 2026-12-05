"""A1 (`head_dim == 64`) pre-clock smoke verification & H100 benchmark suite (`sr-45`).

Runs on rank 0 during `"smoke": true` before `clock.init()`:
  1. Gate (a): FP32-reference unit tests (`N=2048` mixed docs + `N=1999` unaligned tail, sliding + full)
     across all three `head_dim=64` ladder GQA shapes:
       - 130M (`H=8,  KV=2, GQA=4, hd=64`)
       - 300M (`H=12, KV=4, GQA=3, hd=64`)
       - 520M (`H=16, KV=4, GQA=4, hd=64`)
     Verifies full `InklingAttnFused` fwd + all 6 backward grads against exact FP32 reference, explicit
     `torch.inference_mode()` forward safety on fresh inference tensors, AND every individual candidate in
     `sr45_attn_dkv64` (`s3`, `bn128`, `gqa4`, `bn128_gqa4`) against both FP32 `(dk, dv)` and G1 `_dkv_gl2`.
  2. Per-op `_gl_check("dkv", ...)` (`GL_REPS=25`) at exact per-GPU ladder microbatch shapes:
       - 130M (`H=8,  KV=2, N=65536` mixed docs, sliding)
       - 300M (`H=12, KV=4, N=65536` mixed docs, sliding)
       - 520M (`H=16, KV=4, N=32768` mixed docs, sliding)
     Reports exact H100 `ms`, error vs `v3`, and speedup vs G1 `gl2` for every `dkv` implementation.
  3. End-to-end `InklingAttnFused` `fwd+bwd` (`v3` vs `G1` vs `G1+dkv64`, `FAR_BACKEND="fa3"`) across
     `130M` (`N=65536`), `300M` (`N=65536`), and `520M` (`N=32768`, sliding + full).

Re-emits `[a1 summary] ...` at process exit so all numbers appear at the bottom of `log_tail`.
"""
from __future__ import annotations

import atexit
import json
import os
import time

import torch

import inkling_attn_fused as F
import sr45_attn_dkv64 as DKV64

DR, REL, WIN = 16, 1024, 1024
_SUMMARY_LINES: list[str] = []


def _emit(tag: str, payload: dict) -> None:
    line = f"[a1:{tag}] " + json.dumps(payload, separators=(",", ":"))
    _SUMMARY_LINES.append(line)
    print(line, flush=True)


def _atexit_summary() -> None:
    if _SUMMARY_LINES:
        for ln in _SUMMARY_LINES:
            print("[a1 summary] " + ln, flush=True)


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
    pb = rl.gather(-1, dist.clamp(0, REL - 1).unsqueeze(0).expand(H, n, n)).masked_fill(
        (dist < 0) | (dist >= REL), 0.0
    )
    sc = sc + pb
    bad = (dist < 0) | (idx[None, :] < ds.long()[:, None])
    if is_sliding:
        bad = bad | (dist >= window)
    sc = sc.masked_fill(bad.unsqueeze(0), float("-inf"))
    p = torch.softmax(torch.cat([sc, sinks.float().t().unsqueeze(-1)], -1), -1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", p, v.float().repeat_interleave(rep, 1))


def _set_mode(mode: str) -> None:
    A = F.InklingAttnFused
    if mode == "v3":
        A.GL_FWD = A.GL_DQ = A.GL_DKV = False
        A.A1_DKV = A.GL_DKV64 = False
    elif mode == "g1":
        A.GL_FWD = A.GL_DQ = A.GL_DKV = True
        A.A1_DKV = A.GL_DKV64 = False
    elif mode == "dkv64":
        A.GL_FWD = A.GL_DQ = A.GL_DKV = True
        A.A1_DKV = A.GL_DKV64 = True
    else:
        raise ValueError(mode)
    F._GL_STATE.clear()


def _run_apply(t, is_sliding: bool, window: int):
    q, k, v, rs, pw, sinks, ds, de = t
    xs = [x.detach().clone().requires_grad_(True) for x in (q, k, v, rs, pw, sinks)]
    out = F.InklingAttnFused.apply(*xs, ds, de, is_sliding, window, REL)
    return out, xs


def _parse_gl_msg(msg: str) -> dict:
    parts = msg.split(" | ")
    v3_ms = float(parts[0].split("v3=")[-1])
    winner = parts[-1].split(" -> ")[-1]
    parts[-1] = parts[-1].split(" -> ")[0]
    impls = {"v3": v3_ms}
    errs = {}
    stress = {}
    for c in parts[1:]:
        w = c.split()
        if len(w) > 1 and w[1] in ("OK", "MISMATCH"):
            ms_val = float(w[-1].split("ms=")[-1])
            err_toks = [x for x in w[2:-1] if not x.startswith("st=")]
            st_toks = [x[3:] for x in w[2:-1] if x.startswith("st=")]
            mx = max(float(x.split("/")[1]) for x in err_toks) if err_toks else -1.0
            if st_toks:
                stress[w[0]] = st_toks[0]
            if w[1] == "OK":
                impls[w[0]] = round(ms_val, 3)
                errs[w[0]] = round(mx, 5)
            else:
                st_sfx = f",st={st_toks[0]}" if st_toks else ""
                errs[w[0]] = f"MISMATCH({mx:.2e}{st_sfx})"
        else:
            errs[w[0]] = "ERR:" + " ".join(w[1:])[:80]
    gl2_ms = impls.get("gl2", v3_ms)
    best_ms = min(impls.values())
    out = {
        "ms": impls,
        "mx_rel": errs,
        "win": winner,
        "sp_vs_gl2": round(gl2_ms / max(1e-6, best_ms), 3),
        "sp_vs_v3": round(v3_ms / max(1e-6, best_ms), 3),
    }
    if stress:
        out["st"] = stress
    return out


def run_smoke_checks(device: torch.device, out_dir: str) -> None:
    t0 = time.perf_counter()
    A = F.InklingAttnFused
    orig_reps, orig_far, orig_dkv64, orig_a1_dkv = A.GL_REPS, A.FAR_BACKEND, A.GL_DKV64, A.A1_DKV
    orig_stress = getattr(A, "GL_STRESS", 0)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    report: dict = {}
    try:
        A.GL_REPS = 3
        A.GL_STRESS = 200
        A.FAR_BACKEND = "fa3"

        # 1. Gate (a): FP32 reference unit tests across 130M, 300M, 520M (N=2048 + unaligned N=1999)
        fp32_out = {}
        for label, H, KV, HD, n_test in (
            ("130M_8_2", 8, 2, 64, 2048),
            ("300M_12_4", 12, 4, 64, 2048),
            ("520M_16_4", 16, 4, 64, 2048),
            ("520M_unaligned_1999", 16, 4, 64, 1999),
        ):
            t = _inputs(n_test, H, KV, HD, "mixed", device, seed=3)
            q, k, v, rs, pw, sinks, ds, de = t
            g = torch.Generator(device=device).manual_seed(4)
            dout = torch.randn(q.shape, generator=g, device=device)
            xs = [x.detach().float().clone().requires_grad_(True) for x in (q, k, v, rs, pw, sinks)]
            shape_res: dict = {}

            for is_sl, win in ((True, WIN), (False, n_test)):
                ref = _ref_attn(*xs, ds, is_sl, win if is_sl else (1 << 30))
                ref_g = torch.autograd.grad((ref * dout).sum(), xs)
                mode_res = {}
                for mname in ("v3", "g1", "dkv64"):
                    _set_mode(mname)
                    out, ys = _run_apply(t, is_sl, win)
                    gr = torch.autograd.grad((out.float() * dout).sum(), ys)
                    errs = [F._cmp(a, b)[0] for a, b in zip([out] + list(gr), [ref] + list(ref_g))]
                    mx_rms = max(errs)
                    assert mx_rms < 2e-2, f"fp32 mismatch {label} sl={is_sl} mode={mname}: {errs}"
                    mode_res[mname] = round(mx_rms, 6)

                # Direct per-candidate check of every sr45_attn_dkv64 kernel vs FP32 & vs G1 gl2
                if is_sl:
                    r_c = rs.contiguous()
                    P_c = pw.float().contiguous()
                    out_b, lse_b = F._band_fwd_v3(q, k, v, r_c, P_c, sinks.float().contiguous(), ds, de, True, WIN, REL)
                    do_b = dout.to(q.dtype).contiguous()
                    delta_b = (do_b.float() * out_b.float()).sum(-1).contiguous()
                    ba = (do_b, q, k, v, r_c, P_c, lse_b, delta_b, ds, de, True, WIN, REL)
                    dk_gl2, dv_gl2 = F._dkv_gl2(*ba)
                    cand_errs = {}
                    n_ok_cands = 0
                    core_cands = {"s3", "s3p", "ovlp", "pipe", "gqa4", "gqa4_ovlp", "gqa4_pipe"}
                    for cname, cfn in DKV64.get_dkv64_candidates(H, KV, HD):
                        try:
                            dk_c, dv_c = cfn(*ba)
                        except Exception as exc:
                            if cname in core_cands:
                                raise
                            cand_errs[cname] = f"EXC:{type(exc).__name__}:{str(exc)[:120]}"
                            continue
                        rms_fp32 = max(F._cmp(dk_c, ref_g[1])[0], F._cmp(dv_c, ref_g[2])[0])
                        rms_gl2 = max(F._cmp(dk_c, dk_gl2)[0], F._cmp(dv_c, dv_gl2)[0])
                        if rms_fp32 >= 1.5e-2 or rms_gl2 >= 2e-3:
                            if cname in core_cands:
                                assert rms_fp32 < 1.5e-2, f"dkv64 {cname} fp32 mismatch on {label}: {rms_fp32}"
                                assert rms_gl2 < 2e-3, f"dkv64 {cname} gl2 mismatch on {label}: {rms_gl2}"
                            cand_errs[cname] = f"MISMATCH:{rms_fp32:.5f}/{rms_gl2:.5f}"
                            continue
                        cand_errs[cname] = [round(rms_fp32, 6), round(rms_gl2, 6)]
                        n_ok_cands += 1
                    assert n_ok_cands >= 4, f"fewer than 4 working dkv64 candidates on {label}: {cand_errs}"
                    shape_res["cand_rms_fp32_gl2"] = cand_errs

                shape_res["sl" if is_sl else "full"] = mode_res

            # Explicit torch.inference_mode() check on fresh inference tensors (Rule 2 & 6)
            with torch.inference_mode():
                qi, ki, vi, rsi, pwi, si = (x.detach().clone() for x in (q, k, v, rs, pw, sinks))
                dsi, dei = ds.clone(), de.clone()
                _set_mode("v3")
                o_v3 = F.inkling_attn_fused(qi, ki, vi, rsi, pwi, si, dsi, dei, False, n_test, REL)
                _set_mode("dkv64")
                o_gl = F.inkling_attn_fused(qi, ki, vi, rsi, pwi, si, dsi, dei, False, n_test, REL)
                inf_rms = F._cmp(o_gl, o_v3)[0]
            assert inf_rms < 1e-2, f"inference_mode mismatch on {label}: {inf_rms}"
            shape_res["inf_rms"] = round(inf_rms, 6)
            fp32_out[label] = shape_res
            del t, q, k, v, rs, pw, sinks, ds, de, dout, xs
        _emit("fp32", fp32_out)
        report["fp32"] = fp32_out

        # 2. Per-op dkv H100 benchmark (GL_REPS=25) at exact 130M / 300M / 520M microbatch shapes
        A.GL_REPS = 25
        ops_out = {}
        for label, H, KV, n_ops, doc_mode in (
            ("130M_N65536", 8, 2, 65536, "mixed"),
            ("300M_N65536", 12, 4, 65536, "mixed"),
            ("520M_N32768", 16, 4, 32768, "mixed"),
            ("130M_long_N65536", 8, 2, 65536, "one"),
            ("300M_long_N65536", 12, 4, 65536, "one"),
            ("520M_long_N32768", 16, 4, 32768, "one"),
        ):
            F._GL_REPORT.clear()
            _set_mode("dkv64")
            t = _inputs(n_ops, H, KV, 64, doc_mode, device, seed=0)
            q, k, v, rs, pw, sinks, ds, de = t
            r = rs.contiguous()
            P = pw.float().contiguous()
            fa = (q, k, v, r, P, sinks.float().contiguous(), ds, de, True, WIN, REL)
            out_v3, lse_v3 = F._band_fwd_v3(*fa)
            g = torch.Generator(device=device).manual_seed(2)
            do = torch.randn(q.shape, generator=g, device=device).to(q.dtype)
            delta = (do.float() * out_v3.float()).sum(-1).contiguous()
            ba = (do, q, k, v, r, P, lse_v3, delta, ds, de, True, WIN, REL)
            F._gl_check("dkv", ba)
            parsed = _parse_gl_msg(F._GL_REPORT[-1])
            ops_out[label] = parsed
            _emit(f"dkv_{label}", parsed)
            del t, q, k, v, rs, pw, sinks, ds, de, r, P, fa, out_v3, lse_v3, do, delta, ba
        report["dkv_ops"] = ops_out

        # 3. End-to-end InklingAttnFused fwd+bwd (v3 vs G1 vs G1+dkv64) across 130M, 300M, 520M
        A.GL_REPS = 8
        e2e_out = {}
        for label, H, KV, n_e2e in (
            ("130M_N65536", 8, 2, 65536),
            ("300M_N65536", 12, 4, 65536),
            ("520M_N32768", 16, 4, 32768),
        ):
            t = _inputs(n_e2e, H, KV, 64, "mixed", device, seed=0)
            g = torch.Generator(device=device).manual_seed(1)
            dout = torch.randn(t[0].shape, generator=g, device=device).to(torch.bfloat16)
            for is_sl, win, mtag in ((True, WIN, "sl"), (False, n_e2e, "full")):
                res, grads = {}, {}
                picked_map = {}
                for mname in ("v3", "g1", "dkv64"):
                    _set_mode(mname)
                    out, xs = _run_apply(t, is_sl, win)
                    out.backward(dout)
                    grads[mname] = [out.detach()] + [x.grad.detach() for x in xs]
                    picked_map[mname] = sorted({fn.__name__ for fn in F._GL_STATE.values()})
                    torch.cuda.synchronize()
                    best_fw = best_bw = 1e9
                    reps = 8
                    for _ in range(2):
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
                    res[mname] = [round(best_fw, 3), round(best_bw, 3), round(best_fw + best_bw, 3)]
                rms_vs_g1 = max(F._cmp(a, b)[0] for a, b in zip(grads["dkv64"], grads["g1"]))
                rms_vs_v3 = max(F._cmp(a, b)[0] for a, b in zip(grads["dkv64"], grads["v3"]))
                bw_sp = round(res["g1"][1] / max(1e-6, res["dkv64"][1]), 3)
                tot_sp = round(res["g1"][2] / max(1e-6, res["dkv64"][2]), 3)
                kname = f"{label}_{mtag}"
                e2e_out[kname] = {
                    "g1": res["g1"],
                    "dkv64": res["dkv64"],
                    "v3": res["v3"],
                    "bw_sp_vs_g1": bw_sp,
                    "tot_sp_vs_g1": tot_sp,
                    "picked": picked_map["dkv64"],
                    "rms_g1": round(rms_vs_g1, 6),
                    "rms_v3": round(rms_vs_v3, 6),
                }
                del grads
            del t, dout
        _emit("e2e", {"elapsed_s": round(time.perf_counter() - t0, 2), **e2e_out})
        report["e2e"] = e2e_out
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a1_verify.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        A.GL_REPS = orig_reps
        A.FAR_BACKEND = orig_far
        A.GL_DKV64 = orig_dkv64
        A.A1_DKV = orig_a1_dkv
        A.GL_STRESS = orig_stress
        _set_mode("dkv64" if (orig_dkv64 and orig_a1_dkv) else "g1")
        F._GL_REPORT.clear()
        F._BOUNDS_CACHE.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
