# sr-71 A4 Part A: per-GPU ladder-shape bench of G2 (post-sublayer sconv + scale + residual), run after the 130M loop.
# Each rank builds one rule-12 ladder shape and times model.hidden fwd+bwd on its own real batch rows under
# (g2, g8) = (0,0) stock / (2,0) phase 1 / (3,0) phase 2 / (4,0) phase 3 / (5,0) phase 4 / (6,0) phase 5, ABC-CBA order.
# Before timing, a grad check per shape: (0,0) twice (nondeterminism floor), then every other mode.
# No NCCL: results are gathered to rank 0 over a gloo group and printed as KP notes.
import argparse
import datetime
import os
import statistics
import time
import traceback

import torch
import torch.distributed as dist

# (name, layers, hidden, inter, heads, kv_heads, head_dim, rows per micro-step, act_ckpt), ANNOUNCEMENTS rule 12.
# Ranks 0-3: the four shapes without checkpointing (G2 lives in Block.forward; inkling_ckpt's split `_post` bypasses
# it, so the 1.2B gain needs the A10 `_post` wiring); ranks 4-6 repeat 130M/300M/520M; rank 7 = 1.2B as the ladder
# runs it (split ckpt). Override with SR71_LADDER="name:L:D:I:H:KV:hd:rows:ckpt,...".
LADDER = (
    ("130M", 12, 512, 576, 8, 2, 64, 65536, 0),
    ("300M", 12, 768, 2688, 12, 4, 64, 65536, 0),
    ("520M", 24, 1024, 3328, 16, 4, 64, 32768, 0),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 32768, 0),
    ("130M", 12, 512, 576, 8, 2, 64, 65536, 0),
    ("300M", 12, 768, 2688, 12, 4, 64, 65536, 0),
    ("520M", 24, 1024, 3328, 16, 4, 64, 32768, 0),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 32768, 1),
)
MODES = ((0, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0))
ORDER = (0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0)
BUDGET_S = float(os.environ.get("SR71_BENCH_S", "1200"))
ITERS = 2          # timed fwd+bwd per slot


def _ladder():
    env = os.environ.get("SR71_LADDER", "").strip()
    if not env:
        return LADDER
    out = []
    for item in env.split(","):
        f = item.split(":")
        out.append((f[0], *(int(x) for x in f[1:9])))
    return tuple(out)


def _bench_one(M, args, ctok, build_model_config, surf_rows, ids_all, eos_id, device, shape, set_mode):
    name, L, D, I, H, KV, hd, rows0, ckpt = shape
    t0 = time.perf_counter()
    ns = argparse.Namespace(**vars(args))
    ns.layers, ns.hidden, ns.inter, ns.heads, ns.kv_heads, ns.head_dim, ns.act_ckpt = L, D, I, H, KV, hd, int(ckpt)
    cfg = build_model_config(ns, ctok)
    tag = f"{name} L{L} D{D} I{I} H{H}/{KV} hd{hd} ckpt={int(ckpt)}"
    T = int(args.seq_len)
    res = {"tag": tag}
    model = None
    try:
        import inkling_static_sconv as SS
        if hasattr(SS, "select_bwd_impl"):
            ch, _ = SS.select_bwd_impl(device, sorted({D, KV * hd}), N=rows0, iters=10)
            SS.BWD_IMPL.update(ch)
            res["sconv"] = ch
            ch2, ln2 = SS.select_res_bwd_impl(device, [D], N=rows0, iters=10)
            SS.RES_BWD_IMPL.update(ch2)
            res["res_bwd"] = ln2[-1] if ln2 else None
            ch3, ln3 = SS.select_res3_bwd_impl(device, [D], N=rows0, iters=10)
            SS.RES3_BWD_IMPL.update(ch3)
            res["res3_bwd"] = ln3[-1] if ln3 else None
            _ok4, ln4 = SS.check_res4_bwd(device, [D], N=rows0)
            res["res4_bwd"] = ln4[-1] if ln4 else None
            _ok5, ln5 = SS.check_scale3(device, [D], N=rows0)
            res["scale3"] = ln5[-1] if ln5 else None
    except Exception as e:
        res["sconv"] = f"err {type(e).__name__}"
    model = M.Inkling2Mini(cfg).to(device)
    model.init_weights(1234)
    model.surface_rows = surf_rows
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    res["params_m"] = round(sum(p.numel() for p in params) / 1e6, 1)

    rows = None
    for r in (rows0, rows0 // 2, rows0 // 4):
        nseq = max(1, min(r // T, ids_all.shape[0]))
        ids_2d = ids_all[:nseq]
        cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
        ids_1d = ids_2d.reshape(-1)
        try:
            set_mode(*MODES[0])
            h = model.hidden(ids_1d, cu, mx)
            cot = torch.randn(h.shape, generator=torch.Generator(device=device).manual_seed(7), device=device,
                              dtype=torch.float32)
            (h.float() * cot).sum().backward()
            del h
            torch.cuda.synchronize(device)
            rows = ids_1d.numel()
            break
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            h = cot = None
            torch.cuda.empty_cache()
    if rows is None:
        res["err"] = "OOM at every row count"
        return res
    res["rows"] = rows

    def fwd_bwd(grad=False):
        h = model.hidden(ids_1d, cu, mx)
        loss = (h.float() * cot).sum()
        if grad:
            return torch.autograd.grad(loss, params, allow_unused=True)
        loss.backward()
        return None

    # bitwise grad check: (0,0) ref, (0,0) again (noise floor), then every other mode
    try:
        chk = []
        ref = None
        rng = torch.cuda.get_rng_state(device)
        for mi in (0, *range(len(MODES))):
            set_mode(*MODES[mi])
            torch.cuda.set_rng_state(rng, device)
            gs = fwd_bwd(grad=True)
            if ref is None:
                ref = [None if g is None else g.detach().clone() for g in gs]
                continue
            nbad, worst, wn = 0, 0.0, ""
            for n, a, b in zip(names, ref, gs):
                if a is None and b is None:
                    continue
                if a is None or b is None or not torch.equal(a, b):
                    nbad += 1
                    d = float("inf") if (a is None or b is None) else (
                        (a.float() - b.float()).abs().max() / a.float().abs().max().clamp_min(1e-30)).item()
                    if d > worst:
                        worst, wn = d, n
            chk.append(f"{MODES[mi]}:{nbad}" + (f"(max rel {worst:.1e} {wn})" if nbad else ""))
            del gs
        del ref
        res["check"] = " ".join(chk)
    except Exception as e:
        res["check"] = f"err {type(e).__name__}: {str(e)[:120]}"
    torch.cuda.empty_cache()

    # warm every mode, then ABC-CBA rounds until the budget
    try:
        for mi in range(len(MODES)):
            set_mode(*MODES[mi])
            fwd_bwd()
        torch.cuda.synchronize(device)
        times = {m: [] for m in range(len(MODES))}
        t_start = time.perf_counter()
        rounds = 0
        while rounds < 12 and (time.perf_counter() - t_start) < BUDGET_S * 0.6:
            for mi in ORDER:
                set_mode(*MODES[mi])
                for _ in range(ITERS):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    fwd_bwd()
                    e1.record()
                    e1.synchronize()
                    times[mi].append(e0.elapsed_time(e1))
            rounds += 1
        med = {m: statistics.median(v) for m, v in times.items() if v}
        res["rounds"] = rounds
        res["ms"] = {f"{MODES[m][0]}{MODES[m][1]}": round(v, 2) for m, v in med.items()}
        if len(med) == 6:
            res["g2"] = round(med[1] - med[0], 2)
            res["p2"] = round(med[2] - med[1], 2)
            res["p3"] = round(med[3] - med[2], 2)
            res["p4"] = round(med[4] - med[3], 2)
            res["p5"] = round(med[5] - med[4], 2)
        res["peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 1)
    except torch.cuda.OutOfMemoryError:
        res["err"] = "OOM while timing"
    except Exception as e:
        res["err"] = f"{type(e).__name__}: {str(e)[:160]}"
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    return res


def _short(line):
    """Keep a selector/check line short in the ~13 KB judge log tail: the pick before ' |', or the verdict words."""
    if not line:
        return line
    line = str(line).split(" |")[0]
    if " differ" in line:
        t = line.split()
        fwd = " ".join(t[t.index("fwd"):t.index("fwd") + 2]) if "fwd" in t else ""
        return f"{t[0]} {fwd} {' '.join(t[-2:])}"
    return line


def run(M, args, ctok, build_model_config, surf_rows, ids_all, eos_id, device, rank, world, set_mode, note):
    """Every rank calls this (it creates a gloo group, then gathers). Never raises."""
    res = {"rank": rank}
    try:
        # the judge's TMPDIR is noexec: any g++ build Inductor needs for a new shape must go to /tmp (sr-24 on #dbc99fe)
        import tempfile
        td = f"/tmp/sr71_ladder_{os.getuid()}_r{rank}"
        os.makedirs(td, exist_ok=True)
        os.environ["TMPDIR"] = td
        tempfile.tempdir = td
        try:
            torch._inductor.config.cpp_cache_precompile_headers = False
        except Exception:
            pass
        torch._dynamo.reset()
        torch._dynamo.config.automatic_dynamic_shapes = False
        for k in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
            if hasattr(torch._dynamo.config, k):
                setattr(torch._dynamo.config, k, 256)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        lad = _ladder()
        res.update(_bench_one(M, args, ctok, build_model_config, surf_rows, ids_all, eos_id, device,
                              lad[rank % len(lad)], set_mode))
    except Exception as e:
        fr = traceback.extract_tb(e.__traceback__)[-1]
        res["err"] = f"{type(e).__name__}: {str(e)[:200]} @ {os.path.basename(fr.filename)}:{fr.lineno}"
    try:
        set_mode(0, 0)
        torch.cuda.empty_cache()
    except Exception:
        pass
    outs = [res]
    if world > 1 and dist.is_initialized():
        try:
            g = dist.new_group(backend="gloo", timeout=datetime.timedelta(minutes=90))
            outs = [None] * world if rank == 0 else None
            dist.gather_object(res, outs, dst=0, group=g)
        except Exception as e:
            outs = [res, {"err": f"gather {type(e).__name__}: {str(e)[:120]}"}]
    if rank == 0:
        note(f"[ladder] hidden fwd+bwd ms (median of ABC-CBA x{ITERS}) per (g2,g8); g2 = (2,0)-(0,0) phase 1, p2 = (3,0)-(2,0), p3 = (4,0)-(3,0), p4 = (5,0)-(4,0), p5 = (6,0)-(5,0); "
             f"check = grads vs a first (0,0) pass: differing params (max |d|/max|g|); the (0,0) repeat is the noise floor")
        for r in sorted((o for o in outs if o), key=lambda o: o.get("rank", 99)):
            note(f"[ladder] r{r.get('rank')} {r.get('tag', '?')} rows={r.get('rows')} params={r.get('params_m')}M "
                 f"ms={r.get('ms')} g2={r.get('g2')} p2={r.get('p2')} p3={r.get('p3')} p4={r.get('p4')} p5={r.get('p5')} check[{r.get('check')}] "
                 f"peak={r.get('peak_gb')}GiB rounds={r.get('rounds')} wall={r.get('wall_s')}s {_short(r.get('res3_bwd'))} {_short(r.get('res4_bwd'))} {_short(r.get('scale3'))}"
                 + (f" ERR {r['err']}" if r.get("err") else ""))
