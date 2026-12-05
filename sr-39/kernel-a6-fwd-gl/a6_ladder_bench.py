"""8-GPU parallel 4-shape Rule-12 ladder benchmark for Area A6 (`stock` vs `sr39_partA` vs `sr39+sr41`).

Runs after `save_submission_checkpoint` so `model.pt` and `config.json` are already written on disk.
Assigns 2 independent H100 GPUs per ladder shape (`r0,r4=130M`, `r1,r5=300M`, `r2,r6=520M`, `r3,r7=1.2B split`),
gathers via a dedicated Gloo process group (zero NCCL collective risk), and emits `[a6_ladder]` JSON summaries.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import statistics
import time
import traceback

import torch
import torch.distributed as dist

# (name, L, D, I, H, KV, hd, qk_clip, rows_per_micro, act_ckpt, n_micro_per_step)
LADDER_8 = (
    ("130M", 12, 512, 576, 8, 2, 64, 16.0, 65536, 0, 1),
    ("300M", 12, 768, 2688, 12, 4, 64, 16.0, 65536, 0, 1),
    ("520M", 24, 1024, 3328, 16, 4, 64, 16.0, 32768, 0, 4),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 16.0, 32768, 1, 4),
    ("130M", 12, 512, 576, 8, 2, 64, 16.0, 65536, 0, 1),
    ("300M", 12, 768, 2688, 12, 4, 64, 16.0, 65536, 0, 1),
    ("520M", 24, 1024, 3328, 16, 4, 64, 16.0, 32768, 0, 4),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 16.0, 32768, 1, 4),
)

MODE_NAMES = {0: "stock", 1: "sr39_partA", 2: "sr39_sr41_a6ac", 3: "sr39_sr40_sr41_a6abc"}
SLOT_ORDER = (0, 1, 2, 3, 3, 2, 1, 0)
SETTLE_ITERS = 1
TIMED_ITERS = 3


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float(((af - bf).square().mean().sqrt() / bf.square().mean().sqrt().clamp(min=1e-8)).item())


def _bench_rank_shape(
    M,
    LEX,
    inkling_static_sconv,
    args,
    ctok,
    build_model_config,
    surf_rows: torch.Tensor,
    ids_bl: torch.Tensor,
    eos_id: int,
    device: torch.device,
    rank: int,
    shape_spec: tuple,
) -> dict:
    name, L, D, I, H, KV, hd, qk_clip, rows0, ckpt, n_mic_step = shape_spec
    t0 = time.perf_counter()
    res: dict = {
        "rank": rank,
        "shape": name,
        "spec": f"L{L}_D{D}_I{I}_H{H}x{KV}_hd{hd}_N{rows0}_ckpt{ckpt}",
        "n_micro_per_step": n_mic_step,
    }
    model = None
    try:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        M.compile_blocks(all_a6_modes=True)

        if inkling_static_sconv is not None and hasattr(inkling_static_sconv, "select_bwd_impl"):
            ch, _ = inkling_static_sconv.select_bwd_impl(device, sorted({D, KV * hd}), N=rows0, iters=10)
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(ch)
        if getattr(M, "sr40_mlp_bwd_gl", None) is not None:
            ch40, ln40 = M.sr40_mlp_bwd_gl.select_bwd_impl(device, [(rows0, D, I)], packed_modes=(True,), iters=10)
            M.sr40_mlp_bwd_gl.BWD_IMPL.clear()
            M.sr40_mlp_bwd_gl.BWD_IMPL.update(ch40)
            res["bwd_picks"] = ln40

        ns = argparse.Namespace(**vars(args))
        ns.layers = L
        ns.hidden = D
        ns.inter = I
        ns.heads = H
        ns.kv_heads = KV
        ns.head_dim = hd
        ns.qk_l2_clip = qk_clip
        ns.act_ckpt = int(ckpt)
        cfg = build_model_config(ns, ctok)

        model = M.Inkling2Mini(cfg).to(device)
        model.init_weights(1234)
        model.surface_rows = surf_rows
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows)
        model.head_surface_rows = surf_rows
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows)
        model.train()

        T = int(args.seq_len)
        nseq = max(1, rows0 // T)
        if ids_bl.shape[0] >= nseq:
            ids_2d = ids_bl[:nseq].contiguous()
        else:
            reps = (nseq + ids_bl.shape[0] - 1) // ids_bl.shape[0]
            ids_2d = ids_bl.repeat(reps, 1)[:nseq].contiguous()
        cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
        ids_1d = ids_2d.reshape(-1)
        cot = torch.randn(
            (ids_1d.numel(), D),
            generator=torch.Generator(device=device).manual_seed(77),
            device=device,
            dtype=torch.float32,
        )
        req_params = [p for p in model.parameters() if p.requires_grad]

        def _one_fwd_bwd(mode_i: int):
            M.set_a6_mode(mode_i)
            model.zero_grad(set_to_none=True)
            h_out = model.hidden(ids_1d, cu, mx)
            (h_out.float() * cot).sum().backward()
            return h_out.detach()

        # Compile warmup + single-microbatch grad parity vs stock (`mode 0`)
        h_ref0 = _one_fwd_bwd(0)
        torch.cuda.synchronize(device)
        g_ref0 = [p.grad.detach().float().cpu() for p in req_params if p.grad is not None]

        h_ref1 = _one_fwd_bwd(0)
        torch.cuda.synchronize(device)
        rerun_rms = max(
            [_rel_rms(h_ref1.cpu(), h_ref0.cpu())]
            + [_rel_rms(p.grad.detach().float().cpu(), gr) for p, gr in zip([q for q in req_params if q.grad is not None], g_ref0)]
        )
        del h_ref1

        grad_parity: dict = {"stock_rerun_max_rms": round(rerun_rms, 6)}
        mode_mem_gb: dict = {}
        for m_i in (0, 1, 2, 3):
            model.zero_grad(set_to_none=True)
            model.mark_weights_dirty()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            h_m = _one_fwd_bwd(m_i)
            torch.cuda.synchronize(device)
            mode_mem_gb[MODE_NAMES[m_i]] = round(torch.cuda.max_memory_allocated(device) / (2 ** 30), 2)
            if m_i > 0:
                g_cur = [p.grad.detach().float().cpu() for p in req_params if p.grad is not None]
                m_rms = max(
                    [_rel_rms(h_m.cpu(), h_ref0.cpu())]
                    + [_rel_rms(gc_t, gr_t) for gc_t, gr_t in zip(g_cur, g_ref0)]
                )
                grad_parity[f"{MODE_NAMES[m_i]}_max_rms"] = round(m_rms, 6)
                del g_cur
            del h_m
        del h_ref0, g_ref0
        res["grad_parity"] = grad_parity
        res["peak_mem_gb"] = mode_mem_gb

        # Drift-cancelled ABCD-DCBA full-step timing (`0, 1, 2, 3, 3, 2, 1, 0`) including
        # once-per-step `refresh_model_mlp_cache` and `n_mic_step`-microbatch FP32 wgrad accumulation.
        timed_reps = 2 if n_mic_step >= 4 else 4
        samples_ms: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
        for m_i in SLOT_ORDER:
            M.set_a6_mode(m_i)
            for _ in range(SETTLE_ITERS):
                model.zero_grad(set_to_none=True)
                model.mark_weights_dirty()
                for _ in range(n_mic_step):
                    h_w = model.hidden(ids_1d, cu, mx)
                    (h_w.float() * cot).sum().backward()
                    del h_w
            torch.cuda.synchronize(device)
            for _ in range(timed_reps):
                model.zero_grad(set_to_none=True)
                model.mark_weights_dirty()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(n_mic_step):
                    h_t = model.hidden(ids_1d, cu, mx)
                    (h_t.float() * cot).sum().backward()
                    del h_t
                e1.record()
                e1.synchronize()
                samples_ms[m_i].append(float(e0.elapsed_time(e1)) / float(n_mic_step))

        med_micro = {MODE_NAMES[k]: round(statistics.median(v), 3) for k, v in samples_ms.items()}
        est_step = {MODE_NAMES[k]: round(statistics.median(v) * n_mic_step, 2) for k, v in samples_ms.items()}
        res["micro_med_ms"] = med_micro
        res["est_hidden_step_ms"] = est_step
        res["sr39_delta_step_ms"] = round(est_step["sr39_partA"] - est_step["stock"], 2)
        res["a6ac_delta_step_ms"] = round(est_step["sr39_sr41_a6ac"] - est_step["stock"], 2)
        res["a6abc_delta_step_ms"] = round(est_step["sr39_sr40_sr41_a6abc"] - est_step["stock"], 2)
        res["sr39_hidden_speedup"] = round(est_step["stock"] / max(1e-6, est_step["sr39_partA"]), 4)
        res["a6ac_hidden_speedup"] = round(est_step["stock"] / max(1e-6, est_step["sr39_sr41_a6ac"]), 4)
        res["a6abc_hidden_speedup"] = round(est_step["stock"] / max(1e-6, est_step["sr39_sr40_sr41_a6abc"]), 4)
        if getattr(M, "sr39_mlp_fwd_gl", None) is not None:
            res["fwd_picks"] = [x for x in M.sr39_mlp_fwd_gl._FWD_REPORT if f"D={D},I={I}," in x]
        res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    except BaseException as exc:  # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        res["tb"] = traceback.format_exc()[-500:]
    finally:
        M.set_a6_mode(3)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return res


def run_ladder_bench(
    M,
    LEX,
    inkling_static_sconv,
    args,
    ctok,
    build_model_config,
    surf_rows: torch.Tensor,
    ids_bl: torch.Tensor,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    out_dir: str,
) -> list[str]:
    if device.type != "cuda":
        return []
    gloo_grp = dist.new_group(backend="gloo", timeout=datetime.timedelta(minutes=20)) if world > 1 else None
    spec = LADDER_8[rank % len(LADDER_8)]
    if getattr(M, "sr39_mlp_fwd_gl", None) is not None:
        M.sr39_mlp_fwd_gl._FWD_REPORT.clear()
    local_res = _bench_rank_shape(
        M, LEX, inkling_static_sconv, args, ctok, build_model_config, surf_rows, ids_bl, eos_id, device, rank, spec
    )
    gathered = [None] * world if rank == 0 else None
    if world > 1:
        dist.gather_object(local_res, gathered, dst=0, group=gloo_grp)
        dist.destroy_process_group(gloo_grp)
    else:
        gathered = [local_res]

    lines: list[str] = []
    if rank == 0 and gathered is not None:
        by_shape: dict[str, list[dict]] = {}
        for item in gathered:
            if isinstance(item, dict):
                by_shape.setdefault(str(item.get("shape", "unk")), []).append(item)
        agg: dict[str, dict] = {}
        for s_name in ("130M", "300M", "520M", "1.2B"):
            items = by_shape.get(s_name, [])
            ok_items = [x for x in items if "micro_med_ms" in x]
            errs = [x.get("error") for x in items if "error" in x]
            if ok_items:
                n_mic_s = int(ok_items[0]["n_micro_per_step"])
                m_stock = statistics.mean(x["micro_med_ms"]["stock"] for x in ok_items) * n_mic_s
                m_sr39 = statistics.mean(x["micro_med_ms"]["sr39_partA"] for x in ok_items) * n_mic_s
                m_a6ac = statistics.mean(x["micro_med_ms"]["sr39_sr41_a6ac"] for x in ok_items) * n_mic_s
                m_a6abc = statistics.mean(x["micro_med_ms"]["sr39_sr40_sr41_a6abc"] for x in ok_items) * n_mic_s
                agg[s_name] = {
                    "replicas": len(ok_items),
                    "stock_hidden_ms": round(m_stock, 2),
                    "sr39_hidden_ms": round(m_sr39, 2),
                    "a6ac_hidden_ms": round(m_a6ac, 2),
                    "a6abc_hidden_ms": round(m_a6abc, 2),
                    "sr39_delta_ms": round(m_sr39 - m_stock, 2),
                    "a6ac_delta_ms": round(m_a6ac - m_stock, 2),
                    "a6abc_delta_ms": round(m_a6abc - m_stock, 2),
                    "sr39_hidden_speedup": round(m_stock / max(1e-6, m_sr39), 4),
                    "a6ac_hidden_speedup": round(m_stock / max(1e-6, m_a6ac), 4),
                    "a6abc_hidden_speedup": round(m_stock / max(1e-6, m_a6abc), 4),
                    "peak_mem_gb": ok_items[0].get("peak_mem_gb"),
                    "grad_parity": ok_items[0].get("grad_parity"),
                    "fwd_picks": ok_items[0].get("fwd_picks", []),
                    "bwd_picks": ok_items[0].get("bwd_picks", []),
                }
            else:
                agg[s_name] = {"errors": errs}
            ln = f"[a6_ladder] {s_name} " + json.dumps(agg[s_name])
            print(ln, flush=True)
            lines.append(ln)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a6_ladder_bench.json"), "w", encoding="utf-8") as f:
            json.dump({"aggregated": agg, "per_rank": gathered}, f, indent=2)
    return lines
