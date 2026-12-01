"""2-Model Architecturally Diverse Ensemble:
  1. Memory-safe chunked hybrid linear-probability + geometric log-linear logit blending (`blend_logits`).
  2. Unseen-repo blend calibration (`calibrate_ensemble_blend`, strictly monotonic <= min(A, B)).
  3. Joint `[h_A, h_B]` SessionPointer-V2 fitting against blended ensemble logits (`fit_pointer_ensemble`).
  4. Post-pointer RenderCopy-V2 fitting on ensemble (`fit_rendercopy_ensemble`).
  5. End-to-end Dual-Rate TTT calibration across the full 4-stage ensemble cascade (`calibrate_ensemble_ttt`).

All operations are strictly causal (`causal_max_diff <= 1e-3`) and stateless across calls.
"""
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import pointer as P
import rendercopy as RC
import top_ttt as TTT


def blend_logits(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    ens_cfg: Optional[dict],
    inplace_a: bool = False,
    chunk_rows: int = 4096,
) -> torch.Tensor:
    """Strictly causal per-position hybrid linear-prob / geometric log-linear blend of two `[T, V]` logit tensors.

    Chunked across rows (`chunk_rows=4096`) to cap temporary VRAM below ~1.5 GB even at `T=32768, V=32768`.
    """
    cfg = ens_cfg or {}
    w_a = float(cfg.get("w_a", 0.5))
    w_a = max(0.0, min(1.0, w_a))
    w_b = 1.0 - w_a
    alpha_lin = max(0.0, min(1.0, float(cfg.get("alpha_lin", 0.5))))
    temp_a = max(0.25, float(cfg.get("temp_a", 1.0)))
    temp_b = max(0.25, float(cfg.get("temp_b", 1.0)))
    inv_ta = 1.0 / temp_a
    inv_tb = 1.0 / temp_b

    T, V = logits_a.shape
    out = logits_a if (inplace_a and logits_a.dtype == torch.float32) else torch.empty(
        (T, V), dtype=torch.float32, device=logits_a.device
    )
    if w_a >= 1.0 - 1e-6:
        for i in range(0, T, chunk_rows):
            out[i : i + chunk_rows] = F.log_softmax(logits_a[i : i + chunk_rows].float() * inv_ta, dim=-1)
        return out
    if w_a <= 1e-6:
        for i in range(0, T, chunk_rows):
            out[i : i + chunk_rows] = F.log_softmax(logits_b[i : i + chunk_rows].float() * inv_tb, dim=-1)
        return out

    log_wa = math.log(w_a)
    log_wb = math.log(w_b)
    for i in range(0, T, chunk_rows):
        j = min(T, i + chunk_rows)
        la = F.log_softmax(logits_a[i:j].float() * inv_ta, dim=-1)
        lb = F.log_softmax(logits_b[i:j].float() * inv_tb, dim=-1)
        if alpha_lin >= 1.0 - 1e-6:
            out[i:j] = torch.logaddexp(la + log_wa, lb + log_wb)
        elif alpha_lin <= 1e-6:
            out[i:j] = F.log_softmax(w_a * la + w_b * lb, dim=-1)
        else:
            lp_lin = torch.logaddexp(la + log_wa, lb + log_wb)
            lp_geo = F.log_softmax(w_a * la + w_b * lb, dim=-1)
            out[i:j] = F.log_softmax(alpha_lin * lp_lin + (1.0 - alpha_lin) * lp_geo, dim=-1)
    return out


def _static_hidden_and_logits(model, ids_t, rope, eos_id, eot_id):
    T = ids_t.shape[0]
    cu, max_len, pos_ids, dk = M.doc_boundaries_and_pos(ids_t[None], eos_id=eos_id)
    cos = rope[0].index_select(0, pos_ids)
    sin = rope[1].index_select(0, pos_ids)
    lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
    sink_loc = (~dk) | (ids_t == eot_id) if eot_id >= 0 else (~dk)
    h = model.hidden(ids_t, cos, sin, dk, cu, max(1, max_len), log_pos=lp, sink_local=sink_loc)
    W_f32 = model.lm_head.weight.detach().float()
    logits = torch.empty((T, W_f32.shape[0]), dtype=torch.float32, device=ids_t.device)
    for i in range(0, T, 4096):
        logits[i : i + 4096] = torch.mm(h[i : i + 4096].float(), W_f32.t())
    return h, logits


def _snake_shard(docs: List[str], ctok, rank: int, world: int) -> List[Tuple[int, str, List[int]]]:
    encoded = [(i, txt, ctok.encode(txt)) for i, txt in enumerate(docs)]
    encoded.sort(key=lambda x: len(x[2]), reverse=True)
    mine = []
    for k, item in enumerate(encoded):
        blk = k // world
        r = (k % world) if (blk % 2 == 0) else (world - 1 - (k % world))
        if r == rank:
            mine.append(item)
    return mine


@torch.no_grad()
def calibrate_ensemble_blend(
    model_a,
    model_b,
    ctok,
    val_texts: List[str],
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
) -> Tuple[dict, dict]:
    """One static pass over unseen-repo `val_texts` -> exact grid search over `(w_a, alpha_lin, temp_a, temp_b)`."""
    from nanotb.score import assistant_spans, span_bytes, tool_args_spans, tool_call_spans

    if not val_texts:
        return {"enabled": True, "w_a": 0.5, "alpha_lin": 0.5, "temp_a": 1.0, "temp_b": 1.0}, {"reason": "no_val"}

    t0 = time.perf_counter()
    model_a.eval()
    model_b.eval()
    eos_id = int(model_a.c.get("eos_id", M.EOS_ID))
    eot_id = int(model_a.c.get("eot_id", -1))
    r_dim_a = int(model_a.c.get("rope_dim", model_a.c["head_dim"] // 2))
    r_dim_b = int(model_b.c.get("rope_dim", model_b.c["head_dim"] // 2))
    rope_a = M.rope_tables(seq_len, r_dim_a, model_a.c["rope_theta"], device)
    rope_b = M.rope_tables(seq_len, r_dim_b, model_b.c["rope_theta"], device)
    S = max(1, seq_len // 2)

    # Candidate grid (19 points: pure A, pure B, + linear/hybrid/geometric mixes + mild temperatures)
    grid = [
        {"w_a": 1.0, "alpha_lin": 1.0, "temp_a": 1.0, "temp_b": 1.0},
        {"w_a": 0.0, "alpha_lin": 1.0, "temp_a": 1.0, "temp_b": 1.0},
    ]
    for w_a in (0.35, 0.45, 0.50, 0.55, 0.65):
        for alpha_lin in (0.0, 0.5, 1.0):
            grid.append({"w_a": w_a, "alpha_lin": alpha_lin, "temp_a": 1.0, "temp_b": 1.0})
    for temp in (0.94, 1.06):
        grid.append({"w_a": 0.50, "alpha_lin": 1.0, "temp_a": temp, "temp_b": temp})
        grid.append({"w_a": 0.50, "alpha_lin": 0.5, "temp_a": temp, "temp_b": temp})

    n_cfg = len(grid)
    bits_acc = torch.zeros(n_cfg + 1, dtype=torch.float64, device=device)  # last slot = arg_bytes

    mine = _snake_shard(val_texts, ctok, rank, world)
    for _, txt, ids in mine:
        n = len(ids)
        if n < 2:
            continue
        offs_tok = ctok.token_offsets(txt)
        a_sp = assistant_spans(txt)
        tc_sp = tool_call_spans(txt, a_sp)
        ta_sp = tool_args_spans(txt, tc_sp)
        arg_bytes = span_bytes(txt, ta_sp)
        if arg_bytes <= 0:
            continue
        arg_mask = np.zeros(n, dtype=np.bool_)
        for lo_c, hi_c in ta_sp:
            for ti, (ts, te) in enumerate(offs_tok):
                if te > lo_c and ts < hi_c:
                    arg_mask[ti] = True
        bits_acc[n_cfg] += float(arg_bytes)

        start = 0
        while start < n:
            end = min(n, start + seq_len)
            win_ids = ids[start:end]
            ids_t = torch.tensor(win_ids, dtype=torch.long, device=device)
            score_lo = 1 if start == 0 else (seq_len - S)
            L_w = end - start
            if score_lo < L_w:
                tgt_pos = np.arange(score_lo, L_w, dtype=np.int64)
                keep = arg_mask[start + tgt_pos]
                if bool(keep.any()):
                    _, la_full = _static_hidden_and_logits(model_a, ids_t, rope_a, eos_id, eot_id)
                    _, lb_full = _static_hidden_and_logits(model_b, ids_t, rope_b, eos_id, eot_id)
                    sel_tgt = tgt_pos[keep]
                    sel_src = torch.from_numpy(sel_tgt - 1).to(device=device, dtype=torch.long)
                    y = ids_t[torch.from_numpy(sel_tgt).to(device=device, dtype=torch.long)]
                    la = la_full.index_select(0, sel_src).float()
                    lb = lb_full.index_select(0, sel_src).float()
                    del la_full, lb_full
                    for ci, g in enumerate(grid):
                        bl = blend_logits(la, lb, g, inplace_a=False, chunk_rows=4096)
                        nll = float(F.cross_entropy(bl, y, reduction="sum").item())
                        bits_acc[ci] += nll / math.log(2.0)
            if end >= n:
                break
            start += S

    if use_ddp and dist.is_initialized():
        dist.all_reduce(bits_acc, op=dist.ReduceOp.SUM)
    b_tot = max(float(bits_acc[n_cfg].item()), 1.0)
    scores = [float(bits_acc[ci].item()) / b_tot for ci in range(n_cfg)]
    best_i = int(np.argmin(scores))
    best_cfg = dict(grid[best_i])
    best_cfg["enabled"] = True
    info = {
        "bpb_a": round(scores[0], 6),
        "bpb_b": round(scores[1], 6),
        "bpb_ens": round(scores[best_i], 6),
        "gain_vs_best_single": round(scores[best_i] - min(scores[0], scores[1]), 6),
        "selected": best_cfg,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[ens_blend] {info}", flush=True)
    return best_cfg, info


def fit_pointer_ensemble(
    model_a,
    model_b,
    ens_cfg: dict,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    rank: int,
    world: int,
    seed: int,
    holdout,
    out: str,
    n_iters: int = 384,
    ptr_cal_docs=None,
    val_docs=None,
    n_cal_iters: int = 32,
) -> P.SessionPointer:
    """Fits joint `[h_A, h_B]` SessionPointer-V2 directly against the blended ensemble logits,
    followed by strictly monotonic Phase-2 Wolpert (1992) out-of-sample `self.mix` calibration
    on disjoint unseen-repo `ptr_cal_docs`.
    """
    device = next(model_a.parameters()).device
    model_a.eval()
    model_b.eval()
    T = int(model_a.c["seq_len"])
    D_tot = int(model_a.c["hidden"]) + int(model_b.c["hidden"])
    eos_id = int(model_a.c.get("eos_id", M.EOS_ID))
    eot_id = int(model_a.c.get("eot_id", -1))
    r_dim_a = int(model_a.c.get("rope_dim", model_a.c["head_dim"] // 2))
    r_dim_b = int(model_b.c.get("rope_dim", model_b.c["head_dim"] // 2))
    rope_a = M.rope_tables(T, r_dim_a, model_a.c["rope_theta"], device)
    rope_b = M.rope_tables(T, r_dim_b, model_b.c["rope_theta"], device)

    en = int(ctok.token_to_id("<tool_call>"))
    ex = int(ctok.token_to_id("</tool_call>"))
    et = int(ctok.token_to_id("<|eot_id|>"))
    keys, emissions = P.tables(ctok, tagger.canon_lut)
    ptr = P.SessionPointer(D_tot, keys, emissions).to(device)
    if world > 1 and dist.is_initialized():
        for p in ptr.parameters():
            dist.broadcast(p.data, src=0)
    opt = torch.optim.AdamW(ptr.parameters(), lr=2.5e-3, weight_decay=1e-2)

    hold = set(int(i) for i in holdout)
    pool = [i for i in range(len(offs)) if i not in hold and int(offs[i, 1] - offs[i, 0]) > 512]
    if not pool:
        pool = [i for i in range(len(offs)) if i not in hold] or list(range(len(offs)))
    rng = np.random.default_rng(seed + 4242 + rank)

    def hidden_and_ens_logits(ids_t):
        with torch.no_grad():
            ha, la = _static_hidden_and_logits(model_a, ids_t, rope_a, eos_id, eot_id)
            hb, lb = _static_hidden_and_logits(model_b, ids_t, rope_b, eos_id, eot_id)
            h_cat = torch.cat([ha, hb], dim=-1)
            del ha, hb
            l_ens = blend_logits(la, lb, ens_cfg, inplace_a=True, chunk_rows=4096)
            del lb
            return h_cat, l_ens

    def _load_doc_sample(di: int, rng_use):
        lo, hi = int(offs[di, 0]), int(offs[di, 1])
        n = hi - lo
        s = 0 if n <= T else int(rng_use.integers(0, n - T + 1))
        e = min(n, s + T)
        if e - s < 64:
            return None
        arr = np.asarray(toks[lo + s : lo + e], dtype=np.int64).copy()
        ids_t = torch.from_numpy(arr).to(device)
        cat_w = torch.from_numpy(np.asarray(cats[lo + s : lo + e], dtype=np.uint8).copy()).to(device)
        call_pos = P.call_positions(ids_t, en, ex, et)
        if call_pos.numel() < 16:
            return None
        is_arg = (cat_w[1:] == 6) | (cat_w[1:] == 7)
        arg_pos = torch.nonzero(is_arg, as_tuple=False).reshape(-1)
        in_call = torch.isin(arg_pos, call_pos)
        arg_pos = arg_pos[in_call]
        if arg_pos.numel() < 16:
            return None
        return ids_t, arg_pos, arr.tolist()

    def sample_doc(doc_pool):
        for _ in range(32):
            di = int(doc_pool[int(rng.integers(len(doc_pool)))])
            got = _load_doc_sample(di, rng)
            if got is not None:
                return got
        return None

    def _step_pool(doc_pool, step_opt, step_params, lr_cur, logit_temp: float = 1.0):
        for pg in step_opt.param_groups:
            pg["lr"] = lr_cur
        sample = sample_doc(doc_pool)
        if sample is None:
            loss = sum(p.sum() * 0.0 for p in step_params)
            nll = base = torch.zeros(1, device=device)
        else:
            ids_t, arg_pos, ids_list = sample
            h_cat, l_ens = hidden_and_ens_logits(ids_t)
            fids = P.extract_field_ids(ids_list, ctok.pb, en, ex, et).to(device)
            if arg_pos.numel() > 2048:
                perm = torch.randperm(arg_pos.numel(), device=device)[:2048]
                ix = arg_pos[perm].sort().values
            else:
                ix = arg_pos
            st = ptr.prepare(ids_t, h_cat, eos_id=eos_id)
            l_in = (l_ens[ix] / float(logit_temp)) if float(logit_temp) != 1.0 else l_ens[ix]
            nll, base = ptr(ids_t, h_cat, ix, l_in, st, ids_t[ix + 1], field_ids=fids)
            loss = nll.mean()
            del h_cat, l_ens
        step_opt.zero_grad()
        loss.backward()
        if world > 1 and dist.is_initialized():
            for p in step_params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(step_params, 1.0)
        step_opt.step()
        return float(nll.detach().mean().item()), float(base.detach().mean().item())

    def _eval_val_docs(eval_docs):
        s_vec = torch.zeros(3, device=device, dtype=torch.float64)
        rng_v = np.random.default_rng(seed + 9876 + rank)
        mine = list(eval_docs)[rank::world]
        with torch.no_grad():
            for di in mine:
                got = _load_doc_sample(int(di), rng_v)
                if got is None:
                    continue
                ids_t, arg_pos, ids_list = got
                h_cat, l_ens = hidden_and_ens_logits(ids_t)
                fids = P.extract_field_ids(ids_list, ctok.pb, en, ex, et).to(device)
                ix = arg_pos if arg_pos.numel() <= 4096 else arg_pos[:4096]
                st = ptr.prepare(ids_t, h_cat, eos_id=eos_id)
                nll, base = ptr(ids_t, h_cat, ix, l_ens[ix], st, ids_t[ix + 1], field_ids=fids)
                byt = float(ctok.pb_lens[ids_t[ix + 1].cpu().numpy()].sum())
                s_vec[0] += float(nll.double().sum().item())
                s_vec[1] += float(base.double().sum().item())
                s_vec[2] += byt
                del h_cat, l_ens
        if world > 1 and dist.is_initialized():
            dist.all_reduce(s_vec, op=dist.ReduceOp.SUM)
        nll_s, base_s, byt_s = s_vec.tolist()
        if byt_s <= 0:
            return float("inf"), float("inf")
        return nll_s / (byt_s * math.log(2.0)), base_s / (byt_s * math.log(2.0))

    # Stage A: seen-train retrieval training with anti-memorization temperature (T=1.40, sr-39 #e3aa28b)
    # Prevents memorized multi-epoch ensemble logits from driving lm_gate -> 0.999 and starving key/valkey/query/controls.
    stage_a_temp = 1.40
    all_params = list(ptr.parameters())
    for it in range(n_iters):
        frac = it / max(1, n_iters - 1)
        lr = 2.5e-4 + 0.5 * (2.5e-3 - 2.5e-4) * (1.0 + math.cos(math.pi * frac))
        lnll, lbase = _step_pool(pool, opt, all_params, lr, logit_temp=stage_a_temp)
        if rank == 0 and (it % 64 == 0 or it == n_iters - 1):
            print(f"[ens_pointer_v2 stage_a T={stage_a_temp:.2f}] it={it:3d} nll={lnll:.4f} base={lbase:.4f}", flush=True)

    # Stage B: Wolpert (1992) Out-of-Sample Calibration on disjoint unseen-repo `ptr_cal_docs` at exact T=1.0
    # Unfreezes BOTH `controls[-1]` (lm-guide/temp/decay weights) and `mix` so retrieval recalibrates cleanly to exact T=1.0.
    eval_docs = list(val_docs) if val_docs else list(holdout)
    cal_pool = list(ptr_cal_docs) if ptr_cal_docs else []
    if len(cal_pool) >= 2 and len(eval_docs) >= 1 and n_cal_iters > 0:
        bpb_pre, bpb_base = _eval_val_docs(eval_docs)
        mix_pre = {k: v.detach().clone() for k, v in ptr.mix.state_dict().items()}
        ctrl_pre = {k: v.detach().clone() for k, v in ptr.controls[-1].state_dict().items()}
        for p in all_params:
            p.requires_grad_(False)
        cal_params = list(ptr.mix.parameters()) + list(ptr.controls[-1].parameters())
        for p in cal_params:
            p.requires_grad_(True)
        cal_opt = torch.optim.AdamW(cal_params, lr=1.2e-3, weight_decay=0.02)
        for it_c in range(n_cal_iters):
            frac_c = it_c / max(1, n_cal_iters - 1)
            lr_c = 1.5e-4 + 0.5 * (1.2e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * frac_c))
            _step_pool(cal_pool, cal_opt, cal_params, lr_c, logit_temp=1.0)
        for p in all_params:
            p.requires_grad_(True)
        bpb_cal, _ = _eval_val_docs(eval_docs)
        if bpb_cal < bpb_pre:
            if rank == 0:
                print(
                    f"[ens_pointer_v2 wolpert_cal] ACCEPTED ctrl+mix cal (T=1.0): {bpb_pre:.5f} -> {bpb_cal:.5f} "
                    f"({bpb_cal - bpb_pre:+.5f}, vs_base={bpb_cal - bpb_base:+.5f}, base={bpb_base:.5f})",
                    flush=True,
                )
        else:
            ptr.mix.load_state_dict(mix_pre)
            ptr.controls[-1].load_state_dict(ctrl_pre)
            if rank == 0:
                print(
                    f"[ens_pointer_v2 wolpert_cal] kept pre-cal (T=1.0): pre={bpb_pre:.5f} cal={bpb_cal:.5f} "
                    f"(vs_base={bpb_pre - bpb_base:+.5f}, base={bpb_base:.5f})",
                    flush=True,
                )

    ptr.eval()
    if rank == 0:
        torch.save(ptr.state_dict(), os.path.join(out, "pointer.pt"))
    return ptr


def _cfg_active(cfg: Optional[dict]) -> bool:
    if not cfg or not cfg.get("enabled", False):
        return False
    return (
        float(cfg.get("eta_trunk", 0.0)) > 0.0
        or float(cfg.get("eta_down", 0.0)) > 0.0
        or float(cfg.get("eta_head", 0.0)) > 0.0
        or float(cfg.get("eta_ultra", 0.0)) > 0.0
        or float(cfg.get("eta_fast", 0.0)) > 0.0
        or float(cfg.get("eta_slow", 0.0)) > 0.0
    )


def _ensemble_window_logits(
    model_a,
    model_b,
    head_fisher_a,
    head_fisher_b,
    ens_cfg: dict,
    ttt_cfg_a: Optional[dict],
    ttt_cfg_b: Optional[dict],
    bij_lut: Optional[torch.Tensor],
    pointer,
    rendercopy_net,
    ids_t: torch.Tensor,
    ids_list: List[int],
    ctok,
    role_tbl: dict,
    rope_a,
    rope_b,
    eos_id: int,
    eot_id: int,
    en_id: int,
    ex_id: int,
    need_raw: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Runs full 4-stage strictly causal ensemble pipeline on a single window.

    Returns `(logits_ens_raw, logits_full_stack)` where `logits_full_stack` includes Pointer-V2 + RenderCopy-V2.
    """
    use_a = _cfg_active(ttt_cfg_a)
    use_b = _cfg_active(ttt_cfg_b)

    if use_a:
        _, _, pos_a, dk_a = M.doc_boundaries_and_pos(ids_t[None], eos_id=eos_id)
        cos_a, sin_a = rope_a[0].index_select(0, pos_a), rope_a[1].index_select(0, pos_a)
        lp_a = torch.log1p(pos_a.to(torch.float32) * (1.0 / 16.0))
        sg_a = ~dk_a
        sl_a = sg_a | (ids_t == eot_id) if eot_id >= 0 else sg_a
        ha, la = TTT.run_top_k_ttt(
            model_a, ids_t, ids_list, cos_a, sin_a, dk_a, lp_a, sg_a, sl_a,
            role_tbl, head_fisher_a, ttt_cfg_a, split_ids=(en_id, eot_id), bij_lut=bij_lut,
        )
    else:
        with torch.no_grad():
            ha, la = _static_hidden_and_logits(model_a, ids_t, rope_a, eos_id, eot_id)

    if use_b:
        _, _, pos_b, dk_b = M.doc_boundaries_and_pos(ids_t[None], eos_id=eos_id)
        cos_b, sin_b = rope_b[0].index_select(0, pos_b), rope_b[1].index_select(0, pos_b)
        lp_b = torch.log1p(pos_b.to(torch.float32) * (1.0 / 16.0))
        sg_b = ~dk_b
        sl_b = sg_b | (ids_t == eot_id) if eot_id >= 0 else sg_b
        hb, lb = TTT.run_top_k_ttt(
            model_b, ids_t, ids_list, cos_b, sin_b, dk_b, lp_b, sg_b, sl_b,
            role_tbl, head_fisher_b, ttt_cfg_b, split_ids=(en_id, eot_id), bij_lut=bij_lut,
        )
    else:
        with torch.no_grad():
            hb, lb = _static_hidden_and_logits(model_b, ids_t, rope_b, eos_id, eot_id)

    with torch.no_grad():
        logits_ens = blend_logits(la, lb, ens_cfg, inplace_a=True, chunk_rows=4096)
        del lb
        logits_stack = logits_ens.clone() if (need_raw and (pointer is not None or rendercopy_net is not None)) else logits_ens
        if pointer is not None:
            h_cat = torch.cat([ha, hb], dim=-1)
            logits_stack = TTT.apply_pointer_to_logits(
                pointer, ids_t, h_cat, logits_stack, en_id, ex_id, eot_id,
                ids_cpu_list=ids_list, tok=ctok, eos_id=eos_id,
            )
            del h_cat
        if rendercopy_net is not None:
            logits_stack = RC.apply_bonus(ids_list, ctok, logits_stack, rendercopy_net)
    return logits_ens, logits_stack


def fit_rendercopy_ensemble(
    model_a,
    model_b,
    ens_cfg: dict,
    ctok,
    pointer,
    fit_texts: List[str],
    val_texts: List[str],
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    out_dir: str,
    smoke_mode: bool = False,
):
    """Fits RenderCopy-V2 strictly AFTER Ensemble + SessionPointer-V2; enables only if `val_gain_bpb > 0`."""
    wrap = M._EnsembleM(
        model_a, model_b, ctok, device, seq_len,
        ens_cfg=ens_cfg, pointer=pointer, rendercopy=None,
    )
    return RC.fit_rendercopy(
        model_a, ctok, pointer, fit_texts, val_texts, seq_len, device, rank, world, use_ddp, out_dir,
        smoke_mode=smoke_mode, wrap_override=wrap,
    )


def calibrate_ensemble_ttt(
    model_a,
    model_b,
    head_fisher_a,
    head_fisher_b,
    ens_cfg: dict,
    ctok,
    pointer,
    rendercopy_net,
    val_texts: List[str],
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    max_proj_score_s: float = 320.0,
) -> Tuple[dict, dict]:
    """Calibrates Dual-Rate TTT end-to-end across `TTT(A)+TTT(B) -> Blend -> PointerV2 -> RenderCopyV2`."""
    from nanotb.score import assistant_spans, span_bytes, tool_args_spans, tool_call_spans

    if not val_texts:
        return {"enabled": False}, {"reason": "no_val"}

    model_a.eval()
    model_b.eval()
    V = int(model_a.c["vocab"])
    eos_id = int(model_a.c.get("eos_id", M.EOS_ID))
    eot_id = int(model_a.c.get("eot_id", -1))
    role_tbl = M.build_vocab_role_tables(ctok, V, model_a.c.get("bos_id", M.BOS_ID), eos_id)
    if eot_id < 0:
        eot_id = int(role_tbl.get("eot_id", -1))
    en_id = int(ctok.token_to_id("<tool_call>"))
    ex_id = int(ctok.token_to_id("</tool_call>"))
    r_dim_a = int(model_a.c.get("rope_dim", model_a.c["head_dim"] // 2))
    r_dim_b = int(model_b.c.get("rope_dim", model_b.c["head_dim"] // 2))
    rope_a = M.rope_tables(seq_len, r_dim_a, model_a.c["rope_theta"], device)
    rope_b = M.rope_tables(seq_len, r_dim_b, model_b.c["rope_theta"], device)
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if int((bij_np >= 0).sum()) > 0 else None
    S = max(1, seq_len // 2)

    if smoke_mode:
        grid = [
            {"name": "static", "enabled": False, "mode": "top_k_rms", "top_k": 0, "eta_trunk": 0.0, "eta_head": 0.0},
            {"name": "sph_2ts_smoke", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 64, "eta_fast": 0.34, "eta_slow": 0.11, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.15},
            {"name": "swiglu_2ts_smoke", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 64, "eta_down": 0.0012, "lam_down": 0.04,
             "eta_fast": 0.34, "eta_slow": 0.11, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.15},
        ]
    else:
        grid = [
            {"name": "static", "enabled": False, "mode": "top_k_rms", "top_k": 0, "eta_trunk": 0.0, "eta_head": 0.0},
            # Clean 2TS (gamma_conj=0.0): verified #1 on sr-42 (0.12717 #fa557ca) & sr-08 (0.12819 #31ed580)
            {"name": "sph_2ts_512_clean_mid", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 512, "eta_fast": 0.38, "eta_slow": 0.13, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.0},
            {"name": "sph_2ts_512_clean_lo", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 512, "eta_fast": 0.26, "eta_slow": 0.09, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.0},
            {"name": "sph_2ts_512_conj_mid", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 512, "eta_fast": 0.40, "eta_slow": 0.13, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.15},
            {"name": "sph_3ts_512_clean", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 512, "eta_ultra": 0.22, "eta_fast": 0.30, "eta_slow": 0.10,
             "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "gamma_conj": 0.0},
            {"name": "sph_2ts_256_clean", "enabled": True, "mode": "sph_multits", "head_mode": "sph_multits",
             "chunk": 256, "eta_fast": 0.34, "eta_slow": 0.11, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.0},
            # Zero-KV-Staleness Analytical Last-Layer SwiGLU (W_down) + Clean Multi-TS Spherical Head (73.9M params across A+B)
            {"name": "swiglu_only_512", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 512, "eta_down": 0.0020, "lam_down": 0.015,
             "eta_fast": 0.0, "eta_slow": 0.0, "gamma_conj": 0.0},
            {"name": "swiglu_2ts_512_clean_lo", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 512, "eta_down": 0.0006, "lam_down": 0.015,
             "eta_fast": 0.26, "eta_slow": 0.09, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.0},
            {"name": "swiglu_2ts_512_clean_mid", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 512, "eta_down": 0.0010, "lam_down": 0.025,
             "eta_fast": 0.36, "eta_slow": 0.12, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.0},
            {"name": "swiglu_2ts_512_clean_hi", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 512, "eta_down": 0.0018, "lam_down": 0.025,
             "eta_fast": 0.32, "eta_slow": 0.11, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.0},
            {"name": "swiglu_2ts_512_conj_lo", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 512, "eta_down": 0.0008, "lam_down": 0.04,
             "eta_fast": 0.38, "eta_slow": 0.13, "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.15},
            {"name": "swiglu_3ts_512_clean_lo", "enabled": True, "mode": "last_swiglu_sph",
             "chunk": 512, "eta_down": 0.0006, "lam_down": 0.015,
             "eta_ultra": 0.22, "eta_fast": 0.30, "eta_slow": 0.10,
             "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "gamma_conj": 0.0},
        ]

    mine = _snake_shard(val_texts, ctok, rank, world)
    prepped = []
    for _, txt, ids in mine:
        n = len(ids)
        if n < 2:
            continue
        offs_tok = ctok.token_offsets(txt)
        a_sp = assistant_spans(txt)
        tc_sp = tool_call_spans(txt, a_sp)
        ta_sp = tool_args_spans(txt, tc_sp)
        arg_bytes = span_bytes(txt, ta_sp)
        if arg_bytes <= 0:
            continue
        arg_mask = np.zeros(n, dtype=np.bool_)
        for lo_c, hi_c in ta_sp:
            for ti, (ts, te) in enumerate(offs_tok):
                if te > lo_c and ts < hi_c:
                    arg_mask[ti] = True
        prepped.append((ids, arg_mask, arg_bytes))

    n_docs = len(val_texts)
    table = []
    static_raw = static_stack = None
    best_cfg = grid[0]
    best_stack = 1e9

    for cfg in grid:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        stats = torch.zeros(3, dtype=torch.float64, device=device)
        for ids, arg_mask, arg_bytes in prepped:
            n = len(ids)
            raw_nll = 0.0
            stk_nll = 0.0
            start = 0
            while start < n:
                end = min(n, start + seq_len)
                win_ids = ids[start:end]
                ids_t = torch.tensor(win_ids, dtype=torch.long, device=device)
                l_raw, l_stk = _ensemble_window_logits(
                    model_a, model_b, head_fisher_a, head_fisher_b, ens_cfg, cfg, cfg, bij_lut,
                    pointer, rendercopy_net, ids_t, win_ids, ctok, role_tbl,
                    rope_a, rope_b, eos_id, eot_id, en_id, ex_id, need_raw=True,
                )
                score_lo = 1 if start == 0 else (seq_len - S)
                L_w = end - start
                if score_lo < L_w:
                    tgt_pos = np.arange(score_lo, L_w, dtype=np.int64)
                    keep = arg_mask[start + tgt_pos]
                    if bool(keep.any()):
                        sel_tgt = tgt_pos[keep]
                        sel_src = torch.from_numpy(sel_tgt - 1).to(device=device, dtype=torch.long)
                        y = ids_t[torch.from_numpy(sel_tgt).to(device=device, dtype=torch.long)]
                        raw_nll += float(F.cross_entropy(l_raw.index_select(0, sel_src), y, reduction="sum").item())
                        stk_nll += float(F.cross_entropy(l_stk.index_select(0, sel_src), y, reduction="sum").item())
                if end >= n:
                    break
                start += S
            stats[0] += raw_nll / math.log(2.0)
            stats[1] += stk_nll / math.log(2.0)
            stats[2] += float(arg_bytes)

        if use_ddp and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        if device.type == "cuda":
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        b_tot = max(float(stats[2].item()), 1.0)
        raw_bpb = float(stats[0].item()) / b_tot
        stk_bpb = float(stats[1].item()) / b_tot
        if static_raw is None:
            static_raw, static_stack = raw_bpb, stk_bpb
        proj_dev = wall_s * (250.0 / max(1, n_docs))
        row = {
            "name": cfg["name"],
            "raw_bpb": round(raw_bpb, 6),
            "stack_bpb": round(stk_bpb, 6),
            "gain_stack": round(stk_bpb - static_stack, 6),
            "wall_s": round(wall_s, 2),
            "proj_dev_s": round(proj_dev, 1),
        }
        table.append(row)
        if rank == 0:
            print(
                f"[ens_ttt_cal] {cfg['name']:18s} raw={raw_bpb:.5f} ({raw_bpb-static_raw:+.5f}) "
                f"stack={stk_bpb:.5f} ({stk_bpb-static_stack:+.5f}) wall={wall_s:.2f}s proj_dev={proj_dev:.1f}s",
                flush=True,
            )
        ok_budget = smoke_mode or (not cfg.get("enabled", False)) or (proj_dev <= max_proj_score_s)
        if ok_budget and stk_bpb < best_stack - (0.00015 if cfg.get("enabled", False) else -1e9):
            best_stack = stk_bpb
            best_cfg = dict(cfg)

    return best_cfg, {
        "selected": best_cfg["name"],
        "static_stack_bpb": round(static_stack or 0.0, 6),
        "best_stack_bpb": round(best_stack, 6),
        "gain_bpb": round(best_stack - (static_stack or 0.0), 6),
        "table": table,
    }
