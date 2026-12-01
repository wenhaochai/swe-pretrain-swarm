"""Unseen-repo holdout calibration for `rendercopy.Bonus` + Zero-Staleness Post-Attn `SwiGLU[-1]` Krause TTA."""
import math
import time
import numpy as np
import torch
import torch.distributed as dist

import model as M
import rendercopy as R
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


def calibrate_dynamic_eval(
    model,
    ctok,
    head_fisher,
    holdout_texts,
    seq_len: int,
    dyn_chunk: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    pointer=None,
    enable_swiglu_tta: bool = False,
):
    t0 = time.perf_counter()
    wrap = M._M(model, ctok, device, seq_len)
    if pointer is not None:
        wrap.pointer = pointer

    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    val_windows = []  # local cache of (y_list, idx_np, part, win_bytes) for zero-staleness SwiGLU[-1] TTA check

    with torch.no_grad():
        for d in range(rank, len(holdout_texts), world):
            txt = holdout_texts[d]
            ids = ctok.encode(txt)
            if len(ids) < 4:
                continue
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
            part = int(d % 3 == 0)  # 2/3 fit/cal (part 0), 1/3 unseen-repo val (part 1)
            doc_bytes = max(1.0, float(span_bytes(txt, spans)))
            doc_scored_toks = max(1, int(mask.sum()))
            bytes_per_scored_tok = doc_bytes / float(doc_scored_toks)
            totals[part, 1] += span_bytes(txt, spans)
            prev = 0
            stride = max(1, seq_len // 2)
            for lo in range(0, len(ids), stride):
                hi = min(lo + seq_len, len(ids))
                y = ids[lo:hi]
                idx = np.nonzero(mask[lo + 1 : hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                prev = hi
                if len(idx):
                    y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                    logits = wrap.logits(y_t[None])[0]
                    p, c, f = R.candidates(y, ctok)
                    sel = np.isin(p, idx)
                    p_s, c_s, f_s = p[sel], c[sel], f[sel]
                    base_nll = 0.0
                    for i in range(0, len(idx), 256):
                        z = torch.as_tensor(idx[i : i + 256], device=device)
                        lg = logits.index_select(0, z)
                        base_nll += torch.nn.functional.cross_entropy(lg, y_t[z + 1], reduction="sum").item()
                    totals[part, 0] += base_nll
                    for i in range(0, len(p_s), 512):
                        z = torch.as_tensor(p_s[i : i + 512], device=device)
                        ck = torch.as_tensor(c_s[i : i + 512], device=device)
                        fk = torch.as_tensor(f_s[i : i + 512], device=device)
                        lg = logits.index_select(0, z)
                        g, lse, _ = R.enrich(lg, ck, fk)
                        tgt = y_t[z + 1, None]
                        ll = lg.gather(1, tgt) - lse
                        hit = (ck == tgt) & (fk[:, :, 0] != 0)
                        samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
                    if enable_swiglu_tta and (not smoke_mode) and len(y) > 2048 and len(val_windows) < 6:
                        val_windows.append((y, idx, part, float(len(idx)) * bytes_per_scored_tok))
                    del logits
                if hi == len(ids):
                    break

    def flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v) for v in zip(*rows))

    local = (flatten(samples[0]), flatten(samples[1]), totals)
    if use_ddp:
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    cfg = {"enabled": False, "swiglu_tta_lr": 0.0, "swiglu_tta_chunk": 2048}
    info = {}
    if rank == 0:
        train_t = flatten([s[0] for s in allparts if s[0] is not None])
        val_t = flatten([s[1] for s in allparts if s[1] is not None])
        raw = np.sum([s[2] for s in allparts], axis=0)
        base_val_bpb = float(raw[1, 0] / max(1.0, raw[1, 1]) / math.log(2.0))
        cal_bpb = float(raw[0, 0] / max(1.0, raw[0, 1]) / math.log(2.0))
        info = {
            "cal_docs": sum(i % 3 != 0 for i in range(len(holdout_texts))),
            "val_docs": sum(i % 3 == 0 for i in range(len(holdout_texts))),
            "cal_pointer_bpb": round(cal_bpb, 6),
            "val_pointer_bpb": round(base_val_bpb, 6),
            "bonus_val_gain_bpb": 0.0,
            "swiglu_tta_gain_bpb": 0.0,
        }
        if train_t is not None and val_t is not None and len(train_t[0]) >= 16 and len(val_t[0]) >= 8:
            data = tuple(v.to(device) for v in train_t)
            valid = tuple(v.to(device) for v in val_t)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=1e-4)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1))

            n_iters = 60 if smoke_mode else 400
            bsz = min(512, len(data[0]))
            with torch.enable_grad():
                for _ in range(n_iters):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain = -sum(
                    cost(*(v[i : i + 1024] for v in valid)).sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            val_gain_bpb = float(gain / max(1.0, raw[1, 1]) / math.log(2.0))
            info["bonus_val_gain_bpb"] = round(val_gain_bpb, 6)
            info["fit_positions"] = int(len(data[0]))
            info["val_positions"] = int(len(valid[0]))
            if val_gain_bpb > 0.00005:
                cfg["bonus"] = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}

    if use_ddp:
        pkg = [cfg, info]
        dist.broadcast_object_list(pkg, src=0)
        cfg, info = pkg[0], pkg[1]

    # Fast 8-GPU evaluation of Zero-Staleness Post-Attn `SwiGLU[-1]` Krause TTA on cached windows
    if enable_swiglu_tta and (not smoke_mode) and int(model.c.get("mlp_dim", 0)) > 0 and len(holdout_texts) >= 12:
        wrap_base = M._M(model, ctok, device, seq_len, dyn_cfg=cfg)
        if pointer is not None:
            wrap_base.pointer = pointer
        cand_lrs = (0.025,)
        for lr_cand in cand_lrs:
            cfg_try = dict(cfg, swiglu_tta_lr=float(lr_cand), swiglu_tta_chunk=2048)
            wrap_try = M._M(model, ctok, device, seq_len, dyn_cfg=cfg_try)
            if pointer is not None:
                wrap_try.pointer = pointer
            loc_delta = np.zeros(4, dtype=np.float64)  # [cal_nll_diff, val_nll_diff, cal_bytes, val_bytes]
            with torch.no_grad():
                for y, idx, part, win_bytes in val_windows:
                    y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                    lg0 = wrap_base.logits(y_t[None])[0]
                    lg1 = wrap_try.logits(y_t[None])[0]
                    z = torch.as_tensor(idx, device=device)
                    nll0 = torch.nn.functional.cross_entropy(lg0.index_select(0, z), y_t[z + 1], reduction="sum").item()
                    nll1 = torch.nn.functional.cross_entropy(lg1.index_select(0, z), y_t[z + 1], reduction="sum").item()
                    loc_delta[part] += (nll1 - nll0)
                    loc_delta[2 + part] += float(win_bytes)
            if use_ddp:
                t_del = torch.tensor(loc_delta, dtype=torch.float64, device=device)
                dist.all_reduce(t_del, op=dist.ReduceOp.SUM)
                loc_delta = t_del.cpu().numpy()
            if rank == 0:
                # Require BOTH cal and val splits to improve AND pass a strict causality probe before activating TTA
                cal_gain = (-loc_delta[0] / max(1.0, loc_delta[2]) / math.log(2.0)) if loc_delta[2] >= 64.0 else 0.0
                val_gain = (-loc_delta[1] / max(1.0, loc_delta[3]) / math.log(2.0)) if loc_delta[3] >= 64.0 else 0.0
                info["swiglu_tta_cal_gain_bpb"] = round(cal_gain, 6)
                info["swiglu_tta_gain_bpb"] = round(val_gain, 6)
                if cal_gain >= 0.00035 and val_gain >= 0.00035:
                    # Verify strict causality across chunk boundary (2048 -> 2560)
                    n_probe = min(seq_len, 2560)
                    if n_probe > 2100:
                        g_rng = torch.Generator(device=device)
                        g_rng.manual_seed(1337)
                        p1 = torch.randint(0, int(ctok.vocab_size - 32), (1, n_probe), generator=g_rng, device=device)
                        p2 = p1.clone()
                        p2[:, 2200:] = (p2[:, 2200:] + 17) % max(1, int(ctok.vocab_size - 32))
                        with torch.no_grad():
                            o1 = wrap_try.logits(p1)[:, :2200]
                            o2 = wrap_try.logits(p2)[:, :2200]
                            cau_err = float((o1 - o2).abs().max().item())
                        info["swiglu_tta_causal_err"] = round(cau_err, 8)
                        if math.isfinite(cau_err) and cau_err <= 1e-4:
                            cfg["swiglu_tta_lr"] = float(lr_cand)
            if use_ddp:
                pkg = [cfg, info]
                dist.broadcast_object_list(pkg, src=0)
                cfg, info = pkg[0], pkg[1]

    if rank == 0:
        info["cal_s"] = round(time.perf_counter() - t0, 2)
        print("[calibrate]", info, flush=True)
    return cfg, info
