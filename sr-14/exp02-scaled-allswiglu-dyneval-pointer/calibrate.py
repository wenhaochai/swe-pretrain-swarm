"""Distributed post-hoc calibration of `rendercopy.Bonus` residual on top of
`(Trunk + PPM* + Selected Non-Stale DynEval + SessionPointer + CorpusNGram)`,
using exact `nanotb.bpb` windowing (`bos_id`-aware) and out-of-fold validation gating.
"""
import math
import time

import numpy as np
import torch
import torch.distributed as dist
from nanotb.bpb import plan, window_len
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

import model as M
import rendercopy as R


def calibrate_rendercopy(
    model,
    ctok,
    holdout_texts,
    seq_len,
    device,
    rank,
    world,
    use_ddp,
    smoke_mode=False,
    pointer=None,
    corpus_ngram=None,
    dyn_cfg=None,
    head_fisher=None,
):
    t0 = time.perf_counter()
    base_dyn = dict(dyn_cfg) if dyn_cfg else {"enabled": False}
    base_dyn.pop("bonus", None)
    wrap = M._M(model, ctok, device, seq_len, dyn_cfg=base_dyn, head_fisher=head_fisher)
    if pointer is not None:
        wrap.pointer = pointer
    if corpus_ngram is not None:
        wrap.corpus_ngram = corpus_ngram

    texts = list(holdout_texts)
    if smoke_mode and len(texts) > 2:
        texts = texts[:2]

    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    L = window_len(wrap, max_window=seq_len)

    # Build window list across all holdout docs and shard WINDOWS evenly across ranks (avoids long-doc rank stall)
    win_jobs = []
    for d, txt in enumerate(texts):
        if not txt:
            continue
        if smoke_mode and len(txt) > max(32768, seq_len * 16):
            txt = txt[: max(32768, seq_len * 16)]
        ids = ctok.encode(txt)
        if len(ids) < 4:
            continue
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        ab = span_bytes(txt, spans)
        if ab <= 0:
            continue
        mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
        part = int(d % 5 == 0) if len(texts) >= 5 else int(d % 2 == 1)
        if d % world == rank:
            totals[part, 1] += float(ab)
        for lo, hi, s, prepend in plan(len(ids), L, wrap.bos_id, int(ids[0])):
            off = 1 if prepend else 0
            s_eff = max(s, lo + 1 - off)
            if s_eff >= hi:
                continue
            scored_t = np.flatnonzero(mask[s_eff:hi]) + s_eff
            if len(scored_t) == 0:
                continue
            y = ([int(wrap.bos_id)] + ids[lo:hi]) if prepend else ids[lo:hi]
            q_idx = (scored_t - lo + off - 1).astype(np.int64)
            win_jobs.append((part, y, q_idx))

    with torch.no_grad():
        for w_i in range(rank, len(win_jobs), world):
            part, y, q_idx = win_jobs[w_i]
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            logits = wrap.logits(y_t[None])[0]
            p, c, f = R.candidates(y, ctok)
            sel = np.isin(p, q_idx)
            p, c, f = p[sel], c[sel], f[sel]

            for i in range(0, len(q_idx), 256):
                z = torch.as_tensor(q_idx[i : i + 256], device=device)
                lg = logits.index_select(0, z)
                totals[part, 0] += float(
                    torch.nn.functional.cross_entropy(lg, y_t[z + 1], reduction="sum").double().item()
                )
            for i in range(0, len(p), 512):
                z = torch.as_tensor(p[i : i + 512], device=device)
                ck = torch.as_tensor(c[i : i + 512], device=device)
                fk = torch.as_tensor(f[i : i + 512], device=device)
                lg = logits.index_select(0, z)
                g, lse, _ = R.enrich(lg, ck, fk)
                tgt = y_t[z + 1, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
            del logits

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

    cfg = {}
    info = {"cal_s": round(time.perf_counter() - t0, 2)}
    if rank == 0:
        train = flatten([s[0] for s in allparts if s[0] is not None])
        val = flatten([s[1] for s in allparts if s[1] is not None])
        raw = np.sum([s[2] for s in allparts], axis=0)
        if train is not None and val is not None and len(train[0]) > 0 and len(val[0]) > 0:
            data = tuple(v.to(device) for v in train)
            valid = tuple(v.to(device) for v in val)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p(
                    (torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1)
                )

            n_iters = 20 if smoke_mode else 400
            bsz = min(512, max(1, len(data[0])))
            with torch.enable_grad():
                for _ in range(n_iters):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                gain = -sum(
                    cost(*(v[i : i + 1024] for v in valid)).double().sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            ln2 = math.log(2.0)
            val_bytes = max(1.0, float(raw[1, 1]))
            val_gain_bpb = gain / val_bytes / ln2
            info = {
                "val_docs": int(sum((i % 5 == 0) if len(texts) >= 5 else (i % 2 == 1) for i in range(len(texts)))),
                "val_pre_rendercopy_bpb": round(float(raw[1, 0]) / val_bytes / ln2, 6),
                "val_gain_bpb": round(val_gain_bpb, 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
                "cal_s": round(time.perf_counter() - t0, 2),
                "bonus_enabled": bool(val_gain_bpb > 0.0),
            }
            print(f"[rendercopy] {info}", flush=True)
            if val_gain_bpb > 0.0:
                cfg["bonus"] = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
    if use_ddp:
        obj_list = [(cfg, info)]
        dist.broadcast_object_list(obj_list, src=0)
        cfg, info = obj_list[0]
    return cfg, info
