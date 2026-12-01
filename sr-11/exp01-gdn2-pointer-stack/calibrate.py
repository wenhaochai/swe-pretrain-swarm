"""Stacked calibration of `rendercopy.Bonus` on top of frozen trunk + `SessionPointer` over held-out `--data/train` docs."""
import math
import time
import numpy as np
import torch
import torch.distributed as dist

from nanotb.bpb import plan as bpb_plan, window_len as bpb_window_len
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import model as M
import rendercopy as R


def calibrate_dynamic_eval(
    model,
    ctok,
    head_fisher,
    holdout_texts,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    pointer=None,
):
    t0 = time.perf_counter()
    wrap = M._M(model, ctok, device, seq_len)
    if pointer is not None:
        wrap.pointer = pointer
    L_win = bpb_window_len(wrap, max_window=seq_len)
    eos_id = int(wrap.eos_id)

    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return {"enabled": False}, {"status": "no_holdout_docs", "cal_s": 0.0}

    with torch.no_grad():
        for d in range(rank, n_docs, world):
            txt = holdout_texts[d]
            if not txt:
                continue
            if smoke_mode and len(txt) > seq_len * 12:
                txt = txt[:seq_len * 12]
            ids = wrap.tokenize(txt)
            if len(ids) < 4:
                continue
            offs_tok = wrap.token_offsets(txt)
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            if not spans or not offs_tok:
                continue
            mask = model_output_mask(txt, np.asarray(offs_tok, dtype=np.int64), spans)
            part = int(d % 5 == 0) if n_docs >= 5 else int(d == n_docs - 1)
            totals[part, 1] += span_bytes(txt, spans)

            for lo, hi, s_prev, prepend in bpb_plan(len(ids), L_win, wrap.bos_id, int(ids[0])):
                off = 1 if prepend else 0
                s_eff = max(s_prev, lo + 1 - off)
                if s_eff >= hi:
                    continue
                scored_rel = np.nonzero(mask[s_eff:hi])[0]
                if len(scored_rel) == 0:
                    continue
                y = ([int(wrap.bos_id)] + ids[lo:hi]) if prepend else ids[lo:hi]
                # Position in `y` predicting `ids[s_eff + r]` is `(s_eff + r) - lo + off - 1`
                idx = (s_eff - lo + off - 1) + scored_rel
                y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                logits = wrap.logits(y_t[None])[0]
                p, c, f = R.candidates(y, ctok, eos_id=eos_id)
                sel = np.isin(p, idx) if len(p) else np.zeros(0, dtype=bool)
                p, c, f = p[sel], c[sel], f[sel]
                for i in range(0, len(idx), 256):
                    z = torch.as_tensor(idx[i:i + 256], dtype=torch.long, device=device)
                    lg = logits.index_select(0, z).float()
                    totals[part, 0] += float(torch.nn.functional.cross_entropy(lg, y_t[z + 1], reduction="sum").item())
                for i in range(0, len(p), 512):
                    z = torch.as_tensor(p[i:i + 512], dtype=torch.long, device=device)
                    ck = torch.as_tensor(c[i:i + 512], dtype=torch.long, device=device)
                    fk = torch.as_tensor(f[i:i + 512], dtype=torch.float32, device=device)
                    lg = logits.index_select(0, z).float()
                    g, lse, lp = R.enrich(lg, ck, fk)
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
    if use_ddp and dist.is_initialized():
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    cfg = {"enabled": False}
    info = {}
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

            n_it = 32 if smoke_mode else 400
            bs_it = min(len(data[0]), 64 if smoke_mode else 512)
            with torch.enable_grad():
                for _ in range(n_it):
                    ind = torch.randint(len(data[0]), (bs_it,), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain = -sum(
                    cost(*(v[i:i + 1024] for v in valid)).sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            info = {
                "val_docs": int(sum((i % 5 == 0) if n_docs >= 5 else (i == n_docs - 1) for i in range(n_docs))),
                "val_pointer_baseline_bpb": round(float(raw[1, 0] / max(1.0, raw[1, 1]) / math.log(2.0)), 6),
                "val_gain_bpb": round(float(gain / max(1.0, raw[1, 1]) / math.log(2.0)), 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
                "cal_s": round(time.perf_counter() - t0, 2),
            }
            print("[rendercopy]", info, flush=True)
            if gain > 0.0:
                cfg["bonus"] = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
        else:
            info = {"status": "insufficient_samples", "cal_s": round(time.perf_counter() - t0, 2)}
    if use_ddp and dist.is_initialized():
        pkg = [(cfg, info)]
        dist.broadcast_object_list(pkg, src=0)
        cfg, info = pkg[0]
    return cfg, info
