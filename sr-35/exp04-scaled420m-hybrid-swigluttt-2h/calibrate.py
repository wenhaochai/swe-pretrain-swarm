"""8-GPU parallel calibration of rendercopy.Bonus stacked strictly ON TOP OF DynEval + SessionPointer."""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import rendercopy as R
import model as M
from nanotb.score import (
    assistant_spans,
    tool_call_spans,
    tool_args_spans,
    model_output_mask,
    span_bytes,
)


def calibrate_rendercopy(
    model,
    ctok,
    head_fisher,
    holdout_texts,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    dyn_cfg=None,
    pointer=None,
    min_gain_bpb: float = 0.00015,
    smoke_mode: bool = False,
):
    t0 = time.perf_counter()
    if not holdout_texts:
        return None, None, {"enabled": False, "status": "no_holdout_texts", "cal_s": 0.0}

    wrap = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=pointer, bonus=None,
    )
    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)

    with torch.no_grad():
        for d in range(rank, len(holdout_texts), world):
            txt = holdout_texts[d]
            if not txt:
                continue
            if smoke_mode and len(txt) > max(seq_len * 24, 24000):
                txt = txt[:max(seq_len * 24, 24000)]
            ids = ctok.encode(txt)
            if len(ids) < 8:
                continue
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            ab = span_bytes(txt, spans)
            if ab <= 0:
                continue
            offs_np = np.asarray(ctok.token_offsets(txt), dtype=np.int64)
            mask = model_output_mask(txt, offs_np, spans)
            part = int((d % 5) == 0) if len(holdout_texts) >= 5 else int(d == len(holdout_texts) - 1)
            totals[part, 1] += float(ab)
            prev = 0
            step_s = max(1, seq_len // 2)
            for lo in range(0, len(ids), step_s):
                hi = min(lo + seq_len, len(ids))
                y = ids[lo:hi]
                idx = np.nonzero(mask[lo + 1:hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                prev = hi
                if len(idx) > 0:
                    y_t = torch.as_tensor(y, dtype=torch.long, device=device)
                    logits = wrap.logits(y_t[None])[0]
                    p, c, f = R.candidates(y, ctok)
                    sel = np.isin(p, idx)
                    p, c, f = p[sel], c[sel], f[sel]
                    for i in range(0, len(idx), 256):
                        z = torch.as_tensor(idx[i:i + 256], dtype=torch.long, device=device)
                        lg = logits.index_select(0, z)
                        totals[part, 0] += float(
                            torch.nn.functional.cross_entropy(lg, y_t[z + 1], reduction="sum").item()
                        )
                    for i in range(0, len(p), 512):
                        z = torch.as_tensor(p[i:i + 512], dtype=torch.long, device=device)
                        ck = torch.as_tensor(c[i:i + 512], dtype=torch.long, device=device)
                        fk = torch.as_tensor(f[i:i + 512], dtype=torch.float32, device=device)
                        lg = logits.index_select(0, z)
                        g, lse, _ = R.enrich(lg, ck, fk)
                        tgt = y_t[z + 1, None]
                        ll = lg.gather(1, tgt) - lse
                        hit = (ck == tgt) & (fk[:, :, 0] != 0)
                        samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
                    del logits
                if hi == len(ids):
                    break

    def _flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v, dim=0) for v in zip(*rows))

    local = (_flatten(samples[0]), _flatten(samples[1]), totals)
    if use_ddp:
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    bonus_sd = None
    info = {"enabled": False, "status": "insufficient_samples", "cal_s": 0.0}
    if rank == 0:
        train = _flatten([s[0] for s in allparts if s[0] is not None])
        val = _flatten([s[1] for s in allparts if s[1] is not None])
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

            n_fit_iters = 20 if smoke_mode else 400
            bs = min(512, len(data[0]))
            with torch.enable_grad():
                for _ in range(n_fit_iters):
                    ind = torch.randint(len(data[0]), (bs,), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                gain_nats = -sum(
                    float(cost(*(v[i:i + 1024] for v in valid)).sum().item())
                    for i in range(0, len(valid[0]), 1024)
                )
            ln2 = math.log(2.0)
            val_bytes = max(1.0, float(raw[1, 1]))
            base_bpb = float(raw[1, 0]) / val_bytes / ln2
            gain_bpb = gain_nats / val_bytes / ln2
            enable = (gain_bpb >= float(min_gain_bpb)) or smoke_mode
            if enable:
                bonus_sd = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
            info = {
                "enabled": bool(enable),
                "val_base_bpb": round(base_bpb, 6),
                "val_gain_bpb": round(gain_bpb, 6),
                "min_gain_bpb": float(min_gain_bpb),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
                "val_bytes": int(round(val_bytes)),
                "cal_s": round(time.perf_counter() - t0, 2),
            }
            print(f"[rendercopy] {info}", flush=True)
        else:
            info["cal_s"] = round(time.perf_counter() - t0, 2)
            print(f"[rendercopy] {info}", flush=True)

    pkg = [bonus_sd, info]
    if use_ddp:
        dist.broadcast_object_list(pkg, src=0)
    bonus_sd, info = pkg

    bonus_mod = None
    if isinstance(bonus_sd, dict) and bonus_sd:
        bonus_mod = R.Bonus()
        bonus_mod.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in bonus_sd.items()})
        bonus_mod = bonus_mod.to(device).eval()

    return bonus_mod, bonus_sd, info
