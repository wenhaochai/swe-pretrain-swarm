"""Post-Pointer RenderedCopy Bonus calibration & unseen waterfall validation (`sr-45` + `sr-18`)."""
import math
import numpy as np
import torch
import torch.distributed as dist

import model as M
import rendercopy as R
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


def calibrate_rendercopy(
    model,
    ctok,
    dyn_cfg: dict,
    head_fisher: torch.Tensor,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    pointer=None,
    smoke_mode: bool = False,
):
    wrap = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    if pointer is not None:
        wrap.pointer = pointer

    samples = [[], []]
    totals = np.zeros((2, 2), dtype=np.float64)
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return None, {"enabled": False, "status": "no_holdout_docs"}

    val_mod = 2 if n_docs < 5 else 4
    with torch.no_grad():
        for d in range(rank, n_docs, world):
            txt = holdout_texts[d]
            if not txt:
                continue
            if smoke_mode and len(txt) > seq_len * 8:
                tc_end = txt.find("</tool_call>")
                if tc_end > 0:
                    txt = txt[max(0, tc_end - seq_len * 6) : tc_end + seq_len * 2]
                else:
                    txt = txt[: seq_len * 8]
            ids = ctok.encode(txt)
            if len(ids) < 4:
                continue
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            sb = span_bytes(txt, spans)
            if sb <= 0:
                continue
            mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt)), spans)
            part = int((d % val_mod) == 0)
            totals[part, 1] += float(sb)
            prev = 0
            step_w = max(1, seq_len // 2)
            for lo in range(0, len(ids), step_w):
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
                    p, c, f = p[sel], c[sel], f[sel]
                    for i in range(0, len(idx), 256):
                        z = torch.as_tensor(idx[i : i + 256], dtype=torch.long, device=device)
                        lg = logits.index_select(0, z)
                        totals[part, 0] += float(
                            torch.nn.functional.cross_entropy(lg, y_t.index_select(0, z + 1), reduction="sum").item()
                        )
                    for i in range(0, len(p), 512):
                        z = torch.as_tensor(p[i : i + 512], dtype=torch.long, device=device)
                        ck = torch.as_tensor(c[i : i + 512], dtype=torch.long, device=device)
                        fk = torch.as_tensor(f[i : i + 512], dtype=torch.float32, device=device)
                        lg = logits.index_select(0, z)
                        g, lse, _ = R.enrich(lg, ck, fk)
                        tgt = y_t.index_select(0, z + 1)[:, None]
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
    if use_ddp and dist.is_initialized() and world > 1:
        allparts = [None] * world
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    bonus_sd = None
    info = {"enabled": False}
    if rank == 0:
        train_t = _flatten([s[0] for s in allparts if s[0] is not None])
        val_t = _flatten([s[1] for s in allparts if s[1] is not None])
        raw = np.sum([s[2] for s in allparts], axis=0)
        if train_t is not None and val_t is not None and len(train_t[0]) > 0 and len(val_t[0]) > 0:
            data = tuple(v.to(device) for v in train_t)
            valid = tuple(v.to(device) for v in val_t)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007)

            def _cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p(
                    (torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1)
                )

            n_iters = 40 if smoke_mode else 400
            bs = min(512, max(16, len(data[0])))
            with torch.enable_grad():
                for _ in range(n_iters):
                    ind = torch.randint(len(data[0]), (bs,), device=device)
                    loss = _cost(*(v.index_select(0, ind) for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                gain_nats = -sum(
                    _cost(*(v[i : i + 1024] for v in valid)).double().sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            ln2 = math.log(2.0)
            val_bytes = max(1.0, float(raw[1, 1]))
            base_bpb = float(raw[1, 0]) / (val_bytes * ln2)
            gain_bpb = float(gain_nats) / (val_bytes * ln2)
            enabled = bool(gain_bpb > 0.0)
            info = {
                "enabled": enabled,
                "val_docs": sum((i % val_mod) == 0 for i in range(n_docs)),
                "val_pre_bonus_bpb": round(base_bpb, 6),
                "val_gain_bpb": round(gain_bpb, 6),
                "val_post_bonus_bpb": round(base_bpb - max(0.0, gain_bpb), 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
            }
            print(f"[rendercopy] {info}", flush=True)
            if enabled:
                bonus_sd = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}

    if use_ddp and dist.is_initialized() and world > 1:
        pkg = [bonus_sd, info]
        dist.broadcast_object_list(pkg, src=0)
        bonus_sd, info = pkg[0], pkg[1]

    return bonus_sd, info
