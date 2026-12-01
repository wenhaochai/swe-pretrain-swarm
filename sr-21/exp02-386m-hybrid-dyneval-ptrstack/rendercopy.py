"""RenderCopyV2: Prefix-Causal `<eos>`-Safe Rendered-Span Copy Bonus (`<tool_response>` + `<think>` + `user`).

Upgrades `sr-45/scaled-pointer-stack` / `sr-69/merge-1` (`rendercopy.py`):
  1. Renders completed `user` turns (`<|start_header_id|>user<|end_header_id|>...<|eot_id|>` and
     `<|im_start|>user...<|im_end|>`) via `json.dumps(raw)[1:-1]` in addition to `<tool_response>` (raw + de-guttered)
     and `<think>`, capturing GitHub issue tracebacks, repro commands, and file paths copied into `<tool_call>` JSON.
  2. Resets suffix tables and buffered streams at every `<eos>` boundary (`100%` `<eos>`-isolated).
"""
import json
import math
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ORDERS = (2, 3, 4, 6, 10, 16)
K_RC = 8
GUTTER = re.compile(r"(?m)^[ \t]*\d+\t")


def build_rendercopy_tables(tok, vocab_size: int, eos_id: int) -> dict:
    """Builds lightweight rendering metadata using `tok` (`CopyTikTok` or HF tokenizer)."""
    V = int(vocab_size)
    pieces = [b""] * V
    if hasattr(tok, "pb"):
        pieces = [bytes(x) for x in tok.pb[:V]]
    else:
        for i in range(V):
            s = tok.id_to_token(i)
            if s is not None:
                pieces[i] = s.encode("utf-8", errors="ignore")

    def tid(s: str) -> int:
        v = tok.token_to_id(s)
        return int(v) if v is not None else -1

    user_ids = set()
    for i, b in enumerate(pieces):
        if b.strip(b" \t\r\n") == b"user":
            user_ids.add(i)

    def encode_fn(text: str):
        if hasattr(tok, "encode_ordinary"):
            return tok.encode_ordinary(text)
        res = tok.encode(text)
        return res.ids if hasattr(res, "ids") else list(res)

    return {
        "pieces": pieces,
        "encode": encode_fn,
        "eos_id": int(eos_id),
        "open_resp": tid("<tool_response>"),
        "close_resp": tid("</tool_response>"),
        "open_think": tid("<think>"),
        "close_think": tid("</think>"),
        "open_call": tid("<tool_call>"),
        "close_call": tid("</tool_call>"),
        "sh_id": tid("<|start_header_id|>"),
        "eh_id": tid("<|end_header_id|>"),
        "eot_id": tid("<|eot_id|>"),
        "im_start_id": tid("<|im_start|>"),
        "im_end_id": tid("<|im_end|>"),
        "user_ids": user_ids,
    }


def _add_rendered(text: str, encode_fn, tables: list, streams: list, step: int):
    if not text:
        return
    toks = encode_fn(json.dumps(text)[1:-1])
    if len(toks) < 2:
        return
    sid = len(streams)
    streams.append((toks, step))
    L = len(toks)
    for oi, n in enumerate(ORDERS):
        if L <= n:
            continue
        tab = tables[oi]
        for j in range(n, L):
            tab[tuple(toks[j - n : j])] = (toks[j], sid, j)


def candidates(ids, tables_meta: dict):
    """Strictly prefix-causal `<eos>`-safe rendered-span matcher over a token ID sequence `ids`."""
    pieces = tables_meta["pieces"]
    encode_fn = tables_meta["encode"]
    eos_id = tables_meta["eos_id"]
    open_resp, close_resp = tables_meta["open_resp"], tables_meta["close_resp"]
    open_think, close_think = tables_meta["open_think"], tables_meta["close_think"]
    open_call, close_call = tables_meta["open_call"], tables_meta["close_call"]
    sh_id, eh_id, eot_id = tables_meta["sh_id"], tables_meta["eh_id"], tables_meta["eot_id"]
    im_start_id, im_end_id = tables_meta["im_start_id"], tables_meta["im_end_id"]
    user_ids = tables_meta["user_ids"]

    if isinstance(ids, torch.Tensor):
        seq = ids.detach().cpu().tolist()
    elif isinstance(ids, np.ndarray):
        seq = ids.tolist()
    else:
        seq = list(ids)

    tables = [{} for _ in ORDERS]
    streams = []
    in_resp = False
    in_think = False
    in_call = False
    user_hdr_state = 0  # 0=none, 1=saw_sh, 2=saw_user_waiting_eh, 3=capturing_user_body
    seg_start = 0
    buf = []

    rows, cands, masks, feats = [], [], [], []

    for i, t in enumerate(seq):
        if t == eos_id:
            tables = [{} for _ in ORDERS]
            streams = []
            in_resp = in_think = in_call = False
            user_hdr_state = 0
            seg_start = i + 1
            buf.clear()
            continue

        # Track `user` turn header & body (supports both Llama-3 `<|start_header_id|>user<|end_header_id|>...<|eot_id|>`
        # and Marin `<|im_start|>user\n...<|im_end|>`)
        if user_hdr_state == 3:
            if t == eot_id or t == im_end_id or t == sh_id or t == im_start_id:
                raw_u = b"".join(buf).decode("utf-8", errors="ignore")
                buf.clear()
                _add_rendered(raw_u, encode_fn, tables, streams, i)
                user_hdr_state = 1 if (t == sh_id or t == im_start_id) else 0
            else:
                if 0 <= t < len(pieces):
                    buf.append(pieces[t])
        elif user_hdr_state == 1:
            if t in user_ids:
                if eh_id < 0:
                    user_hdr_state = 3
                    buf.clear()
                else:
                    user_hdr_state = 2
            else:
                user_hdr_state = 0
        elif user_hdr_state == 2:
            if t == eh_id:
                user_hdr_state = 3
                buf.clear()
            elif t == eot_id or t == sh_id:
                user_hdr_state = 1 if t == sh_id else 0
        else:
            if (t == sh_id or t == im_start_id) and not (in_resp or in_think or in_call):
                user_hdr_state = 1

        if t == open_resp:
            in_resp = True
            buf.clear()
        elif t == close_resp and in_resp:
            in_resp = False
            raw = b"".join(buf).decode("utf-8", errors="ignore")
            buf.clear()
            _add_rendered(raw, encode_fn, tables, streams, i)
            stripped = GUTTER.sub("", raw)
            if stripped != raw:
                _add_rendered(stripped, encode_fn, tables, streams, i)
        elif in_resp:
            if 0 <= t < len(pieces):
                buf.append(pieces[t])
        elif t == open_think:
            in_think = True
            buf.clear()
        elif t == close_think and in_think:
            in_think = False
            raw = b"".join(buf).decode("utf-8", errors="ignore")
            buf.clear()
            _add_rendered(raw, encode_fn, tables, streams, i)
        elif in_think:
            if 0 <= t < len(pieces):
                buf.append(pieces[t])

        if t == open_call:
            in_call = True
        elif t == close_call:
            in_call = False

        if not in_call or not streams:
            continue

        found = {}
        seg_len = i - seg_start + 1
        for oi in range(len(ORDERS) - 1, -1, -1):
            n = ORDERS[oi]
            if seg_len < n:
                continue
            hit = tables[oi].get(tuple(seq[i + 1 - n : i + 1]))
            if hit is None:
                continue
            tok_id, sid, pos = hit
            stream, born = streams[sid]
            run = n
            cap = min(64, seg_len, pos)
            while run < cap and seq[i - run] == stream[pos - 1 - run]:
                run += 1
            prev = found.get(tok_id)
            score = (run, -oi, born)
            if prev is None or score > prev[0]:
                found[tok_id] = (score, [math.log1p(run), float(n) / 16.0, math.log1p(i - born) / 10.0])

        if not found:
            continue
        ranked = sorted(found.items(), key=lambda kv: kv[1][0], reverse=True)[:K_RC]
        m = len(ranked)
        rows.append(i)
        cands.append([kv[0] for kv in ranked] + [0] * (K_RC - m))
        masks.append([True] * m + [False] * (K_RC - m))
        feats.append([kv[1][1] for kv in ranked] + [[0.0, 0.0, 0.0]] * (K_RC - m))

    if not rows:
        return (
            torch.zeros(0, dtype=torch.long),
            torch.zeros((0, K_RC), dtype=torch.long),
            torch.zeros((0, K_RC), dtype=torch.bool),
            torch.zeros((0, K_RC, 3), dtype=torch.float32),
        )
    return (
        torch.tensor(rows, dtype=torch.long),
        torch.tensor(cands, dtype=torch.long),
        torch.tensor(masks, dtype=torch.bool),
        torch.tensor(feats, dtype=torch.float32),
    )


class Bonus(nn.Module):
    """Lightweight MLP predicting additive log-probability bonus for rendered-stream continuation hits."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        with torch.no_grad():
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat: torch.Tensor, base_lp: torch.Tensor, top_lp: torch.Tensor) -> torch.Tensor:
        # `base_lp`: [M, K], `top_lp`: [M, 1] from normalized log-probs
        rel = ((base_lp - top_lp) * 0.125).clamp(-4.0, 0.0)
        bs = (base_lp * 0.125).clamp(-4.0, 0.0)
        x = torch.cat([feat, bs.unsqueeze(-1), rel.unsqueeze(-1)], dim=-1)
        return self.net(x).squeeze(-1).clamp(-4.0, 12.0)


@torch.no_grad()
def apply_bonus(lg: torch.Tensor, ids: torch.Tensor, tables_meta: dict, net: Bonus) -> torch.Tensor:
    rows, cand, mask, feat = candidates(ids, tables_meta)
    if rows.numel() == 0:
        return lg
    dev = lg.device
    rows = rows.to(dev)
    cand = cand.to(dev)
    mask = mask.to(dev)
    feat = feat.to(dev)

    sub = F.log_softmax(lg.index_select(0, rows).float(), dim=-1)
    top_lp = sub.max(dim=-1, keepdim=True).values
    base_lp = sub.gather(1, cand)
    b = torch.where(mask, net(feat, base_lp, top_lp), torch.zeros_like(base_lp))
    delta = torch.zeros_like(sub)
    delta.scatter_add_(1, cand, b)
    lg[rows] = F.log_softmax(sub + delta, dim=-1)
    return lg
