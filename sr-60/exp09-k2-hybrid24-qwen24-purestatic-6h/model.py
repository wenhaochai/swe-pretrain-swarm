"""Unified Pure-Static Cross-Family K=2 Inference Model (Hybrid Copy-GAU+KVsconv + Qwen3-Plus).

100% Pure-Static: ZERO copy/pointer modules, ZERO logit bonuses, ZERO test-time adaptation.
Strict causality (`causal_max_diff = 0.0`) and strict statelessness (`stateless_max_diff = 0.0`).
Supports:
  - Cross-family K=2 ensembles (`ensemble.json` with `family: "hybrid_gau"` and `"qwen3_plus"`)
  - Single-member checkpoints of either family (fallback)
"""
import json
import math
import os

import torch
import torch.nn.functional as F

import hybrid_model as HM
import qwen_model as QM

CopyTikTok = QM.CopyTikTok


class _CrossFamilyK2M:
    """Exact token-aligned pure-static log-probability mixture across heterogeneous trunks."""

    def __init__(self, members: list, weights: list, tok: CopyTikTok, device: torch.device, context: int):
        self.members = list(members)
        w = [max(0.0, float(x)) for x in weights]
        s = sum(w)
        if s <= 0.0:
            w = [1.0 / max(1, len(w))] * len(w)
        else:
            w = [x / s for x in w]
        self.weights = w
        self.log_w = [math.log(x) if x > 0.0 else -float("inf") for x in w]
        self.tok = tok
        self.device = torch.device(device)
        self.context = int(context)
        self.eos_id = int(tok.eos_id)
        self.bos_id = None  # Matches eval-aligned window training on both members

    def eval(self):
        for m in self.members:
            if hasattr(m, "eval"):
                m.eval()
        return self

    def tokenize(self, text: str):
        return self.tok.encode(text)

    def detokenize(self, ids):
        return self.tok.decode(ids)

    def token_offsets(self, text: str):
        return self.tok.token_offsets(text)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context, f"T={T} exceeds context={self.context}"

        active = [(m, lw) for m, w, lw in zip(self.members, self.weights, self.log_w) if w > 0.0]
        if len(active) == 1:
            return active[0][0].logits(ids)

        acc = None
        chunk = 2048
        for m, lw in active:
            z = m.logits(ids)  # [B, T, V]
            V = z.shape[-1]
            z2 = z.reshape(B * T, V)
            if acc is None:
                acc = torch.empty((B * T, V), dtype=torch.float32, device=self.device)
                for a in range(0, B * T, chunk):
                    b = min(B * T, a + chunk)
                    zc = z2[a:b].float()
                    acc[a:b] = zc - torch.logsumexp(zc, dim=-1, keepdim=True) + lw
            else:
                for a in range(0, B * T, chunk):
                    b = min(B * T, a + chunk)
                    zc = z2[a:b].float()
                    lp = zc - torch.logsumexp(zc, dim=-1, keepdim=True) + lw
                    acc[a:b] = torch.logaddexp(acc[a:b], lp)
            del z, z2
        return acc.view(B, T, -1)


def _load_member(family: str, mdir: str, tok: CopyTikTok, device: torch.device):
    if family == "hybrid_gau":
        with open(os.path.join(mdir, "config.json"), "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        mcfg = raw_cfg["model"] if "model" in raw_cfg and isinstance(raw_cfg["model"], dict) else raw_cfg
        net = HM.MHGAU(mcfg).to(device)
        pt_p = os.path.join(mdir, "weights.pt")
        if not os.path.isfile(pt_p):
            pt_p = os.path.join(mdir, "model.pt")
        sd = torch.load(pt_p, map_location=device, weights_only=True)
        net.load_state_dict(sd, strict=True)
        net.eval()
        ctx = int(mcfg.get("seq_len", 32768))
        return HM._M(net, tok, device, ctx), ctx
    if family == "qwen3_plus":
        pt_p = os.path.join(mdir, "weights.pt")
        if not os.path.isfile(pt_p):
            pt_p = os.path.join(mdir, "model.pt")
        net = QM._load_one(os.path.join(mdir, "config.json"), pt_p, device)
        ctx = int(net.c.get("seq_len", 32768))
        return QM._M(net, tok, device, ctx), ctx
    raise ValueError(f"Unknown member family: {family!r}")


def load(out_dir: str, device):
    dev = torch.device(device)
    tok_p = os.path.join(out_dir, "copy_tokenizer.json")
    if not os.path.isfile(tok_p):
        tok_p = os.path.join(out_dir, "custom_tok.json")
    tok = CopyTikTok.load(tok_p)

    ens_p = os.path.join(out_dir, "ensemble.json")
    if os.path.isfile(ens_p):
        with open(ens_p, "r", encoding="utf-8") as f:
            ens = json.load(f)
        members = []
        weights = []
        ctx = int(ens.get("seq_len", 32768))
        for m_info in ens["members"]:
            fam = str(m_info.get("family", "qwen3_plus"))
            mdir = os.path.join(out_dir, m_info["dir"])
            m_wrap, m_ctx = _load_member(fam, mdir, tok, dev)
            members.append(m_wrap)
            weights.append(float(m_info.get("weight", 1.0)))
            ctx = min(ctx, m_ctx)
        if "weights" in ens and ens["weights"] is not None:
            weights = [float(x) for x in ens["weights"]]
        return _CrossFamilyK2M(members, weights, tok, dev, ctx)

    # Single-member fallback
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    fam = "hybrid_gau" if ("model" in cfg and isinstance(cfg["model"], dict)) or ("short_window" in cfg) else "qwen3_plus"
    m_wrap, _ = _load_member(fam, out_dir, tok, dev)
    return m_wrap
