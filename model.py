"""Pure-static cross-family ensemble loader (Inkling 2 Mini Wide-12L HoloDual+Fourier + MHGAU Softcap).

Spec 8.2 strictly causal, strictly stateless inference (`test_time_adaptation = false`):
  - Loads heterogeneous members (`arch = "inkling_wide12"` or `"mhgau_softcap"`) under a shared
    `CopyTikTok` tokenizer (`custom_tok.json`).
  - Blends member log-probabilities in memory-bounded chunks (`4096` tokens) using:
      1. Per-member temperature `inv_tau_k = 1 / T_k` and simplex weights `w_k` (`sum w_k = 1`).
      2. Pure-static Hybrid Linear + Product-of-Experts (`beta_geo in [0, 1]`):
           lp_lin = logsumexp_k(log(w_k) + lp_k)
           lp_geo = log_softmax(sum_k w_k * lp_k)
           lp_hyb = logaddexp(log(1 - beta_geo) + lp_lin, log(beta_geo) + lp_geo)
      3. Optional 2-fold OOF-gated post-blend strictly-causal per-input-token temperature
         `id_inv_tau[ids[t]]` and static unigram residual bias `eb_resbias`.
  - Never touches `sys.modules[__name__]` (N6 isolated `spec_from_file_location` safe).
"""
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE and _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import inkling_model as IM
import mhgau_model as MM

CopyTikTok = IM.CopyTikTok
resolve_tokenizer_path = IM.resolve_tokenizer_path


def _load_member(spec: dict, out_dir: str, tok, device: torch.device):
    arch = str(spec.get("arch", "mhgau_softcap")).lower()
    subdir = spec.get("subdir")
    ckpt_rel = spec.get("checkpoint")
    if subdir:
        mdir = os.path.join(out_dir, subdir)
        cfg_path = os.path.join(mdir, "config.json")
        ckpt_path = os.path.join(mdir, "model.pt")
        with open(cfg_path, "r", encoding="utf-8") as f:
            mcfg = json.load(f)
        model_cfg = mcfg["model"] if "model" in mcfg else mcfg
    else:
        ckpt_path = os.path.join(out_dir, ckpt_rel)
        model_cfg = spec["model"]

    if arch in ("inkling_wide12", "inkling", "inkling_2_mini"):
        with torch.device("meta"):
            model = IM.Inkling2Mini(model_cfg)
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        for k, v in list(sd.items()):
            if torch.is_tensor(v) and (v.device != device or v.dtype != torch.float32 or not v.is_contiguous()):
                sd[k] = v.to(device=device, dtype=torch.float32).contiguous()
        model.load_state_dict(sd, strict=True, assign=True)
        if device.type == "cuda":
            model.prepare_cuda_eval()
        model.eval()
        return IM._M(model, tok, device, int(model_cfg["seq_len"]))
    return MM._load_single_member(model_cfg, ckpt_path, tok, device)


class _EnsembleM:
    """Pure-static strictly causal, strictly stateless cross-family ensemble."""

    def __init__(
        self,
        members: list,
        weights: list,
        inv_taus: list,
        tok,
        device: torch.device,
        context: int,
        beta_geo: float = 0.0,
        id_inv_tau: torch.Tensor = None,
        eb_resbias: torch.Tensor = None,
        chunk: int = 4096,
    ):
        self.members = list(members)
        K = len(self.members)
        assert K >= 1
        w = [max(1e-8, float(x)) for x in weights]
        s = sum(w)
        self.weights = [x / s for x in w]
        self.log_weights = [math.log(x) for x in self.weights]
        self.inv_taus = [max(0.1, float(x)) for x in inv_taus]
        self.beta_geo = min(max(float(beta_geo), 0.0), 1.0)
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)
        self.chunk = max(256, int(chunk))
        self.id_inv_tau = (
            id_inv_tau.to(device=self.device, dtype=torch.float32).contiguous()
            if id_inv_tau is not None
            else None
        )
        self.eb_resbias = (
            eb_resbias.to(device=self.device, dtype=torch.float32).contiguous()
            if eb_resbias is not None
            else None
        )

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode(list(ids), skip_special_tokens=False)

    @torch.no_grad()
    def _member_logits_2d(self, m, ids_2d: torch.Tensor) -> torch.Tensor:
        out = m.logits(ids_2d)
        if out.dim() == 3:
            out = out[0]
        return out

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        squeeze = ids.dim() == 1
        ids_2d = ids.unsqueeze(0) if squeeze else ids
        B, T = ids_2d.shape
        if B != 1:
            outs = [self.logits(ids_2d[b : b + 1]) for b in range(B)]
            return torch.cat(outs, dim=0)

        ids_dev = ids_2d.to(self.device)
        K = len(self.members)
        raw_list = [self._member_logits_2d(m, ids_dev) for m in self.members]
        V = int(raw_list[0].shape[-1])
        out = torch.empty((T, V), device=self.device, dtype=torch.float32)

        use_geo = (K >= 2) and (self.beta_geo > 1e-7)
        use_lin = (not use_geo) or (self.beta_geo < 1.0 - 1e-7)
        log_1mb = math.log(max(1e-12, 1.0 - self.beta_geo)) if (use_geo and use_lin) else 0.0
        log_b = math.log(max(1e-12, self.beta_geo)) if (use_geo and use_lin) else 0.0
        ids_1d = ids_dev[0]

        for i in range(0, T, self.chunk):
            j = min(T, i + self.chunk)
            acc_lin = None
            acc_geo = None
            for k in range(K):
                lg = raw_list[k][i:j].float()
                it = self.inv_taus[k]
                if abs(it - 1.0) > 1e-6:
                    lg.mul_(it)
                lse = torch.logsumexp(lg, dim=-1, keepdim=True)
                lg.sub_(lse)
                del lse
                if use_lin:
                    lp_w = lg + self.log_weights[k]
                    if acc_lin is None:
                        acc_lin = lp_w
                    else:
                        torch.logaddexp(acc_lin, lp_w, out=acc_lin)
                        del lp_w
                if use_geo:
                    if acc_geo is None:
                        acc_geo = lg.mul_(self.weights[k])
                    else:
                        acc_geo.add_(lg, alpha=self.weights[k])
                        del lg
                else:
                    del lg

            if use_geo:
                lp_geo = F.log_softmax(acc_geo, dim=-1)
                del acc_geo
                if use_lin:
                    acc_lin.add_(log_1mb)
                    lp_geo.add_(log_b)
                    torch.logaddexp(acc_lin, lp_geo, out=acc_lin)
                    del lp_geo
                    blend = acc_lin
                else:
                    blend = lp_geo
            else:
                blend = acc_lin

            if self.id_inv_tau is not None:
                tok_i = ids_1d[i:j].clamp(0, self.id_inv_tau.numel() - 1)
                blend.mul_(self.id_inv_tau.index_select(0, tok_i).unsqueeze(-1))
            if self.eb_resbias is not None:
                blend.add_(self.eb_resbias.unsqueeze(0))
            out[i:j] = blend
            del blend

        del raw_list
        return out if squeeze else out.unsqueeze(0)


def load(out_dir: str, device):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    members_cfg = cfg.get("members")
    if not members_cfg:
        arch = str((cfg.get("model") or {}).get("arch", "mhgau_softcap")).lower()
        if arch in ("inkling_wide12", "inkling", "inkling_2_mini"):
            return IM.load(out_dir, dev)
        return MM.load(out_dir, dev)

    loaded = [_load_member(mc, out_dir, tok, dev) for mc in members_cfg]
    ens = cfg.get("ensemble") or {}
    weights = ens.get("weights") or [float(mc.get("weight", 1.0)) for mc in members_cfg]
    if "inv_taus" in ens:
        inv_taus = [float(x) for x in ens["inv_taus"]]
    elif "temps" in ens:
        inv_taus = [1.0 / max(0.1, float(x)) for x in ens["temps"]]
    else:
        inv_taus = [1.0 / max(0.1, float(mc.get("temperature", 1.0))) for mc in members_cfg]
    beta_geo = float(ens.get("beta_geo", 0.0))
    ctx = int(cfg.get("context", min(int(m.context) for m in loaded)))

    id_inv_tau = None
    eb_resbias = None
    cal_path = os.path.join(out_dir, "cal.pt")
    if os.path.isfile(cal_path):
        cal = torch.load(cal_path, map_location=dev, weights_only=True)
        if "id_inv_tau" in cal and cal["id_inv_tau"] is not None:
            id_inv_tau = cal["id_inv_tau"]
        if "eb_resbias" in cal and cal["eb_resbias"] is not None:
            eb_resbias = cal["eb_resbias"]

    return _EnsembleM(
        loaded,
        weights=weights,
        inv_taus=inv_taus,
        tok=tok,
        device=dev,
        context=ctx,
        beta_geo=beta_geo,
        id_inv_tau=id_inv_tau,
        eb_resbias=eb_resbias,
    )
