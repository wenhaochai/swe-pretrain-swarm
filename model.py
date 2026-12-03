"""Pure-Static Cross-Family Ensemble (`Inkling 2 Mini` + `MHGAU`, Group B `sr-35/exp17`).

Strictly causal, strictly stateless (`test_time_adaptation=false`), zero external cache/TTA modules.
Loads sibling `inkling_model.py` and `mhgau_model.py` via `spec_from_file_location` (safe under `python3 -I`).
Blends member distributions in exact probability space (`logsumexp(log(w_k) + log_softmax(logits_k * inv_tau_k))`)
with optional strictly-causal post-blend static `id_inv_tau[ids[t]]` and static `eb_resbias`.
"""
import importlib.util
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_MOD_CACHE = {}


def _load_sibling(name: str):
    if name in _MOD_CACHE:
        return _MOD_CACHE[name]
    path = os.path.join(_HERE, f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_exp17_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MOD_CACHE[name] = mod
    return mod


class _EnsembleM:
    """Strictly causal, strictly stateless cross-family probability-mixture ensemble."""

    def __init__(
        self,
        members,
        weights,
        member_inv_taus,
        tok,
        device,
        context: int,
        eb_resbias=None,
        id_inv_tau=None,
        blend_inv_tau: float = 1.0,
    ):
        self.members = list(members)
        self.tok = tok
        self.device = torch.device(device)
        self.context = int(context)
        self.bos_id = None
        self.eos_id = int(getattr(self.members[0], "eos_id", 128001))
        self._is_custom = hasattr(tok, "token_offsets")

        w = [max(1e-6, float(x)) for x in weights]
        w_sum = sum(w)
        self.weights = [x / w_sum for x in w]
        self.log_weights = [math.log(x) for x in self.weights]
        self.member_inv_taus = [float(t) for t in member_inv_taus]
        self.blend_inv_tau = float(blend_inv_tau)

        self.eb_resbias = (
            torch.as_tensor(eb_resbias, dtype=torch.float32, device=self.device).contiguous()
            if eb_resbias is not None
            else None
        )
        self.id_inv_tau = (
            torch.as_tensor(id_inv_tau, dtype=torch.float32, device=self.device).contiguous()
            if id_inv_tau is not None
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
    def logits(self, ids):
        ids_dev = ids.to(self.device, dtype=torch.long)
        B, T = ids_dev.shape
        assert T <= self.context, f"Sequence length {T} exceeds context {self.context}"
        N = B * T
        log_mix = None
        chunk = 4096

        for m, lw, inv_tau in zip(self.members, self.log_weights, self.member_inv_taus):
            lg = m.logits(ids_dev).reshape(N, -1)
            V = lg.shape[-1]
            if log_mix is None:
                log_mix = torch.empty((N, V), dtype=torch.float32, device=self.device)
                for i in range(0, N, chunk):
                    c = lg[i : i + chunk].float()
                    if inv_tau != 1.0:
                        c = c * inv_tau
                    log_mix[i : i + chunk] = F.log_softmax(c, dim=-1) + lw
            else:
                for i in range(0, N, chunk):
                    c = lg[i : i + chunk].float()
                    if inv_tau != 1.0:
                        c = c * inv_tau
                    lp = F.log_softmax(c, dim=-1) + lw
                    log_mix[i : i + chunk] = torch.logaddexp(log_mix[i : i + chunk], lp)
            del lg

        if self.blend_inv_tau != 1.0 or self.id_inv_tau is not None or self.eb_resbias is not None:
            ids_flat = ids_dev.reshape(N)
            for i in range(0, N, chunk):
                c = log_mix[i : i + chunk]
                if self.blend_inv_tau != 1.0:
                    c = c * self.blend_inv_tau
                if self.id_inv_tau is not None:
                    s = self.id_inv_tau.index_select(0, ids_flat[i : i + chunk]).unsqueeze(-1)
                    c = c * s
                if self.eb_resbias is not None:
                    c = c + self.eb_resbias
                log_mix[i : i + chunk] = c

        return log_mix.view(B, T, -1)


def load(out_dir: str, device):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ink_mod = _load_sibling("inkling_model")
    if not bool(cfg.get("ensemble", False)):
        arch = cfg.get("arch", "inkling")
        if arch == "mhgau":
            return _load_sibling("mhgau_model").load(out_dir, dev)
        return ink_mod.load(out_dir, dev)

    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = ink_mod.CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = ink_mod.resolve_tokenizer_path(
            os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", "")
        )
        tok = Tokenizer.from_file(tok_path)

    mhgau_mod = None
    members = []
    weights = []
    inv_taus = []
    for spec in cfg["members"]:
        arch = str(spec["arch"])
        mdir = os.path.join(out_dir, spec["subdir"])
        if arch == "inkling":
            m = ink_mod.load(mdir, dev, tok=tok)
        elif arch == "mhgau":
            if mhgau_mod is None:
                mhgau_mod = _load_sibling("mhgau_model")
            m = mhgau_mod.load(mdir, dev, tok=tok)
        else:
            raise ValueError(f"Unknown member arch: {arch}")
        members.append(m)
        weights.append(float(spec.get("weight", 1.0)))
        inv_taus.append(float(spec.get("inv_tau", 1.0)))

    eb_resbias = None
    id_inv_tau = None
    cal_path = os.path.join(out_dir, "cal.pt")
    if os.path.isfile(cal_path):
        cal = torch.load(cal_path, map_location=dev, weights_only=True)
        eb_resbias = cal.get("eb_resbias")
        id_inv_tau = cal.get("id_inv_tau")

    return _EnsembleM(
        members=members,
        weights=weights,
        member_inv_taus=inv_taus,
        tok=tok,
        device=dev,
        context=int(cfg.get("context", members[0].context)),
        eb_resbias=eb_resbias,
        id_inv_tau=id_inv_tau,
        blend_inv_tau=float(cfg.get("blend_inv_tau", 1.0)),
    )
