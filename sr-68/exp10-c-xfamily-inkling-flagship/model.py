"""Cross-family pure-static causal LM wrapper & loader (`Inkling2Mini` + `MHGAU`).

Strictly causal and stateless across windows and sessions (`test_time_adaptation = false`).
Supports calibrated Hybrid Linear + Log-Linear (PoE) log-probability ensembling across
heterogeneous architectures sharing a single `CopyTikTok` tokenizer.
"""

import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch
import torch.nn.functional as F

import inkling_model as IM
import mhgau_model as MM

CopyTikTok = IM.CopyTikTok
BOS_ID = IM.BOS_ID
EOS_ID = IM.EOS_ID


class _InklingMember:
    """Thin uniform inference adapter around `inkling_model.Inkling2Mini`."""

    def __init__(self, model: IM.Inkling2Mini, tok, device: torch.device, context: int):
        self.family = "inkling2"
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.vocab = int(model.c["vocab"])
        self._head_t = None
        self._head_t_key = None
        self._mm_fp32_out = None
        self._softcap = str(model.c.get("logit_softcap", "none")).lower()

    def eval(self):
        self.model.eval()
        return self

    @torch.no_grad()
    def compute_hidden(self, ids: torch.Tensor) -> torch.Tensor:
        cu, mx = IM.doc_boundaries(ids, eos_id=self.eos_id)
        return self.model.hidden(ids.reshape(-1), cu, mx)

    def get_head_t(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.model.lm_head.weight
        hs = getattr(self.model, "head_surface_rows", None)
        if hs is not None and hs.numel() > 0:
            key = (w.data_ptr(), w._version, dtype, hs.data_ptr(), hs._version)
            if self._head_t_key != key:
                w_fold = w.detach().clone()
                IM.LEX.fold_surface_rows_(w_fold, hs)
                self._head_t = w_fold.to(dtype).t().contiguous()
                self._head_t_key = key
            return self._head_t
        key = (w.data_ptr(), w._version, dtype)
        if self._head_t_key != key:
            self._head_t = w.detach().to(dtype).t().contiguous()
            self._head_t_key = key
        return self._head_t

    def get_head_bias(self):
        return getattr(self.model, "head_bias", None)

    def apply_logit_post(self, z_f32: torch.Tensor) -> torch.Tensor:
        if self._softcap == "tanh30":
            z_f32 = 30.0 * torch.tanh(z_f32 * (1.0 / 30.0))
        elif self._softcap == "asym23":
            z_f32 = 23.0 * torch.sigmoid((z_f32 + 5.0) * (1.0 / 7.5))
        hb = self.get_head_bias()
        if hb is not None:
            z_f32.add_(hb.float())
        return z_f32


class _MHGAUMember:
    """Thin uniform inference adapter around `mhgau_model.MHGAU`."""

    def __init__(self, model: MM.MHGAU, tok, device: torch.device, context: int):
        self.family = "mhgau"
        self._inner = MM._M(model, tok, device, context)
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.eos_id = int(self._inner.eos_id)
        self.context = int(context)
        self.vocab = int(model.c["vocab"])
        self._mm_fp32_out = None

    def eval(self):
        self.model.eval()
        return self

    @torch.no_grad()
    def compute_hidden(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        cu, _, pos_ids, doc_keep = MM.doc_boundaries_and_pos(ids, eos_id=self.eos_id)
        ids_flat = ids.reshape(-1)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        eot_id = self._inner.eot_id
        sink_local = (~doc_keep) | (ids_flat == eot_id) if eot_id >= 0 else (~doc_keep)
        cos = self._inner._rope[0].index_select(0, pos_ids)
        sin = self._inner._rope[1].index_select(0, pos_ids)
        return self.model.hidden(
            ids_flat, cos, sin, doc_keep, cu, max(1, T),
            log_pos=log_pos, sink_local=sink_local,
        )

    def get_head_t(self, dtype: torch.dtype) -> torch.Tensor:
        return self._inner._get_head_t(dtype)

    def apply_logit_post(self, z_f32: torch.Tensor) -> torch.Tensor:
        hb = getattr(self.model, "head_bias", None)
        if hb is not None:
            z_f32.add_(hb.float())
        return z_f32


class _CrossFamilyEnsembleM:
    """Stateless pure-static K-member cross-family causal log-probability mixture."""

    def __init__(
        self,
        members,
        weights,
        inv_temps,
        tok,
        device,
        context: int,
        beta_geo: float = 0.0,
        ens_id_inv_tau=None,
        member_id_inv_taus=None,
    ):
        assert len(members) >= 1
        self.members = list(members)
        w = [float(x) for x in weights]
        s = sum(w)
        self.weights = [x / s for x in w] if s > 0.0 else [1.0 / len(members)] * len(members)
        self.log_weights = [math.log(max(1e-12, x)) for x in self.weights]
        self.inv_temps = [float(x) for x in inv_temps]
        self.beta_geo = float(min(1.0, max(0.0, beta_geo)))
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(members[0].eos_id)
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)
        self.vocab = int(members[0].vocab)
        if ens_id_inv_tau is not None:
            t_vec = torch.as_tensor(ens_id_inv_tau, dtype=torch.float32, device=self.device).reshape(-1)
            assert t_vec.numel() == self.vocab, f"ens_id_inv_tau len {t_vec.numel()} != vocab {self.vocab}"
            self.ens_id_inv_tau = t_vec.contiguous()
        else:
            self.ens_id_inv_tau = None
        self.member_id_inv_taus = []
        for k in range(len(self.members)):
            mv = None
            if member_id_inv_taus is not None and k < len(member_id_inv_taus) and member_id_inv_taus[k] is not None:
                mv = torch.as_tensor(member_id_inv_taus[k], dtype=torch.float32, device=self.device).reshape(-1)
                assert mv.numel() == self.vocab, f"member_id_inv_taus[{k}] len {mv.numel()} != vocab {self.vocab}"
                mv = mv.contiguous()
            self.member_id_inv_taus.append(mv)

    @property
    def vocab_size(self) -> int:
        return self.vocab

    def eval(self):
        for m in self.members:
            m.eval()
        return self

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
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    @staticmethod
    def _project_chunk(m, h_chunk: torch.Tensor, W_t: torch.Tensor, out_buf: torch.Tensor) -> torch.Tensor:
        if m._mm_fp32_out is None:
            if h_chunk.is_cuda and h_chunk.dtype == torch.bfloat16:
                try:
                    torch.mm(h_chunk[:1], W_t, out=out_buf[:1], out_dtype=torch.float32)
                    m._mm_fp32_out = True
                except Exception:
                    m._mm_fp32_out = False
            else:
                m._mm_fp32_out = False
        if m._mm_fp32_out:
            torch.mm(h_chunk, W_t, out=out_buf, out_dtype=torch.float32)
        else:
            out_buf.copy_((h_chunk @ W_t).float())
        z = m.apply_logit_post(out_buf)
        if z is not out_buf:
            out_buf.copy_(z)
        return out_buf

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        N = B * T
        if N == 0:
            return torch.empty((B, T, self.vocab), dtype=torch.float32, device=self.device)

        chunk = 4096
        ids_flat = ids.reshape(-1)
        acc = torch.empty((N, self.vocab), dtype=torch.float32, device=self.device)
        buf = torch.empty((min(chunk, N), self.vocab), dtype=torch.float32, device=self.device)

        if self.beta_geo <= 0.0:
            for k, m in enumerate(self.members):
                h = m.compute_hidden(ids)
                W_t = m.get_head_t(h.dtype)
                inv_t = self.inv_temps[k]
                m_tau = self.member_id_inv_taus[k]
                log_wk = self.log_weights[k]
                for i in range(0, N, chunk):
                    j = min(N, i + chunk)
                    b_view = buf[: j - i]
                    self._project_chunk(m, h[i:j], W_t, b_view)
                    if m_tau is not None:
                        b_view.mul_(m_tau.index_select(0, ids_flat[i:j]).unsqueeze(-1))
                    elif inv_t != 1.0:
                        b_view.mul_(inv_t)
                    lp = F.log_softmax(b_view, dim=-1)
                    lp.add_(log_wk)
                    if k == 0:
                        acc[i:j].copy_(lp)
                    else:
                        torch.logaddexp(acc[i:j], lp, out=acc[i:j])
                del h
            if self.ens_id_inv_tau is not None:
                acc.mul_(self.ens_id_inv_tau.index_select(0, ids_flat).unsqueeze(-1))
            return acc.view(B, T, -1)

        # Hybrid linear + log-linear (PoE) mixture:
        # P_hyb = (1 - beta_geo) * sum_k w_k P_k + beta_geo * softmax(sum_k w_k log P_k)
        h_list = []
        W_list = []
        for m in self.members:
            h = m.compute_hidden(ids)
            h_list.append(h)
            W_list.append(m.get_head_t(h.dtype))

        use_lin = self.beta_geo < 1.0
        lin_buf = torch.empty((min(chunk, N), self.vocab), dtype=torch.float32, device=self.device) if use_lin else None
        geo_buf = torch.empty((min(chunk, N), self.vocab), dtype=torch.float32, device=self.device)
        log_b_lin = math.log(max(1e-12, 1.0 - self.beta_geo)) if use_lin else 0.0
        log_b_geo = math.log(max(1e-12, self.beta_geo))

        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            rows = j - i
            b_view = buf[:rows]
            g_view = geo_buf[:rows]
            l_view = lin_buf[:rows] if use_lin else None
            ids_c = ids_flat[i:j]
            for k, m in enumerate(self.members):
                self._project_chunk(m, h_list[k][i:j], W_list[k], b_view)
                m_tau = self.member_id_inv_taus[k]
                inv_t = self.inv_temps[k]
                if m_tau is not None:
                    b_view.mul_(m_tau.index_select(0, ids_c).unsqueeze(-1))
                elif inv_t != 1.0:
                    b_view.mul_(inv_t)
                lp = F.log_softmax(b_view, dim=-1)
                wk = self.weights[k]
                if k == 0:
                    g_view.copy_(lp).mul_(wk)
                    if use_lin:
                        l_view.copy_(lp).add_(self.log_weights[k])
                else:
                    g_view.add_(lp, alpha=wk)
                    if use_lin:
                        torch.logaddexp(l_view, lp + self.log_weights[k], out=l_view)
            geo_lp = F.log_softmax(g_view, dim=-1)
            if not use_lin:
                acc[i:j].copy_(geo_lp)
            else:
                torch.logaddexp(l_view + log_b_lin, geo_lp + log_b_geo, out=acc[i:j])
        del h_list, W_list
        if self.ens_id_inv_tau is not None:
            acc.mul_(self.ens_id_inv_tau.index_select(0, ids_flat).unsqueeze(-1))
        return acc.view(B, T, -1)


def load_member(out_dir: str, mem: dict, tok, device: torch.device):
    dev = torch.device(device)
    family = str(mem.get("family", "mhgau")).lower()
    mcfg = mem["model"]
    wpath = os.path.join(out_dir, mem["weights_file"])
    if family == "inkling2":
        with torch.device("meta"):
            mdl = IM.Inkling2Mini(mcfg)
        sd = torch.load(wpath, map_location=dev, weights_only=True)
        for k, v in list(sd.items()):
            if torch.is_tensor(v):
                if v.is_floating_point() and (v.device != dev or v.dtype != torch.float32 or not v.is_contiguous()):
                    sd[k] = v.to(device=dev, dtype=torch.float32).contiguous()
                elif (not v.is_floating_point()) and (v.device != dev or not v.is_contiguous()):
                    sd[k] = v.to(device=dev).contiguous()
        mdl.load_state_dict(sd, strict=True, assign=True)
        mdl.eval()
        if dev.type == "cuda":
            IM.prepare_bf16_eval(mdl)
        return _InklingMember(mdl, tok, dev, int(mcfg["seq_len"]))
    if family == "mhgau":
        with torch.device("meta"):
            mdl = MM.MHGAU(mcfg, init_weights=False)
        sd = torch.load(wpath, map_location=dev, weights_only=True)
        for k, v in list(sd.items()):
            if torch.is_tensor(v) and (v.device != dev or not v.is_contiguous()):
                sd[k] = v.to(device=dev).contiguous()
        mdl.load_state_dict(sd, strict=True, assign=True)
        mdl._const_one = torch.ones(1, dtype=torch.float32, device=dev)
        mdl._const_zero = torch.zeros(1, dtype=torch.float32, device=dev)
        mdl.eval()
        return _MHGAUMember(mdl, tok, dev, int(mcfg["seq_len"]))
    raise ValueError(f"Unknown member family: {family!r}")


def load(out_dir: str, device):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = IM.resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    ens_cfg = cfg.get("ensemble", None)
    if ens_cfg and len(ens_cfg.get("members", [])) >= 1:
        members = [load_member(out_dir, mem, tok, dev) for mem in ens_cfg["members"]]
        weights = ens_cfg.get("weights", [1.0 / len(members)] * len(members))
        inv_temps = ens_cfg.get("inv_temps", [1.0] * len(members))
        beta_geo = float(ens_cfg.get("beta_geo", 0.0))
        ctx = int(ens_cfg.get("seq_len", members[0].context))
        id_tau_vec = None
        id_tau_file = ens_cfg.get("ens_id_inv_tau_file", None)
        if id_tau_file:
            tpath = os.path.join(out_dir, str(id_tau_file))
            if os.path.isfile(tpath):
                id_tau_vec = torch.load(tpath, map_location=dev, weights_only=True)
        mem_tau_vecs = None
        mem_tau_files = ens_cfg.get("member_id_inv_tau_files", None)
        if isinstance(mem_tau_files, list) and len(mem_tau_files) == len(members):
            mem_tau_vecs = []
            for mf in mem_tau_files:
                if mf:
                    mp = os.path.join(out_dir, str(mf))
                    mem_tau_vecs.append(torch.load(mp, map_location=dev, weights_only=True) if os.path.isfile(mp) else None)
                else:
                    mem_tau_vecs.append(None)
        return _CrossFamilyEnsembleM(
            members, weights, inv_temps, tok, dev, ctx,
            beta_geo=beta_geo, ens_id_inv_tau=id_tau_vec, member_id_inv_taus=mem_tau_vecs,
        )

    family = str(cfg.get("family", "inkling2")).lower()
    if family == "mhgau":
        return MM.load(out_dir, dev)
    return IM.load(out_dir, dev)
