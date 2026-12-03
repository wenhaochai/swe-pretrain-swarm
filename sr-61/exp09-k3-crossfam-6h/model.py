"""Unified Cross-Family Pure-Static Causal LM & Ensemble Scoring Interface (`Inkling2Mini-Hydra` + `MHGAU`).

Supports any `K >= 1` pure-static ensemble mixing:
  - `arch_family = "inkling_hydra"`: 1-Pass Inkling 2 Mini + Canonical-Surface HydraMem + Block-6 AttnRes +
    SublayerScale + LexSym + Canon-D + Smear + DenseVE + DualSurface + BurstClamp + Args-Bias LSE0
  - `arch_family = "mhgau"`: Hopper SM90 Inter-Layer Fused Holo-PPM* + AtomBridge + LexMix-V + IsoCTW
    Hybrid Copy-GAU+SwiGLU + DualSurface + BurstClamp + Args-Bias LSE0

Strictly stateless (`test_time_adaptation: false`), strictly causal, zero cross-window state,
and bitwise-clean CUDA BF16 eval precast for minimal `score_seconds`.
"""
import json
import math
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
import torch.nn.functional as F

import inkling_model as IM
import gau_model as GM
import lexical as LEX

# Shared tokenizer & boundary re-exports used by train.py, train_member.py, and ensemble_calib.py
BOS_ID = IM.BOS_ID
EOS_ID = IM.EOS_ID
ISO_HOMO_COPY_BPE_PAT = IM.ISO_HOMO_COPY_BPE_PAT
CONFIG = IM.CONFIG
GAU_CONFIG = GM.GAU_CONFIG
_HAS_TRITON = IM._HAS_TRITON
CopyTikTok = IM.CopyTikTok
Inkling2Mini = IM.Inkling2Mini
MHGAU = GM.MHGAU
doc_boundaries = IM.doc_boundaries
doc_boundaries_and_pos_np = IM.doc_boundaries_and_pos_np
build_transducer_conjugate_tables = IM.build_transducer_conjugate_tables
resolve_tokenizer_path = IM.resolve_tokenizer_path


def arch_family_of(mcfg: dict) -> str:
    fam = str(mcfg.get("arch_family", mcfg.get("arch", "inkling_hydra"))).lower()
    if fam in ("mhgau", "gau", "gau++"):
        return "mhgau"
    return "inkling_hydra"


def build_member_model(mcfg: dict):
    fam = arch_family_of(mcfg)
    if fam == "mhgau":
        return GM.MHGAU(mcfg)
    return IM.Inkling2Mini(mcfg)


def compile_blocks(**kw):
    IM.compile_blocks(**kw)
    GM.compile_blocks(**kw)


def disable_compile():
    IM._SLIDE_PRE = IM._sliding_attn_pre
    IM._FULL_PRE = IM._full_attn_pre
    IM._ATTN_POST = IM._attn_out_and_sconv
    IM._MLP_POST = IM._mlp_and_sconv
    IM._MLP_POST_NORMED = IM._mlp_and_sconv_normed
    IM._MSG_GATE = IM._msg_gate_fn
    GM._PRE = GM.gau_pre
    GM._POST = GM.gau_post


_INKLING_BF16_EVAL_SUFFIXES = (
    ".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".ve_proj.weight", ".ve_gate",
    ".o_gate_proj.weight", ".o_proj.weight", ".sink_proj.weight", ".rel_linear.weight",
    ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight", "hydra.proj.weight",
)


def load_member_model(mcfg: dict, sd: dict, device: torch.device, tok=None):
    fam = arch_family_of(mcfg)
    if fam == "mhgau":
        return GM.load_gau_member(mcfg, sd, device)
    with torch.device("meta"):
        m = IM.Inkling2Mini(mcfg)
    use_bf16_precast = (device.type == "cuda")
    for k, v in list(sd.items()):
        if torch.is_tensor(v):
            tgt_dt = torch.bfloat16 if (use_bf16_precast and k.endswith(_INKLING_BF16_EVAL_SUFFIXES)) else torch.float32
            if v.device != device or v.dtype != tgt_dt or not v.is_contiguous():
                sd[k] = v.to(device=device, dtype=tgt_dt).contiguous()
    m.load_state_dict(sd, strict=True, assign=True)
    if m.hydra is not None and bool(mcfg.get("use_hydra_canon", False)):
        V = int(mcfg["vocab"])
        if isinstance(tok, CopyTikTok):
            _, _, canon_lut_np, _ = build_transducer_conjugate_tables(tok, V)
            m.set_hydra_canon_lut(torch.as_tensor(canon_lut_np, dtype=torch.long, device=device))
        else:
            m.set_hydra_canon_lut(torch.arange(V, dtype=torch.long, device=device))
    m.eval()
    return m


@torch.no_grad()
def member_row_logits(model, ids_1d: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Compute `[T, V]` FP32 logits for one member on a 1D token window (used by ensemble_calib.py)."""
    ids_2d = ids_1d.unsqueeze(0)
    cu, mx = doc_boundaries(ids_2d, eos_id=eos_id)
    h = model.hidden(ids_1d, cu, mx)
    W = model.lm_head.weight
    if getattr(model, "head_surface_rows", None) is not None and model.head_surface_rows.numel() > 0:
        W = LEX.compose_vocab(W, model.head_surface_rows)
    W_t = W.detach().to(h.dtype).t().contiguous()
    eb = model.effective_bias()
    bias_f = eb.detach().float() if eb is not None else None
    use_sc = bool(model.c.get("logit_softcap", False))
    N = h.shape[0]
    out = torch.empty((N, W_t.shape[1]), dtype=torch.float32, device=h.device)
    for i in range(0, N, 4096):
        j = min(N, i + 4096)
        lg = (h[i:j] @ W_t).float()
        if bias_f is not None:
            lg.add_(bias_f)
        if use_sc:
            lg = GM.apply_logit_softcap(lg)
        out[i:j] = lg
    return out


class _CrossFamEnsemble:
    """Pure-static cross-family single or `K`-member ensemble wrapper implementing the `nanotb.score` contract."""

    def __init__(self, tok, device: torch.device, context: int, lazy_spec=None, models=None,
                 ens_weights=None, ens_temps=None, ens_beta_geo: float = 0.0, ens_id_inv_tau=None,
                 member_id_inv_taus=None, eos_id: int = EOS_ID):
        self.tok = tok
        self._is_custom = isinstance(tok, CopyTikTok)
        self.device = device
        self.bos_id = None
        self.context = int(context)
        self.eos_id = int(eos_id)
        self._lazy_spec = lazy_spec
        self._loaded = False
        self.models = []
        self.ens_weights = []
        self.ens_log_w = []
        self.ens_temps = []
        self.ens_beta_geo = float(ens_beta_geo)
        self.member_id_inv_taus = []
        self.ens_id_inv_tau = None
        self._w_t_caches = []
        self._w_t_keys = []
        self._mm_fp32_out = None
        if models is not None:
            self._bind(models, ens_weights, ens_temps, ens_beta_geo, ens_id_inv_tau, member_id_inv_taus)

    def _bind(self, models, ens_weights, ens_temps, ens_beta_geo, ens_id_inv_tau=None, member_id_inv_taus=None):
        self.models = list(models)
        K = len(self.models)
        V = int(self.models[0].c["vocab"])
        w = [1.0 / K] * K if not ens_weights else [float(x) for x in ens_weights]
        sw = sum(w) or 1.0
        self.ens_weights = [x / sw for x in w]
        self.ens_log_w = [math.log(max(1e-12, x)) for x in self.ens_weights]
        self.ens_temps = [1.0] * K if not ens_temps else [float(x) for x in ens_temps]
        self.ens_beta_geo = float(ens_beta_geo)
        m_its = []
        for i in range(K):
            raw_v = member_id_inv_taus[i] if (member_id_inv_taus is not None and i < len(member_id_inv_taus)) else None
            if raw_v is not None:
                t_m = torch.as_tensor(raw_v, dtype=torch.float32, device=self.device).contiguous()
                m_its.append(t_m if t_m.numel() == V else None)
            else:
                m_its.append(None)
        self.member_id_inv_taus = m_its
        if ens_id_inv_tau is not None:
            t_it = torch.as_tensor(ens_id_inv_tau, dtype=torch.float32, device=self.device).contiguous()
            self.ens_id_inv_tau = t_it if t_it.numel() == V else None
        else:
            self.ens_id_inv_tau = None
        self._w_t_caches = [None] * K
        self._w_t_keys = [None] * K
        self.eos_id = int(self.models[0].c["eos_id"])
        self._loaded = True

    def _ensure_loaded(self):
        if self._loaded or self._lazy_spec is None:
            return
        out_dir, cfg = self._lazy_spec
        models, weights, temps, member_its = [], [], [], []
        id_inv_tau = None
        if "ensemble" in cfg and isinstance(cfg["ensemble"], list) and len(cfg["ensemble"]) > 0:
            for entry in cfg["ensemble"]:
                sd = torch.load(os.path.join(out_dir, entry["model_file"]), map_location=self.device, weights_only=True)
                m = load_member_model(entry["model"], sd, self.device, tok=self.tok)
                models.append(m)
                weights.append(float(entry.get("weight", 1.0)))
                temps.append(float(entry.get("temp", 1.0)))
                m_it_file = entry.get("id_inv_tau_file")
                m_it = None
                if m_it_file:
                    m_it_path = os.path.join(out_dir, str(m_it_file))
                    if os.path.isfile(m_it_path):
                        m_it = torch.load(m_it_path, map_location=self.device, weights_only=True)
                member_its.append(m_it)
            beta_geo = float(cfg.get("ens_beta_geo", 0.0))
            it_file = cfg.get("ens_id_inv_tau_file")
            if it_file:
                it_path = os.path.join(out_dir, str(it_file))
                if os.path.isfile(it_path):
                    id_inv_tau = torch.load(it_path, map_location=self.device, weights_only=True)
        else:
            sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=self.device, weights_only=True)
            m = load_member_model(cfg["model"], sd, self.device, tok=self.tok)
            models = [m]
            weights = [1.0]
            temps = [1.0]
            member_its = [None]
            beta_geo = 0.0
        self._bind(models, weights, temps, beta_geo, id_inv_tau, member_its)

    def eval(self):
        if self._loaded:
            for m in self.models:
                m.eval()
        return self

    def _get_head_t(self, m_idx: int, dtype: torch.dtype) -> torch.Tensor:
        m = self.models[m_idx]
        W = m.lm_head.weight
        if getattr(m, "head_surface_rows", None) is not None and m.head_surface_rows.numel() > 0:
            return LEX.compose_vocab(W, m.head_surface_rows).to(dtype).t().contiguous()
        key = (W.data_ptr(), -1 if W.is_inference() else int(W._version), dtype, W.device)
        if self._w_t_caches[m_idx] is None or self._w_t_keys[m_idx] != key:
            self._w_t_caches[m_idx] = W.detach().to(dtype).t().contiguous()
            self._w_t_keys[m_idx] = key
        return self._w_t_caches[m_idx]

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

    def _proj_chunk(self, h_c: torch.Tensor, W_t: torch.Tensor, out_buf: torch.Tensor):
        if self._mm_fp32_out is None:
            if h_c.is_cuda and h_c.dtype == torch.bfloat16:
                try:
                    torch.mm(h_c[:1], W_t, out=out_buf[:1], out_dtype=torch.float32)
                    self._mm_fp32_out = True
                except Exception:
                    self._mm_fp32_out = False
            else:
                self._mm_fp32_out = False
        if self._mm_fp32_out:
            torch.mm(h_c, W_t, out=out_buf, out_dtype=torch.float32)
        else:
            out_buf.copy_((h_c @ W_t).float())

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        self._ensure_loaded()
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        K = len(self.models)
        V = int(self.models[0].c["vocab"])
        N_tot = B * T
        if N_tot == 0:
            return torch.empty((B, T, V), dtype=torch.float32, device=self.device)

        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        ids_flat = ids.reshape(-1)

        if K == 1:
            m = self.models[0]
            h = m.hidden(ids_flat, cu, mx)
            W_t = self._get_head_t(0, h.dtype)
            eb = m.effective_bias()
            bias_f = eb.detach().float() if eb is not None else None
            use_sc = bool(m.c.get("logit_softcap", False))
            tau_0 = self.ens_temps[0]
            mit_0 = self.member_id_inv_taus[0] if self.member_id_inv_taus else None
            out = torch.empty((N_tot, V), dtype=torch.float32, device=self.device)
            for i0 in range(0, N_tot, 4096):
                i1 = min(N_tot, i0 + 4096)
                buf = out[i0:i1]
                self._proj_chunk(h[i0:i1], W_t, buf)
                if bias_f is not None:
                    buf.add_(bias_f)
                if use_sc:
                    buf.copy_(GM.apply_logit_softcap(buf))
                if mit_0 is not None:
                    buf.mul_(mit_0[ids_flat[i0:i1]][:, None])
                if abs(tau_0 - 1.0) > 1e-6:
                    buf.mul_(tau_0)
                if self.ens_id_inv_tau is not None:
                    buf.mul_(self.ens_id_inv_tau[ids_flat[i0:i1]][:, None])
            return out.view(B, T, V)

        hs, Wts, biases, use_scs = [], [], [], []
        for m_i, m in enumerate(self.models):
            h_m = m.hidden(ids_flat, cu, mx)
            hs.append(h_m)
            Wts.append(self._get_head_t(m_i, h_m.dtype))
            eb = m.effective_bias()
            biases.append(eb.detach().float() if eb is not None else None)
            use_scs.append(bool(m.c.get("logit_softcap", False)))

        out = torch.empty((N_tot, V), dtype=torch.float32, device=self.device)
        beta_geo = self.ens_beta_geo
        lg_tmp = torch.empty((min(4096, N_tot), V), dtype=torch.float32, device=self.device)
        for i0 in range(0, N_tot, 4096):
            i1 = min(N_tot, i0 + 4096)
            chunk_n = i1 - i0
            chunk_ids = ids_flat[i0:i1]
            acc_lin = None
            acc_poe = None
            for m_i in range(K):
                buf = lg_tmp[:chunk_n]
                self._proj_chunk(hs[m_i][i0:i1], Wts[m_i], buf)
                if biases[m_i] is not None:
                    buf.add_(biases[m_i])
                if use_scs[m_i]:
                    buf.copy_(GM.apply_logit_softcap(buf))
                mit_m = self.member_id_inv_taus[m_i]
                if mit_m is not None:
                    buf.mul_(mit_m[chunk_ids][:, None])
                tau_m = self.ens_temps[m_i]
                if abs(tau_m - 1.0) > 1e-6:
                    buf.mul_(tau_m)
                lp_c = F.log_softmax(buf, dim=-1)
                if beta_geo > 0.0:
                    if acc_poe is None:
                        acc_poe = lp_c * self.ens_weights[m_i]
                    else:
                        acc_poe.add_(lp_c, alpha=self.ens_weights[m_i])
                if beta_geo < 1.0:
                    lp_w = (lp_c + self.ens_log_w[m_i]) if beta_geo > 0.0 else lp_c.add_(self.ens_log_w[m_i])
                    acc_lin = lp_w if acc_lin is None else torch.logaddexp(acc_lin, lp_w)
            if beta_geo <= 0.0:
                row_out = acc_lin
            elif beta_geo >= 1.0:
                row_out = acc_poe
            else:
                row_out = acc_lin.mul_(1.0 - beta_geo).add_(acc_poe, alpha=beta_geo)
            if self.ens_id_inv_tau is not None:
                row_out.mul_(self.ens_id_inv_tau[chunk_ids][:, None])
            out[i0:i1] = row_out
        return out.view(B, T, V)


def load(out_dir: str, device, num_passes=None):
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

    if "ensemble" in cfg and isinstance(cfg["ensemble"], list) and len(cfg["ensemble"]) > 0:
        primary_cfg = cfg["ensemble"][0]["model"]
    else:
        primary_cfg = cfg["model"]
    context = int(primary_cfg.get("seq_len", 32768))
    eos_id = int(primary_cfg.get("eos_id", EOS_ID))
    return _CrossFamEnsemble(tok, dev, context, lazy_spec=(out_dir, cfg), eos_id=eos_id)
