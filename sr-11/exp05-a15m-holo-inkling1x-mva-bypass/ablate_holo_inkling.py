"""Controlled 2-seed x 5-arm strictly repo-disjoint `/data/train` CPU ablation (`0` `/data/dev` access).

Tests at exact iso-trunk-parameters (`~2.83M` non-embed trunk params, `D=256, L=4, H=4, hd=64, T=512`):
  - Arm 0 (`inkling1x_gqa4_sconv`): Unlooped Inkling-1x (`KV=1` 4:1 GQA, `I=704`) + 4-tap K/V ShortConv + Full DocRoPE-64
  - Arm 1 (`inkling1x_mva_sconv`):  Unlooped Inkling-1x (`KV=4` 1:1 MVA, `I=576`) + 4-tap K/V ShortConv + Full DocRoPE-64
  - Arm 2 (`holo_inkling1x`):       Unlooped Holo-Inkling-1x (`KV=4`, `I=580`) + Partial DocRoPE-32 + All-Layer Holo-PPM*-32
                                    + Untied-VE AtomBridge + 1-Hop KeyShift + LexSym + LexMix-V (NO GAU, NO W_ve GEMM)
  - Arm 3 (`gated_holo_inkling1x`): Arm 2 + 1x Output Gate & Diagonal Bypass `2*sigmoid(W_u x) * (av + beta * v)` (`I=452`)
  - Arm 4 (`mhgau_hybrid_ctrl`):    Exact `sr-26/exp04` MHGAU-Hybrid (`g_u=2` 2x GAU + W_ve + Sandwich Norm + Holo-PPM* + IsoCTW + SwiGLU `I=172`)
"""
import collections
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, "/workspace/exp04")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data_pipeline as DP
import inkling_attnres as AR
import lexical as LEX
import model as M

ARGS_STR_RE = re.compile(
    r'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


def load_repo_disjoint_dataset(n_scan_sessions: int = 700, target_vocab: int = 8192, seq_len: int = 512):
    t0 = time.perf_counter()
    train_dir = "/data/train"
    tok_path = "/data/tokenizer/tokenizer.json"
    src_offs = np.load(os.path.join(train_dir, "offsets.npy"), mmap_mode="r")
    src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    src_dec = DP.SourceDecoder(tok_path)

    n_use = min(int(n_scan_sessions), len(src_offs))
    repos = []
    with gzip.open(os.path.join(train_dir, "sessions.jsonl.gz"), "rt", encoding="utf-8") as f:
        for i in range(n_use):
            line = f.readline()
            if not line:
                break
            d = json.loads(line)
            rk = str(d.get("repo_key") or d.get("repo") or f"unknown_{i}")
            repos.append(rk)
    n_use = len(repos)

    train_idx = []
    val_idx = []
    train_repos = set()
    val_repos = set()
    for i, rk in enumerate(repos):
        h = int.from_bytes(hashlib.blake2b(rk.encode("utf-8"), digest_size=4).digest(), "little")
        if (h % 4) == 0:
            val_idx.append(i)
            val_repos.add(rk)
        else:
            train_idx.append(i)
            train_repos.add(rk)
    assert train_repos.isdisjoint(val_repos), "Repo leak between train and val!"

    # Fit 8K IsoHomoCopyTikTok BPE strictly on train_idx (val_idx + rest excluded!)
    excl = set(range(len(src_offs))) - set(train_idx)
    ctok = DP.fit_copy_tokenizer(
        src_toks=src_toks,
        src_offs=src_offs,
        src_dec=src_dec,
        target_vocab=target_vocab,
        fit_docs=256,
        seed=1337,
        exclude_src_set=excl,
        slice_toks=4096,
        max_mb=16.0,
        tc_frac=0.10,
        use_sys_body_tokens=True,
    )

    def encode_with_arg_mask(indices, max_windows: int):
        flat_ids = []
        flat_arg_mask = []
        flat_arg_bytes = []
        for idx in indices:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            if shi - slo <= 8:
                continue
            # Focus on windows containing tool calls so every eval batch measures real <tool_args>
            s, has_bos, has_eos = src_dec.decode_body(src_toks, slo, min(shi, slo + 24576))
            if not s or "<tool_call>" not in s:
                continue
            arg_spans = [m.span(1) for m in ARGS_STR_RE.finditer(s)]
            if not arg_spans:
                continue
            body_ids = ctok.encode(s)
            body_offs = ctok.token_offsets(s)
            n_b = len(body_ids)
            is_arg = np.zeros(n_b, dtype=np.bool_)
            arg_b = np.zeros(n_b, dtype=np.float32)
            # Mark tokens overlapping each JSON arguments span & attribute exact UTF-8 span bytes
            sp_i = 0
            n_sp = len(arg_spans)
            for ti in range(n_b):
                clo, chi = body_offs[ti]
                while sp_i < n_sp and arg_spans[sp_i][1] <= clo:
                    sp_i += 1
                if sp_i < n_sp and chi > arg_spans[sp_i][0] and clo < arg_spans[sp_i][1]:
                    is_arg[ti] = True
                    lo_clip = max(clo, arg_spans[sp_i][0])
                    hi_clip = min(chi, arg_spans[sp_i][1])
                    if hi_clip > lo_clip:
                        arg_b[ti] = float(len(s[lo_clip:hi_clip].encode("utf-8")))

            if has_bos:
                flat_ids.append(ctok.bos_id)
                flat_arg_mask.append(False)
                flat_arg_bytes.append(0.0)
            flat_ids.extend(body_ids)
            flat_arg_mask.extend(is_arg.tolist())
            flat_arg_bytes.extend(arg_b.tolist())
            if has_eos:
                flat_ids.append(ctok.eos_id)
                flat_arg_mask.append(False)
                flat_arg_bytes.append(0.0)
            if len(flat_ids) >= (max_windows * (seq_len + 1)):
                break

        ids_np = np.asarray(flat_ids, dtype=np.int64)
        mask_np = np.asarray(flat_arg_mask, dtype=np.bool_)
        bytes_np = np.asarray(flat_arg_bytes, dtype=np.float32)
        # Keep windows that contain at least 16 <tool_args> target tokens
        xs, ys, ms, bs = [], [], [], []
        stride = seq_len
        for start in range(0, len(ids_np) - seq_len - 1, stride):
            y_m = mask_np[start + 1 : start + seq_len + 1]
            if int(y_m.sum()) >= 16:
                xs.append(ids_np[start : start + seq_len])
                ys.append(ids_np[start + 1 : start + seq_len + 1])
                ms.append(y_m)
                bs.append(bytes_np[start + 1 : start + seq_len + 1])
                if len(xs) >= max_windows:
                    break
        return (
            torch.tensor(np.stack(xs), dtype=torch.long),
            torch.tensor(np.stack(ys), dtype=torch.long),
            torch.tensor(np.stack(ms), dtype=torch.bool),
            torch.tensor(np.stack(bs), dtype=torch.float32),
        )

    tr_x, tr_y, tr_m, tr_b = encode_with_arg_mask(train_idx, max_windows=640)
    va_x, va_y, va_m, va_b = encode_with_arg_mask(val_idx, max_windows=80)
    surf_specials = (*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id)
    srows = LEX.surface_rows(ctok.pb, None, surf_specials)
    dt = time.perf_counter() - t0
    print(
        f"[data] built repo-disjoint /data/train benchmark in {dt:.2f}s | V={ctok.vocab_size} "
        f"| train_repos={len(train_repos)} windows={len(tr_x)} (arg_toks={int(tr_m.sum())}) "
        f"| unseen_val_repos={len(val_repos)} windows={len(va_x)} (arg_toks={int(va_m.sum())}, arg_bytes={float(va_b.sum()):.0f})",
        flush=True,
    )
    return ctok, srows, (tr_x, tr_y, tr_m, tr_b), (va_x, va_y, va_m, va_b)


def doc_meta_dense(ids: torch.Tensor, eos_id: int, max_window: int = 512):
    """Per-batch dense causal + document-isolated attention masks & doc positions `[B, T]`."""
    B, T = ids.shape
    dev = ids.device
    is_start = torch.zeros((B, T), dtype=torch.bool, device=dev)
    is_start[:, 0] = True
    if T > 1:
        is_start[:, 1:] = ids[:, :-1] == int(eos_id)
    doc_keep = ~is_start
    doc_id = is_start.to(torch.int32).cumsum(dim=1)
    idx = torch.arange(T, device=dev, dtype=torch.int32).unsqueeze(0).expand(B, T)
    start_pos = torch.where(is_start, idx, torch.zeros_like(idx)).cummax(dim=1).values
    doc_pos = (idx - start_pos).clamp_min(0)
    log_pos = torch.log1p(doc_pos.to(torch.float32))
    log_scale = (1.0 + 0.08 * torch.log1p(doc_pos.to(torch.float32) / 32.0)).unsqueeze(-1).unsqueeze(-1)
    # Causal + same-doc mask `[B, 1, T, T]`
    q_idx = idx.unsqueeze(2)
    k_idx = idx.unsqueeze(1)
    same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)
    full_mask = same_doc & (k_idx <= q_idx)
    swa_mask = full_mask & ((q_idx - k_idx) < 64)
    return doc_keep, doc_pos, log_pos, log_scale, swa_mask.unsqueeze(1), full_mask.unsqueeze(1)


def build_rope_cache(max_pos: int, dim: int, theta: float):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / float(dim)))
    pos = torch.arange(max_pos, dtype=torch.float32)
    ang = torch.outer(pos, inv)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, r_dim: int):
    """`x`: `[B, T, H, hd]`, `cos/sin`: `[B, T, r_dim//2]`."""
    x_r = x[..., :r_dim]
    half = r_dim // 2
    x1, x2 = x_r[..., :half], x_r[..., half:]
    c = cos.unsqueeze(2)
    s = sin.unsqueeze(2)
    rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    if r_dim == x.shape[-1]:
        return rot
    return torch.cat([rot, x[..., r_dim:]], dim=-1)


def holo_scan_cpu(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    doc_keep: torch.Tensor,
    log_pos: torch.Tensor,
    ss_gain: torch.Tensor | None,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    holo_cs: torch.Tensor,
):
    """Exact differentiable multi-scale complex rotational EMA scan (`Holo-PPM*-32` + `AtomBridge` + `1-Hop KeyShift`)."""
    B, T, H, hd = qf.shape
    assert hd == 64
    q_sz = H // 4
    H_holo = H - q_sz
    ve_atom = ve_f[:, :, q_sz:, :32] + ve_f[:, :, q_sz:, 32:]  # [B, T, H_holo, 32]
    q_in = qf[:, :, q_sz:, 32:] + atom_q[q_sz:].view(1, 1, H_holo, 1) * ve_atom
    k_in = kf[:, :, q_sz:, 32:] + atom_k[q_sz:].view(1, 1, H_holo, 1) * ve_atom

    gammas = 0.90 * torch.sigmoid(holo_logit[q_sz:].float())  # [H_holo]
    cr = holo_cs[:16].view(1, H_holo if False else 1, 16)
    ci = holo_cs[16:].view(1, 1, 16)
    ar = gammas.view(1, H_holo, 1) * cr  # [1, H_holo, 16]
    ai = gammas.view(1, H_holo, 1) * ci  # [1, H_holo, 16]

    # Stack Q and K along batch dim `[2*B, T, H_holo, 32]` for single vectorized scan
    xk = torch.cat([q_in, k_in], dim=0)
    dk2 = torch.cat([doc_keep, doc_keep], dim=0)  # [2*B, T]
    xr_all, xi_all = xk[..., :16], xk[..., 16:]
    sr_list, si_list = [], []
    sr = torch.zeros((2 * B, H_holo, 16), dtype=torch.float32, device=qf.device)
    si = torch.zeros((2 * B, H_holo, 16), dtype=torch.float32, device=qf.device)
    for t in range(T):
        keep = dk2[:, t].view(2 * B, 1, 1).to(torch.float32)
        sr_p = sr * keep
        si_p = si * keep
        sr = xr_all[:, t] + (ar * sr_p - ai * si_p)
        si = xi_all[:, t] + (ar * si_p + ai * sr_p)
        sr_list.append(sr)
        si_list.append(si)
    s_full = torch.cat([torch.stack(sr_list, dim=1), torch.stack(si_list, dim=1)], dim=-1)  # [2*B, T, H_holo, 32]
    y_full = s_full * torch.rsqrt((s_full * s_full).mean(dim=-1, keepdim=True) + 1e-4)
    yq, yk = y_full[:B], y_full[B:]

    sc_q = holo_scale_q[q_sz:].view(1, 1, H_holo, 1)
    if ss_gain is not None:
        ss_m = 1.0 + log_pos.unsqueeze(-1).unsqueeze(-1) * ss_gain[q_sz:].view(1, 1, H_holo, 1)
        q_holo = yq * sc_q * ss_m
    else:
        q_holo = yq * sc_q

    sc_k = holo_scale_k[q_sz:].view(1, 1, H_holo, 1)
    yk_prev = torch.cat([torch.zeros_like(yk[:, :1]), yk[:, :-1]], dim=1)
    k_holo = torch.where(doc_keep.unsqueeze(-1).unsqueeze(-1), yk_prev * sc_k, torch.zeros_like(yk))

    # Quarter 0 (`:q_sz`): unshifted Q, unshifted K
    q_hi = torch.cat([qf[:, :, :q_sz, 32:], q_holo], dim=2)
    k_hi = torch.cat([kf[:, :, :q_sz, 32:], k_holo], dim=2)
    return torch.cat([qf[:, :, :, :32], q_hi], dim=-1), torch.cat([kf[:, :, :, :32], k_hi], dim=-1)


class SoftcappedSwiGLU(nn.Module):
    def __init__(self, d: int, inter: int):
        super().__init__()
        self.w_gate_up = nn.Linear(d, 2 * inter, bias=False)
        self.w_down = nn.Linear(inter, d, bias=False)
        self.inter = inter

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = self.w_gate_up(x)
        g, u = gu[..., : self.inter], gu[..., self.inter :]
        g = 10.0 * torch.tanh(g / 10.0)
        u = 10.0 * torch.tanh(u / 10.0)
        return self.w_down(F.silu(g) * u)


class InklingAttnSublayer(nn.Module):
    """Exact Inkling-1x attention sublayer (`o_gate_proj` included in ALL arms, matching `exp04/model.py`):
      - `sconv`:       Arm 0 (`KV=1`) & Arm 1 (`KV=4`): 4-tap K/V ShortConv + Full DocRoPE-64 + `sigmoid(o_gate)*av`
      - `holo`:        Arm 2 (`KV=4`): Partial DocRoPE-32 + All-Layer Holo-PPM*-32 + Untied-VE AtomBridge
                       + 1-Hop KeyShift + LexSym + normed LexMix-V + `sigmoid(o_gate)*av`
      - `holo_bypass`: Arm 3 (`KV=4`): Arm 2 + unnormed LexMix-V + `2*sigmoid(o_gate)*(av + diag_beta * v)` (`+H` scalars, 0 matrix params!)
    """

    def __init__(self, d: int, h: int, kv: int, hd: int, is_full: bool, mode: str):
        super().__init__()
        self.d, self.h, self.kv, self.hd = d, h, kv, hd
        self.is_full = is_full
        self.mode = mode
        self.eq = h * hd
        self.ekv = kv * hd
        self.use_holo = mode in ("holo", "holo_bypass")
        self.use_bypass = mode == "holo_bypass"

        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.w_q = nn.Linear(d, self.eq, bias=False)
        self.w_k = nn.Linear(d, self.ekv, bias=False)
        self.w_v = nn.Linear(d, self.ekv, bias=False)
        self.w_o_gate = nn.Linear(d, self.eq, bias=False)
        self.diag_beta = nn.Parameter(torch.full((h,), 0.35)) if self.use_bypass else None
        self.w_o = nn.Linear(self.eq, d, bias=False)

        self.q_gain = nn.Parameter(torch.ones(self.eq))
        self.k_gain = nn.Parameter(torch.ones(self.ekv))
        self.ve_gate = nn.Linear(d, kv, bias=True)

        if not self.use_holo:
            if is_full:
                self.dyn_w = nn.Linear(d, 2 * 4 * kv, bias=True)
            else:
                self.stat_k = nn.Parameter(torch.zeros(self.ekv, 4))
                self.stat_v = nn.Parameter(torch.zeros(self.ekv, 4))
        else:
            q_sz = h // 4
            t_log = torch.zeros(h)
            for qi, gv in enumerate((0.35, 0.65, 0.82), start=1):
                p = gv / 0.90
                t_log[qi * q_sz : (qi + 1) * q_sz] = math.log(p / (1.0 - p))
            self.holo_logit = nn.Parameter(t_log)
            self.holo_scale_q = nn.Parameter(torch.ones(h))
            self.holo_scale_k = nn.Parameter(torch.ones(h))
            t_at = torch.zeros(h)
            t_at[q_sz:] = 0.25
            self.atom_q = nn.Parameter(t_at.clone())
            self.atom_k = nn.Parameter(t_at.clone())
            self.ss_gain = nn.Parameter(torch.zeros(h)) if is_full else None

    def apply_sconv(self, k: torch.Tensor, v: torch.Tensor, x_norm: torch.Tensor, doc_keep: torch.Tensor):
        B, T, EKV = k.shape
        # Build 4-tap doc-isolated history `[B, T, 4, EKV]` (`t-3, t-2, t-1, t`)
        k_taps = [k]
        v_taps = [v]
        kp, vp = k, v
        dk = doc_keep.unsqueeze(-1).to(k.dtype)
        for _ in range(3):
            kp = torch.cat([torch.zeros_like(kp[:, :1]), kp[:, :-1]], dim=1) * dk
            vp = torch.cat([torch.zeros_like(vp[:, :1]), vp[:, :-1]], dim=1) * dk
            k_taps.append(kp)
            v_taps.append(vp)
        # taps order `[t-3, t-2, t-1, t]`
        ks = torch.stack(k_taps[::-1], dim=-1)  # [B, T, EKV, 4]
        vs = torch.stack(v_taps[::-1], dim=-1)
        if self.is_full:
            w = self.dyn_w(x_norm).view(B, T, 2, self.kv, 4)
            wk = F.silu(w[:, :, 0]).unsqueeze(3)  # [B, T, KV, 1, 4]
            wv = F.silu(w[:, :, 1]).unsqueeze(3)
            k_out = (ks.view(B, T, self.kv, self.hd, 4) * wk).sum(dim=-1).reshape(B, T, EKV)
            v_out = (vs.view(B, T, self.kv, self.hd, 4) * wv).sum(dim=-1).reshape(B, T, EKV)
            return k_out, v_out
        k_out = (ks * self.stat_k.view(1, 1, EKV, 4)).sum(dim=-1)
        v_out = (vs * self.stat_v.view(1, 1, EKV, 4)).sum(dim=-1)
        return k_out, v_out

    def forward(self, x, ve_l, cos, sin, doc_keep, log_pos, log_scale, attn_mask, holo_cs):
        B, T, D = x.shape
        xn = self.norm(x)
        q = self.w_q(xn)
        k = self.w_k(xn)
        v = self.w_v(xn)

        if not self.use_holo:
            v_mix = v
            gv = 2.0 * torch.sigmoid(self.ve_gate(xn)).unsqueeze(-1)
            v_mix = (v_mix.view(B, T, self.kv, self.hd) + gv * ve_l.view(B, T, self.kv, self.hd)).reshape(B, T, self.ekv)
            k, v_conv = self.apply_sconv(k, v_mix, xn, doc_keep)
            qf = F.rms_norm(q.view(B, T, self.h, self.hd).float(), (self.hd,), eps=1e-6) * self.q_gain.view(1, 1, self.h, self.hd)
            kf = F.rms_norm(k.view(B, T, self.kv, self.hd).float(), (self.hd,), eps=1e-6) * self.k_gain.view(1, 1, self.kv, self.hd)
            qf = apply_rope(qf, cos, sin, 64)
            kf = apply_rope(kf, cos, sin, 64)
            if self.is_full:
                qf = qf * log_scale
            vf = F.rms_norm(v_conv.view(B, T, self.kv, self.hd).float(), (self.hd,), eps=1e-6)
        else:
            qf = F.rms_norm(q.view(B, T, self.h, self.hd).float(), (self.hd,), eps=1e-6) * self.q_gain.view(1, 1, self.h, self.hd)
            kf = F.rms_norm(k.view(B, T, self.kv, self.hd).float(), (self.hd,), eps=1e-6) * self.k_gain.view(1, 1, self.kv, self.hd)
            if self.ss_gain is not None:
                ss_sc = 1.0 + log_pos.unsqueeze(-1).unsqueeze(-1) * self.ss_gain.view(1, 1, self.h, 1)
                qf = torch.cat([qf[..., :32] * ss_sc, qf[..., 32:]], dim=-1)
            qf = apply_rope(qf, cos, sin, 32)
            kf = apply_rope(kf, cos, sin, 32)
            if self.is_full:
                qf = torch.cat([qf[..., :32] * log_scale, qf[..., 32:]], dim=-1)
            qf, kf = holo_scan_cpu(
                qf, kf, ve_l.view(B, T, self.kv, self.hd).float(), doc_keep, log_pos,
                self.ss_gain, self.holo_logit, self.holo_scale_q, self.holo_scale_k,
                self.atom_q, self.atom_k, holo_cs,
            )
            sig = torch.sigmoid(self.ve_gate(xn)).unsqueeze(-1)
            if self.use_bypass:
                vf = 2.0 * (1.0 - sig) * v.view(B, T, self.kv, self.hd).float() + 2.0 * sig * ve_l.view(B, T, self.kv, self.hd).float()
            else:
                vf_raw = F.rms_norm(v.view(B, T, self.kv, self.hd).float(), (self.hd,), eps=1e-6)
                vf = 2.0 * (1.0 - sig) * vf_raw + 2.0 * sig * ve_l.view(B, T, self.kv, self.hd).float()

        qt = qf.transpose(1, 2)  # [B, H, T, hd]
        kt = kf.transpose(1, 2)  # [B, KV, T, hd]
        vt = vf.transpose(1, 2)
        if self.kv < self.h:
            rep = self.h // self.kv
            kt = kt.repeat_interleave(rep, dim=1)
            vt = vt.repeat_interleave(rep, dim=1)
        av = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_mask).transpose(1, 2)  # [B, T, H, hd]
        og = torch.sigmoid(self.w_o_gate(xn)).view(B, T, self.h, self.hd)
        if self.use_bypass:
            gated = (2.0 * og) * (av + self.diag_beta.view(1, 1, self.h, 1) * vf)
        else:
            gated = og * av
        return self.w_o(gated.reshape(B, T, self.eq).to(x.dtype))


class Inkling1xAblationModel(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, h: int, kv: int, hd: int, inter: int, mode: str, srows: torch.Tensor):
        super().__init__()
        self.vocab, self.d, self.n_layers, self.h, self.kv, self.hd = vocab, d, layers, h, kv, hd
        self.mode = mode
        self.embed = nn.Embedding(vocab, d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.final_norm = nn.RMSNorm(d, eps=1e-6)
        self.register_buffer("srows", srows.clone(), persistent=False)

        n_ve = min(5, layers)
        self.ve_tables = nn.ModuleList([nn.Embedding(vocab, kv * hd) for _ in range(n_ve)])

        self.attns = nn.ModuleList([
            InklingAttnSublayer(d, h, kv, hd, is_full=(i == layers - 1), mode=mode) for i in range(layers)
        ])
        self.mlps = nn.ModuleList([
            nn.Sequential(nn.RMSNorm(d, eps=1e-6), SoftcappedSwiGLU(d, inter)) for _ in range(layers)
        ])
        # BlockAttnRes (`block_size = 2` -> 2 blocks across 4 layers)
        self.attn_res_projs = nn.ModuleList([nn.Linear(d, 1, bias=False) for _ in range(2 * layers)])
        self.attn_res_norms = nn.ModuleList([nn.RMSNorm(d, eps=1e-6) for _ in range(2 * layers)])

        r_dim = 32 if mode in ("holo", "holo_bypass") else 64
        c_loc, s_loc = build_rope_cache(2048, r_dim, 10000.0)
        c_glb, s_glb = build_rope_cache(2048, r_dim, 500000.0)
        self.register_buffer("cos_loc", c_loc, persistent=False)
        self.register_buffer("sin_loc", s_loc, persistent=False)
        self.register_buffer("cos_glb", c_glb, persistent=False)
        self.register_buffer("sin_glb", s_glb, persistent=False)
        th = (2.0 * torch.arange(16, dtype=torch.float32) + 1.0) * (math.pi / 32.0)
        self.register_buffer("holo_cs", torch.cat([torch.cos(th), torch.sin(th)], dim=0), persistent=False)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device="cpu").manual_seed(seed)

        def tn(shape, std):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, std=std, a=-2.0 * std, b=2.0 * std, generator=g)
            return t

        z = tn((self.vocab, self.d), 1.0)
        self.embed.weight.copy_(z / self.d)
        self.lm_head.weight.copy_(z / math.sqrt(self.d))
        LEX.zero_non_owner_(self.embed.weight, self.srows)
        LEX.zero_non_owner_(self.lm_head.weight, self.srows)
        for vt in self.ve_tables:
            vt.weight.copy_(tn(vt.weight.shape, 0.25 / math.sqrt(self.d)))
            LEX.zero_non_owner_per_head_(vt.weight, self.srows, self.kv, self.hd)
        for p in self.attn_res_projs:
            p.weight.zero_()
        for i, attn in enumerate(self.attns):
            for lin in (attn.w_q, attn.w_k, attn.w_v, attn.w_o_gate, attn.w_o):
                lin.weight.copy_(tn(lin.weight.shape, 1.0 / math.sqrt(lin.weight.shape[1])))
            attn.ve_gate.weight.zero_()
            attn.ve_gate.bias.fill_(-2.2 if not attn.use_holo else 0.0)
            if not attn.use_holo:
                if attn.is_full:
                    attn.dyn_w.weight.zero_()
                    attn.dyn_w.bias.zero_()
                    # Identity init on current tap `t` (index 3)
                    b = attn.dyn_w.bias.view(2, attn.kv, 4)
                    b[:, :, 3] = 1.28
                else:
                    attn.stat_k.zero_()
                    attn.stat_v.zero_()
                    attn.stat_k[:, 3] = 1.0
                    attn.stat_v[:, 3] = 1.0
            else:
                # LexSym init: `W_k[q_sz:, 32:] = W_q[q_sz:, 32:]`
                q_sz = attn.h // 4
                wq_v = attn.w_q.weight.view(attn.h, attn.hd, self.d)
                wk_v = attn.w_k.weight.view(attn.kv, attn.hd, self.d)
                wk_v[q_sz:, 32:, :].copy_(wq_v[q_sz:, 32:, :])
            mlp = self.mlps[i][1]
            mlp.w_gate_up.weight.copy_(tn(mlp.w_gate_up.weight.shape, 1.0 / math.sqrt(self.d)))
            mlp.w_down.weight.copy_(tn(mlp.w_down.weight.shape, 1.0 / math.sqrt(mlp.inter * 2.0 * self.n_layers)))

    def block_attn_res(self, blocks: list[torch.Tensor], partial: torch.Tensor, idx: int) -> torch.Tensor:
        V = torch.stack(blocks + [partial], dim=0)  # [N_b, B, T, D]
        K = self.attn_res_norms[idx](V)
        logits = torch.einsum("d,nbtd->nbt", self.attn_res_projs[idx].weight.squeeze(0), K)
        w = torch.softmax(logits, dim=0)
        return torch.einsum("nbt,nbtd->btd", w, V)

    def forward(self, ids: torch.Tensor, eos_id: int) -> torch.Tensor:
        doc_keep, doc_pos, log_pos, log_scale, swa_mask, full_mask = doc_meta_dense(ids, eos_id)
        x = LEX.embed(ids, self.embed.weight, self.srows)

        cos_l = self.cos_loc[doc_pos]
        sin_l = self.sin_loc[doc_pos]
        cos_g = self.cos_glb[doc_pos]
        sin_g = self.sin_glb[doc_pos]

        blocks = []
        partial = x
        for i in range(self.n_layers):
            if i > 0 and (i % 2 == 0):
                blocks.append(partial)
                partial = None
            if partial is not None:
                h_in = self.block_attn_res(blocks, partial, 2 * i) if blocks else partial
                base = partial
            else:
                h_in = self.block_attn_res(blocks[:-1], blocks[-1], 2 * i) if len(blocks) > 1 else blocks[-1]
                base = h_in
            ve_idx = i % len(self.ve_tables)
            ve_l = LEX.embed_per_head(ids, self.ve_tables[ve_idx].weight, self.srows, self.kv, self.hd)
            attn = self.attns[i]
            c_use, s_use = (cos_g, sin_g) if attn.is_full else (cos_l, sin_l)
            m_use = full_mask if attn.is_full else swa_mask
            partial = base + attn(h_in, ve_l, c_use, s_use, doc_keep, log_pos, log_scale, m_use, self.holo_cs)

            h_mlp = self.block_attn_res(blocks, partial, 2 * i + 1) if blocks else partial
            partial = partial + self.mlps[i](h_mlp)

        h_out = self.final_norm(partial)
        w_eff = LEX.compose_vocab(self.lm_head.weight, self.srows)
        raw = F.linear(h_out, w_eff).float()
        return 23.0 * torch.sigmoid((raw + 5.0) * (1.0 / 7.5))


class MHGAUHybridControl(nn.Module):
    """Exact `sr-26/exp04` MHGAU-Hybrid control (`2x` SiLU GAU + W_ve + Sandwich Norm + x0/skip + Holo-PPM* + IsoCTW + SwiGLU)."""

    def __init__(self, vocab: int, d: int, layers: int, h: int, hd: int, mlp_dim: int, srows: torch.Tensor):
        super().__init__()
        self.vocab, self.d, self.n_layers, self.h, self.hd, self.mlp_dim = vocab, d, layers, h, hd, mlp_dim
        self.embed = nn.Embedding(vocab, d)
        self.emb_norm = nn.RMSNorm(d, eps=1e-6)
        self.final_norm = nn.RMSNorm(d, eps=1e-6)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.register_buffer("srows", srows.clone(), persistent=False)

        eq = h * hd
        eu = 2 * eq
        self.layers = nn.ModuleList()
        for i in range(layers):
            is_full = i == (layers - 1)
            use_holo = (i >= 1) or is_full  # mirrors MHGAU masking early local layer
            blk = nn.ModuleDict({
                "in_norm": nn.RMSNorm(d, eps=1e-6),
                "post_gau_norm": nn.RMSNorm(d, eps=1e-6),
                "w_u": nn.Linear(d, eu, bias=False),
                "w_v": nn.Linear(d, eq, bias=False),
                "w_q": nn.Linear(d, eq, bias=False),
                "w_k": nn.Linear(d, eq, bias=False),
                "w_ve": nn.Linear(d, eq, bias=False),
                "w_o": nn.Linear(eu, d, bias=False),
                "mlp_norm": nn.RMSNorm(d, eps=1e-6),
                "post_mlp_norm": nn.RMSNorm(d, eps=1e-6),
                "w_gate_up": nn.Linear(d, 2 * mlp_dim, bias=False),
                "w_down": nn.Linear(mlp_dim, d, bias=False),
            })
            blk.is_full = is_full
            blk.use_holo = use_holo
            blk.resid_scale = nn.Parameter(torch.full((1,), 1.1))
            blk.x0_scale = nn.Parameter(torch.full((1,), 0.1))
            blk.ve_gate = nn.Parameter(torch.zeros(h * 16))
            blk.q_norm = nn.Parameter(torch.ones(eq))
            blk.k_norm = nn.Parameter(torch.ones(eq))
            blk.diag_beta = nn.Parameter(torch.linspace(0.15, 0.55, 2).repeat(h))
            blk.w_ctw0 = nn.Parameter((torch.eye(h) * 0.5).reshape(-1))
            blk.b_ctw0 = nn.Parameter(torch.full((h,), -2.0))
            blk.w_ctw1 = nn.Parameter(torch.zeros(h * h))
            blk.b_ctw1 = nn.Parameter(torch.zeros(h))
            blk.s_iso = nn.Parameter(torch.full((h,), 0.25))
            blk.ss_gain = nn.Parameter(torch.zeros(h)) if is_full else None
            if use_holo:
                q_sz = h // 4
                t_log = torch.zeros(h)
                for qi, gv in enumerate((0.35, 0.65, 0.82), start=1):
                    p = gv / 0.90
                    t_log[qi * q_sz : (qi + 1) * q_sz] = math.log(p / (1.0 - p))
                blk.holo_logit = nn.Parameter(t_log)
                blk.holo_scale_q = nn.Parameter(torch.ones(h))
                blk.holo_scale_k = nn.Parameter(torch.ones(h))
                t_at = torch.zeros(h)
                t_at[q_sz:] = 0.25
                blk.atom_q = nn.Parameter(t_at.clone())
                blk.atom_k = nn.Parameter(t_at.clone())
            self.layers.append(blk)

        c_loc, s_loc = build_rope_cache(2048, 32, 10000.0)
        c_glb, s_glb = build_rope_cache(2048, 32, 500000.0)
        self.register_buffer("cos_loc", c_loc, persistent=False)
        self.register_buffer("sin_loc", s_loc, persistent=False)
        self.register_buffer("cos_glb", c_glb, persistent=False)
        self.register_buffer("sin_glb", s_glb, persistent=False)
        th = (2.0 * torch.arange(16, dtype=torch.float32) + 1.0) * (math.pi / 32.0)
        self.register_buffer("holo_cs", torch.cat([torch.cos(th), torch.sin(th)], dim=0), persistent=False)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device="cpu").manual_seed(seed)

        def tn(shape, std):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, std=std, a=-2.0 * std, b=2.0 * std, generator=g)
            return t

        z = tn((self.vocab, self.d), 1.0)
        self.embed.weight.copy_(z / self.d)
        self.lm_head.weight.copy_(z / math.sqrt(self.d))
        LEX.zero_non_owner_(self.embed.weight, self.srows)
        LEX.zero_non_owner_(self.lm_head.weight, self.srows)
        for blk in self.layers:
            for k in ("w_u", "w_v", "w_q", "w_k", "w_ve", "w_o", "w_gate_up", "w_down"):
                lin = blk[k]
                lin.weight.copy_(tn(lin.weight.shape, 1.0 / math.sqrt(lin.weight.shape[1])))
            if blk.use_holo:
                q_sz = self.h // 4
                wq_v = blk["w_q"].weight.view(self.h, self.hd, self.d)
                wk_v = blk["w_k"].weight.view(self.h, self.hd, self.d)
                wk_v[q_sz:, 32:, :].copy_(wq_v[q_sz:, 32:, :])

    def forward(self, ids: torch.Tensor, eos_id: int) -> torch.Tensor:
        B, T = ids.shape
        doc_keep, doc_pos, log_pos, log_scale, swa_mask, full_mask = doc_meta_dense(ids, eos_id)
        x0 = self.emb_norm(LEX.embed(ids, self.embed.weight, self.srows))
        x = x0
        cos_l, sin_l = self.cos_loc[doc_pos], self.sin_loc[doc_pos]
        cos_g, sin_g = self.cos_glb[doc_pos], self.sin_glb[doc_pos]

        for blk in self.layers:
            mix = blk.resid_scale * x + blk.x0_scale * x0
            h_in = blk["in_norm"](mix)
            u = F.silu(blk["w_u"](h_in)).view(B, T, self.h, 2, self.hd)
            v_raw = blk["w_v"](h_in).view(B, T, self.h, self.hd)
            ve = blk["w_ve"](x0).view(B, T, self.h, self.hd)
            gv = (h_in[..., : self.h * 16] * blk.ve_gate.view(1, 1, -1)).view(B, T, self.h, 16).sum(dim=-1, keepdim=True)
            sig = torch.sigmoid(gv)
            v = 2.0 * (1.0 - sig) * v_raw + 2.0 * sig * ve

            qf = F.rms_norm(blk["w_q"](h_in).view(B, T, self.h, self.hd).float(), (self.hd,), eps=1e-6) * blk.q_norm.view(1, 1, self.h, self.hd)
            kf = F.rms_norm(blk["w_k"](h_in).view(B, T, self.h, self.hd).float(), (self.hd,), eps=1e-6) * blk.k_norm.view(1, 1, self.h, self.hd)
            if blk.ss_gain is not None:
                ss_sc = 1.0 + log_pos.unsqueeze(-1).unsqueeze(-1) * blk.ss_gain.view(1, 1, self.h, 1)
                qf = torch.cat([qf[..., :32] * ss_sc, qf[..., 32:]], dim=-1)
            c_use, s_use = (cos_g, sin_g) if blk.is_full else (cos_l, sin_l)
            qf = apply_rope(qf, c_use, s_use, 32)
            kf = apply_rope(kf, c_use, s_use, 32)
            if blk.is_full:
                qf = torch.cat([qf[..., :32] * log_scale, qf[..., 32:]], dim=-1)
            if blk.use_holo:
                qf, kf = holo_scan_cpu(
                    qf, kf, ve.float(), doc_keep, log_pos, blk.ss_gain,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, self.holo_cs,
                )
            else:
                k_hi = kf[..., 32:]
                k_prev = torch.cat([torch.zeros_like(k_hi[:, :1]), k_hi[:, :-1]], dim=1)
                kf = torch.cat([kf[..., :32], torch.where(doc_keep.unsqueeze(-1).unsqueeze(-1), k_prev, torch.zeros_like(k_hi))], dim=-1)

            m_use = full_mask if blk.is_full else swa_mask
            av = F.scaled_dot_product_attention(qf.transpose(1, 2), kf.transpose(1, 2), v.float().transpose(1, 2), attn_mask=m_use).transpose(1, 2)
            # IsoCTW post-GAU readout
            e = 0.5 * torch.log((av * av).mean(dim=-1) + 1e-4)
            p0 = torch.sigmoid(F.linear(e, blk.w_ctw0.view(self.h, self.h), blk.b_ctw0))
            c0 = (p0 * blk.s_iso.view(1, 1, self.h)).unsqueeze(-1)
            c1 = (2.0 * torch.sigmoid(F.linear(e, blk.w_ctw1.view(self.h, self.h), blk.b_ctw1))).unsqueeze(-1)
            db = blk.diag_beta.view(1, 1, self.h, 2)
            g0 = (u[:, :, :, 0, :] + c0) * (av + db[:, :, :, 0:1] * v)
            g1 = u[:, :, :, 1, :] * (av + (c1 * db[:, :, :, 1:2]) * v)
            gated = torch.stack([g0, g1], dim=3).reshape(B, T, -1)
            x = x + blk["post_gau_norm"](blk["w_o"](gated))

            hm = blk["mlp_norm"](x)
            gu = blk["w_gate_up"](hm)
            gm, um = gu[..., : self.mlp_dim], gu[..., self.mlp_dim :]
            x = x + blk["post_mlp_norm"](blk["w_down"](F.silu(gm) * um))

        h_out = self.final_norm(x)
        w_eff = LEX.compose_vocab(self.lm_head.weight, self.srows)
        raw = F.linear(h_out, w_eff).float()
        return 23.0 * torch.sigmoid((raw + 5.0) * (1.0 / 7.5))


def count_trunk_non_embed_params(model: nn.Module) -> int:
    skip_ids = {id(model.embed.weight), id(model.lm_head.weight)}
    if hasattr(model, "ve_tables"):
        for vt in model.ve_tables:
            skip_ids.add(id(vt.weight))
    return sum(p.numel() for p in model.parameters() if id(p) not in skip_ids)


@torch.no_grad()
def newton_schulz_5(G: torch.Tensor) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


@torch.no_grad()
def eval_unseen_agentic_bpb(model: nn.Module, va_data, eos_id: int, batch_size: int = 8) -> tuple[float, float]:
    model.eval()
    va_x, va_y, va_m, va_b = va_data
    tot_arg_nll_nats = 0.0
    tot_all_nll_nats = 0.0
    tot_all_toks = 0
    tot_arg_bytes = float(va_b.sum().item())
    for i in range(0, len(va_x), batch_size):
        xb = va_x[i : i + batch_size]
        yb = va_y[i : i + batch_size]
        mb = va_m[i : i + batch_size]
        logits = model(xb, eos_id)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="none").view_as(yb)
        tot_arg_nll_nats += float(nll[mb].sum().item())
        tot_all_nll_nats += float(nll.sum().item())
        tot_all_toks += int(yb.numel())
    arg_bpb = (tot_arg_nll_nats / math.log(2.0)) / max(1.0, tot_arg_bytes)
    all_nll = tot_all_nll_nats / max(1, tot_all_toks)
    return arg_bpb, all_nll


def train_and_eval_arm(name: str, make_fn, seed: int, tr_data, va_data, eos_id: int, steps: int = 160, batch_size: int = 4):
    torch.manual_seed(seed)
    model = make_fn()
    model.init_weights(seed)
    trunk_p = count_trunk_non_embed_params(model)

    # Split 2D trunk projections (Muon) vs embeddings/VE/1D scalars (AdamW)
    embed_like = {id(model.embed.weight), id(model.lm_head.weight)}
    if hasattr(model, "ve_tables"):
        for vt in model.ve_tables:
            embed_like.add(id(vt.weight))
    for m_sub in model.modules():
        if isinstance(m_sub, nn.Linear) and m_sub.out_features == 1:
            embed_like.add(id(m_sub.weight))

    muon_params = []
    adam_params = []
    for p in model.parameters():
        if p.ndim == 2 and id(p) not in embed_like and min(p.shape) >= 16:
            muon_params.append(p)
        else:
            adam_params.append(p)

    opt_adam = torch.optim.AdamW(adam_params, lr=3.5e-3, betas=(0.9, 0.95), weight_decay=0.01)
    muon_bufs = [torch.zeros_like(p) for p in muon_params]

    tr_x, tr_y, tr_m, _ = tr_data
    rng = np.random.default_rng(seed + 999)
    n_tr = len(tr_x)
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        # Warmup + cosine decay
        if step < 16:
            sched = (step + 1) / 16.0
        else:
            prog = (step - 16) / max(1, steps - 16)
            sched = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

        idx = rng.integers(0, n_tr, size=batch_size)
        xb = tr_x[idx]
        yb = tr_y[idx]
        mb = tr_m[idx]

        opt_adam.zero_grad(set_to_none=True)
        for p in muon_params:
            p.grad = None

        logits = model(xb, eos_id)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="none").view_as(yb)
        w = torch.where(mb, 1.0, 0.25)
        loss = (nll * w).sum() / w.sum()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g_opt in opt_adam.param_groups:
            g_opt["lr"] = 3.5e-3 * sched
        opt_adam.step()

        lr_m = 0.020 * sched
        with torch.no_grad():
            for p, buf in zip(muon_params, muon_bufs):
                if p.grad is None:
                    continue
                buf.mul_(0.95).add_(p.grad)
                g_ns = p.grad + 0.95 * buf
                upd = newton_schulz_5(g_ns)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                p.mul_(1.0 - lr_m * 0.01)
                p.add_(upd, alpha=-lr_m * scale * 0.2)

    dt = time.perf_counter() - t0
    arg_bpb, all_nll = eval_unseen_agentic_bpb(model, va_data, eos_id)
    print(
        f"  [seed={seed}] {name:<26s} | trunk={trunk_p/1e6:.3f}M | unseen_arg_bpb={arg_bpb:.5f} "
        f"| unseen_all_nll={all_nll:.4f} | {dt:.1f}s",
        flush=True,
    )
    return {"trunk_m": trunk_p / 1e6, "arg_bpb": arg_bpb, "all_nll": all_nll, "sec": dt}


def main():
    torch.set_num_threads(4)
    ctok, srows, tr_data, va_data = load_repo_disjoint_dataset(n_scan_sessions=700, target_vocab=4096, seq_len=256)
    V = ctok.vocab_size
    eos_id = ctok.eos_id

    arms = [
        ("arm0_inkling1x_gqa4_sconv",  lambda: Inkling1xAblationModel(V, 128, 4, 4, 1, 64, 480, "sconv", srows)),
        ("arm1_inkling1x_mva_sconv",   lambda: Inkling1xAblationModel(V, 128, 4, 4, 4, 64, 352, "sconv", srows)),
        ("arm2_holo_inkling1x",        lambda: Inkling1xAblationModel(V, 128, 4, 4, 4, 64, 356, "holo", srows)),
        ("arm3_holo_inkling1x_bypass", lambda: Inkling1xAblationModel(V, 128, 4, 4, 4, 64, 356, "holo_bypass", srows)),
        ("arm4_mhgau_hybrid_ctrl",     lambda: MHGAUHybridControl(V, 128, 4, 4, 64, 96, srows)),
    ]

    seeds = (101, 202)
    results = collections.defaultdict(list)
    for seed in seeds:
        print(f"\n=== Running Seed {seed} across all 5 exact-iso-parameter arms (1,196,032 matrix params each) ===", flush=True)
        for name, fn in arms:
            r = train_and_eval_arm(name, fn, seed, tr_data, va_data, eos_id, steps=140, batch_size=4)
            results[name].append(r)

    print("\n=== FINAL 2-SEED REPO-DISJOINT `/data/train` SUMMARY (Unseen-Repo `<tool_args>` AgenticBPB) ===", flush=True)
    base_mean = float(np.mean([r["arg_bpb"] for r in results["arm0_inkling1x_gqa4_sconv"]]))
    for name, _ in arms:
        bpbs = [r["arg_bpb"] for r in results[name]]
        nlls = [r["all_nll"] for r in results[name]]
        trunk_m = results[name][0]["trunk_m"]
        mean_bpb = float(np.mean(bpbs))
        delta = mean_bpb - base_mean
        print(
            f"  {name:<26s} | trunk={trunk_m:.3f}M | s101={bpbs[0]:.5f} s202={bpbs[1]:.5f} "
            f"| mean_arg_bpb={mean_bpb:.5f} ({delta:+.5f}) | mean_all_nll={np.mean(nlls):.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
