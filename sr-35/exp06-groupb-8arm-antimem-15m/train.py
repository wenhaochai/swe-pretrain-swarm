"""Group B `[B][15m]` 8-Arm Epoch-Matched Anti-Memorization DataDecide Screen (`sr-35/exp06`).

Simultaneously evaluates 8 strictly orthogonal, zero-eval-overhead Group B anti-memorization
mechanisms across GPUs 0..7 (`world=1` per arm, identical seed & repo-stratified ~18M token
subset of `/data/train`, pure static causal trunk with `test_time_adaptation=False`):
  Arm 0: control_16L      — 16L x 768D x 1664M (136.93M non-emb), pure static exp04 baseline
  Arm 1: logit_zloss      — Fused Logit Z-Loss (c_z=2e-4) inside SM90 BF16 SMEM CE (0% overhead)
  Arm 2: neftune_rel      — Length-invariant cooldown-annealed NEFTune (eta=0.08->0.0 at t=0.78)
  Arm 3: memgate64        — Zero-FLOP Pass-1 Unseen-NLL Block Memorization Gating (u>=0.45, c<0.65*u)
  Arm 4: ema_pskd         — FP32 Slow-EMA Teacher Progressive Self-Distillation on tool_args (T=1.5)
  Arm 5: noncopy_tok_drop — Copy-Safe Input Context Token Dropout (p=0.06->0.0 on cat in {0,2,3,4})
  Arm 6: iso_24L_deep     — Iso-parameter Depth-vs-Width: 24L x 640D x 1280M (137.73M non-emb, 4 globals)
  Arm 7: combo_z_nef_mg   — Zero-overhead anti-mem triple stack (Z-Loss + NEFTune + MemGate-64)
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import copy
import datetime
import json
import math
import shutil
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import data_utils as DU
import model as M
import optim_zero1 as OZ

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


# --------------------------------------------------------------------------- 8-Arm Group B Specification
ARMS = [
    {
        "id": 0,
        "name": "control_16L",
        "layers": 16, "hidden": 768, "mlp_dim": 1664, "heads": 12, "kv_heads": 12,
        "window_pattern": "SSSL",
        "z_loss_coeff": 0.0,
        "neftune_eta": 0.0,
        "memgate": False,
        "ema_kd": False,
        "tok_drop_p": 0.0,
    },
    {
        "id": 1,
        "name": "logit_zloss",
        "layers": 16, "hidden": 768, "mlp_dim": 1664, "heads": 12, "kv_heads": 12,
        "window_pattern": "SSSL",
        "z_loss_coeff": 2e-4,
        "neftune_eta": 0.0,
        "memgate": False,
        "ema_kd": False,
        "tok_drop_p": 0.0,
    },
    {
        "id": 2,
        "name": "neftune_rel",
        "layers": 16, "hidden": 768, "mlp_dim": 1664, "heads": 12, "kv_heads": 12,
        "window_pattern": "SSSL",
        "z_loss_coeff": 0.0,
        "neftune_eta": 0.08,
        "memgate": False,
        "ema_kd": False,
        "tok_drop_p": 0.0,
    },
    {
        "id": 3,
        "name": "memgate64",
        "layers": 16, "hidden": 768, "mlp_dim": 1664, "heads": 12, "kv_heads": 12,
        "window_pattern": "SSSL",
        "z_loss_coeff": 0.0,
        "neftune_eta": 0.0,
        "memgate": True,
        "ema_kd": False,
        "tok_drop_p": 0.0,
    },
    {
        "id": 4,
        "name": "ema_pskd",
        "layers": 16, "hidden": 768, "mlp_dim": 1664, "heads": 12, "kv_heads": 12,
        "window_pattern": "SSSL",
        "z_loss_coeff": 0.0,
        "neftune_eta": 0.0,
        "memgate": False,
        "ema_kd": True,
        "tok_drop_p": 0.0,
    },
    {
        "id": 5,
        "name": "noncopy_tok_drop",
        "layers": 16, "hidden": 768, "mlp_dim": 1664, "heads": 12, "kv_heads": 12,
        "window_pattern": "SSSL",
        "z_loss_coeff": 0.0,
        "neftune_eta": 0.0,
        "memgate": False,
        "ema_kd": False,
        "tok_drop_p": 0.06,
    },
    {
        "id": 6,
        "name": "iso_24L_deep",
        "layers": 24, "hidden": 640, "mlp_dim": 1280, "heads": 10, "kv_heads": 10,
        "window_pattern": "SSSSSL",
        "z_loss_coeff": 0.0,
        "neftune_eta": 0.0,
        "memgate": False,
        "ema_kd": False,
        "tok_drop_p": 0.0,
    },
    {
        "id": 7,
        "name": "combo_z_nef_mg",
        "layers": 16, "hidden": 768, "mlp_dim": 1664, "heads": 12, "kv_heads": 12,
        "window_pattern": "SSSL",
        "z_loss_coeff": 2e-4,
        "neftune_eta": 0.08,
        "memgate": True,
        "ema_kd": False,
        "tok_drop_p": 0.0,
    },
]


# --------------------------------------------------------------------------- Zero-FLOP MemGate-64
class MemGate64:
    """Zero-FLOP Pass-1 Unseen-NLL 64-Token Block Memorization Gating (Toneva 2019 / Carlini 2023).

    Records each 64-token corpus block's first-pass (unseen) mean NLL `u_q = round(L_unseen * 20)`
    and previous-pass mean NLL `c_q = round(L_last * 20)`. On Pass >= 2, damps ONLY blocks that:
      1. Were genuinely uncertain when unseen (`L_unseen >= u_min_nats`, default `0.45` nats -> `u_q >= 9`,
         strictly preserving `~0.02 BPB` exact-copy blocks at weight `1.0`!), AND
      2. Dropped below `ratio_thr * L_unseen` (default `0.65 * L_unseen`), indicating memorization,
         with smooth floor `w_floor = 0.25`.
    """

    SCALE = 20.0

    def __init__(
        self,
        n_blocks: int,
        device: torch.device,
        u_min_nats: float = 0.45,
        ratio_thr: float = 0.65,
        w_floor: float = 0.25,
        min_block_toks: int = 8,
    ):
        self.n_blocks = max(1, int(n_blocks))
        self.device = device
        self.u_min_q = int(round(u_min_nats * self.SCALE))
        self.ratio_thr = float(ratio_thr)
        self.w_floor = float(w_floor)
        self.min_block_toks = int(min_block_toks)
        self.blk_unseen = torch.zeros(self.n_blocks, dtype=torch.uint8, device=device)
        self.blk_last = torch.zeros(self.n_blocks, dtype=torch.uint8, device=device)
        self.blk_passes = torch.zeros(self.n_blocks, dtype=torch.uint8, device=device)
        self.total_damped_toks = 0
        self.total_valid_toks = 0

    @torch.no_grad()
    def reset(self):
        self.blk_unseen.zero_()
        self.blk_last.zero_()
        self.blk_passes.zero_()
        self.total_damped_toks = 0
        self.total_valid_toks = 0

    @torch.no_grad()
    def compute_weights(self, blk_tgt: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Returns per-token multiplicative gate in `[w_floor, 1.0]`."""
        m_blk = valid & (blk_tgt >= 0) & (blk_tgt < self.n_blocks)
        bid = blk_tgt.clamp(0, self.n_blocks - 1).long()
        p = self.blk_passes.index_select(0, bid)
        u = self.blk_unseen.index_select(0, bid)
        c = self.blk_last.index_select(0, bid)
        u_f = u.float()
        c_f = c.float()
        thr = self.ratio_thr * u_f
        is_mem = m_blk & (p >= 1) & (u >= self.u_min_q) & (c_f < thr)
        mg = torch.where(is_mem, (c_f / thr.clamp(min=1.0)).clamp(min=self.w_floor, max=1.0), 1.0)
        self.total_damped_toks += int(is_mem.sum().item())
        self.total_valid_toks += int(m_blk.sum().item())
        return mg

    @torch.no_grad()
    def update(self, blk_tgt: torch.Tensor, valid: torch.Tensor, raw_nll: torch.Tensor):
        """Updates per-block unseen/last NLL from exact unweighted token NLL emitted by CE forward."""
        m_blk = valid & (blk_tgt >= 0) & (blk_tgt < self.n_blocks) & torch.isfinite(raw_nll)
        if not bool(m_blk.any()):
            return
        b_valid = blk_tgt[m_blk].long()
        n_valid = raw_nll[m_blk].float()
        uniq_b, inv = torch.unique(b_valid, return_inverse=True)
        n_u = uniq_b.shape[0]
        b_sum = torch.zeros(n_u, dtype=torch.float32, device=self.device)
        b_cnt = torch.zeros(n_u, dtype=torch.float32, device=self.device)
        b_sum.scatter_add_(0, inv, n_valid)
        b_cnt.scatter_add_(0, inv, torch.ones_like(n_valid))
        keep = b_cnt >= float(self.min_block_toks)
        if not bool(keep.any()):
            return
        ub = uniq_b[keep]
        b_mean_q = (b_sum[keep] / b_cnt[keep] * self.SCALE).clamp(0.0, 255.0).round().to(torch.uint8)
        prev_p = self.blk_passes.index_select(0, ub)
        first = prev_p == 0
        if bool(first.any()):
            self.blk_unseen.index_copy_(0, ub[first], b_mean_q[first])
        self.blk_last.index_copy_(0, ub, b_mean_q)
        next_p = (prev_p.to(torch.int32) + 1).clamp(max=255).to(torch.uint8)
        self.blk_passes.index_copy_(0, ub, next_p)


# --------------------------------------------------------------------------- Chunked EMA-Teacher PS-KD
class ChunkedToolArgsKDLoss(torch.autograd.Function):
    """Exact chunked `alpha_kd * T^2 * KL(p_tea || p_stu)` on `tool_args` rows only.

    Accumulates exact analytical head gradient `(alpha_kd * T / N_ta) * (p_s - p_t)^T @ h_stu`
    directly into `g_head_sh` (FP32) via `.add_()` — MUST be called AFTER `FusedDenseBF16CE`!
    """

    @staticmethod
    def forward(
        ctx,
        h_stu: torch.Tensor,
        W_s: torch.Tensor,
        h_tea: torch.Tensor,
        W_t: torch.Tensor,
        a_idx: torch.Tensor,
        alpha_kd: float,
        temp: float,
        g_head_sh: torch.Tensor,
        chunk_size: int = 512,
    ):
        N, D = h_stu.shape
        n_ta = int(a_idx.numel())
        if n_ta == 0 or alpha_kd <= 0.0:
            ctx.save_for_backward(torch.zeros_like(h_stu))
            return h_stu.new_zeros((), dtype=torch.float32)

        gh_full = torch.zeros_like(h_stu)
        h_s_sel = h_stu.detach().index_select(0, a_idx)
        h_t_sel = h_tea.detach().index_select(0, a_idx)
        W_s_f = W_s.detach().float()
        W_t_f = W_t.detach().float()
        W_s_dt = W_s.detach().to(h_stu.dtype)
        inv_T = 1.0 / float(temp)
        grad_scale = float(alpha_kd) * float(temp) / float(n_ta)
        loss_scale = float(alpha_kd) * float(temp) * float(temp) / float(n_ta)
        tot_kl = h_stu.new_zeros((), dtype=torch.float32)

        gh_sel = torch.empty_like(h_s_sel)
        cs = max(64, int(chunk_size))
        for lo in range(0, n_ta, cs):
            hi = min(lo + cs, n_ta)
            hs_c = h_s_sel[lo:hi].float()
            ht_c = h_t_sel[lo:hi].float()
            z_s = hs_c @ W_s_f.t()
            z_t = ht_c @ W_t_f.t()
            log_ps = F.log_softmax(z_s * inv_T, dim=-1)
            log_pt = F.log_softmax(z_t * inv_T, dim=-1)
            p_s = log_ps.exp()
            p_t = log_pt.exp()
            tot_kl = tot_kl + (p_t * (log_pt - log_ps)).sum()
            gz = (p_s - p_t) * grad_scale  # [m, V] FP32
            gh_sel[lo:hi].copy_((gz @ W_s_f).to(h_stu.dtype))
            if g_head_sh is not None:
                # Accumulate directly into FP32 head gradient buffer (after CE!)
                g_head_sh[:W_s_f.shape[0]].add_(gz.t() @ hs_c)

        gh_full.index_copy_(0, a_idx, gh_sel)
        ctx.save_for_backward(gh_full)
        return tot_kl * loss_scale

    @staticmethod
    def backward(ctx, go):
        (gh_full,) = ctx.saved_tensors
        return gh_full * go.to(gh_full.dtype), None, None, None, None, None, None, None, None


class FP32EMATeacher:
    """FP32 slow-EMA shadow model (immune to BF16 lerp underflow at decay=0.995)."""

    def __init__(self, model: M.MHGAU, decay: float = 0.995):
        self.decay = float(decay)
        self.initialized = False
        self.model = copy.deepcopy(model).float().eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._ema_params = list(self.model.parameters())

    @torch.no_grad()
    def update_from_opt(self, opt: OZ.ShardedSplitMuonH, stu_model: M.MHGAU):
        opt.sync_fp32_to_model()
        stu_params = list(stu_model.parameters())
        if not self.initialized:
            for ep, sp in zip(self._ema_params, stu_params):
                ep.copy_(sp.detach().float())
            self.initialized = True
        else:
            alpha = 1.0 - self.decay
            for ep, sp in zip(self._ema_params, stu_params):
                ep.lerp_(sp.detach().float(), alpha)
        self.model._ws_dirty = True

    @torch.no_grad()
    def reset_from_model(self, stu_model: M.MHGAU):
        for ep, sp in zip(self._ema_params, stu_model.parameters()):
            ep.copy_(sp.detach().float())
        self.initialized = False
        self.model._ws_dirty = True


# --------------------------------------------------------------------------- Data Splitting & Eval Helpers
def build_eval_doc_record(text: str, ctok: M.CopyTikTok, tagger: DU.ToolArgsTokenTagger):
    """Pre-tokenizes and pre-tags one eval doc into exact `(ids, a_mask, synth_mask, copy_mask, bytes)`."""
    if not text:
        return None
    ids_list = ctok.encode(text)
    if len(ids_list) < 8:
        return None
    offs_list = ctok.token_offsets(text)
    if not offs_list or len(offs_list) != len(ids_list):
        return None
    asst_sp = assistant_spans(text)
    tc_sp = tool_call_spans(text, asst_sp)
    a_spans = tool_args_spans(text, tc_sp)
    a_bytes = int(span_bytes(text, a_spans))
    if a_bytes <= 0:
        return None
    offs_np = np.asarray(offs_list, dtype=np.int64)
    a_mask = model_output_mask(text, offs_np, a_spans).astype(bool)
    if not bool(a_mask.any()):
        return None
    ids_np = np.asarray(ids_list, dtype=np.int32)
    cats_np = tagger.tag_session_slice(ids_np, 0, len(ids_np))
    copy_mask = a_mask & (cats_np == 7)
    synth_mask = a_mask & (~copy_mask)
    tok_bytes = (offs_np[:, 1] - offs_np[:, 0]).astype(np.int64)
    synth_bytes = int(tok_bytes[synth_mask].sum())
    copy_bytes = int(tok_bytes[copy_mask].sum())
    return {
        "ids": ids_np,
        "a_mask": a_mask,
        "synth_mask": synth_mask,
        "copy_mask": copy_mask,
        "a_bytes": a_bytes,
        "synth_bytes": synth_bytes,
        "copy_bytes": copy_bytes,
    }


@torch.no_grad()
def eval_doc_pack(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    records: list,
    seq_len: int,
    device: torch.device,
    max_docs: int = 0,
):
    """Evaluates pure static causal model on pre-tagged eval records.

    Returns aggregate BPB dict (`total`, `synth`, `copy`) AND per-doc arrays for exact paired bootstrap CIs.
    """
    was_train = model.training
    model.eval()
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg={"enabled": False, "lr_head": 0.0})
    ln2 = math.log(2.0)
    recs = records[:max_docs] if (max_docs > 0 and max_docs < len(records)) else records
    n = len(recs)
    doc_bits_tot = np.zeros(n, dtype=np.float64)
    doc_bytes_tot = np.zeros(n, dtype=np.float64)
    doc_bits_synth = np.zeros(n, dtype=np.float64)
    doc_bytes_synth = np.zeros(n, dtype=np.float64)
    doc_bits_copy = np.zeros(n, dtype=np.float64)
    doc_bytes_copy = np.zeros(n, dtype=np.float64)

    S = max(1, seq_len // 2)
    for idx, rec in enumerate(recs):
        ids_np = rec["ids"]
        a_mask = rec["a_mask"]
        s_mask = rec["synth_mask"]
        c_mask = rec["copy_mask"]
        doc_bytes_tot[idx] = float(rec["a_bytes"])
        doc_bytes_synth[idx] = float(rec["synth_bytes"])
        doc_bytes_copy[idx] = float(rec["copy_bytes"])

        lo, prev, n_tok = 0, 0, len(ids_np)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            if hi - lo > sf and bool(a_mask[lo + sf:hi].any()):
                win_ids = torch.from_numpy(ids_np[lo:hi].astype(np.int64)).unsqueeze(0).to(device)
                logits = w_helper.logits(win_ids)[0]
                T_w = hi - lo
                nll_bits = F.cross_entropy(logits[sf - 1:T_w - 1], win_ids[0, sf:T_w], reduction="none") / ln2
                sel_a = torch.from_numpy(a_mask[lo + sf:hi]).to(device=device, dtype=torch.bool)
                sel_s = torch.from_numpy(s_mask[lo + sf:hi]).to(device=device, dtype=torch.bool)
                sel_c = torch.from_numpy(c_mask[lo + sf:hi]).to(device=device, dtype=torch.bool)
                doc_bits_tot[idx] += float(nll_bits[sel_a].double().sum().item())
                if bool(sel_s.any()):
                    doc_bits_synth[idx] += float(nll_bits[sel_s].double().sum().item())
                if bool(sel_c.any()):
                    doc_bits_copy[idx] += float(nll_bits[sel_c].double().sum().item())
            if hi == n_tok:
                break
            prev = hi
            lo += S

    if was_train:
        model.train()

    def _safe_ratio(num, den):
        return float(num / den) if den > 0.0 else float("inf")

    return {
        "bpb_total": _safe_ratio(doc_bits_tot.sum(), doc_bytes_tot.sum()),
        "bpb_synth": _safe_ratio(doc_bits_synth.sum(), doc_bytes_synth.sum()),
        "bpb_copy": _safe_ratio(doc_bits_copy.sum(), doc_bytes_copy.sum()),
        "n_docs": n,
        "doc_bits_tot": doc_bits_tot.tolist(),
        "doc_bytes_tot": doc_bytes_tot.tolist(),
        "doc_bits_synth": doc_bits_synth.tolist(),
        "doc_bytes_synth": doc_bytes_synth.tolist(),
        "doc_bits_copy": doc_bits_copy.tolist(),
        "doc_bytes_copy": doc_bytes_copy.tolist(),
    }


def paired_bootstrap_ci(
    bits_a: list, bytes_a: list, bits_b: list, bytes_b: list, n_boot: int = 2000, seed: int = 42
):
    """Exact paired doc-level bootstrap 95% CI for `BPB(arm) - BPB(ctrl)` (negative = arm wins)."""
    ba = np.asarray(bits_a, dtype=np.float64)
    da = np.asarray(bytes_a, dtype=np.float64)
    bb = np.asarray(bits_b, dtype=np.float64)
    db = np.asarray(bytes_b, dtype=np.float64)
    n = min(len(ba), len(bb))
    if n < 2 or da[:n].sum() <= 0 or db[:n].sum() <= 0:
        return {"delta": float("nan"), "lo95": float("nan"), "hi95": float("nan"), "p_better": 0.5}
    ba, da, bb, db = ba[:n], da[:n], bb[:n], db[:n]
    point = float(ba.sum() / da.sum() - bb.sum() / db.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    num_a = ba[idx].sum(axis=1)
    den_a = np.maximum(da[idx].sum(axis=1), 1.0)
    num_b = bb[idx].sum(axis=1)
    den_b = np.maximum(db[idx].sum(axis=1), 1.0)
    diffs = (num_a / den_a) - (num_b / den_b)
    return {
        "delta": round(point, 6),
        "lo95": round(float(np.quantile(diffs, 0.025)), 6),
        "hi95": round(float(np.quantile(diffs, 0.975)), 6),
        "p_better": round(float((diffs < 0.0).mean()), 4),
    }


@torch.no_grad()
def verify_static_causality_and_stateless(model: M.MHGAU, ctok: M.CopyTikTok, device: torch.device, seq_len: int):
    """Verifies strict causality (`causal_max_diff <= 1e-4`) AND strict statelessness (`stateless_diff == 0.0`)."""
    model.eval()
    w = M._M(model, ctok, device, seq_len, dyn_cfg={"enabled": False, "lr_head": 0.0})
    T_test = min(512, max(64, seq_len))
    gen = torch.Generator(device="cpu").manual_seed(777)
    ids1 = torch.randint(0, ctok.vocab_size, (1, T_test), generator=gen, dtype=torch.long).to(device)
    ids2 = ids1.clone()
    cut = T_test // 2
    ids2[0, cut:] = (ids2[0, cut:] + 13) % ctok.vocab_size

    out1_a = w.logits(ids1)
    out2 = w.logits(ids2)
    out1_b = w.logits(ids1)

    causal_diff = float((out1_a[:, :cut] - out2[:, :cut]).abs().max().item())
    stateless_diff = float((out1_a - out1_b).abs().max().item())
    return causal_diff, stateless_diff


# --------------------------------------------------------------------------- Rank-0 Data Preparation
def scan_prefix_metadata(split_dir: str, max_docs: int, timeout_s: float = 35.0):
    """Fast streaming prefix metadata scan of `sessions.jsonl.gz` (~10s for 3,200 docs across ~750 repos!)."""
    import gzip as _gzip
    import re as _re

    t0 = time.perf_counter()
    path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(split_dir, fn)
        if os.path.isfile(p):
            path = p
            break
    if path is None or max_docs <= 0:
        return None, 0.0, "no_jsonl_gz"
    re_res = _re.compile(rb'"resolved"\s*:\s*(true|false|1|0|-1|null)')
    re_repo = _re.compile(rb'"repo"\s*:\s*"([^"]*)"')
    re_inst = _re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')
    res_list = []
    repos = []
    insts = []
    try:
        with _gzip.open(path, "rb") as f:
            for i, line in enumerate(f):
                if i >= max_docs:
                    break
                if (i & 63) == 63 and (time.perf_counter() - t0) > timeout_s:
                    break
                head = line[:640]
                m1 = re_res.search(head)
                if m1:
                    v = m1.group(1)
                    if v in (b"1", b"true"):
                        rv = 1
                    elif v in (b"0", b"false"):
                        rv = 0
                    else:
                        rv = -1
                else:
                    rv = -1
                m2 = re_repo.search(head)
                m3 = re_inst.search(head)
                res_list.append(rv)
                repos.append(m2.group(1).decode("utf-8", "ignore") if m2 else "")
                insts.append(m3.group(1).decode("utf-8", "ignore") if m3 else "")
        n_got = len(res_list)
        if n_got < 16:
            return None, time.perf_counter() - t0, f"too_few:{n_got}"
        return (np.asarray(res_list, dtype=np.int8), repos, insts), time.perf_counter() - t0, None
    except Exception as exc:
        return None, time.perf_counter() - t0, str(exc)


def prepare_shared_screen_data(args, cache_dir: str):
    """Strictly `/data/train`-only repo-disjoint data partitioning, BPE fit, subset retok/pretag, & eval packs."""
    t0 = time.perf_counter()
    train_dir = os.path.join(args.data, "train")
    src_toks, src_offs = DU.load_source_tokens(train_dir)
    n_total = len(src_offs)
    tok_src_path = M.resolve_tokenizer_path(
        os.path.join(args.data, "tokenizer.json"),
        os.path.join(train_dir, "tokenizer.json"),
    )
    src_dec = DU.SourceDecoder(tok_src_path)

    # 1. Fast prefix metadata scan (strictly /data/train): 3,200 docs (~750 unique repos, ~1,850 res1) in ~5-10s!
    n_pool_req = min(n_total, int(args.meta_pool_docs))
    meta, meta_s, meta_err = scan_prefix_metadata(train_dir, max_docs=n_pool_req, timeout_s=args.meta_timeout_s)
    res_arr = meta[0] if meta is not None else None
    repos_list = meta[1] if meta is not None else None
    insts_list = meta[2] if meta is not None else None
    n_pool = len(repos_list) if repos_list is not None else n_pool_req

    # 2. Group pool sessions strictly by repo (fallback hashes doc middle slice + idx, NEVER shared sys prompt!)
    repo_groups = {}
    for i in range(n_pool):
        r_str = repos_list[i] if (repos_list is not None and i < len(repos_list)) else ""
        if r_str:
            rh = DU._hash64_nonzero(r_str.encode("utf-8", "ignore"))
        else:
            lo, hi = int(src_offs[i, 0]), int(src_offs[i, 1])
            mid = lo + (hi - lo) // 3
            mid_b = np.asarray(src_toks[mid:min(hi, mid + 64)], dtype=np.int32).tobytes()
            rh = DU._hash64_nonzero(mid_b + i.to_bytes(8, "little"))
        repo_groups.setdefault(rh, []).append(i)

    all_repos = sorted(repo_groups.keys())
    rng = np.random.default_rng(202604)
    repo_perm = [all_repos[int(k)] for k in rng.permutation(len(all_repos))]
    n_eval_repos = max(1, min(len(repo_perm) - 1, int(round(0.20 * len(repo_perm))))) if len(repo_perm) >= 2 else 0
    eval_repos = set(repo_perm[:n_eval_repos])
    train_repos = repo_perm[n_eval_repos:] if n_eval_repos > 0 else repo_perm

    eval_doc_idxs = []
    for r in sorted(eval_repos):
        eval_doc_idxs.extend(repo_groups[r])
    eval_doc_set = set(eval_doc_idxs)

    def _is_res1(idx):
        return bool(res_arr is not None and idx < len(res_arr) and int(res_arr[idx]) == 1)

    def _doc_len(idx):
        return int(src_offs[idx, 1] - src_offs[idx, 0])

    # Pick unseen_val_res1 (160) & disjoint sel_res1 (32) strictly from eval_repos
    eval_res1 = [i for i in eval_doc_idxs if _is_res1(i) and _doc_len(i) >= 64]
    if len(eval_res1) < args.n_unseen_eval + args.n_sel_eval:
        extra = [i for i in eval_doc_idxs if i not in set(eval_res1) and _doc_len(i) >= 64]
        eval_res1.extend(extra)
    rng_eval = np.random.default_rng(202605)
    if eval_res1:
        perm_e = rng_eval.permutation(len(eval_res1))
        eval_res1 = [eval_res1[int(k)] for k in perm_e]
    n_unseen_take = min(args.n_unseen_eval, max(1, len(eval_res1) - 1)) if len(eval_res1) >= 2 else len(eval_res1)
    unseen_src_idxs = eval_res1[:n_unseen_take]
    sel_src_idxs = eval_res1[n_unseen_take:n_unseen_take + args.n_sel_eval]
    if not sel_src_idxs and unseen_src_idxs:
        sel_src_idxs = unseen_src_idxs[:min(4, len(unseen_src_idxs))]

    # 3. Fit CopyTikTok strictly on train_repos inside pool 0..n_pool-1 (ZERO eval-repo leakage into BPE merges!)
    t_tok0 = time.perf_counter()
    ctok = DU.fit_copy_tokenizer(
        src_toks, src_offs[:n_pool], src_dec,
        target_vocab=args.target_vocab,
        fit_docs=min(args.tok_fit_docs, max(1, n_pool - len(eval_doc_set))),
        seed=args.seed,
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        exclude_src_set=eval_doc_set,
        slice_toks=args.tok_fit_slice_toks,
        max_mb=args.tok_fit_max_mb,
        tc_frac=args.tok_fit_tc_frac,
    )
    t_tok_s = time.perf_counter() - t_tok0
    tagger = DU.ToolArgsTokenTagger(ctok)
    phi_train = tagger.phi_arr
    conj_stats = tagger.conj_stats

    # 4. Build repo-stratified ~18M-token training subset strictly from train_repos
    # Round-robin across train_repos (shuffled) so the subset preserves full repo diversity & res1/res0 mix!
    rng_sub = np.random.default_rng(202606)
    repo_queues = {}
    for r in train_repos:
        docs_r = [i for i in repo_groups[r] if _doc_len(i) >= 32]
        if docs_r:
            p_r = rng_sub.permutation(len(docs_r))
            repo_queues[r] = [docs_r[int(k)] for k in p_r]
    active_repos = list(repo_queues.keys())
    rng_sub.shuffle(active_repos)

    sub_src_idxs = []
    sub_src_toks_sum = 0
    target_src_toks = int(args.subset_tokens)
    ptr = {r: 0 for r in active_repos}
    while sub_src_toks_sum < target_src_toks and active_repos:
        next_active = []
        for r in active_repos:
            q = repo_queues[r]
            k = ptr[r]
            if k < len(q):
                idx = q[k]
                ptr[r] = k + 1
                sub_src_idxs.append(idx)
                sub_src_toks_sum += _doc_len(idx)
                if ptr[r] < len(q):
                    next_active.append(r)
                if sub_src_toks_sum >= target_src_toks:
                    break
        active_repos = next_active

    # Pick seen_train_res1 (80) strictly FROM sub_src_idxs
    sub_res1 = [i for i in sub_src_idxs if _is_res1(i) and _doc_len(i) >= 64]
    if len(sub_res1) < args.n_seen_eval:
        sub_res1.extend([i for i in sub_src_idxs if i not in set(sub_res1) and _doc_len(i) >= 64])
    rng_seen = np.random.default_rng(202607)
    if sub_res1:
        p_s = rng_seen.permutation(len(sub_res1))
        seen_src_idxs = [sub_res1[int(k)] for k in p_s[:args.n_seen_eval]]
    else:
        seen_src_idxs = sub_src_idxs[:min(args.n_seen_eval, len(sub_src_idxs))]

    # 5. Parallel decode + retokenize + pretag ONLY train_subset (~650 docs, ~2-4s!)
    t_retok0 = time.perf_counter()
    n_workers = max(1, min(16, (os.cpu_count() or 4)))

    def _retok_one(src_idx: int):
        slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
        text, has_bos, has_eos = src_dec.decode_body(src_toks, slo, shi)
        body_ids = ctok.encode(text)
        arr = []
        if has_bos and ctok.bos_id >= 0:
            arr.append(ctok.bos_id)
        arr.extend(body_ids)
        if has_eos and ctok.eos_id >= 0:
            arr.append(ctok.eos_id)
        ids = np.asarray(arr, dtype=np.int32)
        n_no_eos = len(ids) - 1 if (len(ids) > 0 and ids[-1] == ctok.eos_id) else len(ids)
        cats = np.zeros(len(ids), dtype=np.uint8)
        if n_no_eos > 0:
            cats[:n_no_eos] = tagger.tag_session_slice(ids[:n_no_eos], 0, n_no_eos)
        return ids, cats

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        sub_res = list(ex.map(_retok_one, sub_src_idxs))

    n_sub = len(sub_res)
    sub_lens = np.array([len(x[0]) for x in sub_res], dtype=np.int64)
    total_sub_toks = int(sub_lens.sum())
    toks = np.empty(total_sub_toks, dtype=np.int32)
    cats = np.empty(total_sub_toks, dtype=np.uint8)
    offs = np.empty((n_sub, 2), dtype=np.int64)
    cur = 0
    for j, (ids_j, cats_j) in enumerate(sub_res):
        L = len(ids_j)
        toks[cur:cur + L] = ids_j
        cats[cur:cur + L] = cats_j
        offs[j, 0] = cur
        offs[j, 1] = cur + L
        cur += L
    t_retok_s = time.perf_counter() - t_retok0

    # 6. Subset metadata + selection plan (exact same within-repo PPS + GoldenEpochResampler as exp04!)
    sub_meta = None
    if meta is not None:
        idx_arr = np.asarray(sub_src_idxs, dtype=np.int64)
        sub_meta = (
            res_arr[idx_arr],
            [repos_list[int(k)] for k in sub_src_idxs],
            [insts_list[int(k)] for k in sub_src_idxs],
        )
    prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = DU.compute_prompt_hashes_and_shards(
        toks, offs, tagger, n_shards=args.stratify_shards, seed=args.seed + 1000
    )
    p_inc, repo_ids, sel_stats = DU.compute_selection_plan(
        offs, sub_meta, prompt_hashes, holdout_set=set(),
        T=args.seq_len,
        one_win_per_sess=bool(args.one_win_per_sess),
        tier_a_frac=args.tier_a_frac,
        repo_alpha=args.repo_alpha,
        res0_rel=args.res0_rel,
        dup_rel=args.dup_rel,
    )
    probe_counts, _, _, _ = DU.probe_corpus_adaptation(cats, offs, args)

    # 7. Parallel pre-tokenize & pre-tag eval packs (seen / unseen / sel)
    t_evp0 = time.perf_counter()

    def _build_ev(src_idx: int):
        slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
        text, _, _ = src_dec.decode_body(src_toks, slo, shi)
        return build_eval_doc_record(text, ctok, tagger)

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        seen_recs = [r for r in ex.map(_build_ev, seen_src_idxs) if r is not None]
        unseen_recs = [r for r in ex.map(_build_ev, unseen_src_idxs) if r is not None]
        sel_recs = [r for r in ex.map(_build_ev, sel_src_idxs) if r is not None]
    t_evp_s = time.perf_counter() - t_evp0

    # 8. Save compact shared cache to disk for ranks 0..7
    os.makedirs(cache_dir, exist_ok=True)
    ctok.save(os.path.join(cache_dir, "ctok.json"))
    np.savez(
        os.path.join(cache_dir, "train_sub.npz"),
        toks=toks,
        offs=offs,
        cats=cats,
        p_inc=p_inc,
        repo_ids=repo_ids,
        sess_hashes=sess_hashes,
        shard_of=shard_of,
        probe_counts=probe_counts,
        phi_train=phi_train,
    )
    torch.save(
        {
            "seen": seen_recs,
            "unseen": unseen_recs,
            "sel": sel_recs,
            "meta_info": {
                "n_total_docs": n_total,
                "n_eval_repos": len(eval_repos),
                "n_train_repos": len(train_repos),
                "n_sub_docs": n_sub,
                "total_sub_toks": total_sub_toks,
                "eff_shards": int(eff_shards),
                "n_seen_eval": len(seen_recs),
                "n_unseen_eval": len(unseen_recs),
                "n_sel_eval": len(sel_recs),
                "meta_s": round(meta_s, 2),
                "meta_err": str(meta_err),
                "tok_fit_s": round(t_tok_s, 2),
                "retok_s": round(t_retok_s, 2),
                "eval_prep_s": round(t_evp_s, 2),
                "total_prep_s": round(time.perf_counter() - t0, 2),
                "conj_stats": conj_stats,
                "sel_stats": sel_stats,
                "tok_src_path": tok_src_path,
            },
        },
        os.path.join(cache_dir, "eval_packs.pt"),
    )


# --------------------------------------------------------------------------- CLI & Main Runner
def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--arm_ids", type=str, default="0,1,2,3,4,5,6,7")
    ap.add_argument("--tiny_test", type=int, default=0)
    # Screen scale & timing (strictly inside 900s total budget including dev scoring!)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--subset_tokens", type=int, default=18_000_000)
    ap.add_argument("--n_seen_eval", type=int, default=80)
    ap.add_argument("--n_unseen_eval", type=int, default=160)
    ap.add_argument("--n_sel_eval", type=int, default=32)
    ap.add_argument("--milestone_seen_docs", type=int, default=48)
    ap.add_argument("--milestone_unseen_docs", type=int, default=96)
    ap.add_argument("--train_budget_s", type=float, default=510.0)
    ap.add_argument("--hard_wall_s", type=float, default=690.0)
    ap.add_argument("--post_reserve_s", type=float, default=150.0)
    ap.add_argument("--max_steps", type=int, default=0)
    # Optimizer & schedule (matched across all 8 arms)
    ap.add_argument("--lr_mult", type=float, default=0.55)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.50)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.78)
    ap.add_argument("--swa_every", type=int, default=10)
    # Tokenizer & selection (matched to exp04)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=1400)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=24.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--meta_pool_docs", type=int, default=3200)
    ap.add_argument("--meta_timeout_s", type=float, default=35.0)
    ap.add_argument("--stratify_shards", type=int, default=8)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--work_match_block", type=int, default=32)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    # 9-Category loss weights + HomoConj-CE + TF-MTP (exact exp04 recipe)
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.65)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=100)
    return ap.parse_args()


def _build_arm_model_cfg(arm: dict, ctok: M.CopyTikTok, args) -> dict:
    if args.tiny_test:
        L = 4 if arm["layers"] == 24 else 2
        D = 64
        M_dim = 128
        H = 2
        hd = 32
        rd = 16
        pat = "SL" if L == 2 else "SSSL"
    else:
        L = int(arm["layers"])
        D = int(arm["hidden"])
        M_dim = int(arm["mlp_dim"])
        H = int(arm["heads"])
        hd = int(args.head_dim)
        rd = int(args.rope_dim)
        pat = str(arm["window_pattern"])
    return dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        seq_len=int(args.seq_len),
        short_window=int(args.short_window),
        window_pattern=pat,
        window_schedule="",
        rope_theta=float(args.rope_theta),
        layers=L,
        hidden=D,
        mlp_dim=M_dim,
        heads=H,
        kv_heads=H,
        gate_groups=min(int(args.gate_groups), H),
        head_dim=hd,
        rope_dim=rd,
        unet_skips=True,
        global_shift_nope=True,
        diag_beta_low=0.05,
        diag_beta_high=0.80,
        use_ctw_isocopy=True,
        use_holo=True,
        use_lexmix_v=True,
        use_ssmax=False,
        use_ptr_sink=False,
        use_recency=True,
        use_lexsym_init=True,
        s_iso_init=0.25,
        ctw0_diag_init=0.5,
        ctw0_bias_init=-2.0,
        holo_gammas=[0.35, 0.65, 0.82],
        atom_init=0.25,
    )


def _run_main():
    t_wall0 = time.perf_counter()
    args = parse()
    if args.tiny_test:
        args.seq_len = min(args.seq_len, 512)
        args.short_window = min(args.short_window, 128)
        args.ce_chunk = min(args.ce_chunk, 256)
        args.ctx_warmup = min(args.ctx_warmup, 64)
        args.target_vocab = min(args.target_vocab, 2048)
        args.tok_fit_docs = min(args.tok_fit_docs, 64)
        args.tok_fit_slice_toks = min(args.tok_fit_slice_toks, 1024)
        args.tok_fit_max_mb = min(args.tok_fit_max_mb, 2.0)
        args.meta_pool_docs = min(args.meta_pool_docs, 160)
        args.subset_tokens = min(args.subset_tokens, 60_000)
        args.n_seen_eval = min(args.n_seen_eval, 4)
        args.n_unseen_eval = min(args.n_unseen_eval, 6)
        args.n_sel_eval = min(args.n_sel_eval, 4)
        args.milestone_seen_docs = min(args.milestone_seen_docs, 4)
        args.milestone_unseen_docs = min(args.milestone_unseen_docs, 4)
        args.log_every = 2
        if args.max_steps <= 0:
            args.max_steps = 8
    use_ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=1800))
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        rank, world, local_rank = 0, 1, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    arm_id_list = [int(x.strip()) for x in args.arm_ids.split(",") if x.strip()]
    arm_id = arm_id_list[rank % len(arm_id_list)]
    arm = dict(ARMS[arm_id])

    cache_dir = os.path.join(args.out, "_exp06_cache")
    loader = None
    _run_ok = False
    try:
        # 1. Rank 0 builds strictly repo-disjoint train_subset + CopyTikTok + eval packs
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            prepare_shared_screen_data(args, cache_dir)
        if use_ddp:
            dist.barrier()

        # 2. All ranks load shared subset, tokenizer, and pre-tagged eval packs
        ctok = M.CopyTikTok.load(os.path.join(cache_dir, "ctok.json"))
        sub_npz = np.load(os.path.join(cache_dir, "train_sub.npz"))
        toks = sub_npz["toks"]
        offs = sub_npz["offs"]
        cats = sub_npz["cats"]
        p_inc = sub_npz["p_inc"]
        repo_ids = sub_npz["repo_ids"]
        sess_hashes = sub_npz["sess_hashes"]
        shard_of = sub_npz["shard_of"]
        probe_counts = sub_npz["probe_counts"]
        phi_train = sub_npz["phi_train"]
        eval_packs = torch.load(os.path.join(cache_dir, "eval_packs.pt"), map_location="cpu", weights_only=False)
        seen_recs = eval_packs["seen"]
        unseen_recs = eval_packs["unseen"]
        sel_recs = eval_packs["sel"]
        prep_meta = eval_packs["meta_info"]
        total_sub_toks = int(prep_meta["total_sub_toks"])
        eff_shards = int(prep_meta["eff_shards"])

        # 3. Build identical deterministic bin-packing stream (`world=1, B=1, T=seq_len, seed=args.seed`)
        T = int(args.seq_len)
        resampler = DU.GoldenEpochResampler(p_inc, repo_ids, holdout_set=set(), seed=args.seed + 777)
        mcfg = _build_arm_model_cfg(arm, ctok, args)
        pat_u = str(mcfg["window_pattern"]).upper()
        layer_windows = [
            -1 if ((pat_u[l_i % len(pat_u)] == "L") or (l_i == mcfg["layers"] - 1)) else int(mcfg["short_window"])
            for l_i in range(mcfg["layers"])
        ]
        epoch_cache = {}

        def pack_fn(T_cur: int, ep: int):
            cw = min(int(args.ctx_warmup), T_cur // 4)
            return DU.pack_epoch_sharded_bins(
                offs, T_cur, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
            )

        # 4. Build arm model, single-GPU ZeRO-1 SplitMuonH (`world=1`), CE workspace, MTP, & arm hooks
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(args.seed)
        D = int(mcfg["hidden"])
        V = int(ctok.vocab_size)
        n_total_params = sum(p.numel() for p in model.parameters())
        n_nonemb_params = n_total_params - model.embed.weight.numel() - model.lm_head.weight.numel()

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), V)] = None
        smem_ok = CK.verify_dense_bf16_ce(V, D, device) if (args.smem_ce and device.type == "cuda") else False

        if args.compile and device.type == "cuda" and not args.tiny_test:
            OZ.compile_optim_helpers()
        opt = OZ.ShardedSplitMuonH(
            model, rank=0, world=1,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=100,
        )
        if args.compile and device.type == "cuda" and not args.tiny_test:
            opt.warmup_compiled_helpers()

        rope_cos, rope_sin = M.rope_tables(T, mcfg["rope_dim"], mcfg["rope_theta"], device)
        ce_chunk_eff = min(int(args.ce_chunk), T)
        ce_ws = CK.DenseBF16CEWorkspace(chunk=ce_chunk_eff, vocab=V, hidden=D, device=device, world=1)

        # Training-only TF-MTP-{2,3} (identical across all 8 arms)
        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0 and not args.tiny_test
        mtp_cap = min(int(args.mtp_cap), T)
        if use_mtp:
            mtp_mod = DU.ToolCallMTPAdapter(D, eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(args.seed)
            mtp_params = list(mtp_mod.parameters())
            mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
            mtp_flat_views = []
            off_m = 0
            for p in mtp_params:
                nm = p.numel()
                fv = mtp_flat_buf[off_m:off_m + nm].view_as(p)
                mtp_flat_views.append(fv)
                p.grad = fv
                off_m += nm

            def _make_mtp_opt():
                return torch.optim.AdamW(
                    mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                    fused=torch.cuda.is_available(),
                )

            mtp_opt = _make_mtp_opt()
            mtp_ws = CK.DenseBF16CEWorkspace(chunk=mtp_cap, vocab=V, hidden=D, device=device, world=1, alloc_wgrad=False)
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        # Arm-specific Group B mechanisms
        memgate = MemGate64((len(toks) + 63) // 64, device=device) if arm["memgate"] else None
        raw_nll_buf = torch.empty(T, dtype=torch.float32, device=device) if arm["memgate"] else None
        ema_teacher = FP32EMATeacher(model, decay=0.995) if arm["ema_kd"] else None
        z_loss_coeff = float(arm["z_loss_coeff"])
        neftune_eta_max = float(arm["neftune_eta"])
        tok_drop_p_max = float(arm["tok_drop_p"])

        # 9-Category LUTs & HomoConj tables
        w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, args.w_reply, args.w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src], dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 0.60, 0.0], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([False, False, False, False, False, False, True, True, True], dtype=torch.bool, device=device)
        phi_lut_gpu = torch.from_numpy(phi_train.astype(np.int64)).to(device)
        has_conj_vocab = (int(np.sum(phi_train >= 0)) > 0) and (args.beta_conj_max > 0.0)
        args_stats_out = [torch.zeros((), dtype=torch.float32, device=device), torch.zeros((), dtype=torch.float32, device=device)]
        eot_id = ctok.token_to_id("<|eot_id|>")
        if eot_id is None:
            eot_id = -1

        base_scale = (512.0 / float(D)) ** 0.5 * float(args.lr_mult)
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        anneal_min_dead = 1.0 if args.anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if args.anneal_min >= 0.999 else 0.50
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        def compute_aux_schedules(t_frac: float, af_cur: float):
            if t_frac <= args.anneal_start:
                af_dead, af_src = 1.0, 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
            p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
            w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
            w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
            if t_frac >= args.stage2_end:
                stg12_scale = 0.0
            elif t_frac <= args.stage1_end:
                stg12_scale = 1.0
            else:
                stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)
            beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        def run_step(
            batch_tuple,
            step_idx: int,
            lr_cur: float,
            adam_lr_cur: float,
            af_cur: float,
            mom_cd_cur: float,
            t_frac_cur: float,
            is_warmup: bool = False,
        ):
            ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid, cat_in, blk_tgt = batch_tuple
            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)

            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf

            # Arm 3 / 7: Zero-FLOP Pass-1 Unseen-NLL Block Memorization Gating (before CE!)
            if memgate is not None and not is_warmup:
                w_tot = w_tot * memgate.compute_weights(blk_tgt, valid)

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_tgt = torch.where(use_conj, raw_phi, -1)
            else:
                conj_tgt = None

            mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
            idx2 = idx3 = w2_sel = w3_sel = None
            w2_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_sum = torch.zeros((), dtype=torch.float32, device=device)
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    k2 = min(mtp_cap, N_loc - 1)
                    w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap, N_loc - 2)
                    w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                    w3_sum = w3_sel.sum()

            w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

            opt.zero_grads()
            if mtp_flat_buf is not None:
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv

            # Arm 2 / 7: Length-Invariant Cooldown-Annealed NEFTune (0.0 at t >= 0.78)
            if neftune_eta_max > 0.0 and t_frac_cur < 0.78:
                nef_cur = neftune_eta_max * (1.0 - t_frac_cur / 0.78)
            else:
                nef_cur = 0.0

            # Arm 5: Copy-Safe Input Context Token Dropout (strictly cat_in in {0,2,3,4}, 0.0 at t >= 0.78)
            if tok_drop_p_max > 0.0 and t_frac_cur < 0.78:
                tdp_cur = tok_drop_p_max * (1.0 - t_frac_cur / 0.78)
                td_mask = (
                    ((cat_in == 0) | (cat_in == 2) | (cat_in == 3) | (cat_in == 4))
                    & doc_keep
                    & (ids != ctok.bos_id)
                    & (ids != ctok.eos_id)
                )
            else:
                tdp_cur = 0.0
                td_mask = None

            if use_direct_leaf:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx,
                    log_pos=log_pos, sink_local=sink_local,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                    neftune_eta=nef_cur,
                    tok_drop_p=tdp_cur,
                    tok_drop_mask=td_mask,
                )
            else:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx,
                    log_pos=log_pos, sink_local=sink_local,
                    neftune_eta=nef_cur,
                    tok_drop_p=tdp_cur,
                    tok_drop_mask=td_mask,
                )

            # Main Fused BF16 SMEM CE (+ Arm 1/7 Z-Loss, + Arm 3/7 raw_nll_buf, head_works_list=None -> local copy!)
            loss_main = CK.FusedDenseBF16CE.apply(
                h, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], None, 1.0, ce_ws, opt.g_head_sh, None, args_stats_out,
                conj_tgt, beta_conj_cur, True,
                z_loss_coeff, raw_nll_buf,
            )

            # Arm 3 / 7: Update per-block unseen & last NLL table (zero extra FLOPs!)
            if memgate is not None and not is_warmup:
                memgate.update(blk_tgt, valid, raw_nll_buf)

            total_loss = loss_main

            # Arm 4: FP32 Slow-EMA Teacher PS-KD on tool_args rows AFTER CE (adds into opt.g_head_sh!)
            if (
                ema_teacher is not None
                and ema_teacher.initialized
                and not is_warmup
                and (0.30 <= t_frac_cur <= 0.85)
                and (step_idx % 2 == 0)
            ):
                a_idx = torch.nonzero(a_mask > 0.0, as_tuple=False).squeeze(-1)
                if a_idx.numel() > 0:
                    kd_prog = (t_frac_cur - 0.30) / (0.85 - 0.30)
                    alpha_kd = 0.20 * max(0.0, 1.0 - kd_prog)
                    with torch.no_grad():
                        h_tea = ema_teacher.model.hidden(
                            ids, cos, sin, doc_keep, cu, mx,
                            log_pos=log_pos, sink_local=sink_local,
                        )
                    loss_kd = ChunkedToolArgsKDLoss.apply(
                        h, opt.head_act, h_tea, ema_teacher.model.lm_head.weight,
                        a_idx, alpha_kd, 1.5, opt.g_head_sh, 512,
                    )
                    total_loss = total_loss + loss_kd

            # Detached-Head TF-MTP-{2,3}
            if mtp_active:
                W_det = opt.head_act.detach()
                emb_det = model.embed.weight.detach()
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt.index_select(0, idx2)))
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0, None,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    z3 = mtp_mod.head3(
                        h.index_select(0, idx3),
                        emb_det.index_select(0, tgt.index_select(0, idx3)),
                        emb_det.index_select(0, tgt.index_select(0, idx3 + 1)),
                    )
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0, None,
                    )
                    total_loss = total_loss + lam3_cur * loss3

            total_loss.backward()

            if not use_direct_leaf:
                for l_idx, blk in enumerate(model.layers):
                    w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
                    w_uvqk_leaf.grad = torch.cat(
                        [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                    )
                    wo_leaf.grad = blk.w_o.weight.grad
                    if blk.mlp_dim > 0 and w_gu_leaf is not None:
                        w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                        w_down_leaf.grad = blk.w_down.weight.grad
                if opt.w_ve_all_leaf is not None:
                    opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                for p in opt.muon_params:
                    p.grad = None

            st = opt.step(lr_cur, adam_lr_cur, None, None, mom_cd_frac=mom_cd_cur, batch_mult=1.0)

            if mtp_active and lr_cur > 0.0:
                mtp_norm = mtp_flat_buf.norm()
                mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                for grp in mtp_opt.param_groups:
                    grp["lr"] = mtp_lr
                mtp_opt.step()

            if not use_direct_leaf:
                opt.sync_fp32_to_model()

            # Arm 4: Update FP32 slow-EMA shadow weights starting at t_frac >= 0.20
            if ema_teacher is not None and not is_warmup and t_frac_cur >= 0.20:
                ema_teacher.update_from_opt(opt, model)

            return float(loss_main.item()), st

        # 5. Fast unclocked kernel/allocator warmup (strictly undone before clock.start())
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        warm_loader = DU.StageLoader(
            toks, cats, T, 1, 0, 1, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        )
        run_step(warm_loader.next(device), 0, 0.0, 0.0, 1.0, 0.0, 0.05, is_warmup=True)
        warm_loader.stop()

        model.load_state_dict(init_sd)
        del init_sd
        if use_mtp and init_mtp_sd is not None:
            mtp_mod.load_state_dict(init_mtp_sd)
            del init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        if memgate is not None:
            memgate.reset()
        if ema_teacher is not None:
            ema_teacher.reset_from_model(model)

        loader = DU.StageLoader(
            toks, cats, T, 1, 0, 1, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        )
        first_batch = loader.next(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        # 6. Shared wall-clock budget broadcast from rank 0 + single lockstep clock.start()
        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        wall_so_far = time.perf_counter() - t_wall0
        avail_s = max(60.0, min(raw_budget_s - wall_so_far - args.post_reserve_s, args.hard_wall_s - wall_so_far))
        train_budget_s = min(float(args.train_budget_s), avail_s)
        hard_deadline = t_wall0 + min(float(args.hard_wall_s), raw_budget_s - args.post_reserve_s)
        bc_t = torch.tensor([train_budget_s, hard_deadline - t_wall0], dtype=torch.float64, device=device)
        if use_ddp:
            dist.broadcast(bc_t, src=0)
        train_budget_s = float(bc_t[0].item())
        hard_deadline = t_wall0 + float(bc_t[1].item())

        if rank == 0:
            print(
                f"[exp06 setup] prep={prep_meta['total_prep_s']}s (meta={prep_meta['meta_s']}s "
                f"tok={prep_meta['tok_fit_s']}s retok={prep_meta['retok_s']}s evp={prep_meta['eval_prep_s']}s) "
                f"sub={prep_meta['n_sub_docs']} docs ({total_sub_toks/1e6:.2f}M toks) "
                f"eval=(seen={len(seen_recs)}, unseen={len(unseen_recs)}, sel={len(sel_recs)}) "
                f"train_budget={train_budget_s:.1f}s raw_budget={raw_budget_s:.1f}s",
                flush=True,
            )
        print(
            f"[arm r={rank}] id={arm['id']} name={arm['name']} "
            f"arch={mcfg['layers']}L x {mcfg['hidden']}D x {mcfg['mlp_dim']}M "
            f"params={n_total_params/1e6:.2f}M(non_emb={n_nonemb_params/1e6:.2f}M) "
            f"smem_ce={smem_ok} z={z_loss_coeff} nef={neftune_eta_max} mg={arm['memgate']} "
            f"ema_kd={arm['ema_kd']} td={tok_drop_p_max}",
            flush=True,
        )

        # Equal-token milestone thresholds (1.0x, 2.5x, 4.0x raw subset tokens)
        milestone_mults = [1.0, 2.5, 4.0] if not args.tiny_test else [0.5]
        next_ms_idx = 0
        milestones = []

        # Single lockstep clock.start() wrapping all 8 independent arms
        clock.start()
        step = 0
        total_tokens = 0
        train_time_s = 0.0
        eval_time_s = 0.0

        while True:
            if args.max_steps > 0:
                if step >= args.max_steps:
                    break
                t_frac = min(1.0, float(step) / float(max(1, args.max_steps)))
            else:
                if train_time_s >= train_budget_s or time.perf_counter() >= hard_deadline:
                    break
                t_frac = min(1.0, train_time_s / max(1.0, train_budget_s))

            step += 1
            total_tokens += T
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            lr_cur, af_cur, mom_cd_cur = DU.clock_wsd_schedule(
                step, t_frac, peak_lr,
                warmup_steps=args.warmup_steps,
                wsd_decay=args.wsd_decay,
                min_lr_frac=args.min_lr_frac,
                anneal_start=args.anneal_start,
                anneal_min=args.anneal_min,
                mom_cooldown=bool(args.mom_cooldown),
            )
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

            ts0 = time.perf_counter()
            loss_v, st = run_step(batch_cur, step, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, t_frac)
            if device.type == "cuda":
                torch.cuda.synchronize()
            train_time_s += time.perf_counter() - ts0

            if args.use_swa and t_frac >= args.swa_start and (step % max(1, args.swa_every) == 0):
                opt.update_swa()

            if step % max(1, args.log_every) == 0 or step == 1:
                ep_f = total_tokens / max(1.0, float(total_sub_toks))
                mg_str = ""
                if memgate is not None and memgate.total_valid_toks > 0:
                    mg_str = f" mg_damped={100.0*memgate.total_damped_toks/memgate.total_valid_toks:.1f}%"
                print(
                    f"[r={rank} {arm['name']}] step={step} ep={ep_f:.2f}x t={train_time_s:.1f}s "
                    f"tf={t_frac:.2f} lr={lr_cur:.4g} loss={loss_v:.4f}{mg_str}",
                    flush=True,
                )

            # Equal-token milestone eval (fast subset, paused out of train_time_s!)
            if (
                next_ms_idx < len(milestone_mults)
                and total_tokens >= int(round(milestone_mults[next_ms_idx] * total_sub_toks))
                and (args.max_steps > 0 or (hard_deadline - time.perf_counter()) > 25.0)
            ):
                ms_mult = milestone_mults[next_ms_idx]
                next_ms_idx += 1
                te0 = time.perf_counter()
                opt.sync_fp32_to_model()
                ev_s = eval_doc_pack(model, ctok, seen_recs, T, device, max_docs=args.milestone_seen_docs)
                ev_u = eval_doc_pack(model, ctok, unseen_recs, T, device, max_docs=args.milestone_unseen_docs)
                ev_dt = time.perf_counter() - te0
                eval_time_s += ev_dt
                rec_ms = {
                    "mult": ms_mult,
                    "step": step,
                    "tokens": total_tokens,
                    "train_s": round(train_time_s, 2),
                    "lr": round(lr_cur, 6),
                    "seen_tot": round(ev_s["bpb_total"], 6),
                    "unseen_tot": round(ev_u["bpb_total"], 6),
                    "gap": round(ev_u["bpb_total"] - ev_s["bpb_total"], 6),
                    "unseen_synth": round(ev_u["bpb_synth"], 6),
                    "unseen_copy": round(ev_u["bpb_copy"], 6),
                }
                milestones.append(rec_ms)
                print(
                    f"[MS {ms_mult:.1f}x | r={rank} {arm['name']}] step={step} t={train_time_s:.1f}s "
                    f"seen={rec_ms['seen_tot']:.5f} unseen={rec_ms['unseen_tot']:.5f} "
                    f"gap={rec_ms['gap']:+.5f} synth={rec_ms['unseen_synth']:.5f} copy={rec_ms['unseen_copy']:.5f}",
                    flush=True,
                )

        # Synchronize all 8 arms before single lockstep clock.stop()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()
        clock.stop()

        # 7. Comprehensive Final + Post-SWA Evaluation on Full Seen (80), Unseen (160), & Sel (32)
        opt.sync_fp32_to_model()
        final_sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ev_final_seen = eval_doc_pack(model, ctok, seen_recs, T, device)
        ev_final_unseen = eval_doc_pack(model, ctok, unseen_recs, T, device)
        ev_final_sel = eval_doc_pack(model, ctok, sel_recs, T, device)

        best_state = "final"
        best_seen, best_unseen, best_sel = ev_final_seen, ev_final_unseen, ev_final_sel
        ev_swa_seen = ev_swa_unseen = ev_swa_sel = None

        if args.use_swa and opt.swa_n > 0:
            opt.sync_swa_to_model()
            ev_swa_seen = eval_doc_pack(model, ctok, seen_recs, T, device)
            ev_swa_unseen = eval_doc_pack(model, ctok, unseen_recs, T, device)
            ev_swa_sel = eval_doc_pack(model, ctok, sel_recs, T, device)
            if ev_swa_sel["bpb_total"] < ev_final_sel["bpb_total"]:
                best_state = f"swa({opt.swa_n})"
                best_seen, best_unseen, best_sel = ev_swa_seen, ev_swa_unseen, ev_swa_sel
            else:
                model.load_state_dict({k: v.to(device) for k, v in final_sd_cpu.items()})
        del final_sd_cpu

        arm_report = {
            "rank": rank,
            "arm": arm,
            "mcfg": mcfg,
            "params_M": round(n_total_params / 1e6, 3),
            "nonemb_M": round(n_nonemb_params / 1e6, 3),
            "steps": step,
            "tokens": total_tokens,
            "epochs": round(total_tokens / max(1.0, float(total_sub_toks)), 3),
            "train_s": round(train_time_s, 2),
            "eval_s": round(eval_time_s, 2),
            "tok_per_s": int(round(total_tokens / max(1e-6, train_time_s))),
            "swa_n": int(opt.swa_n),
            "best_state": best_state,
            "memgate_damped_pct": (
                round(100.0 * memgate.total_damped_toks / max(1, memgate.total_valid_toks), 2)
                if memgate is not None
                else 0.0
            ),
            "milestones": milestones,
            "final": {
                "seen_tot": round(ev_final_seen["bpb_total"], 6),
                "unseen_tot": round(ev_final_unseen["bpb_total"], 6),
                "gap": round(ev_final_unseen["bpb_total"] - ev_final_seen["bpb_total"], 6),
                "unseen_synth": round(ev_final_unseen["bpb_synth"], 6),
                "unseen_copy": round(ev_final_unseen["bpb_copy"], 6),
                "sel_tot": round(ev_final_sel["bpb_total"], 6),
            },
            "swa": (
                {
                    "seen_tot": round(ev_swa_seen["bpb_total"], 6),
                    "unseen_tot": round(ev_swa_unseen["bpb_total"], 6),
                    "gap": round(ev_swa_unseen["bpb_total"] - ev_swa_seen["bpb_total"], 6),
                    "unseen_synth": round(ev_swa_unseen["bpb_synth"], 6),
                    "unseen_copy": round(ev_swa_unseen["bpb_copy"], 6),
                    "sel_tot": round(ev_swa_sel["bpb_total"], 6),
                }
                if ev_swa_unseen is not None
                else None
            ),
            "best": {
                "seen_tot": round(best_seen["bpb_total"], 6),
                "unseen_tot": round(best_unseen["bpb_total"], 6),
                "gap": round(best_unseen["bpb_total"] - best_seen["bpb_total"], 6),
                "unseen_synth": round(best_unseen["bpb_synth"], 6),
                "unseen_copy": round(best_unseen["bpb_copy"], 6),
                "sel_tot": round(best_sel["bpb_total"], 6),
            },
            "per_doc_unseen": {
                "bits_tot": best_unseen["doc_bits_tot"],
                "bytes_tot": best_unseen["doc_bytes_tot"],
                "bits_synth": best_unseen["doc_bits_synth"],
                "bytes_synth": best_unseen["doc_bytes_synth"],
                "bits_copy": best_unseen["doc_bits_copy"],
                "bytes_copy": best_unseen["doc_bytes_copy"],
            },
        }

        if use_ddp:
            all_reports = [None for _ in range(world)]
            dist.all_gather_object(all_reports, arm_report)
        else:
            all_reports = [arm_report]

        # 8. Rank 0 computes Paired Bootstrap 95% CIs vs Arm 0 & selects winner on disjoint sel_res1
        best_rank = 0
        summary_compact = {}
        if rank == 0:
            ctrl = next((r for r in all_reports if r["arm"]["id"] == 0), all_reports[0])
            ctrl_pd = ctrl["per_doc_unseen"]
            boot_vs_ctrl = {}
            for r in all_reports:
                aid = r["arm"]["id"]
                pd = r["per_doc_unseen"]
                boot_vs_ctrl[aid] = {
                    "total": paired_bootstrap_ci(pd["bits_tot"], pd["bytes_tot"], ctrl_pd["bits_tot"], ctrl_pd["bytes_tot"]),
                    "synth": paired_bootstrap_ci(pd["bits_synth"], pd["bytes_synth"], ctrl_pd["bits_synth"], ctrl_pd["bytes_synth"]),
                    "copy": paired_bootstrap_ci(pd["bits_copy"], pd["bytes_copy"], ctrl_pd["bits_copy"], ctrl_pd["bytes_copy"]),
                    "delta_gap": round(r["best"]["gap"] - ctrl["best"]["gap"], 6),
                }

            best_rep = min(all_reports, key=lambda r: r["best"]["sel_tot"])
            best_rank = int(best_rep["rank"])

            print("\n" + "=" * 116, flush=True)
            print("[EXP06 GROUP B 8-ARM DATADECIDE SUMMARY — EQUAL WALL-CLOCK POST-SWA & PAIRED BOOTSTRAP 95% CI vs ARM 0]", flush=True)
            print("=" * 116, flush=True)
            print(
                f"{'Arm':<18} {'Steps':>5} {'Ep':>5} {'State':<9} {'Seen':>8} {'Unseen':>8} {'Gap':>8} "
                f"{'Synth':>8} {'Copy':>8} {'dUnseen [95% CI]':>26} {'p<0':>6} {'Sel':>8}",
                flush=True,
            )
            for r in sorted(all_reports, key=lambda x: x["arm"]["id"]):
                aid = r["arm"]["id"]
                b = r["best"]
                ci = boot_vs_ctrl[aid]["total"]
                ci_s = (
                    "CONTROL"
                    if aid == ctrl["arm"]["id"]
                    else f"{ci['delta']:+.5f} [{ci['lo95']:+.5f},{ci['hi95']:+.5f}]"
                )
                print(
                    f"{aid}:{r['arm']['name']:<16} {r['steps']:>5} {r['epochs']:>4.2f}x {r['best_state']:<9} "
                    f"{b['seen_tot']:>8.5f} {b['unseen_tot']:>8.5f} {b['gap']:>+8.5f} "
                    f"{b['unseen_synth']:>8.5f} {b['unseen_copy']:>8.5f} {ci_s:>26} {ci['p_better']:>6.3f} {b['sel_tot']:>8.5f}",
                    flush=True,
                )
            print("-" * 116, flush=True)
            print("[EQUAL-TOKEN MILESTONES (1.0x / 2.5x / 4.0x raw subset epochs)]", flush=True)
            for r in sorted(all_reports, key=lambda x: x["arm"]["id"]):
                ms_s = " | ".join(
                    f"{m['mult']:.1f}x: s={m['seen_tot']:.5f} u={m['unseen_tot']:.5f} g={m['gap']:+.5f} (st={m['step']},t={m['train_s']}s)"
                    for m in r["milestones"]
                )
                print(f"  {r['arm']['id']}:{r['arm']['name']:<16} -> {ms_s}", flush=True)
            print("=" * 116, flush=True)
            print(
                f"[WINNER on disjoint sel_res1 ({len(sel_recs)} docs)] rank={best_rank} "
                f"arm={best_rep['arm']['id']}:{best_rep['arm']['name']} sel={best_rep['best']['sel_tot']:.5f} "
                f"unseen={best_rep['best']['unseen_tot']:.5f}",
                flush=True,
            )

            summary_compact = {
                "prep": prep_meta,
                "winner_rank": best_rank,
                "winner_arm": best_rep["arm"]["name"],
                "arms": [
                    {k: v for k, v in r.items() if k not in ("per_doc_unseen", "mcfg")}
                    for r in sorted(all_reports, key=lambda x: x["arm"]["id"])
                ],
                "bootstrap_vs_ctrl": boot_vs_ctrl,
            }
            print("[EXP06_JSON_SUMMARY] " + json.dumps(summary_compact), flush=True)

        br_t = torch.tensor([best_rank], dtype=torch.int64, device=device)
        if use_ddp:
            dist.broadcast(br_t, src=0)
        best_rank = int(br_t.item())

        # 9. Winning rank verifies strict static causality + statelessness and exports /out checkpoint
        if rank == best_rank:
            cau_diff, sl_diff = verify_static_causality_and_stateless(model, ctok, device, T)
            print(
                f"[export r={rank} {arm['name']}] causal_max_diff={cau_diff:.3e} stateless_diff={sl_diff:.3e}",
                flush=True,
            )
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": prep_meta["tok_src_path"],
                "dyn_eval": {"enabled": False, "lr_head": 0.0},
                "pointer_enabled": False,
                "rendercopy_bonus": None,
                "train_summary": {
                    "winner_arm": arm["name"],
                    "winner_rank": rank,
                    "steps": step,
                    "total_tokens": int(total_tokens),
                    "train_s": round(train_time_s, 2),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "causal_max_diff": float(cau_diff),
                    "stateless_diff": float(sl_diff),
                    "best_metrics": arm_report["best"],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] exported arm={arm['id']}:{arm['name']} wall={time.perf_counter()-t_wall0:.1f}s "
                f"unseen={arm_report['best']['unseen_tot']:.5f} seen={arm_report['best']['seen_tot']:.5f}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        if rank == 0 and os.path.isdir(cache_dir):
            shutil.rmtree(cache_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
