"""Self-contained Main Line v2 (`v1_130m`) Group D 200-step Parity + ABBA + 4-Ladder Verification Suite (`sr-53`)."""
from __future__ import annotations

import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
for _d in (_jit_root, f"{_jit_root}/triton", f"{_jit_root}/inductor", f"{_jit_root}/torch_ext"):
    os.makedirs(_d, mode=0o755, exist_ok=True)
    try:
        os.chmod(_d, 0o755)
    except OSError:
        pass
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FRAC = float(os.environ.get("V2_FRAC", "0.01"))

import argparse
import atexit
import datetime
import json
import math
import queue
import shutil
import statistics
import sys
import threading
import time
import types
import warnings

_LADDER4_SUMMARY: list[str] = []


def _emit_ladder4_summary():
    for ln in _LADDER4_SUMMARY:
        print(f"[ladder4 summary] {ln}", flush=True)


atexit.register(_emit_ladder4_summary)

warnings.filterwarnings("ignore", message=".*Online softmax is disabled on the fly.*")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

torch._dynamo.config.cache_size_limit = 128
if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
    torch._dynamo.config.accumulated_cache_size_limit = 512

from nanotb import clock

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import cuda_kernels as CK
import data_prep as DP
import inkling_attn_fused as IAF_G1
import inkling_attnres_v2 as IAR2_G5
import inkling_ckpt
import inkling_sconv as SCONV_G4
import inkling_static_sconv
import inkling_step_fused as ISF
import lexical as LEX_G2B
import model as M
import optim_zero1 as OZ_G6

import stock_inkling_attn_fused as IAF_STOCK
import stock_inkling_attnres_v2 as IAR2_STOCK
import stock_inkling_sconv as SCONV_STOCK
import stock_lexical as LEX_STOCK
import stock_optim_zero1 as OZ_STOCK
from ladder4_bench import run_4ladder_matrix


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=FRAC)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--inter", type=int, default=576)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv_heads", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--qk_l2_clip", type=float, default=16.0)
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--act_ckpt", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--wall_reserve_s", type=float, default=90.0)
    ap.add_argument("--kernel_set", default="auto", choices=["auto", "gd_joint_opt", "v2_base"])
    return ap.parse_args()


def build_model_config(args, ctok: M.CopyTikTok) -> dict:
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    L = int(args.layers)
    loop_start = min(3, max(0, L - 1))
    return dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        eot_id=eot_id,
        layers=L,
        hidden=int(args.hidden),
        inter=int(args.inter),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=int(args.head_dim),
        qk_l2_clip_threshold=float(args.qk_l2_clip),
        seq_len=int(args.seq_len),
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        sconv_kernel_size=4,
        loop_start=loop_start,
        loop_end=L,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=bool(args.act_ckpt),
        full_attn_every=6,
        full_attn_offset=3,
        use_split_band=True,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )


class InklingLoader:
    """Background prefetch loader supporting both stock (`next`) and G7 zero-sync (`next_with_cu`)."""

    def __init__(
        self,
        stream: DP.FracInklingStream,
        B: int,
        rank: int,
        world: int,
        data_seed: int,
        start_step: int,
        pin: bool = True,
        micro: int = 0,
        eos_id: int = -1,
    ):
        self.st = stream
        self.n = stream.n
        rng = np.random.default_rng(data_seed)
        if self.n == 1:
            self.a, self.b = 1, 0
        else:
            while True:
                a = int(rng.integers(1, self.n))
                if math.gcd(a, self.n) == 1:
                    break
            self.a, self.b = a, int(rng.integers(0, self.n))
        self.B = int(B)
        self.bl = self.B // int(world)
        self.lo = int(rank) * self.bl
        self.pin = bool(pin)
        self.micro = int(micro)
        self.eos_id = int(eos_id)
        self.q: queue.Queue = queue.Queue(maxsize=3)
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, args=(int(start_step),), daemon=True)
        self._thr.start()

    def wid(self, i: int) -> int:
        return (self.a * (i % self.n) + self.b) % self.n

    def _run(self, start_s: int):
        s = start_s
        do_cu = (self.micro > 0 and self.eos_id >= 0)
        n_m = (self.bl // self.micro) if do_cu else 0
        while not self._stop.is_set():
            pairs = [self.st.window(self.wid(s * self.B + j)) for j in range(self.lo, self.lo + self.bl)]
            ids_np = np.stack([p[0] for p in pairs])
            cats_np = np.stack([p[1] for p in pairs])
            ids = torch.from_numpy(ids_np)
            cats = torch.from_numpy(cats_np)
            cu_items = None
            if do_cu:
                cu_items = []
                for m_i in range(n_m):
                    cu_np, mx = ISF.cu_seqlens_and_max_np(
                        ids_np[m_i * self.micro : (m_i + 1) * self.micro], self.eos_id
                    )
                    cu_t = torch.from_numpy(cu_np)
                    if self.pin:
                        cu_t = cu_t.pin_memory()
                    cu_items.append((cu_t, mx))
            if self.pin:
                ids = ids.pin_memory()
                cats = cats.pin_memory()
            while not self._stop.is_set():
                try:
                    self.q.put((ids, cats, cu_items), timeout=0.2)
                    break
                except queue.Full:
                    continue
            s += 1

    def next(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ids, cats, _ = self.q.get()
        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin)

    def next_with_cu(self, device: torch.device):
        ids, cats, cu_items = self.q.get()
        cu_gpu = (
            [(cu_t.to(device, non_blocking=self.pin), mx) for cu_t, mx in cu_items]
            if cu_items is not None
            else None
        )
        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin), cu_gpu

    def stop(self):
        self._stop.set()


USE_COMPILED_MTP = True


def _set_compiled_mtp(flag: bool) -> None:
    global USE_COMPILED_MTP
    USE_COMPILED_MTP = bool(flag)


class _MTPHorizonHead(torch.nn.Module):
    def __init__(self, d: int, n_ctx_toks: int = 1, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.eps = float(eps)
        in_d = self.d * (1 + int(n_ctx_toks))
        mid = max(256, self.d // 2)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_d, mid, bias=False)
        self.w_cand = torch.nn.Linear(in_d, mid, bias=False)
        self.w_proj = torch.nn.Linear(mid, self.d, bias=False)
        self.out_ln = torch.nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(self.w_proj.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        if USE_COMPILED_MTP and torch.is_grad_enabled() and h_sel.is_cuda:
            if len(e_toks) == 1:
                return ISF.run_mtp_head2(self, h_sel, e_toks[0])
            if len(e_toks) == 2:
                return ISF.run_mtp_head3(self, h_sel, e_toks[0], e_toks[1])
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


class ToolCallMTPAdapter(torch.nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


def step_wsd_schedule(
    step_1idx: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.60,
    anneal_min: float = 0.15,
    mom_cooldown: bool = True,
):
    t_frac = min(1.0, max(0.0, (float(step_1idx) - 0.5) / float(max(1, total_steps))))
    warm = min(1.0, float(step_1idx) / float(max(1, warmup_steps)))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)
    lr = peak_lr * min(warm, wsd_f)

    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog
    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return t_frac, lr, af, mom_cd_frac


def compute_aux_schedules(t_frac: float, has_conj_vocab: bool, use_mtp: bool, anneal_min: float = 0.15):
    anneal_start = 0.60
    anneal_min_dead = 0.15
    anneal_min_src = max(0.50, float(anneal_min))
    stage1_end = 0.12
    stage2_end = 0.65

    if t_frac <= anneal_start:
        af_dead = 1.0
        af_src = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
        af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

    p_cal = min(1.0, max(0.0, (t_frac - stage2_end) / 0.20))
    w6_cur = (1.0 - p_cal) * 1.24 + p_cal * 1.00
    w7_cur = (1.0 - p_cal) * 0.96 + p_cal * 1.00

    if t_frac >= stage2_end:
        stg12_scale = 0.0
    elif t_frac <= stage1_end:
        stg12_scale = 1.0
    else:
        stg12_scale = 1.0 - (t_frac - stage1_end) / max(1e-6, stage2_end - stage1_end)

    beta_conj = (0.10 * stg12_scale) if has_conj_vocab else 0.0
    lam2 = (0.12 * stg12_scale) if use_mtp else 0.0
    lam3 = (0.06 * stg12_scale) if use_mtp else 0.0
    head_drop = 0.03 * (1.0 if t_frac <= 0.82 else max(0.0, 1.0 - (t_frac - 0.82) / 0.18))
    return af_dead, af_src, w6_cur, w7_cur, beta_conj, lam2, lam3, head_drop


def save_submission_checkpoint(out_dir: str, rank: int, world: int, opt, mcfg: dict, meta_dict: dict):
    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
    if rank == 0:
        assert folded_sd is not None
        os.makedirs(out_dir, exist_ok=True)
        tmp_pt = os.path.join(out_dir, "model.pt.tmp")
        torch.save(folded_sd, tmp_pt)
        os.replace(tmp_pt, os.path.join(out_dir, "model.pt"))

        cfg_export = dict(mcfg)
        cfg_export["checkpoint_loop"] = False
        cfg_export["seq_len"] = max(32768, int(mcfg["seq_len"]))
        tmp_cfg = os.path.join(out_dir, "config.json.tmp")
        with open(tmp_cfg, "w", encoding="utf-8") as f:
            json.dump({"model": cfg_export, "meta": meta_dict}, f, indent=2)
        os.replace(tmp_cfg, os.path.join(out_dir, "config.json"))
    if world > 1:
        dist.barrier()


def run_ladder_kernel_bench(device: torch.device, surf_rows: torch.Tensor, rank: int) -> dict:
    """Fast 4-ladder-size (`130M`, `300M`, `520M`, `1.2B`) H100 fwd+bwd micro-benchmark & parity check (<5s total)."""
    if rank != 0 or device.type != "cuda":
        return {}
    ladder = [
        ("130M", 512, 2, 64, 65536),
        ("300M", 768, 4, 64, 65536),
        ("520M", 1024, 4, 64, 32768),
        ("1.2B", 2048, 8, 64, 32768),
    ]
    out = {}
    for name, D, KV, hd, N_b in ladder:
        C_kv = KV * hd
        # 1. G4 dyn_sconv fwd+bwd
        x0 = torch.randn((N_b, C_kv), dtype=torch.bfloat16, device=device, requires_grad=True)
        din0 = torch.randn((N_b, D), dtype=torch.bfloat16, device=device, requires_grad=True)
        stw0 = torch.randn((4, 1, C_kv), dtype=torch.float32, device=device, requires_grad=True)
        wp0 = torch.randn((KV * 4, D), dtype=torch.float32, device=device, requires_grad=True)
        s1 = torch.ones(N_b, dtype=torch.bfloat16, device=device)
        s2 = torch.ones(N_b, dtype=torch.bfloat16, device=device)
        s3 = torch.ones(N_b, dtype=torch.bfloat16, device=device)
        gy = torch.randn((N_b, C_kv), dtype=torch.bfloat16, device=device)

        def _run_sconv(fn):
            x_c = x0.detach().clone().requires_grad_(True)
            d_c = din0.detach().clone().requires_grad_(True)
            st_c = stw0.detach().clone().requires_grad_(True)
            w_c = wp0.detach().clone().requires_grad_(True)
            y = fn(x_c, d_c, st_c, w_c, s1, s2, s3, KV)
            y.backward(gy)
            return y.detach(), x_c.grad.detach()

        y_st, gx_st = _run_sconv(SCONV_STOCK.dynamic_sconv)
        y_g4, gx_g4 = _run_sconv(SCONV_G4.dynamic_sconv)
        g4_ydiff = float((y_st.float() - y_g4.float()).abs().max().item())
        g4_gdiff = float((gx_st.float() - gx_g4.float()).abs().max().item())
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(8):
            _run_sconv(SCONV_STOCK.dynamic_sconv)
        torch.cuda.synchronize()
        g4_st_ms = (time.perf_counter() - t0) * 1000.0 / 8.0
        t0 = time.perf_counter()
        for _ in range(8):
            _run_sconv(SCONV_G4.dynamic_sconv)
        torch.cuda.synchronize()
        g4_opt_ms = (time.perf_counter() - t0) * 1000.0 / 8.0
        del x0, din0, stw0, wp0, s1, s2, s3, gy, y_st, gx_st, y_g4, gx_g4

        # 2. G5 3-way BlockAttnRes+RMSNorm fwd+bwd (3 blocks + partial)
        blks = [torch.randn((N_b, D), dtype=torch.bfloat16, device=device, requires_grad=True) for _ in range(3)]
        part = torch.randn((N_b, D), dtype=torch.bfloat16, device=device, requires_grad=True)
        qry3 = torch.randn((3, 1, D), dtype=torch.float32, device=device, requires_grad=True)
        wq_ln = torch.ones(D, dtype=torch.float32, device=device, requires_grad=True)
        wk_ln = torch.ones(D, dtype=torch.float32, device=device, requires_grad=True)
        wv_ln = torch.ones(D, dtype=torch.float32, device=device, requires_grad=True)
        g3 = torch.randn((N_b, D), dtype=torch.bfloat16, device=device)

        def _run_ar3(mod):
            bs = [b.detach().clone().requires_grad_(True) for b in blks]
            pt = part.detach().clone().requires_grad_(True)
            qr = qry3.detach().clone().requires_grad_(True)
            qo, ko, vo = mod.block_attn_res_rms_norm_3way(bs, pt, qr, wq_ln, wk_ln, wv_ln, 1e-6, torch.bfloat16)
            (qo + ko + vo).backward(g3)
            return qo.detach(), pt.grad.detach()

        qo_st, gp_st = _run_ar3(IAR2_STOCK)
        qo_g5, gp_g5 = _run_ar3(IAR2_G5)
        g5_ydiff = float((qo_st.float() - qo_g5.float()).abs().max().item())
        g5_gdiff = float((gp_st.float() - gp_g5.float()).abs().max().item())
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(8):
            _run_ar3(IAR2_STOCK)
        torch.cuda.synchronize()
        g5_st_ms = (time.perf_counter() - t0) * 1000.0 / 8.0
        t0 = time.perf_counter()
        for _ in range(8):
            _run_ar3(IAR2_G5)
        torch.cuda.synchronize()
        g5_opt_ms = (time.perf_counter() - t0) * 1000.0 / 8.0
        del blks, part, qry3, wq_ln, wk_ln, wv_ln, g3, qo_st, gp_st, qo_g5, gp_g5

        # 3. G2b compose_vocab (V=32768 x D)
        V_b = int(surf_rows.shape[0])
        emb_b = torch.randn((V_b, D), dtype=torch.bfloat16, device=device)
        c_st = LEX_STOCK.compose_vocab(emb_b, surf_rows)
        c_g2b = LEX_G2B.compose_vocab(emb_b, surf_rows)
        g2b_diff = float((c_st.float() - c_g2b.float()).abs().max().item())
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(12):
            LEX_STOCK.compose_vocab(emb_b, surf_rows)
        torch.cuda.synchronize()
        g2b_st_ms = (time.perf_counter() - t0) * 1000.0 / 12.0
        t0 = time.perf_counter()
        for _ in range(12):
            LEX_G2B.compose_vocab(emb_b, surf_rows)
        torch.cuda.synchronize()
        g2b_opt_ms = (time.perf_counter() - t0) * 1000.0 / 12.0
        del emb_b, c_st, c_g2b

        out[name] = {
            "D": D,
            "N": N_b,
            "G4_sconv_ms": [round(g4_st_ms, 3), round(g4_opt_ms, 3)],
            "G4_max_diff": [round(g4_ydiff, 6), round(g4_gdiff, 6)],
            "G5_ar3_ms": [round(g5_st_ms, 3), round(g5_opt_ms, 3)],
            "G5_max_diff": [round(g5_ydiff, 6), round(g5_gdiff, 6)],
            "G2b_compose_ms": [round(g2b_st_ms, 3), round(g2b_opt_ms, 3)],
            "G2b_max_diff": round(g2b_diff, 6),
        }
    torch.cuda.empty_cache()
    return out


# Mode specification: (g1, g2, g2b, g4, g5, g6, g7)
MODE_SPECS = {
    "stock":   (False, False, False, False, False, False, False),
    "G2b":     (False, False, True,  False, False, False, False),
    "G4":      (False, False, False, True,  False, False, False),
    "G5":      (False, False, False, False, True,  False, False),
    "G6":      (False, False, False, False, False, True,  False),
    "G7":      (False, False, False, False, False, False, True),
    "G1_G2":   (True,  True,  False, False, False, False, False),
    "d_joint": (True,  True,  True,  True,  True,  True,  True),
}


def main():
    global USE_COMPILED_MTP
    t_proc0 = time.perf_counter()
    args = parse()
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    use_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if use_ddp:
        dist.init_process_group(backend, timeout=datetime.timedelta(minutes=30))
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    local = int(os.environ.get("LOCAL_RANK", 0))
    if use_cuda:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device("cpu")

    T = int(args.seq_len)
    B = max(world, int(args.batch))
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = min(bl, max(1, int(args.micro)))
    while bl % micro != 0 and micro > 1:
        micro -= 1
    n_micro = bl // micro
    N_micro = micro * T

    tmp_store_dir = None
    stream = None
    loader = None
    logf = None
    try:
        ctok, ctok_path, stream, tmp_store_dir, prep_info = DP.build_sandbox_frac_store(
            data_dir=args.data,
            out_dir=args.out,
            seed=args.seed,
            frac=float(args.frac),
            T=T,
            B=B,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            is_cpu_only=(device.type == "cpu"),
        )
        eos_id = int(ctok.eos_id)
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

        orig_build_doc_meta = M.build_doc_meta
        orig_full_attn_pre = M._full_attn_pre

        kernel_set = M.configure_kernel_set(args.kernel_set, size="130m")
        IAF_STOCK.set_kernel_set(kernel_set)
        IAF_G1.set_kernel_set(kernel_set)
        OZ_STOCK.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
        OZ_G6.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")

        SCONV_G4.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        ISF.patch(M)

        # Build dedicated `_full_attn_pre` closures bound to stock vs G4 `dynamic_sconv`
        _full_pre_stock_eager = types.FunctionType(
            orig_full_attn_pre.__code__,
            {**M.__dict__, "dynamic_sconv": SCONV_STOCK.dynamic_sconv},
        )
        _full_pre_g4_eager = types.FunctionType(
            orig_full_attn_pre.__code__,
            {**M.__dict__, "dynamic_sconv": SCONV_G4.dynamic_sconv},
        )

        sconv_bwd_choice = {}
        if device.type == "cuda":
            if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim)})
                obj = [None, []]
                if rank == 0:
                    ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                    obj = [ch, ln]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                sconv_bwd_choice, sconv_bwd_lines = obj[0], obj[1]
                inkling_static_sconv.BWD_IMPL.clear()
                inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
                if rank == 0:
                    for line in sconv_bwd_lines:
                        print(line, flush=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            else:
                inkling_static_sconv.BWD_IMPL.clear()

        if args.compile and device.type == "cuda":
            M.compile_blocks()
            full_pre_stock = torch.compile(_full_pre_stock_eager)
            full_pre_g4 = torch.compile(_full_pre_g4_eager)
            OZ_STOCK.compile_optim_helpers()
            OZ_G6.compile_optim_helpers()
            ISF.compile_step_helpers()
        else:
            full_pre_stock = _full_pre_stock_eager
            full_pre_g4 = _full_pre_g4_eager

        surf_specials = (
            *ctok.special_tokens.values(),
            *getattr(ctok, "system_bodies", {}).values(),
            ctok.bos_id,
            ctok.eos_id,
        )
        surf_rows_all = LEX_G2B.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)

        is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
        run_4ladder = (
            device.type == "cuda"
            and int(args.layers) == 12
            and int(args.seq_len) == 32768
            and os.environ.get("SKIP_LADDER4", "0") != "1"
        )
        run_full_suite = False

        ladder4_matrix = {}
        if run_4ladder:
            CK.verify_dense_bf16_ce(ctok.vocab_size, 512, device)
            max_preclock_wall_s = float(os.environ.get("MAX_PRECLOCK_WALL_S", "435.0" if is_smoke_lane else "2400.0"))
            ladder4_matrix = run_4ladder_matrix(
                args=args,
                ctok=ctok,
                stream=stream,
                eos_id=eos_id,
                phi_arr=phi_arr,
                surf_rows_all=surf_rows_all,
                prep_info=prep_info,
                device=device,
                rank=rank,
                world=world,
                t_proc0=t_proc0,
                max_wall_s=max_preclock_wall_s,
                M=M,
                CK=CK,
                ISF=ISF,
                inkling_ckpt=inkling_ckpt,
                inkling_static_sconv=inkling_static_sconv,
                IAF_G1=IAF_G1,
                IAF_STOCK=IAF_STOCK,
                IAR2_G5=IAR2_G5,
                IAR2_STOCK=IAR2_STOCK,
                SCONV_G4=SCONV_G4,
                SCONV_STOCK=SCONV_STOCK,
                LEX_G2B=LEX_G2B,
                LEX_STOCK=LEX_STOCK,
                OZ_G6=OZ_G6,
                OZ_STOCK=OZ_STOCK,
                build_model_config=build_model_config,
                InklingLoader=InklingLoader,
                ToolCallMTPAdapter=ToolCallMTPAdapter,
                step_wsd_schedule=step_wsd_schedule,
                compute_aux_schedules=compute_aux_schedules,
                orig_build_doc_meta=orig_build_doc_meta,
                full_pre_stock=full_pre_stock,
                full_pre_g4=full_pre_g4,
                set_compiled_mtp=_set_compiled_mtp,
                summary_sink=_LADDER4_SUMMARY,
            )
            # Restore 130M static_sconv BWD_IMPL choice after 4-ladder sweep
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)

        ladder_bench = {}
        if run_full_suite:
            ladder_bench = run_ladder_kernel_bench(device, surf_rows_all, rank)
            if world > 1:
                dist.barrier()
            torch.cuda.reset_peak_memory_stats(device)

        total_steps = max(1, stream.n // B)
        mcfg = build_model_config(args, ctok)
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)

        model.surface_rows = surf_rows_all
        LEX_G2B.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        model.head_surface_rows = surf_rows_all
        LEX_G2B.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

        if device.type == "cuda":
            CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)

        batch_mult = float(B) / 16.0
        sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
        base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(args.lr_mult) * sde_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        warmup_steps = min(200, max(1, total_steps // 100))

        opt_kw = dict(
            rank=rank,
            world=world,
            horizon_b2=True,
            mom_warm_steps=min(200, max(2, total_steps // 20)),
            emb_wd=0.04,
            muon_wd=0.0,
            head_wd=0.0,
            head_row_eq=0.15,
        )
        opt_stock = OZ_STOCK.ShardedInklingMuonH(model, **opt_kw) if run_full_suite else None
        opt_g6 = OZ_G6.ShardedInklingMuonH(model, **opt_kw)
        if args.compile and device.type == "cuda":
            if opt_stock is not None:
                opt_stock.warmup_compiled_helpers()
            opt_g6.warmup_compiled_helpers()

        mtp_cap_micro = max(16, min(int(args.mtp_cap) // n_micro, N_micro))
        mtp_mod = ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(args.seed)
        mtp_params = list(mtp_mod.parameters())
        mtp_flat_numel = sum(p.numel() for p in mtp_params)
        mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
        mtp_flat_views = []
        off_m = 0
        for p in mtp_params:
            nm = p.numel()
            fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
            mtp_flat_views.append(fv)
            p.grad = fv
            off_m += nm

        def _make_mtp_opt():
            return torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                fused=(device.type == "cuda"),
            )

        mtp_opt = _make_mtp_opt()
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

        ce_chunk_eff = min(int(args.ce_chunk), N_micro)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
            surf_rows=model.head_surface_rows,
        )
        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]
        head_works: list = []

        w_tc_shell = 0.36
        w_reply = 0.28
        anneal_min = 0.15
        w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)
        step_prep_ws = ISF.StepPrepWorkspace(
            n_micro, micro, T, device,
            w_dead_lut, w_ctx_lut, w_src_lut, w_synth_lut, w_copy_lut,
            mtp_cat_lut, conj_cat_lut, phi_lut_gpu,
        )

        state = {"mode": "d_joint", "opt": opt_g6, "g2b": True, "g7": True}

        def apply_mode(mode_name: str):
            global USE_COMPILED_MTP
            g1, g2, g2b, g4, g5, g6, g7 = MODE_SPECS[mode_name]
            M.inkling_attn_fused = IAF_G1 if g1 else IAF_STOCK
            M._InklingTritonAttn = M.inkling_attn_fused.ACTIVE_ATTN_CLS
            M.G2_EPILOGUE = bool(g2)
            M.G2_KERNEL = bool(g2)
            M.G8_ACCUM = bool(mode_name == "d_joint")
            inkling_ckpt.FUSED_PRE_AR = bool(g5)
            lex_mod = LEX_G2B if g2b else LEX_STOCK
            M.LEX = lex_mod
            OZ_STOCK.LEX = lex_mod
            OZ_G6.LEX = lex_mod
            M._FULL_PRE = full_pre_g4 if g4 else full_pre_stock
            M.dynamic_sconv = SCONV_G4.dynamic_sconv if g4 else SCONV_STOCK.dynamic_sconv
            if M._HAS_TRITON:
                M._IAR2 = IAR2_G5 if g5 else IAR2_STOCK
                M._BLOCK_AR = M._IAR2.block_attn_res
            M._ISF = ISF if g7 else None
            M.build_doc_meta = ISF.build_doc_meta_fast if g7 else orig_build_doc_meta
            USE_COMPILED_MTP = bool(g7)
            state["mode"] = mode_name
            state["opt"] = opt_g6 if (g6 or opt_stock is None) else opt_stock
            state["g2b"] = bool(g2b)
            state["g7"] = bool(g7)

        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False, cu_list=None):
            opt_cur = state["opt"]
            g2b_cur = state["g2b"]
            g7_cur = state["g7"]

            t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule(
                step_1idx=step_1idx,
                total_steps=total_steps,
                peak_lr=peak_lr,
                warmup_steps=warmup_steps,
                anneal_min=anneal_min,
            )
            if zero_lr:
                lr_cur = 0.0
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
                t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
            )

            mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
            micro_inputs = []
            w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

            if g7_cur:
                step_prep_ws.update_w_lut(af_dead, af_cur, af_src, w6_cur, w7_cur)
                for m_i in range(n_micro):
                    ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                    cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                    if cu_list is not None:
                        cu, mx = cu_list[m_i]
                    else:
                        cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
                    ids_1d, tgt_1d, w_m, a_mask_m, conj_m, w2_cand, w3_cand = step_prep_ws.prep_micro(
                        m_i,
                        ids_2d,
                        cats_2d,
                        eos_id=eos_id,
                        do_conj=(beta_conj_cur > 0.0),
                        do_mtp2=(mtp_active and lam2_cur > 0.0),
                        do_mtp3=(mtp_active and lam3_cur > 0.0),
                    )
                    w_tot_sum = w_tot_sum + w_m.sum()
                    idx2 = idx3 = w2_sel = w3_sel = None
                    if mtp_active:
                        N_loc = ids_1d.shape[0]
                        if w2_cand is not None:
                            k2 = min(mtp_cap_micro, N_loc - 1)
                            jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                            _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                            w2_sel = w2_cand.index_select(0, idx2)
                            w2_tot_sum = w2_tot_sum + w2_sel.sum()
                        if w3_cand is not None:
                            k3 = min(mtp_cap_micro, N_loc - 2)
                            jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                            _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                            w3_sel = w3_cand.index_select(0, idx3)
                            w3_tot_sum = w3_tot_sum + w3_sel.sum()
                    micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))
            else:
                w_lut_cur = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )
                for m_i in range(n_micro):
                    ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                    cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                    cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)

                    tgt_2d = torch.roll(ids_2d, -1, dims=1)
                    cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
                    boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
                    boundary[:, -1] = True
                    valid = (~boundary).reshape(-1)
                    vf = valid.to(torch.float32)

                    ids_1d = ids_2d.reshape(-1)
                    tgt_1d = tgt_2d.reshape(-1)
                    cat_idx = cat_tgt_2d.reshape(-1).long()

                    w_m = w_lut_cur.index_select(0, cat_idx) * vf
                    a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf
                    w_tot_sum = w_tot_sum + w_m.sum()

                    if beta_conj_cur > 0.0:
                        raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
                        use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                        conj_m = torch.where(use_conj, raw_phi, -1)
                    else:
                        conj_m = None

                    idx2 = idx3 = w2_sel = w3_sel = None
                    if mtp_active:
                        N_loc = valid.shape[0]
                        if lam2_cur > 0.0 and N_loc >= 2:
                            valid2 = valid[:-1] & valid[1:]
                            w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                            k2 = min(mtp_cap_micro, N_loc - 1)
                            jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                            _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                            w2_sel = w2_cand.index_select(0, idx2)
                            w2_tot_sum = w2_tot_sum + w2_sel.sum()
                        if lam3_cur > 0.0 and N_loc >= 3:
                            valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                            w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                            k3 = min(mtp_cap_micro, N_loc - 2)
                            jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                            _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                            w3_sel = w3_cand.index_select(0, idx3)
                            w3_tot_sum = w3_tot_sum + w3_sel.sum()
                    micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

            w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

            opt_cur.zero_grads()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
            head_works.clear()
            if gW_acc is not None:
                gW_acc.zero_()

            loss_step = torch.zeros((), dtype=torch.float32, device=device)
            args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
            args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)

            W_det = opt_cur.head_act.detach() if mtp_active else None
            if g2b_cur:
                emb_det = model.embed.weight.detach() if mtp_active else None
                surf_rows_mtp = model.surface_rows if mtp_active else None
            else:
                surf_rows_mtp = None
                emb_det = None
                if mtp_active:
                    emb_det = model.embed.weight.detach()
                    if model.surface_rows is not None and model.surface_rows.numel() > 0:
                        emb_det = LEX_STOCK.compose_vocab(emb_det, model.surface_rows)

            for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                is_last = (m_i == n_micro - 1)
                h = model.hidden(ids_1d, cu, mx)
                if head_drop_cur > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop_cur, training=True)

                if n_micro == 1:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt_cur.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats[0], w_work, 1.0, ce_ws, opt_cur.g_head_sh, head_works, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                else:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt_cur.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                    gW_acc.add_(ce_ws.gW_fp32_pad)
                    if is_last:
                        if world > 1 and dist.get_backend() != "gloo":
                            head_works.append(
                                dist.reduce_scatter_tensor(opt_cur.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                            )
                        elif world > 1:
                            head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                        else:
                            opt_cur.g_head_sh.copy_(gW_acc[: opt_cur.g_head_sh.shape[0]])

                args_nll_sum = args_nll_sum + args_stats_out[0]
                args_cnt_sum = args_cnt_sum + args_stats_out[1]
                loss_step = loss_step + loss_m.detach()

                tot_m = loss_m
                if mtp_active:
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        if g2b_cur:
                            e1_2 = LEX_G2B.gather_mtp(tgt_1d, idx2, 0, emb_det, surf_rows_mtp)
                        else:
                            e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt_1d.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                        m3 = idx3.numel()
                        h3_in = h.index_select(0, idx3)
                        if g2b_cur:
                            e1_3 = LEX_G2B.gather_mtp(tgt_1d, idx3, 0, emb_det, surf_rows_mtp)
                            e2_3 = LEX_G2B.gather_mtp(tgt_1d, idx3, 1, emb_det, surf_rows_mtp)
                        else:
                            e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                            e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt_1d.index_select(0, idx3 + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam3_cur * loss3

                tot_m.backward()

            mtp_work = None
            if mtp_active and world > 1:
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        if p.grad is not None:
                            fv.copy_(p.grad)
                        p.grad = fv
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

            gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
            st = opt_cur.step(
                lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            )

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt.step()

            args_nll_t = (args_nll_sum / args_cnt_sum.clamp(min=1.0)).detach()
            return loss_step, args_nll_t, lr_cur / max(1e-12, peak_lr), st

        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

        def restore_exact_init(mode_name: str):
            nonlocal mtp_opt
            if device.type == "cuda":
                torch.cuda.synchronize()
            apply_mode(mode_name)
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            if opt_stock is not None:
                opt_stock.reset_from_model()
                opt_stock.zero_grads()
            opt_g6.reset_from_model()
            opt_g6.zero_grads()
            state["opt"].zero_grads()
            torch.manual_seed(133700 + args.seed * 100 + rank)
            np.random.seed(133700 + args.seed * 100 + rank)
            if device.type == "cuda":
                torch.cuda.manual_seed(133700 + args.seed * 100 + rank)
                torch.cuda.reset_peak_memory_stats(device)

        t_comp0 = time.perf_counter()
        if args.compile and device.type == "cuda":
            warm_loader = InklingLoader(
                stream, B, rank, world, 42 + args.seed, start_step=0, pin=True, micro=micro, eos_id=eos_id
            )
            b_ids, b_cats, b_cus = warm_loader.next_with_cu(device)
            warm_loader.stop()
            if run_full_suite:
                apply_mode("stock")
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True, cu_list=None)
            apply_mode("d_joint")
            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True, cu_list=b_cus)
            restore_exact_init("d_joint")
        else:
            restore_exact_init("d_joint")
        compile_s = round(time.perf_counter() - t_comp0, 2)

        # Phase A: In-run 200-step `seed=0` reference & single-factor runs (`stock`, `G2b`, `G4`, `G5`, `G6`, `G7`)
        PARITY_STEPS = 200
        suite_traces: dict[str, list[float]] = {}
        suite_step_ms: dict[str, dict] = {}
        if run_full_suite:
            for cand_mode in ("stock", "G2b", "G4", "G5", "G6", "G7"):
                restore_exact_init(cand_mode)
                use_cu = state["g7"]
                c_loader = InklingLoader(
                    stream, B, rank, world, 42 + args.seed, start_step=0,
                    pin=True, micro=(micro if use_cu else 0), eos_id=(eos_id if use_cu else -1),
                )
                model.train()
                c_losses = []
                c_dts = []
                c_all_dts = []
                for s_i in range(PARITY_STEPS):
                    if use_cu:
                        b_ids, b_cats, b_cus = c_loader.next_with_cu(device)
                    else:
                        b_ids, b_cats = c_loader.next(device)
                        b_cus = None
                    torch.cuda.synchronize()
                    ts0 = time.perf_counter()
                    loss_v, _, _, _ = run_step(b_ids, b_cats, step_1idx=s_i + 1, zero_lr=False, cu_list=b_cus)
                    torch.cuda.synchronize()
                    dt_ms = (time.perf_counter() - ts0) * 1000.0
                    c_losses.append(loss_v.detach().float().reshape(1))
                    c_all_dts.append(dt_ms)
                    if s_i >= 20:
                        c_dts.append(dt_ms)
                c_loader.stop()
                l_cpu = torch.cat(c_losses).cpu().tolist()
                suite_traces[cand_mode] = l_cpu
                dts_eff = sorted(c_dts if c_dts else c_all_dts)
                med_ms = round(statistics.median(dts_eff), 3)
                mean_ms = round(statistics.mean(dts_eff), 3)
                p10_ms = round(dts_eff[int(0.10 * (len(dts_eff) - 1))], 3)
                p90_ms = round(dts_eff[int(0.90 * (len(dts_eff) - 1))], 3)
                mem_m = round(torch.cuda.max_memory_allocated(device) / (2 ** 30), 3)
                suite_step_ms[cand_mode] = {
                    "median_ms": med_ms, "mean_ms": mean_ms, "p10_ms": p10_ms, "p90_ms": p90_ms, "mem_gb": mem_m
                }
                if rank == 0:
                    ref_l = suite_traces["stock"]
                    diffs = [abs(a - b) for a, b in zip(l_cpu, ref_l)]
                    print(
                        "SUITE_CAND",
                        json.dumps({
                            "mode": cand_mode,
                            "median_step_ms": med_ms,
                            "mean_step_ms": mean_ms,
                            "mem_gb": mem_m,
                            "loss_1_3": [round(x, 6) for x in l_cpu[:3]],
                            "loss_200": round(l_cpu[-1], 6),
                            "dL_step1": round(diffs[0], 8),
                            "dL_max": round(max(diffs), 6),
                            "dL_max_step": int(diffs.index(max(diffs)) + 1),
                            "dL_step200": round(diffs[-1], 6),
                            "parity_pass": bool(diffs[0] <= 1e-4 and max(diffs) <= 0.14 and diffs[-1] <= 0.01),
                        }),
                        flush=True,
                    )
            restore_exact_init("d_joint")
        del init_sd, init_mtp_sd

        # Phase B: Clocked `d_joint` 200-step `seed=0` parity + clean checkpoint save + 240-step ABBA (`stock`, `G1_G2`, `d_joint`)
        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        declared_budget = os.environ.get("NANOTB_BUDGET_DECLARED") == "1"
        if is_smoke_lane:
            hard_wall_s = 540.0
        elif declared_budget:
            hard_wall_s = raw_budget_s
        else:
            job_s = float(os.environ.get("NANOTB_JOB_SECONDS") or (10800.0 if raw_budget_s <= 9000.0 else 23400.0))
            hard_wall_s = max(raw_budget_s, job_s - 600.0)
        wall_stop_s = max(30.0, hard_wall_s - (35.0 if is_smoke_lane else float(args.wall_reserve_s)))

        pc = model.param_counts()
        tok_step = B * T
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            plan = {
                "variant": "v1_130m_d_suite_verify",
                "frac": float(args.frac),
                "prep": {k: v for k, v in prep_info.items() if k != "tmp_dir"},
                "compile_s": compile_s,
                "params": {
                    "total": pc["total_params"],
                    "non_embedding": pc["non_embed_params"],
                    "embedding": pc["embed_params"],
                    "lm_head": pc["lm_head_params"],
                },
                "batch_windows": B,
                "micro": micro,
                "n_micro": n_micro,
                "seq_len": T,
                "tokens_per_step": tok_step,
                "total_steps": total_steps,
                "warmup_steps": warmup_steps,
                "seed": args.seed,
                "kernel_set": kernel_set,
                "sconv_bwd_choice": {str(k): v for k, v in sconv_bwd_choice.items()},
                "budget_seconds": raw_budget_s,
                "hard_wall_seconds": hard_wall_s,
            }
            with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as f:
                json.dump(plan, f, indent=2)
            print("PLAN", json.dumps(plan), flush=True)
            logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1, encoding="utf-8")

        ABBA_SCHEDULE = ("stock", "G1_G2", "d_joint", "d_joint", "G1_G2", "stock")
        ABBA_BLOCK = 40
        max_clocked_steps = (PARITY_STEPS + len(ABBA_SCHEDULE) * ABBA_BLOCK) if run_full_suite else total_steps

        loader = InklingLoader(
            stream, B, rank, world, 42 + args.seed, start_step=0,
            pin=(device.type == "cuda"), micro=micro, eos_id=eos_id,
        )
        model.train()
        step = 0
        stop_reason = "completed_frac"
        losses = []
        t_log = time.perf_counter()
        n_log = 0
        ckpt_saved_at_200 = False
        djoint_losses = []
        djoint_dts = []
        djoint_all_dts = []
        abba_dts: dict[str, list[float]] = {"stock": [], "G1_G2": [], "d_joint": []}
        prev_abba_mode = "d_joint"

        while step < min(total_steps, max_clocked_steps):
            if run_full_suite and step >= PARITY_STEPS:
                blk_idx = (step - PARITY_STEPS) // ABBA_BLOCK
                blk_off = (step - PARITY_STEPS) % ABBA_BLOCK
                cur_m = ABBA_SCHEDULE[blk_idx]
                if cur_m != prev_abba_mode:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    apply_mode(cur_m)
                    prev_abba_mode = cur_m
            else:
                blk_off = -1
                cur_m = "d_joint"

            ids_bl, cats_bl, cu_list = loader.next_with_cu(device)
            if not state["g7"]:
                cu_list = None

            if run_full_suite:
                torch.cuda.synchronize()
            ts_step = time.perf_counter()
            clock.start()
            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False, cu_list=cu_list)
            go = clock.stop()
            if run_full_suite:
                torch.cuda.synchronize()
            dt_step_ms = (time.perf_counter() - ts_step) * 1000.0

            if run_full_suite:
                if step < PARITY_STEPS:
                    djoint_losses.append(loss.detach().float().reshape(1))
                    djoint_all_dts.append(dt_step_ms)
                    if step >= 20:
                        djoint_dts.append(dt_step_ms)
                elif blk_off >= 5:
                    abba_dts[cur_m].append(dt_step_ms)

            step += 1
            losses.append(loss)
            n_log += 1

            if run_full_suite and step == PARITY_STEPS and not ckpt_saved_at_200:
                meta_200 = {
                    "variant": "v1_130m_d_joint",
                    "seed": int(args.seed),
                    "frac": float(args.frac),
                    "step": int(step),
                    "total_steps": int(total_steps),
                    "tokens_seen": int(step * tok_step),
                    "stream_sessions": int(stream.sessions),
                    "stream_tokens": int(stream.tokens),
                    "clock_seconds": round(float(clock.total()), 3),
                    "wall_seconds": round(time.perf_counter() - t_proc0, 3),
                    "stop_reason": "parity_200_ckpt",
                    "kernel_set": kernel_set,
                    "ctok_path": os.path.basename(ctok_path),
                }
                save_submission_checkpoint(args.out, rank, world, opt_g6, mcfg, meta_200)
                ckpt_saved_at_200 = True
                # Sync `opt_stock` to the step-200 `d_joint` model weights before interleaved ABBA blocks
                if opt_stock is not None:
                    opt_g6.sync_fp32_to_model()
                    opt_stock.reset_from_model()
                    opt_stock.zero_grads()

            if step % args.log_every == 0 or step <= 3 or step == total_steps or step == max_clocked_steps or not go:
                ls = torch.stack(losses).float().mean().item()
                anll = float(args_nll.float().item())
                dt = (time.perf_counter() - t_log) / max(1, n_log)
                if rank == 0:
                    mem_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                    rec = {
                        "step": step,
                        "mode": cur_m,
                        "total_steps": total_steps,
                        "tokens": step * tok_step,
                        "loss": round(ls, 6),
                        "args_nll": round(anll, 6),
                        "lr_factor": round(lr_fac, 6),
                        "step_ms": round(dt * 1000.0, 2),
                        "tok_s": round(tok_step / max(1e-6, dt), 1),
                        "clock_s": round(float(clock.total()), 2),
                        "wall_s": round(time.perf_counter() - t_proc0, 2),
                        "mem_gb": round(mem_gb, 2),
                        **{k: round(float(v.item()), 4) for k, v in st.items()},
                    }
                    print(json.dumps(rec), flush=True)
                    if logf is not None:
                        logf.write(json.dumps(rec) + "\n")
                if not math.isfinite(ls):
                    raise SystemExit(f"non-finite loss at step {step}")
                losses, t_log, n_log = [], time.perf_counter(), 0

            if not go:
                stop_reason = "clock_budget"
                break
            if step >= total_steps:
                stop_reason = "completed_frac"
                break
            if step >= max_clocked_steps:
                stop_reason = "completed_suite"
                break
            if step % 10 == 0:
                w_flag = torch.tensor(
                    [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= wall_stop_s) else 0],
                    dtype=torch.int32,
                    device=device,
                )
                if world > 1:
                    dist.broadcast(w_flag, src=0)
                if bool(w_flag.item()):
                    stop_reason = "wall_guard"
                    break

        loader.stop()
        loader = None
        apply_mode("d_joint")

        meta_end = {
            "variant": "v1_130m_d_suite_verify",
            "seed": int(args.seed),
            "frac": float(args.frac),
            "step": int(step),
            "total_steps": int(total_steps),
            "tokens_seen": int(step * tok_step),
            "stream_sessions": int(stream.sessions),
            "stream_tokens": int(stream.tokens),
            "clock_seconds": round(float(clock.total()), 3),
            "wall_seconds": round(time.perf_counter() - t_proc0, 3),
            "stop_reason": stop_reason,
            "kernel_set": kernel_set,
            "ctok_path": os.path.basename(ctok_path),
        }
        if not ckpt_saved_at_200:
            save_submission_checkpoint(args.out, rank, world, opt_g6, mcfg, meta_end)

        if rank == 0:
            if run_full_suite and djoint_losses:
                dj_l = torch.cat(djoint_losses).cpu().tolist()
                suite_traces["d_joint"] = dj_l
                dj_eff = sorted(djoint_dts if djoint_dts else djoint_all_dts)
                suite_step_ms["d_joint"] = {
                    "median_ms": round(statistics.median(dj_eff), 3),
                    "mean_ms": round(statistics.mean(dj_eff), 3),
                    "p10_ms": round(dj_eff[int(0.10 * (len(dj_eff) - 1))], 3),
                    "p90_ms": round(dj_eff[int(0.90 * (len(dj_eff) - 1))], 3),
                    "mem_gb": round(torch.cuda.max_memory_allocated(device) / (2 ** 30), 3),
                }
                ref_l = suite_traces["stock"]
                parity_table = {}
                for m_name in ("stock", "G2b", "G4", "G5", "G6", "G7", "d_joint"):
                    tr = suite_traces[m_name]
                    n_c = min(len(tr), len(ref_l))
                    ds = [abs(a - b) for a, b in zip(tr[:n_c], ref_l[:n_c])]
                    parity_table[m_name] = {
                        "median_step_ms_21_200": suite_step_ms[m_name]["median_ms"],
                        "p10_ms": suite_step_ms[m_name]["p10_ms"],
                        "p90_ms": suite_step_ms[m_name]["p90_ms"],
                        "delta_ms_vs_stock": round(suite_step_ms[m_name]["median_ms"] - suite_step_ms["stock"]["median_ms"], 3),
                        "speedup_x": round(suite_step_ms["stock"]["median_ms"] / max(1e-6, suite_step_ms[m_name]["median_ms"]), 4),
                        "mem_gb": suite_step_ms[m_name]["mem_gb"],
                        "loss_step1": round(tr[0], 6),
                        "loss_step200": round(tr[-1], 6),
                        "dL_step1": round(ds[0], 8),
                        "dL_max": round(max(ds), 6),
                        "dL_max_step": int(ds.index(max(ds)) + 1),
                        "dL_mean": round(statistics.mean(ds), 6),
                        "dL_step200": round(ds[-1], 6),
                        "pass": bool(ds[0] <= 1e-4 and max(ds) <= 0.14 and ds[-1] <= 0.01),
                    }
                abba_summary = {}
                for k, v in abba_dts.items():
                    vs = sorted(v)
                    abba_summary[k] = {
                        "n": len(vs),
                        "median_ms": round(statistics.median(vs), 3) if vs else None,
                        "mean_ms": round(statistics.mean(vs), 3) if vs else None,
                        "p10_ms": round(vs[int(0.10 * (len(vs) - 1))], 3) if vs else None,
                        "p90_ms": round(vs[int(0.90 * (len(vs) - 1))], 3) if vs else None,
                    }
                full_report = {
                    "prep_total_s": prep_info.get("prep_total_s"),
                    "compile_s": compile_s,
                    "ladder_bench": ladder_bench,
                    "parity_200": parity_table,
                    "abba_240": abba_summary,
                }
                with open(os.path.join(args.out, "suite_summary.json"), "w", encoding="utf-8") as f:
                    json.dump(full_report, f, indent=2)
                print("TRAIN_DONE", json.dumps(meta_end), flush=True)
                print("SUITE_LADDER", json.dumps(ladder_bench), flush=True)
                for m_name, row in parity_table.items():
                    print(f"SUITE_PARITY[{m_name}]", json.dumps(row), flush=True)
                print("SUITE_ABBA", json.dumps(abba_summary), flush=True)
            else:
                print("TRAIN_DONE", json.dumps(meta_end), flush=True)
    finally:
        if loader is not None:
            loader.stop()
        if logf is not None:
            logf.close()
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if use_ddp and dist.is_initialized():
            dist.barrier()
        if rank == 0 and tmp_store_dir and os.path.isdir(tmp_store_dir):
            shutil.rmtree(tmp_store_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
