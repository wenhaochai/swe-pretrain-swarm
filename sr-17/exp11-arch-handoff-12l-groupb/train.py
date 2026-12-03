"""sr-17/exp11-b60m-inkling1p-groupb-synergy — 1-Pass Fast `12L x 1024D (5:1 SWA:Full, block=3)` Inkling 2 Mini + Group B Unseen-Repo Synergy.

Group B (`sr-17`) 60-minute speedrun experiment on `Inkling2Mini` (`loop_num_passes=1`), verified via 63-run
3-seed unseen-repository `/data/train` ablations (`Wave-1..6b`):
1. 1-Pass `12L x 1024D (5:1 SWA:Full, block=3)` Inkling 2 Mini trunk (`L5, L11` Full-32K DCT-FA3 + `10` SWA-1024) +
   fused Triton `inkling_attnres_v2` (`BlockAttnRes + RMSNorm`) + single-GEMM `Canon-D` (`canond_swiglu_packed`) +
   `<eos>`-isolated `BoundaryMSAR12` (`-10.28 mBPB`, `3/3` unseen-repo seeds) + zero-init gated **`NorMuonH DenseVE`** +
   symmetric **`30 * tanh(z / 30)`** logit softcap (`0` extra SMEM in `FusedDenseBF16CE`, `396` CTAs on H100).
2. **`PropExact(0.05)`** `<tool_args>`-proportional low-discrepancy Golden quasi-MC window selection on both
   primary `/data/train` (`data_utils.py`) and `<data>/extra/` (`extra_stream.py`).
3. **3-Phase Primary-First -> Clean-Extra -> Primary-Purification Curriculum** (`stage_fracs = 0.22,0.48,0.30`):
   - `[0.00, 0.22)`: `100%` pure primary `/data/train` symmetry-breaking warmup while background producers pre-fill;
   - `[0.22, 0.58)`: `34%` (`p_a=0.22, p_b=0.12`) zero-hardcoding (`§1.2`) anti-loop-truncated (`k=3`, runtime `p99`
     assistant-turn cap), cross-subset `prompt_hash`-deduped (`cap=2`), `RNPM`-filtered `<data>/extra/` windows;
   - `[0.58, 0.76) -> [0.76, 1.00]`: smooth linear anneal to `0%` extra + `100%` primary `res=1` (`cool_res0_rel=0.02`) 32K cooldown.
4. **`RepoSqrt` (`1/sqrt(repo_doc_count)`) `ArgsLogOdds-LSE0` (`s=0.45`, `lse=0`)** learnable `head_bias` + PMI readout
   prior + `CtxFloor(0.35)` + post-extra (`[0.78..1.00]`) PEMA/Sphere-SWA/Blend50/BEMA tournament + 2-fold guarded 2D
   `(1/tau*, delta_pmi*)` + `rcap=6.0` Empirical-Bayes `post_id_inv_tau` post-calibration.
"""

import os
import tempfile
import time as _early_time

_PROCESS_T0 = _early_time.perf_counter()

# Cause-N4 Guard: Unconditionally isolate per-rank JIT & temp dirs onto local NVMe `/tmp` (`0o755`)
# BEFORE `import torch` / `triton` (overriding any shared GPFS env vars inherited from `judge.py`).
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
os.makedirs(_jit_root, mode=0o755, exist_ok=True)
os.chmod(_jit_root, 0o755)
for _ek, _sub in (
    ("TMPDIR", "tmp"),
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TORCH_EXTENSIONS_DIR", "torch_ext"),
):
    _sub_p = os.path.join(_jit_root, _sub)
    os.makedirs(_sub_p, mode=0o755, exist_ok=True)
    os.chmod(_sub_p, 0o755)
    os.environ[_ek] = _sub_p
tempfile.tempdir = os.environ["TMPDIR"]
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from contextlib import nullcontext
import datetime
import json
import math
import shutil
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

import cuda_kernels as CK
import data_utils as DU
import extra_stream as ES
import model as M
import optim_zero1 as OZ


LN2 = math.log(2.0)


def parse_stages(seq_len: int, batch_max: int, world: int, stage3_double: bool = False):
    T_max = int(seq_len)
    B_max = max(world, (int(batch_max) // world) * world)
    if T_max < 16384:
        return [(T_max, B_max)]
    t1 = max(2048, T_max // 4)
    t2 = max(4096, T_max // 2)
    b1 = max(world, ((B_max * 4) // world) * world)
    b2 = max(world, ((B_max * 2) // world) * world)
    b3 = max(world, ((B_max * 2) // world) * world) if stage3_double else B_max
    return [(t1, b1), (t2, b2), (T_max, b3)]


class WallClockSchedule:
    """Broadcasts rank-0 elapsed wall time so all DDP ranks take identical stage, LR, and exit transitions."""

    def __init__(
        self,
        max_steps: int,
        total_wall_s: float,
        post_reserve_s: float,
        stage_fracs,
        use_ddp: bool,
        device,
        t_run0: float = None,
    ):
        self.max_steps = max(1, int(max_steps))
        self.time_driven = float(total_wall_s) > 0.0
        self.total_wall_s = float(total_wall_s)
        self.post_reserve_s = float(post_reserve_s)
        self.use_ddp = use_ddp
        self._buf = torch.zeros(1, dtype=torch.float64, device=device)
        self.t_run0 = t_run0
        self.t0 = time.perf_counter()
        self.loop_budget_s = max(10.0, self.total_wall_s - self.post_reserve_s)
        self.bounds = []
        acc = 0.0
        for f in stage_fracs[:-1]:
            acc += float(f)
            self.bounds.append(acc)

    def init(self):
        self.t0 = time.perf_counter()
        if self.time_driven:
            already_used = (self.t0 - self.t_run0) if self.t_run0 is not None else 0.0
            self.loop_budget_s = max(15.0, self.total_wall_s - already_used - self.post_reserve_s)

    def progress(self, step: int):
        step_frac = step / float(self.max_steps)
        if not self.time_driven:
            tf = min(1.0, step_frac)
            elapsed = time.perf_counter() - self.t0
        else:
            if not self.use_ddp or dist.get_rank() == 0:
                self._buf[0] = time.perf_counter() - self.t0
            if self.use_ddp:
                dist.broadcast(self._buf, src=0)
            elapsed = float(self._buf.item())
            tf = max(step_frac, elapsed / self.loop_budget_s)
        st = 0
        for b in self.bounds:
            if tf >= b:
                st += 1
        return tf, st, elapsed


def _sample_uniform_primary_texts(
    src_toks,
    src_offs: np.ndarray,
    src_dec: DU.SourceDecoder,
    exclude_set: set,
    n_samples: int = 96,
    seed: int = 1337,
    max_toks_per_doc: int = 16384,
) -> list:
    """Decode `n_samples` full/prefix+tail primary sessions uniformly across the entire `/data/train` corpus."""
    n_tot = len(src_offs)
    avail = [i for i in range(n_tot) if i not in exclude_set and (int(src_offs[i, 1]) - int(src_offs[i, 0])) >= 64]
    if not avail:
        return []
    k = min(len(avail), max(16, int(n_samples)))
    rng = np.random.default_rng((int(seed), 90210))
    chosen = [avail[int(j)] for j in np.linspace(0, len(avail) - 1, num=k, dtype=np.int64)]
    rng.shuffle(chosen)
    out = []
    half = max(2048, int(max_toks_per_doc) // 2)
    for idx in chosen:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L <= max_toks_per_doc:
            s, _, _ = src_dec.decode_body(src_toks, slo, shi)
        else:
            # Preserve both head (system + user + early turns) and tail (final completion `<tool_call>`)!
            s_head, _, _ = src_dec.decode_body(src_toks, slo, slo + half)
            s_tail, _, _ = src_dec.decode_body(src_toks, shi - half, shi)
            s = s_head + "\n" + s_tail
        if s:
            out.append(s)
    return out


def _collect_norm_user_prompt_hashes(
    src_toks,
    src_offs: np.ndarray,
    src_dec: DU.SourceDecoder,
    doc_indices,
    rank: int,
    world: int,
    use_ddp: bool,
) -> set:
    """Compute exact 63-bit normalized user-prompt hashes (`DU._hash_norm_prompt_bytes`) across `doc_indices` in parallel."""
    idxs = list(doc_indices)
    my_idxs = idxs[rank::max(1, world)]
    u_hdr = "<|start_header_id|>user<|end_header_id|>\n"
    eot_s = "<|eot_id|>"
    local_hashes = []
    for i in my_idxs:
        slo, shi = int(src_offs[i, 0]), int(src_offs[i, 1])
        if shi - slo <= 8:
            continue
        s, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
        if not s:
            continue
        u = s.find(u_hdr)
        if u < 0:
            continue
        u_s = u + len(u_hdr)
        u_e = s.find(eot_s, u_s, u_s + 16384)
        span = s[u_s : (u_e if u_e > u_s else u_s + 2048)].encode("utf-8", "ignore")
        ph = DU._hash_norm_prompt_bytes(span)
        if ph > 0:
            local_hashes.append(int(ph))
    if use_ddp and world > 1:
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, local_hashes)
        return {int(x) for sub in gathered for x in (sub or [])}
    return set(local_hashes)


def build_args_logodds_and_pmi_priors(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    holdout_set: set,
    V: int,
    prior_scale: float,
    rank: int,
    use_ddp: bool,
    device: torch.device,
    repos=None,
    repo_sqrt_prior: bool = True,
):
    """Compute `(b_args_lse0, pmi_vec)` strictly on non-holdout `/data/train` tokens (`0` holdout leakage):
    - When `repo_sqrt_prior=True`, weights each session by `1 / sqrt(repo_doc_count)` so mega-repositories cannot
      bias the global readout prior against unseen repositories.
    - `b_args_lse0`: `s * log P_train(v | <tool_args>)` shifted so `logsumexp(b_args_lse0) == 0.0` (`z_loss(0) == 0`).
    - `pmi_vec`: clipped smoothed `log(P(v | <tool_args>) / P(v | corpus))` for 2D post-calibration.
    """
    buf = torch.zeros((2, V), dtype=torch.float32, device=device)
    stats_meta = {"args_toks": 0, "tot_toks": 0, "repo_sqrt": bool(repo_sqrt_prior), "b_std": 0.0, "pmi_std": 0.0}
    if rank == 0:
        c_all = np.zeros(V, dtype=np.float64)
        c_args = np.zeros(V, dtype=np.float64)
        raw_tot_a = 0
        raw_tot_c = 0
        n_docs = len(offs)
        doc_w = np.ones(n_docs, dtype=np.float64)
        if repo_sqrt_prior and repos is not None and len(repos) == n_docs:
            repo_cnts = {}
            canon_r = [""] * n_docs
            for i_r in range(n_docs):
                if i_r in holdout_set:
                    continue
                cr = ES.canon_repo(repos[i_r]) if repos[i_r] else ""
                canon_r[i_r] = cr
                if cr:
                    repo_cnts[cr] = repo_cnts.get(cr, 0) + 1
            for i_r in range(n_docs):
                if i_r not in holdout_set and canon_r[i_r]:
                    doc_w[i_r] = 1.0 / math.sqrt(float(max(1, repo_cnts.get(canon_r[i_r], 1))))

        step = max(1, n_docs // 2500)
        for s_i in range(0, n_docs, step):
            if s_i in holdout_set:
                continue
            slo, shi = int(offs[s_i, 0]), int(offs[s_i, 1])
            if shi - slo <= 4:
                continue
            t_sl = np.asarray(toks[slo:shi], dtype=np.int64)
            c_sl = np.asarray(cats_mmap[slo:shi], dtype=np.uint8)
            valid_v = (t_sl >= 0) & (t_sl < V)
            if not valid_v.any():
                continue
            tv = t_sl[valid_v]
            cv = c_sl[valid_v]
            w_d = float(doc_w[s_i])
            bc_all = np.bincount(tv, minlength=V)[:V]
            raw_tot_c += int(bc_all.sum())
            c_all += w_d * bc_all.astype(np.float64)
            m_a = (cv == 6) | (cv == 7)
            if m_a.any():
                bc_a = np.bincount(tv[m_a], minlength=V)[:V]
                raw_tot_a += int(bc_a.sum())
                c_args += w_d * bc_a.astype(np.float64)

        eff_a = float(c_args.sum())
        eff_c = float(c_all.sum())
        if raw_tot_a >= 256 and raw_tot_c >= 1024 and eff_a > 0.0 and eff_c > 0.0:
            # 1. RepoSqrt ArgsLogOdds-LSE0 init (`b_init`)
            if float(prior_scale) > 0.0:
                log_pa = np.log((c_args + 1.0) / (eff_a + float(V)))
                b_raw = float(prior_scale) * (log_pa - float(log_pa.mean()))
                m_max = float(b_raw.max())
                lse = m_max + math.log(float(np.exp(b_raw - m_max).sum()))
                b_lse0 = (b_raw - lse).astype(np.float32)
                buf[0].copy_(torch.from_numpy(b_lse0).to(device))
            # 2. Clipped smoothed PMI direction (`pmi_vec`)
            sm = 5.0 if repo_sqrt_prior else 10.0
            pa_sm = (c_args + sm) / (eff_a + sm * float(V))
            pc_sm = (c_all + sm) / (eff_c + sm * float(V))
            pmi = np.clip(np.log(pa_sm / np.maximum(pc_sm, 1e-12)), -4.0, 4.0)
            pmi = (pmi - float(np.sum(pa_sm * pmi))).astype(np.float32)
            buf[1].copy_(torch.from_numpy(pmi).to(device))
            stats_meta = {
                "args_toks": raw_tot_a,
                "tot_toks": raw_tot_c,
                "repo_sqrt": bool(repo_sqrt_prior),
                "b_std": round(float(buf[0].std().item()), 4),
                "pmi_std": round(float(buf[1].std().item()), 4),
            }
    if use_ddp:
        dist.broadcast(buf, src=0)
    return buf[0].clone(), buf[1].clone(), stats_meta


def prepare_sharded_eval_docs(
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    offs: np.ndarray,
    holdout_indices,
    T: int,
    use_ddp: bool = False,
    rank: int = 0,
    world: int = 1,
):
    """Pre-decode, re-tokenize, and build Spec 8.3 eval windows once per rank for reuse across tournament candidates."""
    docs_all = list(holdout_indices)
    stride = max(1, world) if (use_ddp and world > 1) else 1
    start = rank if (use_ddp and world > 1) else 0
    prepared = []

    for doc_pos in range(start, len(docs_all), stride):
        s_idx = docs_all[doc_pos]
        slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
        ids_raw = toks[slo:shi].astype(np.int64).tolist()
        if ids_raw and ids_raw[-1] == ctok.eos_id:
            ids_raw = ids_raw[:-1]
        if len(ids_raw) < 8:
            continue
        text = ctok.decode(ids_raw)
        ids = ctok.encode(text)
        if len(ids) < 8:
            continue
        arg_spans = DU._find_eval_tool_args_char_spans(text)
        if not arg_spans:
            continue
        tok_offs = ctok.token_offsets(text)
        if len(tok_offs) != len(ids):
            continue

        in_args = DU._eval_model_output_mask(tok_offs, arg_spans)
        in_args[0] = False
        if not in_args.any():
            continue
        doc_arg_bytes = sum(len(text[a:b].encode("utf-8")) for a, b in arg_spans)
        if doc_arg_bytes <= 0:
            continue

        ids_np = np.asarray(ids, dtype=np.int64)
        n = len(ids)
        wins = []
        for lo, hi, s_idx_tok, prepend in DU._eval_windows_spec83(n, T, None, int(ids[0])):
            rel_mask = in_args[s_idx_tok:hi]
            if not rel_mask.any():
                continue
            seg = [int(ctok.bos_id)] + ids[lo:hi] if prepend else ids[lo:hi]
            off_b = 1 if prepend else 0
            k_abs = np.flatnonzero(rel_mask) + s_idx_tok
            p_idx = off_b + (k_abs - lo) - 1
            valid_p = p_idx >= 0
            if not valid_p.any():
                continue
            k_abs = k_abs[valid_p]
            p_idx = p_idx[valid_p]
            wins.append((
                np.asarray(seg, dtype=np.int64),
                np.ascontiguousarray(p_idx, dtype=np.int64),
                np.ascontiguousarray(ids_np[k_abs], dtype=np.int64),
            ))
        if wins:
            prepared.append((doc_pos & 1, doc_arg_bytes, wins))
    return prepared


@torch.no_grad()
def eval_holdout_bpb_sharded(
    raw_model,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    offs: np.ndarray,
    holdout_indices,
    T: int,
    device: torch.device,
    use_ddp: bool = False,
    rank: int = 0,
    world: int = 1,
    prepared_docs=None,
):
    """Exact Spec 8.2/8.3 `<tool_args>` BPB on unseen `--data/train` holdout, sharded 8x across DDP ranks."""
    was_training = raw_model.training
    raw_model.eval()
    W_surf = raw_model.effective_lm_head_weight()
    hb = raw_model.head_bias.detach() if getattr(raw_model, "head_bias", None) is not None else None
    sc = float(getattr(raw_model, "logit_softcap", 0.0))
    pls_buf = getattr(raw_model, "post_logit_scale", None)
    pls = float(pls_buf.item()) if pls_buf is not None else 1.0
    plb_buf = getattr(raw_model, "post_logit_bias", None)
    plb = (
        plb_buf.detach().to(device=device, dtype=torch.float32)
        if (plb_buf is not None and float(plb_buf.abs().max().item()) > 0.0)
        else None
    )
    pit_buf = getattr(raw_model, "post_id_inv_tau", None)
    pit = (
        pit_buf.detach().to(device=device, dtype=torch.float32)
        if (pit_buf is not None and float((pit_buf - 1.0).abs().max().item()) > 0.0)
        else None
    )
    V_out = W_surf.shape[0]
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    if prepared_docs is None:
        prepared_docs = prepare_sharded_eval_docs(
            ctok, toks, offs, holdout_indices, T, use_ddp=use_ddp, rank=rank, world=world
        )

    tot_nll = 0.0
    tot_bytes = 0
    n_scored = 0

    with M.uncompiled_blocks():
        for _fold_id, doc_arg_bytes, wins in prepared_docs:
            doc_nll = 0.0
            for seg_np, p_idx, tgt_np in wins:
                win_len = int(len(seg_np))
                x_flat = torch.from_numpy(seg_np).to(device=device, dtype=torch.long)
                cu_w = torch.tensor([0, win_len], dtype=torch.int32, device=device)
                with amp_ctx:
                    h = raw_model.hidden(x_flat, cu_w, win_len)
                p_t = torch.from_numpy(p_idx).to(device=device, dtype=torch.long)
                tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
                h_sel = h.index_select(0, p_t)
                W_use = W_surf.to(h_sel.dtype)
                hb_use = hb.to(dtype=h_sel.dtype, device=device) if hb is not None else None
                lgt = F.linear(h_sel, W_use, hb_use).float()
                if sc > 0.0:
                    lgt = sc * torch.tanh(lgt * (1.0 / sc))
                if pls != 1.0:
                    lgt = lgt * pls
                if plb is not None:
                    lgt = lgt + plb
                if pit is not None:
                    prev_ids = x_flat.index_select(0, p_t).clamp(0, V_out - 1)
                    lgt = lgt * pit.index_select(0, prev_ids).unsqueeze(-1)
                nll = F.cross_entropy(lgt, tgt_t, reduction="sum")
                doc_nll += float(nll.item())

            tot_nll += doc_nll
            tot_bytes += doc_arg_bytes
            n_scored += 1

    if use_ddp and world > 1:
        st_t = torch.tensor([tot_nll, float(tot_bytes), float(n_scored)], dtype=torch.float64, device=device)
        dist.all_reduce(st_t, op=dist.ReduceOp.SUM)
        tot_nll = float(st_t[0].item())
        tot_bytes = int(round(float(st_t[1].item())))
        n_scored = int(round(float(st_t[2].item())))

    if was_training:
        raw_model.train()
    if tot_bytes <= 0:
        return None, 0, 0
    return tot_nll / (tot_bytes * LN2), n_scored, tot_bytes


@torch.no_grad()
def calibrate_and_fold_2d_readout(
    raw_model,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    offs: np.ndarray,
    cal_indices,
    pmi_vec: torch.Tensor,
    T: int,
    device: torch.device,
    use_ddp: bool = False,
    rank: int = 0,
    world: int = 1,
    prepared_docs=None,
    use_post_id_inv_tau: bool = True,
    post_cal_rcap: float = 6.0,
):
    """8-rank sharded 1-pass logit capture + Stage-1 2D `(inv_tau*, delta_pmi*)` + Stage-2 Empirical-Bayes `post_id_inv_tau[ids[t]]`.

    Stage 1 evaluates `(logits + delta_pmi * pmi_vec) * inv_tau` across Fold 0 (`even` docs) and Fold 1 (`odd` docs),
    accepting `(inv_tau*, delta_pmi*)` ONLY when it improves BOTH folds over `(1.0, 0.0)` by `>= 1.5e-4` BPB.
    Stage 2 fits per-conditioning-token `post_id_inv_tau[ids[t]]` via 6 damped 1D Newton steps over `pseudo_ms=(12,24,48,96,192)`
    with strict 2-fold OOF CV (`>= 1.0e-4` BPB gain on BOTH folds), falling back to `ones(V)` otherwise (`0` extra trunk passes).
    """
    info = {
        "applied": False,
        "inv_tau": 1.0,
        "tau": 1.0,
        "delta_pmi": 0.0,
        "bpb_before": None,
        "bpb_after": None,
        "fold0_gain": 0.0,
        "fold1_gain": 0.0,
        "id_tau_applied": False,
    }
    docs = list(cal_indices)
    if len(docs) < 8 or getattr(raw_model, "head_bias", None) is None or not bool(raw_model.c.get("indep_head", True)):
        return info

    was_training = raw_model.training
    raw_model.eval()
    W_surf = raw_model.effective_lm_head_weight()
    V = W_surf.shape[0]
    hb = raw_model.head_bias.detach()
    sc = float(getattr(raw_model, "logit_softcap", 0.0))
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    if prepared_docs is None:
        prepared_docs = prepare_sharded_eval_docs(
            ctok, toks, offs, docs, T, use_ddp=use_ddp, rank=rank, world=world
        )

    lgt_chunks = []
    prev_chunks = []
    tgt_chunks = []
    fold_chunks = []
    wobs_chunks = []
    bytes_f = [0.0, 0.0]
    rcap_f = float(post_cal_rcap)

    with M.uncompiled_blocks():
        for fold_id, doc_bytes, wins in prepared_docs:
            doc_added = False
            doc_prevs = []
            for seg_np, p_idx, tgt_np in wins:
                win_len = int(len(seg_np))
                x_flat = torch.from_numpy(seg_np).to(device=device, dtype=torch.long)
                cu_w = torch.tensor([0, win_len], dtype=torch.int32, device=device)
                with amp_ctx:
                    h = raw_model.hidden(x_flat, cu_w, win_len)
                p_t = torch.from_numpy(p_idx).to(device=device, dtype=torch.long)
                tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
                prev_t = x_flat.index_select(0, p_t).clamp(0, V - 1)
                h_sel = h.index_select(0, p_t)
                W_use = W_surf.to(h_sel.dtype)
                lgt_f = F.linear(h_sel, W_use, hb.to(dtype=h_sel.dtype, device=device)).float()
                if sc > 0.0:
                    lgt_f = sc * torch.tanh(lgt_f * (1.0 / sc))
                lgt_bf16 = lgt_f.to(torch.bfloat16)
                lgt_chunks.append(lgt_bf16)
                prev_chunks.append(prev_t)
                doc_prevs.append(prev_t)
                tgt_chunks.append(tgt_t)
                fold_chunks.append(torch.full((len(p_idx),), fold_id, dtype=torch.uint8, device=device))
                doc_added = True
            if doc_added:
                dp_cat = torch.cat(doc_prevs, dim=0)
                if rcap_f > 0.0:
                    cnt_dp = torch.bincount(dp_cat, minlength=V).index_select(0, dp_cat).clamp_min(1).float()
                    wobs_chunks.append((rcap_f / cnt_dp).clamp_max(1.0))
                else:
                    wobs_chunks.append(torch.ones((dp_cat.numel(),), dtype=torch.float32, device=device))
                bytes_f[fold_id] += float(doc_bytes)

    bytes_t = torch.tensor(bytes_f, dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(bytes_t, op=dist.ReduceOp.SUM)
    b0 = float(bytes_t[0].item())
    b1 = float(bytes_t[1].item())
    if b0 < 256.0 or b1 < 256.0:
        if was_training:
            raw_model.train()
        return info

    if lgt_chunks:
        L_loc = torch.cat(lgt_chunks, dim=0)
        prev_loc = torch.cat(prev_chunks, dim=0)
        tgt_loc = torch.cat(tgt_chunks, dim=0)
        f_loc = torch.cat(fold_chunks, dim=0).to(torch.long)
        wobs_loc = torch.cat(wobs_chunks, dim=0)
        f0_mask = (f_loc == 0)
        f1_mask = ~f0_mask
    else:
        L_loc = torch.empty((0, V), dtype=torch.bfloat16, device=device)
        prev_loc = torch.empty((0,), dtype=torch.long, device=device)
        tgt_loc = torch.empty((0,), dtype=torch.long, device=device)
        f_loc = torch.empty((0,), dtype=torch.long, device=device)
        wobs_loc = torch.empty((0,), dtype=torch.float32, device=device)
        f0_mask = torch.empty((0,), dtype=torch.bool, device=device)
        f1_mask = torch.empty((0,), dtype=torch.bool, device=device)

    inv_taus = [round(0.88 + 0.01 * k, 4) for k in range(27)]  # [0.88 .. 1.14]
    has_pmi = bool(pmi_vec is not None and float(pmi_vec.abs().max().item()) > 1e-6)
    deltas = [round(-0.12 + 0.02 * k, 4) for k in range(15)] if has_pmi else [0.0]
    n_it = len(inv_taus)
    n_dp = len(deltas)
    grid_nll = torch.zeros((n_dp, n_it, 2), dtype=torch.float64, device=device)

    if L_loc.shape[0] > 0:
        inv_t_gpu = torch.tensor(inv_taus, dtype=torch.float32, device=device)  # [T_g]
        pmi_f = pmi_vec.to(device=device, dtype=torch.float32) if has_pmi else None
        row_bs = 512
        for d_i, dp in enumerate(deltas):
            for r0 in range(0, L_loc.shape[0], row_bs):
                r1 = min(L_loc.shape[0], r0 + row_bs)
                lf = L_loc[r0:r1].float()  # [m, V]
                if dp != 0.0 and pmi_f is not None:
                    lf = lf + float(dp) * pmi_f.unsqueeze(0)
                tc = tgt_loc[r0:r1]
                z_tgt = lf.gather(1, tc[:, None]).squeeze(1)  # [m]
                # Exact LSE for all 27 inv_tau values: [T_g, m]
                # Chunk over inv_taus by 9 so temp memory stays < 75 MB
                nll_mat = torch.empty((n_it, r1 - r0), dtype=torch.float32, device=device)
                for k0 in range(0, n_it, 9):
                    k1 = min(n_it, k0 + 9)
                    it_sub = inv_t_gpu[k0:k1]  # [k]
                    lse_sub = torch.logsumexp(lf.unsqueeze(0) * it_sub[:, None, None], dim=-1)  # [k, m]
                    nll_mat[k0:k1] = lse_sub - it_sub[:, None] * z_tgt.unsqueeze(0)
                m0 = f0_mask[r0:r1]
                m1 = f1_mask[r0:r1]
                if m0.any():
                    grid_nll[d_i, :, 0] += nll_mat[:, m0].double().sum(dim=1)
                if m1.any():
                    grid_nll[d_i, :, 1] += nll_mat[:, m1].double().sum(dim=1)

    if use_ddp and world > 1:
        dist.all_reduce(grid_nll, op=dist.ReduceOp.SUM)

    grid_cpu = grid_nll.cpu().numpy()
    d0_idx = deltas.index(0.0)
    t0_idx = inv_taus.index(1.0)
    bpb0_base = float(grid_cpu[d0_idx, t0_idx, 0]) / (b0 * LN2)
    bpb1_base = float(grid_cpu[d0_idx, t0_idx, 1]) / (b1 * LN2)
    bpb_tot_base = float(grid_cpu[d0_idx, t0_idx, 0] + grid_cpu[d0_idx, t0_idx, 1]) / ((b0 + b1) * LN2)
    info["bpb_before"] = round(bpb_tot_base, 6)
    info["bpb_after"] = round(bpb_tot_base, 6)

    # First find best 1D temperature-only (`delta_pmi = 0.0`) passing strict 2-fold guard
    best_it = 1.0
    best_dp = 0.0
    best_tot = bpb_tot_base
    best_g0 = 0.0
    best_g1 = 0.0
    min_fold_gain = 1.5e-4

    for t_i, it_v in enumerate(inv_taus):
        bpb0 = float(grid_cpu[d0_idx, t_i, 0]) / (b0 * LN2)
        bpb1 = float(grid_cpu[d0_idx, t_i, 1]) / (b1 * LN2)
        tot_v = float(grid_cpu[d0_idx, t_i, 0] + grid_cpu[d0_idx, t_i, 1]) / ((b0 + b1) * LN2)
        g0 = bpb0_base - bpb0
        g1 = bpb1_base - bpb1
        if g0 >= min_fold_gain and g1 >= min_fold_gain and tot_v < best_tot:
            best_tot = tot_v
            best_it = it_v
            best_dp = 0.0
            best_g0 = g0
            best_g1 = g1

    # Then check 2D `(inv_tau, delta_pmi)`: require beating the 1D winner on BOTH folds by >= 1.0e-4!
    bpb0_1d = float(grid_cpu[d0_idx, inv_taus.index(best_it), 0]) / (b0 * LN2)
    bpb1_1d = float(grid_cpu[d0_idx, inv_taus.index(best_it), 1]) / (b1 * LN2)
    for d_i, dp_v in enumerate(deltas):
        if dp_v == 0.0:
            continue
        for t_i, it_v in enumerate(inv_taus):
            bpb0 = float(grid_cpu[d_i, t_i, 0]) / (b0 * LN2)
            bpb1 = float(grid_cpu[d_i, t_i, 1]) / (b1 * LN2)
            tot_v = float(grid_cpu[d_i, t_i, 0] + grid_cpu[d_i, t_i, 1]) / ((b0 + b1) * LN2)
            if (
                (bpb0_base - bpb0) >= min_fold_gain
                and (bpb1_base - bpb1) >= min_fold_gain
                and (bpb0_1d - bpb0) >= 1.0e-4
                and (bpb1_1d - bpb1) >= 1.0e-4
                and tot_v < best_tot
            ):
                best_tot = tot_v
                best_it = it_v
                best_dp = dp_v
                best_g0 = bpb0_base - bpb0
                best_g1 = bpb1_base - bpb1

    if best_it != 1.0 or best_dp != 0.0:
        if sc > 0.0 and getattr(raw_model, "post_logit_scale", None) is not None:
            raw_model.post_logit_scale.fill_(float(best_it))
            if best_dp != 0.0 and has_pmi and getattr(raw_model, "post_logit_bias", None) is not None:
                raw_model.post_logit_bias.copy_(
                    pmi_vec.to(device=device, dtype=raw_model.post_logit_bias.dtype) * (float(best_it) * float(best_dp))
                )
        else:
            if best_dp != 0.0 and has_pmi:
                raw_model.head_bias.data.add_(pmi_vec.to(device=device, dtype=raw_model.head_bias.dtype), alpha=float(best_dp))
            if best_it != 1.0:
                raw_model.lm_head.weight.data.mul_(float(best_it))
                raw_model.head_bias.data.mul_(float(best_it))
        info.update({
            "applied": True,
            "inv_tau": float(best_it),
            "tau": round(1.0 / float(best_it), 5),
            "delta_pmi": float(best_dp),
            "bpb_after": round(best_tot, 6),
            "fold0_gain": round(best_g0, 6),
            "fold1_gain": round(best_g1, 6),
        })

    # Stage 2: Orthogonal 2-fold OOF Empirical-Bayes per-conditioning-token `post_id_inv_tau[ids[t]]` calibration
    pit_buf = getattr(raw_model, "post_id_inv_tau", None)
    if bool(use_post_id_inv_tau) and pit_buf is not None:
        pseudo_ms = (12.0, 24.0, 48.0, 96.0, 192.0)
        K_m = len(pseudo_ms)
        lams = torch.tensor(pseudo_ms, dtype=torch.float64, device=device).view(K_m, 1)
        pmi_cal = pmi_vec.to(device=device, dtype=torch.float32) if (best_dp != 0.0 and has_pmi) else None
        plb_scale = float(best_it) * float(best_dp)
        N_loc = L_loc.shape[0]
        chunk_sz = 512

        def _stage1_chunk(r0: int, r1: int) -> torch.Tensor:
            lg = L_loc[r0:r1].float()
            if best_it != 1.0:
                lg = lg * float(best_it)
            if pmi_cal is not None:
                lg = lg + plb_scale * pmi_cal.unsqueeze(0)
            return lg

        def _newton_folds(s_init: torch.Tensor, split_folds: bool, lams_vec: torch.Tensor) -> torch.Tensor:
            s_cur = s_init.clone()
            n_f, k_c, _ = s_cur.shape
            for _ in range(6):
                buf = torch.zeros((2, n_f, k_c, V), dtype=torch.float64, device=device)
                for r0 in range(0, N_loc, chunk_sz):
                    r1 = min(N_loc, r0 + chunk_sz)
                    lg = _stage1_chunk(r0, r1)
                    z0 = lg - lg.max(dim=-1, keepdim=True).values
                    yc = tgt_loc[r0:r1]
                    pc = prev_loc[r0:r1]
                    fc = f_loc[r0:r1]
                    wc = wobs_loc[r0:r1]
                    z0_tgt = z0.gather(1, yc.unsqueeze(1)).squeeze(1)
                    for f_i in range(n_f):
                        if split_folds:
                            mf = (fc == f_i)
                            if not bool(mf.any()):
                                continue
                            z_sub, p_sub, zt_sub, w_sub = z0[mf], pc[mf], z0_tgt[mf], wc[mf]
                        else:
                            z_sub, p_sub, zt_sub, w_sub = z0, pc, z0_tgt, wc
                        for ki in range(k_c):
                            sc_v = s_cur[f_i, ki].index_select(0, p_sub).float()
                            w = torch.exp(z_sub * sc_v.unsqueeze(-1))
                            Zs = w.sum(dim=-1).clamp_min(1e-30)
                            wz = w * z_sub
                            mu0 = wz.sum(dim=-1) / Zs
                            e2 = (wz * z_sub).sum(dim=-1) / Zs
                            var = (e2 - mu0.square()).clamp_min(0.0)
                            buf[0, f_i, ki].scatter_add_(0, p_sub, (w_sub * (mu0 - zt_sub)).to(torch.float64))
                            buf[1, f_i, ki].scatter_add_(0, p_sub, (w_sub * var).to(torch.float64))
                if use_ddp and world > 1:
                    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                step_n = (buf[0] + lams_vec.unsqueeze(0) * (s_cur - 1.0)) / (buf[1] + lams_vec.unsqueeze(0)).clamp_min(1e-6)
                s_cur = (s_cur - step_n.clamp(-0.20, 0.20)).clamp(0.75, 1.35)
            return s_cur

        s_folds = _newton_folds(torch.ones((2, K_m, V), dtype=torch.float64, device=device), True, lams)
        nll_oof = torch.zeros((2, K_m + 1), dtype=torch.float64, device=device)
        for r0 in range(0, N_loc, chunk_sz):
            r1 = min(N_loc, r0 + chunk_sz)
            lg = _stage1_chunk(r0, r1)
            yc = tgt_loc[r0:r1]
            pc = prev_loc[r0:r1]
            fc = f_loc[r0:r1]
            for f_i in (0, 1):
                mf = (fc == f_i)
                if not bool(mf.any()):
                    continue
                lg_sub, y_sub, p_sub = lg[mf], yc[mf], pc[mf]
                nll_oof[f_i, K_m] += F.cross_entropy(lg_sub, y_sub, reduction="sum").to(torch.float64)
                other_f = 1 - f_i
                for ki in range(K_m):
                    sc_v = s_folds[other_f, ki].index_select(0, p_sub).float()
                    nll_oof[f_i, ki] += F.cross_entropy(lg_sub * sc_v.unsqueeze(-1), y_sub, reduction="sum").to(torch.float64)
        if use_ddp and world > 1:
            dist.all_reduce(nll_oof, op=dist.ReduceOp.SUM)
        no = nll_oof.cpu().numpy()
        tb = b0 + b1
        base0_id = float(no[0, K_m]) / (b0 * LN2)
        base1_id = float(no[1, K_m]) / (b1 * LN2)
        base_id_bpb = float(no[0, K_m] + no[1, K_m]) / (tb * LN2)
        best_ki = None
        best_id_oof = base_id_bpb - 1.0e-4
        oof_by_m = {}
        for ki, pm in enumerate(pseudo_ms):
            v0 = float(no[0, ki]) / (b0 * LN2)
            v1 = float(no[1, ki]) / (b1 * LN2)
            vo = float(no[0, ki] + no[1, ki]) / (tb * LN2)
            oof_by_m[str(int(pm))] = round(vo, 6)
            if (v0 < base0_id - 1.0e-4) and (v1 < base1_id - 1.0e-4) and (vo < best_id_oof):
                best_id_oof = vo
                best_ki = ki
        info["id_tau_oof"] = oof_by_m
        if best_ki is not None:
            best_m = float(pseudo_ms[best_ki])
            lam_best = torch.tensor([[best_m]], dtype=torch.float64, device=device)
            s_full = _newton_folds(
                torch.ones((1, 1, V), dtype=torch.float64, device=device), False, lam_best
            )[0, 0].to(dtype=pit_buf.dtype)
            pit_buf.copy_(s_full)
            info.update({
                "applied": True,
                "id_tau_applied": True,
                "id_tau_m": best_m,
                "bpb_after_id_tau": round(best_id_oof, 6),
                "id_tau_oof_gain": round(base_id_bpb - best_id_oof, 6),
            })

    if was_training:
        raw_model.train()
    return info


def lr_mult_wsd(tf: float, warm_frac: float = 0.03, cool_start: float = 0.22, min_ratio: float = 0.015) -> float:
    if tf < warm_frac:
        return (tf + 1e-4) / max(1e-4, warm_frac)
    if tf < cool_start:
        return 1.0
    u = min(1.0, (tf - cool_start) / max(1e-4, 1.0 - cool_start))
    return min_ratio + (1.0 - min_ratio) * (1.0 - u)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--vocab", type=int, default=16384)
    p.add_argument("--fit_docs", type=int, default=1500)
    p.add_argument("--fit_slice_toks", type=int, default=4096)
    p.add_argument("--fit_max_mb", type=float, default=76.0)
    p.add_argument("--fit_tc_frac", type=float, default=0.10)
    p.add_argument("--compress_sys", type=int, default=1)
    p.add_argument("--max_system_bodies", type=int, default=12)
    p.add_argument("--max_docs", type=int, default=0)

    # 1-Pass Fast `12L x 1024D (5:1 SWA:Full, block=3)` Inkling 2 Mini Trunk
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--inter", type=int, default=3072)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--kv_heads", type=int, default=4)
    p.add_argument("--head_dim", type=int, default=64)
    p.add_argument("--sliding_window", type=int, default=1024)
    p.add_argument("--sliding_window_pattern", type=int, default=6)
    p.add_argument("--full_attn_offset", type=int, default=1)
    p.add_argument("--fourier_rel_near", type=int, default=64)
    p.add_argument("--fourier_rel_freqs", type=int, default=32)
    p.add_argument("--n_layers_per_attn_res_block", type=int, default=3)
    p.add_argument("--ar_reset_boundary", type=int, default=1)
    p.add_argument("--loop_start", type=int, default=0)
    p.add_argument("--loop_end", type=int, default=-1)
    p.add_argument("--loop_num_passes", type=int, default=1)
    p.add_argument("--use_smear", type=int, default=1)
    p.add_argument("--sublayer_scale", type=int, default=1)
    p.add_argument("--use_boundary_msar", type=int, default=1)
    p.add_argument("--use_canon_d", type=int, default=1)
    p.add_argument("--mlp_down_radius_scale", type=float, default=0.408248290463863)
    p.add_argument("--use_dense_ve", type=int, default=1)
    p.add_argument("--logit_softcap", type=float, default=30.0)
    p.add_argument("--indep_head", type=int, default=1)
    p.add_argument("--emb_sqrtD", type=int, default=0)
    p.add_argument("--dual_surface", type=int, default=1)
    p.add_argument("--head_bias", type=int, default=1)
    p.add_argument("--head_bias_learn", type=int, default=1)
    p.add_argument("--args_only_hb_grad", type=int, default=0)
    p.add_argument("--repo_sqrt_prior", type=int, default=1)
    p.add_argument("--pmi_prior_scale", type=float, default=0.45)
    p.add_argument("--post_cal_2d", type=int, default=1)
    p.add_argument("--post_cal_id_tau", type=int, default=1)
    p.add_argument("--post_cal_rcap", type=float, default=6.0)

    # Sequence & Wall-Clock Schedule (`stage3_double=0`: `8Kx32 -> 16Kx16 -> 32Kx8`, `0` activation ckpt)
    p.add_argument("--seq_len", type=int, default=32768)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--stage3_double", type=int, default=0)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--retok_max_s", type=float, default=28.0)
    p.add_argument("--target_train_wall", type=float, default=3510.0)
    p.add_argument("--post_reserve_s", type=float, default=20.0)
    p.add_argument("--stage_fracs", type=str, default="0.22,0.48,0.30")

    # Norm-Preserving ShardedInklingMuonH + Linear WSD (`peak_muon_lr=0.0130, peak_adam_lr=0.0052` at D=1024, `wsd_decay=0.78`)
    p.add_argument("--lr", type=float, default=0.0052)
    p.add_argument("--lr_scale_d", type=int, default=1)
    p.add_argument("--lr_warm_frac", type=float, default=0.03)
    p.add_argument("--lr_cool_start", type=float, default=0.22)
    p.add_argument("--lr_min_ratio", type=float, default=0.015)
    p.add_argument("--muon_lr_mult", type=float, default=2.5)
    p.add_argument("--muon_mom", type=float, default=0.95)
    p.add_argument("--muon_mom_cool", type=float, default=0.88)
    p.add_argument("--ns_steps", type=int, default=5)
    p.add_argument("--wd", type=float, default=0.02)
    p.add_argument("--emb_wd", type=float, default=0.005)
    p.add_argument("--wd_emb_anneal", type=int, default=0)
    p.add_argument("--fball_head_final_scale", type=float, default=0.85)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--z_loss", type=float, default=5e-5)

    # Token-Level Loss Weights & CtxFloor
    p.add_argument("--w_tool", type=float, default=0.11)
    p.add_argument("--w_sys", type=float, default=0.05)
    p.add_argument("--w_user", type=float, default=0.25)
    p.add_argument("--w_think", type=float, default=0.30)
    p.add_argument("--w_reply", type=float, default=0.35)
    p.add_argument("--w_tc_shell", type=float, default=0.55)
    p.add_argument("--w_args", type=float, default=2.35)
    p.add_argument("--w_args_novel", type=float, default=2.65)
    p.add_argument("--w_args_copy", type=float, default=2.05)
    p.add_argument("--w_copy_src", type=float, default=0.55)
    p.add_argument("--anneal_min", type=float, default=0.15)
    p.add_argument("--bg_anneal_end", type=float, default=0.76)
    p.add_argument("--ibd_mask", type=int, default=1)
    p.add_argument("--w_ibd_dup", type=float, default=0.02)
    p.add_argument("--ctx_floor_tau", type=float, default=0.35)
    p.add_argument("--ctx_floor_temp", type=float, default=0.05)
    p.add_argument("--neftune_eta", type=float, default=0.0)
    p.add_argument("--emb_drop", type=float, default=0.0)
    p.add_argument("--head_drop", type=float, default=0.0)

    # Group B Data Selection (`R1Safe-Quality`), `PropExact(0.05)` Window Phase, & Holdout
    p.add_argument("--ctx_warmup", type=int, default=128)
    p.add_argument("--win_best_k", type=int, default=3)
    p.add_argument("--win_prop_exact", type=float, default=0.05)
    p.add_argument("--antithetic_shards", type=int, default=4)
    p.add_argument("--work_match_block", type=int, default=32)
    p.add_argument("--val_sel_docs", type=int, default=48)
    p.add_argument("--unseen_val_docs", type=int, default=16)
    p.add_argument("--sampler_mode", type=str, default="sr37", choices=["tmsars", "sr37"])
    p.add_argument("--res1_dup_rel", type=float, default=0.90)
    p.add_argument("--main_tier_a_frac", type=float, default=0.76)
    p.add_argument("--main_repo_alpha", type=float, default=0.50)
    p.add_argument("--main_res0_rel", type=float, default=0.20)
    p.add_argument("--main_r1_unsolved_rel", type=float, default=0.55)
    p.add_argument("--main_r2_res0_rel", type=float, default=0.14)
    p.add_argument("--main_dup_rel", type=float, default=0.22)
    p.add_argument("--main_one_win", type=int, default=1)
    p.add_argument("--cool_phase_start", type=float, default=0.76)
    p.add_argument("--cool_tier_a_frac", type=float, default=0.62)
    p.add_argument("--cool_repo_alpha", type=float, default=0.40)
    p.add_argument("--cool_res0_rel", type=float, default=0.02)
    p.add_argument("--cool_dup_rel", type=float, default=0.15)
    p.add_argument("--cool_one_win", type=int, default=0)

    # Zero-Hardcoding Extra Curriculum (`RNPM` + Structural Transduction + 3-Phase Primary-First + Anti-Loop)
    p.add_argument("--extra_enable", type=int, default=1)
    p.add_argument("--extra_families", type=str, default="all", choices=["all", "native+bash", "native", "bash_only", "none"])
    p.add_argument("--extra_a_subsets", type=str, default="auto")
    p.add_argument("--extra_b_subsets", type=str, default="auto")
    p.add_argument("--extra_warm_end", type=float, default=0.22)
    p.add_argument("--extra_p_a", type=float, default=0.22)
    p.add_argument("--extra_p_b", type=float, default=0.12)
    p.add_argument("--extra_mid_start", type=float, default=0.58)
    p.add_argument("--extra_cool_start", type=float, default=0.76)
    p.add_argument("--extra_cool_p_a", type=float, default=0.0)
    p.add_argument("--extra_b_res0_prob", type=float, default=0.0)
    p.add_argument("--extra_b_unk_prob", type=float, default=0.5)
    p.add_argument("--extra_a_r2_prob", type=float, default=0.25)
    p.add_argument("--extra_b_r2_prob", type=float, default=0.05)
    p.add_argument("--extra_role_gate", type=int, default=1)
    p.add_argument("--extra_modal_pace", type=int, default=1)
    p.add_argument("--extra_antiloop_k", type=int, default=3)
    p.add_argument("--extra_prompt_cap", type=int, default=2)
    p.add_argument("--extra_prop_exact", type=int, default=1)
    p.add_argument("--extra_max_wins", type=int, default=2)

    # Strictly Post-Extra (`[0.78..1.00]`) Weight Averaging (`PEMA` + `Sphere-SWA` + `BEMA`)
    p.add_argument("--pema_start", type=float, default=0.78)
    p.add_argument("--pema_gamma", type=float, default=3.5)
    p.add_argument("--pema2_start", type=float, default=0.82)
    p.add_argument("--pema2_gamma", type=float, default=2.5)
    p.add_argument("--pema3_start", type=float, default=0.86)
    p.add_argument("--pema3_gamma", type=float, default=1.8)
    p.add_argument("--swa_wide_start", type=float, default=0.80)
    p.add_argument("--swa_mid_start", type=float, default=0.86)
    p.add_argument("--swa_tight_start", type=float, default=0.92)
    p.add_argument("--swa_every", type=int, default=10)
    p.add_argument("--bema_alpha", type=float, default=0.25)

    p.add_argument("--log_every", type=int, default=40)
    return p.parse_args()


def main():
    t_run0 = _PROCESS_T0
    args = parse()
    if args.max_steps <= 0:
        args.max_steps = int(args.steps)
    else:
        args.steps = int(args.max_steps)
    use_ddp = "RANK" in os.environ
    tmp_dir = None
    meta_scanner = None
    loader = None
    extra_mgr = None

    if use_ddp:
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            backend = os.environ.get("NANOTB_DDP_BACKEND", "nccl")
            dev_id = torch.device(f"cuda:{local_rank}") if backend == "nccl" else None
        else:
            backend = "gloo"
            dev_id = None
        dist.init_process_group(
            backend=backend,
            timeout=datetime.timedelta(minutes=30),
            device_id=dev_id,
        )
        rank = dist.get_rank()
        world = dist.get_world_size()
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    else:
        rank, world, local_rank = 0, 1, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        train_dir = (
            args.data
            if os.path.isfile(os.path.join(args.data, "tokens.bin"))
            else os.path.join(args.data, "train")
        )
        data_root = os.path.dirname(os.path.abspath(train_dir))
        extra_dir = os.path.join(train_dir, "extra")
        src_toks, src_offs = DU.load_source_tokens(train_dir)
        src_tok_path = next(
            (
                p for p in (
                    os.path.join(args.data, "tokenizer", "tokenizer.json"),
                    os.path.join(data_root, "tokenizer", "tokenizer.json"),
                    os.path.join(train_dir, "tokenizer.json"),
                    "/task/tokenizer/tokenizer.json",
                )
                if os.path.isfile(p)
            ),
            os.path.join(data_root, "tokenizer", "tokenizer.json"),
        )
        src_dec = DU.SourceDecoder(src_tok_path)

        # 1. Start rank-0 background metadata scan immediately (`0s` net wait overlapped with BPE fit + retok)
        n_src_docs = len(src_offs) if args.max_docs <= 0 else min(len(src_offs), args.max_docs)
        meta_scanner = DU.AsyncMetadataScanner(train_dir, expected_n=n_src_docs) if rank == 0 else None

        # 2. Pre-reserve singleton-repo holdout candidates BEFORE fitting CopyTikTok (`0` tokenizer holdout leakage)
        tot_hold_req = max(0, int(args.val_sel_docs)) + max(0, int(args.unseen_val_docs))
        pre_holdout_src = set()
        if rank == 0 and tot_hold_req > 0 and n_src_docs >= max(96, tot_hold_req * 8):
            pre_holdout_src = DU.prescan_holdout_candidates(
                src_toks, src_offs[:n_src_docs], src_dec, tot_hold_req, args.seed, args.seq_len
            )

        # 3. Rank-0 CopyTikTok fit strictly on non-holdout `/data/train` (+ up to 12 `SystemBodyMacro` slots)
        t_fit0 = time.perf_counter()
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok = DU.fit_copy_tokenizer(
                src_toks,
                src_offs[:n_src_docs],
                src_dec,
                args.vocab,
                args.fit_docs,
                args.seed,
                pat_str=M.ISO_HOMO_COPY_BPE_PAT,
                exclude_src_set=pre_holdout_src,
                slice_toks=args.fit_slice_toks,
                max_mb=args.fit_max_mb,
                tc_frac=args.fit_tc_frac,
                compress_system_body=bool(args.compress_sys),
                extra_dir=extra_dir if bool(args.extra_enable) else "",
                max_system_bodies=int(args.max_system_bodies),
            )
            ctok.save(os.path.join(args.out, "custom_tok.json"))
        if use_ddp:
            dist.barrier()
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        fit_s = time.perf_counter() - t_fit0
        V = ctok.vocab_size

        # 4. Parallel 8-rank retokenization (`merged.u16`) + parallel 8-rank pre-tagging (`merged_cats.u8`)
        toks, offs, doc_indices, tmp_dir, retok_stats = DU.retokenize_corpus_parallel(
            src_toks, src_offs[:n_src_docs], src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = DU.ToolArgsTokenTagger(ctok, ibd_mask=bool(args.ibd_mask))
        cats_mmap, pretag_s = DU.pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, tmp_dir, rank, world, use_ddp
        )
        # O(1) prefix-sum over `<tool_args>` tokens (`cats_mmap in {6, 7}`) for `Best-of-k` window phase selection
        arg_psum = np.empty(len(cats_mmap) + 1, dtype=np.int32)
        arg_psum[0] = 0
        np.cumsum(((cats_mmap == 6) | (cats_mmap == 7)), dtype=np.int32, out=arg_psum[1:])

        # 5. Collect rank-0 metadata scan & broadcast `(meta, holdout, selection plans)`
        if rank == 0:
            raw_meta, meta_s, meta_err = meta_scanner.join()
            if raw_meta is not None and len(doc_indices) == len(raw_meta[0]):
                meta = raw_meta
            elif raw_meta is not None:
                res_a, rep_a, ins_a, lng_a, src_a = raw_meta
                meta = (
                    res_a[doc_indices],
                    [rep_a[i] for i in doc_indices],
                    [ins_a[i] for i in doc_indices],
                    [lng_a[i] for i in doc_indices],
                    [src_a[i] for i in doc_indices],
                )
            else:
                meta = DU.extract_corpus_metadata_fallback(toks, offs, ctok)
                meta_err = f"fallback_used({meta_err})"
        else:
            meta, meta_s, meta_err = None, 0.0, None
        if use_ddp:
            meta_box = [meta]
            dist.broadcast_object_list(meta_box, src=0)
            meta = meta_box[0]

        stages = parse_stages(args.seq_len, args.batch, world, stage3_double=bool(args.stage3_double))
        stage_fracs = [float(x) for x in args.stage_fracs.split(",")]
        if len(stage_fracs) != len(stages):
            stage_fracs = [1.0 / len(stages)] * len(stages)

        cat_counts, w_tc_eff, w_rep_eff, anneal_min_eff = DU.probe_corpus_adaptation(cats_mmap, offs, args)
        prompt_hashes, sess_hashes, shard_of, n_uniq_prompts, eff_shards = DU.compute_prompt_hashes_and_shards(
            toks, offs, tagger, args.antithetic_shards, args.seed
        )

        # Stratified unseen singleton-repo holdout split (`val_sel_docs=32` + `unseen_val_docs=16` = 48 docs)
        if pre_holdout_src or tot_hold_req > 0:
            if rank == 0:
                if pre_holdout_src:
                    cand_map = {int(src_i): new_i for new_i, src_i in enumerate(doc_indices)}
                    pool_new = sorted(cand_map[s] for s in pre_holdout_src if s in cand_map)
                    if meta is not None and len(pool_new) > tot_hold_req:
                        res_arr_h = meta[0]
                        langs_h = meta[3] if len(meta) >= 5 else [""] * len(offs)
                        srcs_h = meta[4] if len(meta) >= 5 else [""] * len(offs)
                        res1_pool = [i for i in pool_new if int(res_arr_h[i]) == 1]
                        if len(res1_pool) >= tot_hold_req:
                            from collections import Counter as _Ctr, defaultdict as _dd
                            rng_h = np.random.default_rng((args.seed, 271828))
                            tot_g = _Ctr((langs_h[i], srcs_h[i]) for i in range(len(offs)) if int(res_arr_h[i]) == 1)
                            tot_r1 = max(1, sum(tot_g.values()))
                            by_g = _dd(list)
                            for i in res1_pool:
                                by_g[(langs_h[i], srcs_h[i])].append(i)
                            for g in by_g:
                                rng_h.shuffle(by_g[g])
                            quotas, rems = {}, []
                            for g, pl in by_g.items():
                                ex = tot_hold_req * (tot_g.get(g, 0) / tot_r1)
                                q = min(len(pl), int(math.floor(ex)))
                                quotas[g] = q
                                rems.append((ex - q, g))
                            rem_k = tot_hold_req - sum(quotas.values())
                            rems.sort(key=lambda x: (-x[0], x[1]))
                            for _, g in rems:
                                if rem_k <= 0:
                                    break
                                if quotas[g] < len(by_g[g]):
                                    quotas[g] += 1
                                    rem_k -= 1
                            all_hold = sorted(i for g in sorted(by_g.keys()) for i in by_g[g][:quotas[g]])[:tot_hold_req]
                        else:
                            all_hold = (res1_pool + [i for i in pool_new if int(res_arr_h[i]) != 1])[:tot_hold_req]
                    else:
                        all_hold = pool_new[:tot_hold_req]
                else:
                    all_hold = DU.pick_unseen_holdout_docs(
                        offs, meta, prompt_hashes, tot_hold_req, args.seed, args.seq_len, prefer_resolved=True
                    )
            else:
                all_hold = None
            if use_ddp:
                hb_box = [all_hold]
                dist.broadcast_object_list(hb_box, src=0)
                all_hold = hb_box[0]
        else:
            all_hold = []

        n_sel = min(max(0, int(args.val_sel_docs)), len(all_hold))
        val_sel_docs = all_hold[::2][:n_sel] if (args.unseen_val_docs > 0 and n_sel > 0) else all_hold[:n_sel]
        sel_set = set(val_sel_docs)
        unseen_val_docs = [d for d in all_hold if d not in sel_set][: max(0, int(args.unseen_val_docs))]
        holdout_set = set(val_sel_docs) | set(unseen_val_docs)
        cal_holdout_docs = list(val_sel_docs) + list(unseen_val_docs)

        # Primary Selection Plans (`R1Safe-Quality` in Stages 1–2 -> sharp res=1 focus in Stage 3 cooldown)
        T_main = stages[min(1, len(stages) - 1)][0]
        p_main, repo_ids, sel_main_stats = DU.compute_selection_plan(
            offs, meta, prompt_hashes, holdout_set, T_main, bool(args.main_one_win),
            args.main_tier_a_frac, args.main_repo_alpha, args.main_res0_rel, args.main_dup_rel,
            sampler_mode=args.sampler_mode, res1_dup_rel=args.res1_dup_rel,
            r1_unsolved_rel=args.main_r1_unsolved_rel, r2_res0_rel=args.main_r2_res0_rel,
        )
        p_cool, _, sel_cool_stats = DU.compute_selection_plan(
            offs, meta, prompt_hashes, holdout_set, stages[-1][0], bool(args.cool_one_win),
            args.cool_tier_a_frac, args.cool_repo_alpha, args.cool_res0_rel, args.cool_dup_rel,
            sampler_mode=args.sampler_mode, res1_dup_rel=args.res1_dup_rel,
        )
        resampler_main = DU.GoldenEpochResampler(p_main, repo_ids, holdout_set, args.seed)
        resampler_cool = DU.GoldenEpochResampler(p_cool, repo_ids, holdout_set, args.seed + 7919)

        layer_windows = [
            (-1 if ((i + 1) % max(1, int(args.sliding_window_pattern)) == 0 or i == args.layers - 1) else int(args.sliding_window))
            for i in range(args.layers)
        ]
        epoch_cache_main, epoch_cache_cool = {}, {}

        def pack_main(T_s: int, ep: int):
            return DU.pack_epoch_sharded_bins(
                offs, T_s, shard_of, eff_shards, resampler_main,
                sess_hashes, bool(args.main_one_win), args.ctx_warmup, ep,
                layer_windows=layer_windows, window_jitter=True,
                arg_psum=arg_psum, win_best_k=int(args.win_best_k),
                win_prop_exact=float(args.win_prop_exact),
            )

        def pack_cool(T_s: int, ep: int):
            return DU.pack_epoch_sharded_bins(
                offs, T_s, shard_of, eff_shards, resampler_cool,
                sess_hashes, bool(args.cool_one_win), args.ctx_warmup, ep,
                layer_windows=layer_windows, window_jitter=True,
                arg_psum=arg_psum, win_best_k=int(args.win_best_k),
                win_prop_exact=float(args.win_prop_exact),
            )

        # 6. Zero-Hardcoding Extra Discovery + Transduction + RNPM + Prompt-Hash Holdout/Duplicate Isolation
        hold_canon_repos, train_res1_repos, train_all_repos = set(), set(), set()
        prim_has_res1 = None
        prim_modal_lang = ""
        if meta is not None and len(meta) >= 2:
            res_m, repos_m = meta[0], meta[1]
            prim_has_res1 = bool(np.any(res_m == 1))
            if len(meta) >= 4:
                from collections import Counter as _CtrL
                lc = _CtrL(
                    str(meta[3][i]).strip().lower()
                    for i in range(len(repos_m))
                    if (i not in holdout_set) and meta[3][i]
                )
                if lc:
                    prim_modal_lang = lc.most_common(1)[0][0]
            for i_m, r_m in enumerate(repos_m):
                cr = ES.canon_repo(r_m)
                if not cr:
                    continue
                if i_m in holdout_set:
                    hold_canon_repos.add(cr)
                else:
                    train_all_repos.add(cr)
                    if int(res_m[i_m]) == 1:
                        train_res1_repos.add(cr)

        t_disc0 = time.perf_counter()
        disc_info = {}
        hold_norm_p_hashes = set()
        train_norm_p_hashes = set()
        max_prim_turns = 72
        if bool(args.extra_enable) and os.path.isdir(extra_dir):
            hold_src_idxs = [int(doc_indices[i]) for i in sorted(holdout_set)]
            train_src_idxs = [int(doc_indices[i]) for i in range(len(offs)) if i not in holdout_set]
            hold_norm_p_hashes = _collect_norm_user_prompt_hashes(
                src_toks, src_offs, src_dec, hold_src_idxs, rank, world, use_ddp
            )
            train_norm_p_hashes = _collect_norm_user_prompt_hashes(
                src_toks, src_offs, src_dec, train_src_idxs, rank, world, use_ddp
            )
            if rank == 0:
                prim_sample_txts = _sample_uniform_primary_texts(
                    src_toks, src_offs[:n_src_docs], src_dec,
                    exclude_set=set(hold_src_idxs), n_samples=96, seed=args.seed,
                )
                # Zero-hardcoding (`§1.2`) runtime `p99` assistant-turn budget across full non-holdout primary sessions
                if train_src_idxs:
                    k_tp = min(len(train_src_idxs), 128)
                    asst_hdr_s = "<|start_header_id|>assistant<|end_header_id|>"
                    turn_cnts = []
                    for j_tp in np.linspace(0, len(train_src_idxs) - 1, num=k_tp, dtype=np.int64):
                        idx_tp = int(train_src_idxs[int(j_tp)])
                        slo_tp, shi_tp = int(src_offs[idx_tp, 0]), int(src_offs[idx_tp, 1])
                        if shi_tp - slo_tp >= 32:
                            s_full, _, _ = src_dec.decode_body(src_toks, slo_tp, shi_tp)
                            if s_full:
                                turn_cnts.append(s_full.count(asst_hdr_s))
                    if turn_cnts:
                        max_prim_turns = max(48, min(160, int(np.percentile(turn_cnts, 99))))
            else:
                prim_sample_txts = None
            if use_ddp:
                mpt_box = [int(max_prim_turns)]
                dist.broadcast_object_list(mpt_box, src=0)
                max_prim_turns = int(mpt_box[0])
            disc_info = ES.discover_extra_subsets(
                primary_dir=train_dir,
                extra_dir=extra_dir,
                primary_lines=96,
                subset_lines=32,
                prim_sample_texts=prim_sample_txts,
                prim_has_res1=prim_has_res1,
                prim_modal_lang=prim_modal_lang,
                rank=rank,
                world=world,
                dist_mod=dist if use_ddp else None,
                families=args.extra_families,
            )
        disc_s = time.perf_counter() - t_disc0

        extra_mgr = None
        if bool(args.extra_enable) and os.path.isdir(extra_dir):
            extra_mgr = ES.ExtraCurriculumManager(
                extra_dir=extra_dir,
                ctok=ctok,
                tagger=tagger,
                rank=rank,
                world=world,
                seed=args.seed,
                ctx_warmup=args.ctx_warmup,
                a_subsets=args.extra_a_subsets,
                b_subsets=args.extra_b_subsets,
                p_a_plateau=args.extra_p_a,
                p_b_plateau=args.extra_p_b,
                warm_end=args.extra_warm_end,
                mid_start=args.extra_mid_start,
                cool_start=args.extra_cool_start,
                cool_p_a=args.extra_cool_p_a,
                b_res0_prob=args.extra_b_res0_prob,
                b_unk_prob=args.extra_b_unk_prob,
                a_r2_prob=args.extra_a_r2_prob,
                b_r2_prob=args.extra_b_r2_prob,
                hold_repos=hold_canon_repos,
                train_res1_repos=train_res1_repos,
                train_all_repos=train_all_repos,
                hold_prompt_hashes=hold_norm_p_hashes,
                train_prompt_hashes=train_norm_p_hashes,
                extra_role_gate=bool(args.extra_role_gate),
                disc_info=disc_info,
                use_modal_pace=bool(args.extra_modal_pace),
                antiloop_k=int(args.extra_antiloop_k),
                max_asst_turns=int(max_prim_turns) if int(args.extra_antiloop_k) > 0 else 0,
                extra_prompt_cap=int(args.extra_prompt_cap),
                extra_prop_exact=bool(args.extra_prop_exact),
                extra_max_wins_per_doc=int(args.extra_max_wins),
            )
            if not extra_mgr.enabled:
                extra_mgr = None

        # 7. Build 1-Pass `16L x 1024D` Inkling 2 Mini Trunk + `RepoSqrt ArgsLogOdds-LSE0` Prior + `ShardedInklingMuonH`
        use_hb = bool(args.head_bias > 0 or args.pmi_prior_scale > 0.0)
        repos_for_prior = meta[1] if (meta is not None and len(meta) >= 2) else None
        b_args_lse0, pmi_vec, prior_stats = build_args_logodds_and_pmi_priors(
            toks, cats_mmap, offs, holdout_set, V, args.pmi_prior_scale, rank, use_ddp, device,
            repos=repos_for_prior, repo_sqrt_prior=bool(args.repo_sqrt_prior),
        )

        surf_owners_np = None
        surf_is_owner_np = None
        if args.dual_surface and (args.hidden % 8 == 0):
            _, _, canon_lut_surf, _ = M.build_transducer_conjugate_tables(ctok, V)
            surf_owners_np, surf_is_owner_np = DU.build_surface_owner_luts(ctok, canon_lut_surf)

        model_cfg = {
            "arch": "inkling2_mini",
            "vocab": V,
            "vocab_size": V,
            "hidden": args.hidden,
            "inter": args.inter,
            "layers": args.layers,
            "heads": args.heads,
            "kv_heads": args.kv_heads,
            "head_dim": args.head_dim,
            "seq_len": args.seq_len,
            "sliding_window": args.sliding_window,
            "sliding_window_size": args.sliding_window,
            "sliding_window_pattern": args.sliding_window_pattern,
            "full_attn_offset": int(args.full_attn_offset),
            "fourier_rel_near": int(args.fourier_rel_near),
            "fourier_rel_freqs": int(args.fourier_rel_freqs),
            "n_layers_per_attn_res_block": args.n_layers_per_attn_res_block,
            "ar_reset_boundary": bool(args.ar_reset_boundary),
            "loop_start": min(int(args.loop_start), int(args.layers)),
            "loop_end": int(args.layers) if int(args.loop_end) < 0 else min(int(args.loop_end), int(args.layers)),
            "loop_num_passes": args.loop_num_passes,
            "checkpoint_loop": False,
            "use_smear": bool(args.use_smear),
            "sublayer_scale": bool(args.sublayer_scale),
            "use_boundary_msar": bool(args.use_boundary_msar),
            "use_canon_d": bool(args.use_canon_d),
            "mlp_down_radius_scale": float(args.mlp_down_radius_scale),
            "use_dense_ve": bool(args.use_dense_ve),
            "logit_softcap": float(args.logit_softcap),
            "indep_head": bool(args.indep_head),
            "emb_sqrtD": bool(args.emb_sqrtD),
            "use_head_bias": use_hb,
            "head_bias_learn": bool(args.head_bias_learn) and use_hb,
            "use_post_id_inv_tau": bool(args.post_cal_id_tau),
            "bos_id": ctok.bos_id,
            "eos_id": ctok.eos_id,
        }

        torch.manual_seed(args.seed)
        raw_model = M.Inkling2Mini(model_cfg, init_weights=True, seed=args.seed).to(device)
        if surf_owners_np is not None:
            raw_model.set_surface_owners(surf_owners_np, surf_owners_np)
        if use_hb and getattr(raw_model, "head_bias", None) is not None and float(args.pmi_prior_scale) > 0.0:
            raw_model.head_bias.data.copy_(b_args_lse0)

        # Verify CUDA fused dense BF16 CE kernel gate (`select_verified_dense_ce`)
        use_fused_ce = CK.select_verified_dense_ce(True, V, args.hidden, device)
        ce_status = "fused_bf16" if use_fused_ce else "torch"
        max_n_loc = max((b_s // world) * t_s for t_s, b_s in stages)
        ce_chunk = min(4096, max_n_loc)
        ce_ws = CK.DenseBF16CEWorkspace(ce_chunk, V, args.hidden, device, world=world) if use_fused_ce else None

        opt = OZ.ShardedInklingMuonH(
            raw_model,
            rank=rank,
            world=world,
            momentum=args.muon_mom,
            max_grad_norm=args.grad_clip,
            emb_wd=args.emb_wd,
            head_row_eq=0.05,
        )
        if surf_is_owner_np is not None:
            opt.set_surface_owner_masks(surf_is_owner_np, surf_is_owner_np)
        # Keep non-sharded DDP wrapper purely as pass-through (`find_unused_parameters=False`, zero DDP reducers needed
        # since `ShardedInklingMuonH` handles exact sharded MuonH + `all_reduce` on `oned` & `embed`, and `FusedDenseBF16CE`
        # handles async sharded `lm_head` `reduce_scatter_tensor`).
        _ = DDP if use_ddp else None

        if rank == 0:
            with open(os.path.join(args.out, "config.json"), "w") as f:
                json.dump({"model": model_cfg}, f, indent=2)
            n_params = sum(p.numel() for p in raw_model.parameters())
            p_info = disc_info.get("profile") or {}
            print(
                f"[init] arch=Inkling2Mini({args.layers}L,{args.hidden}D,passes={args.loop_num_passes},"
                f"pat={args.sliding_window_pattern},blk={args.n_layers_per_attn_res_block},smear={args.use_smear},"
                f"bmsar={args.use_boundary_msar},canond={args.use_canon_d},subscale={args.sublayer_scale},"
                f"dve={args.use_dense_ve},softcap={args.logit_softcap}) "
                f"params={n_params/1e6:.2f}M V={V} sys_macros={len(ctok.system_bodies)} "
                f"ce={ce_status} fit_s={fit_s:.2f} retok={retok_stats} pretag_s={pretag_s:.2f} "
                f"meta_s={meta_s:.2f}({meta_err}) disc_s={disc_s:.2f} max_prim_turns={max_prim_turns} stages={stages}",
                flush=True,
            )
            print(
                f"[groupb] holdout=(sel={len(val_sel_docs)},unseen={len(unseen_val_docs)},hold_repos={len(hold_canon_repos)},"
                f"hold_ph={len(hold_norm_p_hashes)},train_ph={len(train_norm_p_hashes)}) "
                f"sel_main={sel_main_stats} sel_cool={sel_cool_stats} prior={prior_stats}",
                flush=True,
            )
            print(
                f"[extra] enabled={extra_mgr is not None} "
                f"a={getattr(extra_mgr, 'a_subsets_resolved', '')} b={getattr(extra_mgr, 'b_subsets_resolved', '')} "
                f"prof_tools={p_info.get('tool_names')} shell={p_info.get('shell_tool')} term={p_info.get('term_tool')} "
                f"mount={p_info.get('mount_root')}({p_info.get('mount_ver_suffix')}) "
                f"trunc={repr(p_info.get('truncation_marker', '')[:32])}",
                flush=True,
            )

        # 8. Build 21-Category Role Weight LUTs (`0..9` primary, `10..19` extra role-gated, `20` masked empty `{}` args)
        def make_w_lut(scale_bg: float) -> torch.Tensor:
            s = float(scale_bg)
            w = np.zeros(21, dtype=np.float32)
            w[0] = args.w_tool * s
            w[1] = args.w_sys * s
            w[2] = args.w_user * s
            w[3] = args.w_think * s
            w[4] = w_rep_eff * s
            w[5] = w_tc_eff
            w[6] = args.w_args_novel
            w[7] = args.w_args_copy
            w[8] = args.w_copy_src * max(s, 0.50)
            w[9] = args.w_ibd_dup * s
            # Extra role-gated slots `10..19`: attenuate harness-specific response/prompt noise while keeping `<tool_args>` full
            w[10] = 0.25 * w[0]
            w[11] = 0.25 * w[1]
            w[12] = 0.50 * w[2]
            w[13] = 0.80 * w[3]
            w[14] = 0.75 * w[4]
            w[15] = 0.85 * w[5]
            w[16] = w[6]
            w[17] = w[7]
            w[18] = 0.85 * w[8]
            w[19] = 0.25 * w[9]
            w[20] = 0.0  # Demoted empty `{}` tool arguments on transduced extra sessions
            return torch.from_numpy(w).to(device=device, dtype=torch.float32)

        surf_owners_gpu = raw_model._head_surf_owners
        args_stats_buf = torch.zeros(2, dtype=torch.float32, device=device)

        if extra_mgr is not None:
            extra_mgr.start()

        stage_idx = 0
        in_cool_sampler = False
        T_cur, B_cur = stages[0]
        loader = DU.StageLoader(
            toks, cats_mmap, T_cur, B_cur, rank, world, args.seed,
            ctok.bos_id, ctok.eos_id, args.work_match_block,
            epoch_cache_main, pack_main, start_ep=0, start_frac=0.0,
            autostart=True, extra_mgr=extra_mgr,
        )

        if device.type == "cuda":
            opt.warmup_compiled_helpers()
        if use_ddp:
            dist.barrier()
        clock = WallClockSchedule(
            args.steps, args.target_train_wall, args.post_reserve_s,
            stage_fracs, use_ddp, device, t_run0=t_run0,
        )
        clock.init()

        bema_captured = False
        amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
        raw_model.train()

        run_loss_sum = 0.0
        run_args_nll = 0.0
        run_args_cnt = 0.0
        run_steps = 0
        total_tokens_seen = 0
        step = 0

        while step < args.steps:
            tf, new_stage, elapsed_s = clock.progress(step)
            if tf >= 1.0 and step >= 2:
                break

            want_cool = tf >= float(args.cool_phase_start)
            if extra_mgr is not None:
                extra_mgr.set_t_frac(tf)

            if new_stage != stage_idx or (want_cool and not in_cool_sampler):
                prev_ep = loader._cur_ep
                loader.stop()
                stage_idx = min(new_stage, len(stages) - 1)
                in_cool_sampler = in_cool_sampler or want_cool
                T_cur, B_cur = stages[stage_idx]
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                loader = DU.StageLoader(
                    toks, cats_mmap, T_cur, B_cur, rank, world,
                    args.seed + (500 if in_cool_sampler else 0),
                    ctok.bos_id, ctok.eos_id, args.work_match_block,
                    epoch_cache_cool if in_cool_sampler else epoch_cache_main,
                    pack_cool if in_cool_sampler else pack_main,
                    start_ep=prev_ep + 1,
                    start_frac=0.0,
                    autostart=True,
                    extra_mgr=(None if in_cool_sampler else extra_mgr),
                )
                if rank == 0:
                    print(
                        f"[stage] step={step} tf={tf:.3f} elapsed={elapsed_s:.1f}s -> "
                        f"stage={stage_idx} ({T_cur}x{B_cur}) cool_sampler={in_cool_sampler}",
                        flush=True,
                    )

            # Schedule: Linear WSD LR + decoupled background role anneal + momentum cooldown + emb_wd anneal
            lrm = lr_mult_wsd(tf, args.lr_warm_frac, args.lr_cool_start, args.lr_min_ratio)
            bg_scale = 1.0 - (1.0 - anneal_min_eff) * min(1.0, tf / max(1e-4, float(args.bg_anneal_end)))
            w_lut = make_w_lut(bg_scale)
            if args.wd_emb_anneal == 2:
                emb_wd_mult = lrm * lrm
            elif args.wd_emb_anneal == 1:
                emb_wd_mult = lrm
            else:
                emb_wd_mult = 1.0

            ids_flat, cu, mx_len, _pos, _dk, tgt, cat, val, _cat_in, _blk_tgt = loader.next(device)
            bl = B_cur // world

            val_f = val.to(torch.float32)
            w_tok = w_lut[cat.long()] * val_f
            a_mask = (((cat == 6) | (cat == 7) | (cat == 16) | (cat == 17)) & val).to(torch.float32)

            w_sum = w_tok.sum()
            w_work = dist.all_reduce(w_sum, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

            if args.ctx_floor_tau > 0.0:
                tau_rows = torch.where(
                    (val & (a_mask <= 0.5)),
                    torch.full_like(w_tok, float(args.ctx_floor_tau)),
                    torch.zeros_like(w_tok),
                )
            else:
                tau_rows = None

            opt.zero_grads()
            head_works = []

            with amp_ctx:
                h_flat = raw_model.hidden(
                    ids_flat,
                    cu,
                    mx_len,
                    neftune_eta=args.neftune_eta,
                    emb_drop_p=args.emb_drop,
                ).reshape(-1, args.hidden)
                if args.head_drop > 0.0:
                    h_flat = F.dropout(h_flat, p=float(args.head_drop), training=True)

            hb_param = getattr(raw_model, "head_bias", None)
            hb_is_param = isinstance(hb_param, torch.nn.Parameter)
            if hb_is_param and hb_param.grad is None:
                hb_param.grad = torch.zeros_like(hb_param, dtype=torch.float32)

            gW_step_arg = None
            if use_fused_ce:
                loss = CK.FusedDenseBF16CE.apply(
                    h_flat.to(torch.bfloat16),
                    raw_model.lm_head.weight.to(torch.bfloat16),
                    tgt,
                    w_tok,
                    a_mask,
                    w_sum,
                    w_work,
                    1.0,
                    ce_ws,
                    opt.g_head_sh,
                    head_works,
                    args_stats_buf,
                    None,
                    0.0,
                    True,
                    float(args.z_loss),
                    None,
                    surf_owners_gpu,
                    1.0,
                    False,
                    True,
                    tau_rows,
                    float(args.ctx_floor_temp),
                    hb_param,
                    hb_param.grad if hb_is_param else None,
                    float(args.logit_softcap),
                    bool(args.args_only_hb_grad),
                )
                gW_step_arg = ce_ws.gW_fp32_pad
            else:
                if w_work is not None:
                    w_work.wait()
                W_h = raw_model.effective_lm_head_weight()
                lgt = F.linear(h_flat.float(), W_h.float(), hb_param.float() if hb_param is not None else None)
                if float(args.logit_softcap) > 0.0:
                    sc_t = float(args.logit_softcap)
                    lgt = sc_t * torch.tanh(lgt * (1.0 / sc_t))
                lse = torch.logsumexp(lgt, dim=-1)
                logp = lgt - lse[:, None]
                nll_t = F.nll_loss(logp, tgt.clamp(min=0, max=V - 1), reduction="none")
                if tau_rows is not None:
                    has_t = tau_rows > 0.0
                    inv_ft = 1.0 / max(1e-4, float(args.ctx_floor_temp))
                    xf = (nll_t - tau_rows) * inv_ft
                    nll_eff = torch.where(has_t, tau_rows + F.softplus(xf) / inv_ft, nll_t)
                else:
                    nll_eff = nll_t
                if args.z_loss > 0.0:
                    nll_eff = nll_eff + float(args.z_loss) * (lse * lse)
                denom = w_sum.clamp(min=1.0)
                loss = (nll_eff * w_tok).sum() / denom
                args_stats_buf[0] = (nll_t.detach() * a_mask).sum()
                args_stats_buf[1] = a_mask.sum().detach()

            loss.backward()
            if not use_fused_ce and raw_model.lm_head.weight.grad is not None:
                g_full = raw_model.lm_head.weight.grad.float()
                if use_ddp:
                    dist.all_reduce(g_full, op=dist.ReduceOp.AVG)
                opt.g_head_sh.zero_()
                if opt.head_valid_rows > 0:
                    opt.g_head_sh[: opt.head_valid_rows].copy_(g_full[opt.head_r0 : opt.head_r1])
                raw_model.lm_head.weight.grad = None
                gW_step_arg = opt.g_head_sh if not use_ddp else g_full

            mom_cd = (
                max(0.0, min(1.0, (tf - args.lr_cool_start) / max(1e-4, 1.0 - args.lr_cool_start)))
                if tf >= args.lr_cool_start
                else 0.0
            )
            d_lr_sc = math.sqrt(1024.0 / max(1.0, float(args.hidden))) if args.lr_scale_d else 1.0
            fball_sc = 1.0 + (float(args.fball_head_final_scale) - 1.0) * min(1.0, max(0.0, tf))
            opt.step(
                lr=args.lr * d_lr_sc * args.muon_lr_mult * lrm,
                adam_lr=args.lr * d_lr_sc * lrm,
                gW_full_or_pad=gW_step_arg,
                head_works_list=head_works,
                mom_cd_frac=mom_cd,
                batch_mult=float(B_cur * T_cur) / float(max(1, stages[0][0] * stages[0][1])),
                b2_cd_frac=mom_cd,
                fball_head_scale=fball_sc,
                wd_emb_scale=emb_wd_mult,
            )

            step += 1
            total_tokens_seen += B_cur * T_cur
            run_loss_sum += float(loss.detach().item())
            run_args_nll += float(args_stats_buf[0].item())
            run_args_cnt += float(args_stats_buf[1].item())
            run_steps += 1

            # Strictly Post-Extra `[0.78..1.00]` Weight Averaging (`PEMA` + `Sphere-SWA` + `BEMA` anchor)
            if tf >= args.pema_start:
                opt.update_pema(tf, gamma=args.pema_gamma, bank="pema", t_origin=args.pema_start)
            if tf >= args.pema2_start:
                opt.update_pema(tf, gamma=args.pema2_gamma, bank="pema2", t_origin=args.pema2_start)
            if tf >= args.pema3_start:
                opt.update_pema(tf, gamma=args.pema3_gamma, bank="pema3", t_origin=args.pema3_start)

            if not bema_captured and tf >= args.swa_mid_start:
                opt.capture_bema_anchor()
                bema_captured = True

            if step % max(1, int(args.swa_every)) == 0:
                if tf >= args.swa_wide_start:
                    opt.update_swa("swa_wide")
                if tf >= args.swa_mid_start:
                    opt.update_swa("swa_mid")
                if tf >= args.swa_tight_start:
                    opt.update_swa("swa_tight")

            if rank == 0 and (step % max(1, int(args.log_every)) == 0 or step == 1):
                avg_l = run_loss_sum / max(1, run_steps)
                a_nll = run_args_nll / max(1.0, run_args_cnt)
                tok_s = total_tokens_seen / max(1e-3, time.perf_counter() - clock.t0)
                ex_s = extra_mgr.stats() if extra_mgr is not None else {}
                print(
                    f"[step {step:5d}] tf={tf:.3f} el={elapsed_s:6.1f}s st={stage_idx}({T_cur}x{B_cur}) "
                    f"lrm={lrm:.3f} loss={avg_l:.4f} args_nll={a_nll:.4f} tok/s={tok_s/1e3:.1f}k "
                    f"extra=({ex_s.get('share_a', 0):.2f},{ex_s.get('share_b', 0):.2f})",
                    flush=True,
                )
                run_loss_sum = 0.0
                run_args_nll = 0.0
                run_args_cnt = 0.0
                run_steps = 0

        # Ensure at least one SWA snapshot exists on ultra-short smoke runs (`--steps 4`)
        if opt.swa_count("swa_tight") == 0:
            opt.update_swa("swa_tight")
        if opt.swa_count("pema") == 0:
            opt.update_pema(1.0, gamma=args.pema_gamma, bank="pema", t_origin=0.5)

        # Stop streaming threads before post-training tournament & calibration
        if loader is not None:
            loader.stop()
            loader = None
        if extra_mgr is not None:
            extra_mgr.stop()

        # 9. 8-Rank Sharded Holdout Candidate Tournament (`val_sel_docs`)
        t_post0 = time.perf_counter()
        opt._final_adam_backup = [p.detach().clone() for p in opt.adam_params]
        candidates = [("live", "live")]
        for k_p in ("pema", "pema2", "pema3"):
            if opt.swa_count(k_p) > 0:
                candidates.append((k_p, "swa"))
        for k_s in ("swa_wide", "swa_mid", "swa_tight"):
            if opt.swa_count(k_s) > 0:
                candidates.append((k_s, "swa"))
        if opt.swa_count("swa_tight") > 0:
            candidates.append(("blend50_tight", "blend"))
        if opt.swa_count("swa_mid") > 0:
            candidates.append(("blend50_mid", "blend"))
        if opt.swa_count("pema2") > 0:
            candidates.append(("blend45_pema2", "blend"))
        if opt.bema_anchor is not None and opt.swa_count("swa_mid") >= 2:
            candidates.append(("bema_mid_025", "bema"))
        cand_kind_map = dict(candidates)

        best_name = "live"
        best_bpb = float("inf")
        cand_scores = {}

        def _apply_candidate(cname: str, ckind: str):
            if cname == "live" or ckind == "live":
                opt.restore_final_to_model()
            elif ckind == "blend":
                if cname == "blend50_tight":
                    opt.sync_swa_blend_to_model([(None, 0.50), ("swa_tight", 0.50)], sphere_reproject=True)
                elif cname == "blend50_mid":
                    opt.sync_swa_blend_to_model([(None, 0.50), ("swa_mid", 0.50)], sphere_reproject=True)
                elif cname == "blend45_pema2":
                    opt.sync_swa_blend_to_model([(None, 0.45), ("pema2", 0.55)], sphere_reproject=True)
                else:
                    opt.restore_final_to_model()
            elif ckind == "bema":
                opt.sync_swa_to_model("swa_mid", sphere_reproject=True, bema_alpha=float(args.bema_alpha))
            else:
                opt.sync_swa_to_model(cname, sphere_reproject=True)

        prepared_sel = (
            prepare_sharded_eval_docs(
                ctok, toks, offs, val_sel_docs, args.seq_len, use_ddp=use_ddp, rank=rank, world=world
            )
            if len(val_sel_docs) > 0
            else []
        )
        prepared_unseen = (
            prepare_sharded_eval_docs(
                ctok, toks, offs, unseen_val_docs, args.seq_len, use_ddp=use_ddp, rank=rank, world=world
            )
            if len(unseen_val_docs) > 0
            else []
        )

        if len(val_sel_docs) > 0:
            for cname, ckind in candidates:
                _apply_candidate(cname, ckind)
                bpb_c, n_sc, n_by = eval_holdout_bpb_sharded(
                    raw_model, ctok, toks, offs, val_sel_docs, args.seq_len, device,
                    use_ddp=use_ddp, rank=rank, world=world, prepared_docs=prepared_sel,
                )
                if bpb_c is not None:
                    cand_scores[cname] = round(float(bpb_c), 6)
                    if bpb_c < best_bpb:
                        best_bpb = bpb_c
                        best_name = cname
            _apply_candidate(best_name, cand_kind_map.get(best_name, "live"))
        else:
            if opt.swa_count("blend50_tight") > 0 or opt.swa_count("swa_tight") > 0:
                best_name = "blend50_tight"
                _apply_candidate("blend50_tight", "blend")
            elif opt.swa_count("pema2") > 0:
                best_name = "pema2"
                _apply_candidate("pema2", "swa")

        # Fold 4-channel DualSurface owner tables into standard dense `(embed.weight, lm_head.weight)` (`0.000s` eval cost)
        raw_model.fold_surface_weights_()

        unseen_bpb_pre = None
        if len(unseen_val_docs) > 0:
            unseen_bpb_pre, _, _ = eval_holdout_bpb_sharded(
                raw_model, ctok, toks, offs, unseen_val_docs, args.seq_len, device,
                use_ddp=use_ddp, rank=rank, world=world, prepared_docs=prepared_unseen,
            )

        # 10. Split-Half Guarded 2D `(1/tau*, delta_pmi*)` Readout Post-Calibration -> Folded into `(lm_head, head_bias)`
        cal_info = {"applied": False}
        if bool(args.post_cal_2d) and len(cal_holdout_docs) >= 8:
            prepared_cal = prepared_sel if list(cal_holdout_docs) == list(val_sel_docs) else None
            cal_info = calibrate_and_fold_2d_readout(
                raw_model, ctok, toks, offs, cal_holdout_docs, pmi_vec, args.seq_len, device,
                use_ddp=use_ddp, rank=rank, world=world, prepared_docs=prepared_cal,
                use_post_id_inv_tau=bool(args.post_cal_id_tau),
                post_cal_rcap=float(args.post_cal_rcap),
            )

        unseen_bpb_post = unseen_bpb_pre
        if cal_info.get("applied") and len(unseen_val_docs) > 0:
            unseen_bpb_post, _, _ = eval_holdout_bpb_sharded(
                raw_model, ctok, toks, offs, unseen_val_docs, args.seq_len, device,
                use_ddp=use_ddp, rank=rank, world=world, prepared_docs=prepared_unseen,
            )

        # 11. Save BF16 trunk + FP32 norm/gate/bias checkpoint (`model.pt` + `config.json` + `custom_tok.json`)
        if rank == 0:
            sd_out = {}
            for k, v in raw_model.state_dict().items():
                t = v.detach().cpu()
                if t.ndim >= 2 and t.is_floating_point():
                    t = t.to(torch.bfloat16)
                sd_out[k] = t
            torch.save(sd_out, os.path.join(args.out, "model.pt"))
            tot_wall = time.perf_counter() - t_run0
            post_s = time.perf_counter() - t_post0
            summary = {
                "steps": int(step),
                "tokens_B": round(total_tokens_seen / 1e9, 4),
                "wall_s": round(tot_wall, 2),
                "post_s": round(post_s, 2),
                "winner": best_name,
                "val_sel_bpb": round(best_bpb, 6) if best_bpb < 1e9 else None,
                "cand_scores": cand_scores,
                "unseen_val_bpb_pre": round(float(unseen_bpb_pre), 6) if unseen_bpb_pre is not None else None,
                "unseen_val_bpb_post": round(float(unseen_bpb_post), 6) if unseen_bpb_post is not None else None,
                "cal_2d": cal_info,
                "extra_final": extra_mgr.stats() if extra_mgr is not None else {},
            }
            with open(os.path.join(args.out, "train_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print(f"[done] {json.dumps(summary)}", flush=True)

        if use_ddp:
            dist.barrier()

    finally:
        exc_active = sys.exc_info()[0] is not None
        # 8-Rank Teardown Guard: stop all background workers on EVERY rank, barrier BEFORE rank-0 rmtree, destroy PG
        if loader is not None:
            try:
                loader.stop()
            except Exception:
                pass
        if extra_mgr is not None:
            try:
                extra_mgr.stop()
            except Exception:
                pass
        if meta_scanner is not None:
            try:
                meta_scanner.stop()
            except Exception:
                pass
        if not exc_active and use_ddp and dist.is_available() and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        if rank == 0 and tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if _jit_root and os.path.isdir(_jit_root):
            shutil.rmtree(_jit_root, ignore_errors=True)
        if use_ddp and dist.is_available() and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    main()
