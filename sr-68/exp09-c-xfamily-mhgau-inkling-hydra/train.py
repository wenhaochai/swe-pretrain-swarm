"""Cross-family sequential ensemble trainer (`MHGAU-24L-exp10` + `18L` & `12Lx1280D` `Inkling2-Hydra`).

Trains heterogeneous pure-static causal LMs sharing one `CopyTikTok` tokenizer
(`V=32,768` + `SystemBodyMacro`) and one deterministic unseen-repo `/data/train`
holdout split, then calibrates Hybrid Linear + PoE (`weights`, `inv_temps`, `beta_geo`)
with `0.00e+00` parity against `model._CrossFamilyEnsembleM.logits`.
"""

import os
import tempfile

# Isolate per-process, per-rank /tmp JIT caches + TMPDIR (avoid overlayfs EPERM in Inductor cpp_builder,
# nanotb/394) + expandable CUDA allocator BEFORE importing torch/triton.
if not os.environ.get("_NANOTB_JIT_INIT"):
    _local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    _jit_root = f"/tmp/nanotb_jit_{os.getpid()}_r{_local_rank_env}"
    for _sub in ("tmp", "triton", "inductor", "torch_ext"):
        os.makedirs(f"{_jit_root}/{_sub}", mode=0o755, exist_ok=True)
    os.environ["TMPDIR"] = f"{_jit_root}/tmp"
    tempfile.tempdir = f"{_jit_root}/tmp"
    os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["_NANOTB_JIT_INIT"] = "1"

import argparse
import gc
import json
import math
import shutil
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as XF
import train_inkling as TI
import train_mhgau as TM


def _reset_member_compile_state():
    """Clear compiled hooks, Dynamo caches, Fourier buffers, and unused CUDA segments between heterogeneous members."""
    try:
        TI.M.uncompile_blocks()
        TI.OZ.uncompile_optim_helpers()
        TM.OZ.uncompile_optim_helpers()
    except Exception:
        pass
    try:
        import inkling_attn_fourier as _IAF
        _IAF._FourierSplitBandAttn._DLOG_BUF.clear()
        _IAF._DCT_BASIS_CACHE.clear()
        _IAF._DCT_CARRIER_CACHE.clear()
    except Exception:
        pass
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

CAL_INV_TEMPS = (0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12, 1.16)
BETA_GEO_GRID = (0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.0)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preset", type=str, default="k2_ink_fast", choices=("k2_ink_fast", "k2_fast", "k3_6h"))
    ap.add_argument("--target_train_wall", type=float, default=8500.0)
    ap.add_argument("--m0_frac", type=float, default=0.33)
    ap.add_argument("--holdout_docs", type=int, default=64)
    # Inkling2-Hydra v2.3 locked toggles (`nanotb/381` + `nanotb/386` + `SplitBand-FA3` + `ckpt=0` + WSD-0.22 + no-softcap)
    ap.add_argument("--ink_layers", type=int, default=18)
    ap.add_argument("--ink_hidden", type=int, default=1024)
    ap.add_argument("--ink_mlp_dim", type=int, default=3072)
    ap.add_argument("--ink_attn_res_block", type=int, default=3)
    ap.add_argument("--ink_ar_reset_boundary", type=int, default=0)
    ap.add_argument("--ink_full_attn_offset", type=int, default=3)
    ap.add_argument("--ink_fourier_rel_near", type=int, default=64)
    ap.add_argument("--ink_fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--ink_argdense_k", type=int, default=3)
    ap.add_argument("--ink_wsd_decay", type=float, default=0.22)
    ap.add_argument("--ink_ngram_mem", type=int, default=1)
    ap.add_argument("--ink_ngram_init_std", type=float, default=0.01)
    ap.add_argument("--ink_use_smear", type=int, default=1)
    ap.add_argument("--ink_use_sublayer_scale", type=int, default=1)
    ap.add_argument("--ink_attn_scale_init", type=float, default=2.0)
    ap.add_argument("--ink_mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--ink_mlp_down_radius", type=float, default=1.0)
    ap.add_argument("--ink_lexmix_mode", type=str, default="boundary8", choices=("none", "boundary8", "full", "all"))
    ap.add_argument("--ink_lexmix_gate_dim", type=int, default=32)
    ap.add_argument("--ink_lexmix_gate_bias", type=float, default=-1.5)
    ap.add_argument("--ink_use_head_bias", type=int, default=1)
    ap.add_argument("--ink_head_bias_mass", type=float, default=8.0)
    ap.add_argument("--ink_args_bias_repo_balance", type=int, default=1)
    ap.add_argument("--ink_logit_softcap", type=str, default="none", choices=("none", "tanh30", "asym23"))
    ap.add_argument("--ink_z_loss", type=float, default=2e-4)
    ap.add_argument("--ink_stage3_double_batch", type=int, default=0)
    ap.add_argument("--ink_stage3_grad_accum", type=int, default=1)
    # Smoke / local override args
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--compile", type=int, default=1)
    return ap.parse_args()


def _build_cal_windows(cal_docs: list, T: int, bos_id: int, eos_id: int, max_windows: int = 2):
    """Build stride-matched eval windows with `<tool_args>` (`cat in {6, 7}`) target positions."""
    stride = max(1, T // 2)
    windows = []
    for toks, cats in cal_docs:
        L = int(len(toks))
        if L < 3:
            continue
        starts = list(range(0, max(1, L - T + 1), stride))
        if not starts:
            starts = [0]
        doc_wins = []
        for s0 in starts:
            s1 = min(L, s0 + T)
            w_len = s1 - s0
            if w_len < 3:
                continue
            c_slice = cats[s0:s1]
            # Avoid double-counting overlapped prefix (exact parity with `nanotb.score`)
            sf = 0 if s0 == 0 else min(stride, w_len - 1)
            # Target at index p (0..w_len-2) predicts token at index p+1 (1..w_len-1)
            c_tgt = c_slice[1:]
            is_arg = (c_tgt == 6) | (c_tgt == 7)
            if sf > 0:
                is_arg[: max(0, sf - 1)] = False
            arg_pos = np.nonzero(is_arg)[0]
            if len(arg_pos) == 0:
                continue
            doc_wins.append((toks[s0:s1], arg_pos.astype(np.int64)))
            if len(doc_wins) >= max_windows:
                break
        windows.extend(doc_wins)
    return windows


@torch.no_grad()
def calibrate_cross_family_ensemble(
    out_dir: str,
    member_records: list[dict],
    cal_path: str,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke: bool = False,
):
    """Exact 2-stage OOS calibration strictly on held-out unseen `/data/train` repos."""
    K = len(member_records)
    default_w = [round(1.0 / K, 4)] * K
    default_w[-1] = round(1.0 - sum(default_w[:-1]), 4)
    default_t = [1.0] * K
    default_bg = 0.0

    cal_payload = None
    load_err = None
    if rank == 0:
        try:
            if os.path.isfile(cal_path):
                cal_payload = torch.load(cal_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            traceback.print_exc()
            load_err = repr(exc)
    if use_ddp:
        box = [cal_payload, load_err]
        dist.broadcast_object_list(box, src=0)
        cal_payload, load_err = box[0], box[1]
    if load_err is not None or not cal_payload or not cal_payload.get("docs"):
        return default_w, default_t, default_bg, {"fitted": False, "reason": load_err or "no_cal_docs"}

    tok = XF.CopyTikTok.load(os.path.join(out_dir, "custom_tok.json"))
    tok_bytes = np.array([len(b) for b in tok.pb], dtype=np.int32)
    T_cal = int(cal_payload["seq_len"])
    bos_id = int(cal_payload["bos_id"])
    eos_id = int(cal_payload["eos_id"])
    windows = _build_cal_windows(cal_payload["docs"], T_cal, bos_id, eos_id, max_windows=(1 if smoke else 2))
    if not windows:
        return default_w, default_t, default_bg, {"fitted": False, "reason": "no_arg_windows"}

    local_windows = windows[rank::world]
    members = [XF.load_member(out_dir, mem, tok, device) for mem in member_records]
    for m in members:
        m.eval()

    # Stage A: Collect per-member exact `<tool_args>` log-probs across `CAL_INV_TEMPS`
    it_t = torch.tensor(CAL_INV_TEMPS, dtype=torch.float32, device=device)
    local_member_lps = [[] for _ in range(K)]
    local_bytes = 0
    for ids_np, arg_pos in local_windows:
        x_np = np.asarray(ids_np[:-1], dtype=np.int64)
        y_np = np.asarray(ids_np[1:], dtype=np.int64)
        y_arg = y_np[arg_pos]
        valid = (y_arg >= 0) & (y_arg < len(tok_bytes))
        if not np.any(valid):
            continue
        arg_pos_v = arg_pos[valid]
        y_arg_v = y_arg[valid]
        local_bytes += int(tok_bytes[y_arg_v].sum())

        x_t = torch.from_numpy(x_np).unsqueeze(0).to(device=device, dtype=torch.long)
        pos_t = torch.from_numpy(arg_pos_v).to(device=device, dtype=torch.long)
        tgt_t = torch.from_numpy(y_arg_v).to(device=device, dtype=torch.long)
        for k, m in enumerate(members):
            h = m.compute_hidden(x_t)
            h_sel = h.index_select(0, pos_t)
            W_t = m.get_head_t(h_sel.dtype)
            z = (h_sel @ W_t).float()
            z = m.apply_logit_post(z)
            # [N_sel, len(CAL_INV_TEMPS)]
            cols = []
            for ti in range(len(CAL_INV_TEMPS)):
                zs = z * it_t[ti]
                lp = F.log_softmax(zs, dim=-1).gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
                cols.append(lp)
            local_member_lps[k].append(torch.stack(cols, dim=-1).cpu().numpy().astype(np.float32))
            del h, h_sel, z

    local_cat = [
        (np.concatenate(parts, axis=0) if parts else np.zeros((0, len(CAL_INV_TEMPS)), dtype=np.float32))
        for parts in local_member_lps
    ]
    if use_ddp:
        gathered = [None] * world
        dist.all_gather_object(gathered, (local_cat, int(local_bytes)))
    else:
        gathered = [(local_cat, int(local_bytes))]

    fit_res = None
    if rank == 0:
        try:
            tot_bytes = sum(g[1] for g in gathered)
            all_lps = [
                np.concatenate([g[0][k] for g in gathered if g[0][k].shape[0] > 0], axis=0)
                if any(g[0][k].shape[0] > 0 for g in gathered)
                else np.zeros((0, len(CAL_INV_TEMPS)), dtype=np.float32)
                for k in range(K)
            ]
            bw, bt, info = TM.fit_ensemble_weights_and_temps(all_lps, tot_bytes, CAL_INV_TEMPS)
            fit_res = (bw, bt, info, int(tot_bytes))
        except Exception as exc:
            traceback.print_exc()
            fit_res = (default_w, default_t, {"fitted": False, "error": repr(exc)}, 0)
    if use_ddp:
        fbox = [fit_res]
        dist.broadcast_object_list(fbox, src=0)
        fit_res = fbox[0]
    best_w, best_t, cal_info, tot_bytes = fit_res

    # Stage B: Exact `beta_geo` sweep directly calling `_CrossFamilyEnsembleM.logits` (`0.00e+00` parity!)
    best_bg = 0.0
    if cal_info.get("fitted", False) and tot_bytes > 0:
        bg_bpbs = {}
        best_bpb = 999.0
        ln2 = math.log(2.0)
        for bg in BETA_GEO_GRID:
            ens_m = XF._CrossFamilyEnsembleM(members, best_w, best_t, tok, device, T_cal, beta_geo=bg)
            loc_nll = 0.0
            loc_b = 0.0
            for ids_np, arg_pos in local_windows:
                x_np = np.asarray(ids_np[:-1], dtype=np.int64)
                y_np = np.asarray(ids_np[1:], dtype=np.int64)
                y_arg = y_np[arg_pos]
                valid = (y_arg >= 0) & (y_arg < len(tok_bytes))
                if not np.any(valid):
                    continue
                arg_pos_v = arg_pos[valid]
                y_arg_v = y_arg[valid]
                x_t = torch.from_numpy(x_np).unsqueeze(0).to(device=device, dtype=torch.long)
                lg = ens_m.logits(x_t)[0]  # [T-1, V]
                pos_t = torch.from_numpy(arg_pos_v).to(device=device, dtype=torch.long)
                tgt_t = torch.from_numpy(y_arg_v).to(device=device, dtype=torch.long)
                lg_sel = lg.index_select(0, pos_t).float()
                nll = F.cross_entropy(lg_sel, tgt_t, reduction="sum")
                loc_nll += float(nll.item())
                loc_b += float(tok_bytes[y_arg_v].sum())
                del lg, lg_sel
            stat = torch.tensor([loc_nll, loc_b], dtype=torch.float64, device=device)
            if use_ddp:
                dist.all_reduce(stat, op=dist.ReduceOp.SUM)
            g_nll, g_b = float(stat[0].item()), float(stat[1].item())
            bpb = (g_nll / (ln2 * g_b)) if g_b > 0.0 else 999.0
            bg_bpbs[f"{bg:.2f}"] = round(bpb, 6)
            if bpb < best_bpb - 1e-6:
                best_bpb = bpb
                best_bg = float(bg)
        cal_info["beta_geo_sweep"] = bg_bpbs
        cal_info["beta_geo"] = float(best_bg)
        cal_info["ens_hybrid_val_bpb"] = round(best_bpb, 6)

    del members
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_w, best_t, best_bg, cal_info


def main():
    t0 = time.perf_counter()
    args = parse_args()
    use_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    os.makedirs(args.out, exist_ok=True)
    tok_path = os.path.join(args.out, "custom_tok.json")
    import hashlib as _hl
    _out_tag = _hl.md5(os.path.abspath(args.out).encode("utf-8")).hexdigest()[:8]
    cal_dir = os.path.join("/tmp", f"xfam_cal_seed{args.seed}_{_out_tag}")

    smoke = bool(args.smoke)
    cal_reserve = 30.0 if smoke else 90.0
    total_budget = max(60.0, float(args.target_train_wall) - cal_reserve)

    if args.preset == "k3_6h":
        b0 = total_budget * 0.33
        b1 = total_budget * 0.34
        b2 = total_budget * 0.33
    elif args.preset == "k2_ink_fast":
        b0 = total_budget * 0.50
        b1 = total_budget * 0.50
        b2 = 0.0
    else:
        b0 = total_budget * float(args.m0_frac)
        b1 = total_budget * (1.0 - float(args.m0_frac))
        b2 = 0.0

    shared_holdout_path = os.path.join(cal_dir, "shared_holdout.json")
    retok_manifest_path = os.path.join(cal_dir, "retok_manifest.json")

    def _make_ink_argv(
        *,
        seed_offset: int,
        layers: int,
        hidden: int,
        mlp_dim: int,
        heads: int,
        kv_heads: int,
        ngram_orders: str,
        ngram_prime_offset: int,
        budget_s: float,
        weights_file: str,
        cfg_file: str,
        is_first: bool,
        save_cal: bool,
    ) -> list[str]:
        av = [
            "--data", args.data,
            "--out", args.out,
            "--seed", str(int(args.seed) + int(seed_offset)),
            "--holdout_seed", str(int(args.seed)),
            "--holdout_docs", str(args.holdout_docs),
            "--seq_len", str(256 if smoke else args.seq_len),
            "--batch", str(2 if smoke else args.batch),
            "--layers", str(6 if smoke else layers),
            "--hidden", str(128 if smoke else hidden),
            "--mlp_dim", str(256 if smoke else mlp_dim),
            "--heads", str(4 if smoke else heads),
            "--kv_heads", str(2 if smoke else kv_heads),
            "--head_dim", str(32 if smoke else 64),
            "--attn_res_block", str(3 if smoke else args.ink_attn_res_block),
            "--ar_reset_boundary", str(int(args.ink_ar_reset_boundary)),
            "--full_attn_offset", str(int(args.ink_full_attn_offset)),
            "--fourier_rel_near", str(int(args.ink_fourier_rel_near)),
            "--fourier_rel_freqs", str(int(args.ink_fourier_rel_freqs)),
            "--argdense_k", str(int(args.ink_argdense_k)),
            "--wsd_decay", str(float(args.ink_wsd_decay)),
            "--loop_passes", "1",
            "--ngram_mem", str(int(args.ink_ngram_mem)),
            "--ngram_orders", str(ngram_orders),
            "--ngram_heads", "2",
            "--ngram_rows", str(1024 if smoke else 32768),
            "--ngram_dim", str(32 if smoke else 128),
            "--ngram_inject", "source",
            "--ngram_init_std", str(args.ink_ngram_init_std),
            "--ngram_prime_offset", str(int(ngram_prime_offset)),
            "--lexmix_mode", str(args.ink_lexmix_mode),
            "--lexmix_gate_dim", str(args.ink_lexmix_gate_dim),
            "--lexmix_gate_bias", str(args.ink_lexmix_gate_bias),
            "--use_smear", str(args.ink_use_smear),
            "--use_sublayer_scale", str(args.ink_use_sublayer_scale),
            "--attn_out_scale_init", str(args.ink_attn_scale_init),
            "--mlp_out_scale_init", str(args.ink_mlp_scale_init),
            "--mlp_down_radius", str(args.ink_mlp_down_radius),
            "--use_canon_q", "0",
            "--use_canon_mlp", "0",
            "--logit_softcap", str(args.ink_logit_softcap),
            "--z_loss", str(float(args.ink_z_loss)),
            "--stage3_double_batch", str(int(args.ink_stage3_double_batch)),
            "--stage3_grad_accum", str(int(args.ink_stage3_grad_accum)),
            "--use_head_bias", str(int(args.ink_use_head_bias)),
            "--head_bias_mass", str(float(args.ink_head_bias_mass)),
            "--args_bias_repo_balance", str(int(args.ink_args_bias_repo_balance)),
            "--cal_head_temp", "0",
            "--extra_curated", str(0 if smoke else 1),
            "--target_train_wall", str(round(float(budget_s), 1)),
            "--compile", str(0 if smoke else args.compile),
            "--preflight", str(0 if smoke else 1),
            "--keep_ddp_alive", "1",
            "--weights_file", str(weights_file),
            "--cfg_file", str(cfg_file),
        ]
        if is_first:
            av += [
                "--save_holdout_path", shared_holdout_path,
                "--save_retok_manifest", retok_manifest_path,
            ]
        else:
            av += [
                "--load_tok_path", tok_path,
                "--load_holdout_path", shared_holdout_path,
                "--load_retok_manifest", retok_manifest_path,
            ]
        if save_cal:
            av += ["--save_cal_dir", cal_dir]
        if smoke:
            av += ["--max_steps", str(args.max_steps or 6), "--target_vocab", "2048", "--tok_fit_docs", "64", "--log_every", "3"]
        elif args.max_steps > 0:
            av += ["--max_steps", str(args.max_steps)]
        return av

    try:
        if args.preset == "k2_ink_fast":
            # Pure 1-pass Inkling 2 Mini K=2 fast-lane preset:
            # M0 = 18L x 1024D H=16/4 Inkling2-Hydra(2,3) + M1 = 12L x 1280D H=20/4 Wide Inkling2-Hydra(2,3,4)
            argv_i0 = _make_ink_argv(
                seed_offset=202,
                layers=int(args.ink_layers),
                hidden=int(args.ink_hidden),
                mlp_dim=int(args.ink_mlp_dim),
                heads=16,
                kv_heads=4,
                ngram_orders="2,3",
                ngram_prime_offset=0,
                budget_s=b0,
                weights_file="member_0.pt",
                cfg_file="member_0.json",
                is_first=True,
                save_cal=True,
            )
            if rank == 0:
                print(f"[xfamily] === Member 0: Inkling2-Hydra-18L (budget={b0:.1f}s) ===", flush=True)
            TI._run_main(argv_i0)
            _reset_member_compile_state()
            if use_ddp and dist.is_initialized():
                dist.barrier()

            elapsed_i0 = time.perf_counter() - t0
            if use_ddp and dist.is_initialized():
                _ei0_box = [float(elapsed_i0)]
                dist.broadcast_object_list(_ei0_box, src=0)
                elapsed_i0 = float(_ei0_box[0])
            b1_eff = max(60.0, float(args.target_train_wall) - elapsed_i0 - cal_reserve)
            argv_i1 = _make_ink_argv(
                seed_offset=303,
                layers=12,
                hidden=1280,
                mlp_dim=3584,
                heads=20,
                kv_heads=4,
                ngram_orders="2,3,4",
                ngram_prime_offset=8,
                budget_s=b1_eff,
                weights_file="member_1.pt",
                cfg_file="member_1.json",
                is_first=False,
                save_cal=False,
            )
            if rank == 0:
                print(f"[xfamily] === Member 1: Inkling2-Hydra-Wide12 (budget={b1_eff:.1f}s, elapsed_m0={elapsed_i0:.1f}s) ===", flush=True)
            TI._run_main(argv_i1)
            _reset_member_compile_state()
            if use_ddp and dist.is_initialized():
                dist.barrier()
            member_cfgs = [
                ("inkling2", "member_0.pt", "member_0.json"),
                ("inkling2", "member_1.pt", "member_1.json"),
            ]
        else:
            # ------------------------------------------------------------------
            # Member 0: MHGAU-24L (runs pre-CUDA 64-worker fork FIRST -> initializes NCCL -> keeps DDP alive)
            # ------------------------------------------------------------------
            if smoke:
                m0_spec = [{
                    "name": "m0_mhgau_smoke",
                    "layers": 4, "hidden": 128, "mlp_dim": 256, "heads": 4, "kv_heads": 4,
                    "head_dim": 32, "rope_dim": 16, "window_schedule": "64,-1",
                    "seed": int(args.seed) + 101, "lr_mult": 0.90, "budget_frac": 1.0,
                }]
            else:
                m0_spec = [{
                    "name": "m0_mhgau_deep24_d1024_m2560",
                    "layers": 24, "hidden": 1024, "mlp_dim": 2560, "heads": 16, "kv_heads": 16,
                    "head_dim": 64, "rope_dim": 32, "window_schedule": "1024,2048,4096,2048,8192,-1",
                    "seed": int(args.seed) + 101, "lr_mult": 0.85, "budget_frac": 1.0,
                    "extra_s1": [0.38, 0.22, 0.40],
                }]

            argv_m0 = [
                "--data", args.data,
                "--out", args.out,
                "--seed", str(args.seed),
                "--seq_len", str(256 if smoke else args.seq_len),
                "--batch", str(2 if smoke else args.batch),
                "--members_json", json.dumps(m0_spec),
                "--target_train_wall", str(round(b0, 1)),
                "--val_docs", str(8 if smoke else args.holdout_docs),
                "--use_extra", str(0 if smoke else 1),
                "--compile", str(0 if smoke else args.compile),
                "--keep_ddp_alive", "1",
                "--weights_file", "member_0.pt",
                "--cfg_file", "member_0.json",
                "--eval_milestones", "",
                "--seen_eval_docs", "0",
                "--save_holdout_path", shared_holdout_path,
                "--save_retok_manifest", retok_manifest_path,
            ]
            if smoke:
                argv_m0 += [
                    "--max_steps", str(args.max_steps or 6),
                    "--target_vocab", "2048",
                    "--tok_fit_docs", "64",
                    "--log_every", "3",
                ]
            elif args.max_steps > 0:
                argv_m0 += ["--max_steps", str(args.max_steps)]

            if rank == 0:
                print(f"[xfamily] === Member 0: MHGAU (budget={b0:.1f}s) ===", flush=True)
            TM._run_main(argv_m0)
            _reset_member_compile_state()
            if use_ddp and dist.is_initialized():
                dist.barrier()

            # ------------------------------------------------------------------
            # Member 1: 1-pass Inkling2-Hydra-18L (reuses custom_tok.json + retok + NCCL + exact holdout_seed)
            # ------------------------------------------------------------------
            elapsed_m0 = time.perf_counter() - t0
            if use_ddp and dist.is_initialized():
                _em0_box = [float(elapsed_m0)]
                dist.broadcast_object_list(_em0_box, src=0)
                elapsed_m0 = float(_em0_box[0])
            if args.preset == "k3_6h":
                rem_after_m0 = max(120.0, float(args.target_train_wall) - elapsed_m0 - cal_reserve)
                b1_eff = rem_after_m0 * 0.51
            else:
                b1_eff = max(60.0, float(args.target_train_wall) - elapsed_m0 - cal_reserve)

            argv_m1 = _make_ink_argv(
                seed_offset=202,
                layers=int(args.ink_layers),
                hidden=int(args.ink_hidden),
                mlp_dim=int(args.ink_mlp_dim),
                heads=16,
                kv_heads=4,
                ngram_orders="2,3",
                ngram_prime_offset=0,
                budget_s=b1_eff,
                weights_file="member_1.pt",
                cfg_file="member_1.json",
                is_first=False,
                save_cal=True,
            )
            if rank == 0:
                print(f"[xfamily] === Member 1: Inkling2-Hydra (budget={b1_eff:.1f}s, elapsed_m0={elapsed_m0:.1f}s) ===", flush=True)
            TI._run_main(argv_m1)
            _reset_member_compile_state()
            if use_ddp and dist.is_initialized():
                dist.barrier()

            # Optional Member 2 for K=3 6h preset (Fast Wide 12L Inkling2-Hydra(2,3,4) D=1280, ckpt=0 + disjoint primes)
            member_cfgs = [("mhgau", "member_0.pt", "member_0.json"), ("inkling2", "member_1.pt", "member_1.json")]
            if args.preset == "k3_6h":
                elapsed_m1 = time.perf_counter() - t0
                if use_ddp and dist.is_initialized():
                    _em1_box = [float(elapsed_m1)]
                    dist.broadcast_object_list(_em1_box, src=0)
                    elapsed_m1 = float(_em1_box[0])
                b2_eff = max(60.0, float(args.target_train_wall) - elapsed_m1 - cal_reserve)
                argv_m2 = _make_ink_argv(
                    seed_offset=303,
                    layers=12,
                    hidden=1280,
                    mlp_dim=3584,
                    heads=20,
                    kv_heads=4,
                    ngram_orders="2,3,4",
                    ngram_prime_offset=8,
                    budget_s=b2_eff,
                    weights_file="member_2.pt",
                    cfg_file="member_2.json",
                    is_first=False,
                    save_cal=False,
                )
                if rank == 0:
                    print(f"[xfamily] === Member 2: Inkling2-Hydra-Wide12 (budget={b2_eff:.1f}s) ===", flush=True)
                TI._run_main(argv_m2)
                member_cfgs.append(("inkling2", "member_2.pt", "member_2.json"))
                _reset_member_compile_state()
                if use_ddp and dist.is_initialized():
                    dist.barrier()

        # ------------------------------------------------------------------
        # Joint Cross-Family OOS Calibration + Final config.json Export
        # ------------------------------------------------------------------
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))) if torch.cuda.is_available() else torch.device("cpu")
        member_records = []
        member_summaries = []
        tok_src_path = ""
        for fam, wfile, cfile in member_cfgs:
            with open(os.path.join(args.out, cfile), "r", encoding="utf-8") as f:
                mc = json.load(f)
            if not tok_src_path:
                tok_src_path = mc.get("tokenizer_path", "")
            member_records.append({
                "family": fam,
                "weights_file": wfile,
                "model": mc["model"],
            })
            member_summaries.append({
                "family": fam,
                "weights_file": wfile,
                "train_summary": mc.get("train_summary", {}),
            })

        cal_path = os.path.join(cal_dir, "cal_holdout.pt")
        ens_w, ens_t, ens_bg, cal_info = calibrate_cross_family_ensemble(
            args.out, member_records, cal_path, device, rank, world, use_ddp, smoke=smoke,
        )

        if use_ddp and dist.is_initialized():
            dist.barrier()

        cfg_err = None
        if rank == 0:
            try:
                cfg_out = {
                    "model": member_records[0]["model"],
                    "tokenizer_path": tok_src_path,
                    "ensemble": {
                        "members": member_records,
                        "weights": ens_w,
                        "inv_temps": ens_t,
                        "beta_geo": float(ens_bg),
                        "seq_len": int(256 if smoke else args.seq_len),
                        "calibration": cal_info,
                    },
                    "train_summary": {
                        "preset": args.preset,
                        "k_members": len(member_records),
                        "wall_s": round(time.perf_counter() - t0, 2),
                        "members": member_summaries,
                        "ensemble_cal": cal_info,
                    },
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[xfamily][done] K={len(member_records)} wall={time.perf_counter()-t0:.1f}s "
                    f"weights={ens_w} inv_temps={ens_t} beta_geo={ens_bg} cal={cal_info}",
                    flush=True,
                )
            except Exception as exc:
                traceback.print_exc()
                cfg_err = repr(exc)
        if use_ddp and dist.is_initialized():
            _ce_box = [cfg_err]
            dist.broadcast_object_list(_ce_box, src=0)
            cfg_err = _ce_box[0]
        if cfg_err is not None:
            raise RuntimeError(f"rank-0 final config.json write failed: {cfg_err}")
    finally:
        # Synchronize ALL ranks and destroy process group BEFORE rank-0 GPFS temp-dir cleanup!
        if use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        if rank == 0:
            if os.path.isfile(retok_manifest_path):
                try:
                    with open(retok_manifest_path, "r", encoding="utf-8") as _rmf:
                        _rdir = str(json.load(_rmf).get("retok_tmp_dir") or "")
                    if _rdir and os.path.isdir(_rdir):
                        shutil.rmtree(_rdir, ignore_errors=True)
                except Exception:
                    pass
            try:
                shutil.rmtree(cal_dir, ignore_errors=True)
            except Exception:
                pass


if __name__ == "__main__":
    main()
