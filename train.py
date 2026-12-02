"""Group B Pure-Static Confirmation Trainer (`sr-38/exp08`, `[B][60m]` & `[B][15m-sub10]`).

100% Pure-Static causal LM (`0.000s` eval overhead) uniting:
  - Compile-away 4-channel `DualSurface` (`lexical.py`, `sr-26/exp04` `nanotb/213`) + `RowEq-AdamH` (`head_row_eq=0.15`)
    + `CtxHomoConj` (`ctx_only_conj=1, conj_end=0.92`), bit-exact folded before export (`0.000s` eval cost).
  - Fused SMEM CE Logit Z-Loss (`z_loss=1e-4`, `sr-35/exp06` `nanotb/192`, zero extra wall cost).
  - `PackedBytes` PyArrow gather decode (`source_bytes.py`, `sr-54/source-decode` `nanotb/222`, `4.48x` faster decode).
  - Zero-stall curated `/data/train/extra/` Two-Phase WSD Curriculum (`b4:3,b1:3,a:1,b3:2` `res1_only`,
    annealing `0.50 -> 0.0` over `t=0.55..0.72` so the entire `28%` WSD cooldown is 100% pure `/data/train`).
  - Sharded FP32 Validation-Gated Partial Frobenius `Sphere-SWA` (`alpha in {0.0, 0.5, 0.7, 0.85, 1.0}`) +
    Post-SWA Zero-FLOP `lm_head` Temperature Folding (`--cal_head_temp 1`, Guo et al., ICML 2017).
"""
import os

# Per-rank isolated /tmp JIT caches BEFORE importing torch/triton to avoid GPFS lock races
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime
import gc
import json
import math
import sys
import time
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist

try:
    torch._dynamo.config.cache_size_limit = 64
    torch._dynamo.config.recompile_limit = 64
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

import cuda_kernels as CK
import data_utils as DU
import extra_stream as ES
import groupb_antimem as GB
import lexical as LEX
import model as M
import optim_zero1 as OZ

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def _state_dict_compact(model) -> dict:
    """Compact CPU state_dict matching `model.py`'s `load()` (bf16 weights for 2D matrices, fp32 for norms/1D)."""
    sd = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.ndim >= 2 and t.is_floating_point():
            t = t.to(torch.bfloat16)
        else:
            t = t.float()
        sd[k] = t.clone()
    return sd


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)

    # `[B][15m-sub10]` clean resubmission (100% pure-static causal LM, 12L x 1024D x 2048M ~243M capacity-matched)
    ap.add_argument("--sub10_mode", type=int, default=1)
    ap.add_argument("--target_total_train_s", type=float, default=780.0)
    ap.add_argument("--post_eval_reserve_s", type=float, default=25.0)
    ap.add_argument("--k_holdout", type=int, default=0)  # 0 = auto (24 on sub10, 64 on full)
    ap.add_argument("--mem_curve_eps", type=str, default="1,2,3")

    # Architecture (default: 12L x 1024D x 2048M ~243M pure-static Hybrid GAU+SwiGLU for [B][15m-sub10], ~3900 steps)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument(
        "--window_schedule",
        type=str,
        default="1024,2048,2048,4096,8192,-1",
    )
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--unet_skips", type=int, default=1)
    ap.add_argument("--global_shift_nope", type=int, default=1)
    ap.add_argument("--diag_beta_low", type=float, default=0.05)
    ap.add_argument("--diag_beta_high", type=float, default=0.80)
    ap.add_argument("--use_ctw_isocopy", type=int, default=1)
    ap.add_argument("--use_holo", type=int, default=1)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--use_ssmax", type=int, default=0)
    ap.add_argument("--use_ptr_sink", type=int, default=0)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)

    # Group B anti-memorization knobs (Claim f55ddda; configure to Job 4 winning stack)
    ap.add_argument("--slug_p", type=float, default=0.0)
    ap.add_argument("--slug_start_ep", type=int, default=1)
    ap.add_argument("--slug_stop_t", type=float, default=0.78)
    ap.add_argument("--dropval_p", type=float, default=0.0)
    ap.add_argument("--dropval_anneal_start", type=float, default=0.60)
    ap.add_argument("--dropval_anneal_end", type=float, default=0.90)
    ap.add_argument("--logit_softcap", type=float, default=0.0)
    ap.add_argument("--zclip_z", type=float, default=0.0)
    ap.add_argument("--zclip_alpha", type=float, default=0.97)
    ap.add_argument("--zclip_warmup", type=int, default=20)
    ap.add_argument("--use_pma", type=int, default=0)
    ap.add_argument("--pma_max_snaps", type=int, default=3)
    ap.add_argument("--pma_mom_damp", type=float, default=0.50)
    ap.add_argument("--pma_stop_t", type=float, default=0.78)
    ap.add_argument("--topdown_llrd", type=int, default=0)
    ap.add_argument("--llrd_min_mul", type=float, default=0.50)
    ap.add_argument("--llrd_head_mul", type=float, default=0.50)
    ap.add_argument("--llrd_embed_mul", type=float, default=0.50)
    ap.add_argument("--head_sp_alpha", type=float, default=0.0)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.02)
    ap.add_argument("--drop_p", type=float, default=0.0)
    ap.add_argument("--golden_tile", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--use_system_macros", type=int, default=1)

    # Gen-10 H100-verified pure-static wins (DualSurface + RowEq-AdamH + SMEM Z-Loss + CtxHomoConj + Pre-SwiGLU x0 + FBallHead)
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--z_loss", type=float, default=2e-4)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--use_mlp_x0", type=int, default=1)
    ap.add_argument("--mlp_x0_init", type=float, default=0.1)
    ap.add_argument("--fball_head_final", type=float, default=0.85)

    # Zero-stall `/data/train/extra/*` streaming + §1.2 Dynamic Discovery + Smooth Cosine WSD Curriculum (`extra -> core`)
    ap.add_argument("--extra_dir", type=str, default="")  # empty -> `<train_dir>/extra`
    ap.add_argument("--extra_subsets", type=str, default="auto")
    ap.add_argument("--extra_excl_nonsub10", type=int, default=1)
    ap.add_argument("--extra_res_mode", type=str, default="res1_only")  # res1_only | curated | all
    ap.add_argument("--extra_res0_keep", type=float, default=0.16)
    ap.add_argument("--extra_max_docs_cap", type=int, default=6)
    ap.add_argument("--extra_frac_start", type=float, default=0.68)
    ap.add_argument("--extra_frac_end", type=float, default=0.0)
    ap.add_argument("--extra_anneal_start", type=float, default=0.56)
    ap.add_argument("--extra_anneal_end", type=float, default=0.78)

    # Sharded FP32 Validation-Gated Partial Frobenius Sphere-SWA + EDM2 Power-EMA + Post-SWA Zero-FLOP lm_head Temp Folding
    ap.add_argument("--swa_start", type=float, default=0.85)
    ap.add_argument("--swa_snaps", type=int, default=36)
    ap.add_argument("--swa_alphas", type=str, default="0.0,0.5,0.75,0.9,1.0")
    ap.add_argument("--pema_enabled", type=int, default=1)
    ap.add_argument("--pema_gammas", type=str, default="1.94,3.50,6.94")
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_snaps", type=int, default=44)
    ap.add_argument("--cal_head_temp", type=int, default=1)
    ap.add_argument("--cal_min_gain", type=float, default=2e-4)

    # Schedule, tokenizer, curation, and loss weighting flags
    ap.add_argument("--warmup_steps", type=int, default=40)
    ap.add_argument("--lr_sched", type=str, default="wsd")  # linear WSD per 10:00 UTC controlled ablation
    ap.add_argument("--air_c", type=float, default=8.0)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--wd_emb", type=float, default=0.02)
    ap.add_argument("--adamc", type=int, default=0)  # keep const wd_emb=0.02 by default (tail slug anti-memorization)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--fix_res0_norm", type=int, default=1)
    ap.add_argument("--meta_timeout_s", type=float, default=260.0)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2000)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.42)
    ap.add_argument("--w_think", type=float, default=0.42)
    ap.add_argument("--w_user", type=float, default=0.42)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.28)
    ap.add_argument("--anneal_start", type=float, default=0.62)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    return ap.parse_args()


def _run_ddp(args, rank: int, world: int, device: torch.device):
    t0_all = time.perf_counter()
    use_ddp = dist.is_initialized() and world > 1
    T = int(args.seq_len)
    B = int(args.batch)
    bl = max(1, B // world)
    N_loc = bl * T
    w_sched = [int(x) for x in args.window_schedule.split(",") if x.strip()]

    # Step 0: Synthetic 1-step peak `(T, bl)` OOM/kernel smoke BEFORE CPU setup (KNOWN_FAILURES #7)
    if device.type == "cuda":
        s_V = int(args.target_vocab)
        smoke_cfg = {
            "vocab": s_V, "hidden": int(args.hidden), "layers": int(args.layers),
            "heads": int(args.heads), "kv_heads": int(args.kv_heads), "gate_groups": int(args.gate_groups),
            "head_dim": int(args.head_dim), "rope_dim": int(args.rope_dim), "rope_theta": float(args.rope_theta),
            "mlp_dim": int(args.mlp_dim), "eps": 1e-6, "seq_len": T, "eos_id": 0, "bos_id": 1, "eot_id": -1,
            "window_pattern": args.window_pattern, "short_window": int(args.short_window), "window_schedule": w_sched,
            "unet_skips": bool(args.unet_skips), "global_shift_nope": bool(args.global_shift_nope),
            "diag_beta_low": float(args.diag_beta_low), "diag_beta_high": float(args.diag_beta_high),
            "use_ctw_isocopy": bool(args.use_ctw_isocopy), "use_holo": bool(args.use_holo),
            "use_lexmix_v": bool(args.use_lexmix_v), "use_ssmax": bool(args.use_ssmax),
            "use_ptr_sink": bool(args.use_ptr_sink), "use_recency": bool(args.use_recency),
            "use_lexsym_init": bool(args.use_lexsym_init), "s_iso_init": float(args.s_iso_init),
            "ctw0_diag_init": float(args.ctw0_diag_init), "ctw0_bias_init": float(args.ctw0_bias_init),
            "holo_gammas": [float(x) for x in args.holo_gammas.split(",") if x.strip()],
            "atom_init": float(args.atom_init), "dropval_p": float(args.dropval_p),
            "use_mlp_x0": bool(args.use_mlp_x0), "mlp_x0_init": float(args.mlp_x0_init),
            "logit_softcap": float(args.logit_softcap), "logit_temp": 1.0,
        }
        sm = M.MHGAU(smoke_cfg).to(device)
        s_surf = None
        if bool(args.use_dual_surface):
            s_surf = torch.arange(s_V, device=device, dtype=torch.long).unsqueeze(1).expand(-1, 3).contiguous()
            sm.surface_rows = s_surf
            sm.head_surface_rows = s_surf
        sopt = OZ.ShardedSplitMuonH(
            sm, rank=rank, world=world, zclip_z=float(args.zclip_z), head_row_eq=float(args.head_row_eq),
        )
        sws = CK.DenseBF16CEWorkspace(
            min(int(args.ce_chunk), N_loc), s_V, int(args.hidden), device,
            world=world, surf_rows=s_surf,
        )
        rc, rs = M.rope_tables(T, int(args.rope_dim), float(args.rope_theta), device)
        s_ids = torch.randint(2, s_V, (N_loc,), device=device)
        s_tgt = torch.randint(2, s_V, (N_loc,), device=device)
        s_cu = torch.arange(0, N_loc + 1, T, dtype=torch.int32, device=device)
        s_dk = torch.ones(N_loc, dtype=torch.bool, device=device); s_dk[::T] = False
        s_pos = torch.arange(T, device=device).repeat(bl)
        s_w = torch.ones(N_loc, dtype=torch.float32, device=device)
        s_hw = []
        sopt.zero_grads()
        sh = sm.hidden(s_ids, rc.index_select(0, s_pos), rs.index_select(0, s_pos), s_dk, s_cu, T,
                       bf16_layer_views=sopt.bf16_layer_views, w_ve_all_leaf=sopt.w_ve_all_leaf)
        sloss = CK.FusedDenseBF16CE.apply(
            sh, sopt.head_act, s_tgt, s_w, s_w, s_w.sum(), None, 1.0, sws, sopt.g_head_sh, s_hw,
            torch.zeros(2, device=device), None, 0.0, True, float(args.z_loss), None,
        )
        sloss.backward()
        sopt.step(0.0, 0.0, sws.gW_fp32_pad, s_hw)
        torch.cuda.synchronize(device)
        del sm, s_surf, sopt, sws, rc, rs, s_ids, s_tgt, s_cu, s_dk, s_pos, s_w, sh, sloss
        gc.collect()
        torch.cuda.empty_cache()
        if rank == 0:
            print(f"[ddp] peak (T={T}, bl={bl}) 1-step synthetic smoke PASSED in {time.perf_counter()-t0_all:.1f}s", flush=True)

    # Step 1: Load source tokens; if `--sub10_mode 1`, extract exact `sub10` in ~2s BEFORE BPE fit/retok
    train_dir = os.path.join(args.data, "train") if os.path.isdir(os.path.join(args.data, "train")) else args.data
    src_toks, src_offs = DU.load_source_tokens(train_dir)
    tok_json_path = M.resolve_tokenizer_path(
        os.path.join(args.data, "tokenizer", "tokenizer.json"),
        os.path.join(args.data, "tokenizer.json"),
        args.data,
    )
    src_dec = DU.SourceDecoder(tok_json_path)

    sub10_repo_keys = None
    sub10_idx = None
    nonsub10_repo_keys = set()
    orig_n_docs = len(src_offs)
    extra_root_resolved = str(args.extra_dir).strip()
    if not extra_root_resolved:
        cand_ex = os.path.join(train_dir, "extra")
        extra_root_resolved = cand_ex if os.path.isdir(cand_ex) else ""
    meta_timeout_eff = min(35.0, float(args.meta_timeout_s)) if bool(args.sub10_mode) else float(args.meta_timeout_s)
    meta_scanner = DU.AsyncMetadataScanner(train_dir, orig_n_docs, timeout_s=meta_timeout_eff) if rank == 0 else None
    if bool(args.sub10_mode):
        t_sub = time.perf_counter()
        if rank == 0:
            try:
                all_rks, sub10_idx = DU.extract_all_repo_keys_parallel(train_dir, src_offs, tok_json_path)
                if len(sub10_idx) < 16:
                    # Tiny synthetic smoke fallback (when repo slugs are scarce)
                    sub10_idx = np.arange(len(src_offs), dtype=np.int64)
                sub_rks = [all_rks[int(i)] for i in sub10_idx]
                sub_canon = {ES.canon_repo_key(r) for r in sub_rks if r and ES.canon_repo_key(r)}
                all_canon = {ES.canon_repo_key(r) for r in all_rks if r and ES.canon_repo_key(r)}
                nonsub_set = all_canon - sub_canon
                n_sub_repos = len({r for r in sub_rks if r})
                sub_src_toks = int(np.sum(src_offs[sub10_idx, 1] - src_offs[sub10_idx, 0]))
                print(
                    f"[sub10] exact tokens.bin extract: {len(sub10_idx)}/{len(src_offs)} docs, "
                    f"{n_sub_repos} repos, nonsub10_excl={len(nonsub_set)}, {sub_src_toks:,} Marin toks in {time.perf_counter()-t_sub:.2f}s",
                    flush=True,
                )
                payload = ("ok", sub10_idx, sub_rks, nonsub_set)
            except BaseException as exc:
                traceback.print_exc()
                payload = ("err", repr(exc), None, set())
        else:
            payload = None
        if use_ddp:
            box = [payload]
            dist.broadcast_object_list(box, src=0)
            payload = box[0]
        if payload[0] != "ok":
            raise RuntimeError(f"rank-0 sub10 extract failed: {payload[1]}")
        sub10_idx, sub10_repo_keys, nonsub10_repo_keys = payload[1], payload[2], payload[3]
        src_offs = src_offs[sub10_idx]

    tok_status = "ok"
    resolved_extra_spec = ""
    train_sys_prefix = ""
    if rank == 0:
        try:
            extra_disc_info = "none"
            if str(args.extra_subsets).strip():
                resolved_extra_spec, train_sys_prefix, extra_disc_info = ES.resolve_extra_subsets_spec(
                    extra_root_resolved, str(args.extra_subsets), src_toks, src_offs, src_dec
                )
            ctok = DU.fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=int(args.target_vocab),
                fit_docs=min(int(args.tok_fit_docs), len(src_offs)),
                seed=int(args.seed),
                slice_toks=int(args.tok_fit_slice_toks),
                max_mb=float(args.tok_fit_max_mb),
                tc_frac=float(args.tok_fit_tc_frac),
                use_system_macros=bool(args.use_system_macros),
                extra_root=extra_root_resolved if resolved_extra_spec else None,
                extra_subsets=resolved_extra_spec,
            )
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            print(
                f"[tok] fitted CopyTikTok vocab={ctok.vocab_size} specials={len(ctok.special_tokens)} "
                f"sys_macros={len(ctok.system_bodies)} lens={[len(k) for k in ctok.system_bodies]} "
                f"extra={extra_disc_info} -> {resolved_extra_spec!r}",
                flush=True,
            )
        except BaseException as exc:
            traceback.print_exc()
            tok_status = repr(exc)
    if use_ddp:
        tbox = [(tok_status, resolved_extra_spec, train_sys_prefix)]
        dist.broadcast_object_list(tbox, src=0)
        tok_status, resolved_extra_spec, train_sys_prefix = tbox[0]
    if tok_status != "ok":
        raise RuntimeError(f"rank-0 tokenizer fit failed: {tok_status}")
    ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))

    toks, offs, doc_indices, retok_dir, retok_info = DU.retokenize_corpus_parallel(
        src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
    )
    eos_id, bos_id = int(ctok.eos_id), int(ctok.bos_id)
    eot_id = int(ctok.token_to_id("<|eot_id|>") or -1)
    V = int(ctok.vocab_size)
    tagger_local = DU.ToolArgsTokenTagger(ctok)
    phi_arr = tagger_local.phi_arr
    cats_mmap, pretag_s = DU.pretag_corpus_parallel(
        toks, offs, tagger_local, eos_id, retok_dir, rank, world, use_ddp
    )

    if bool(args.sub10_mode):
        N_cur = len(offs)
        if len(doc_indices) < len(sub10_repo_keys):
            cur_rks = [sub10_repo_keys[int(i)] for i in doc_indices]
        else:
            cur_rks = list(sub10_repo_keys[:N_cur])
        r_sub_bcast = None
        if rank == 0:
            r_sub = np.full(N_cur, -1, dtype=np.int8)
            ms, merr = 0.0, None
            try:
                if meta_scanner is not None:
                    meta_raw, ms, merr = meta_scanner.join()
                    if meta_raw is not None:
                        r_full = meta_raw[0][sub10_idx]
                        r_sub = r_full[doc_indices] if len(doc_indices) < len(r_full) else r_full[:N_cur]
            except BaseException as exc:
                traceback.print_exc()
                merr = repr(exc)
            r_sub_bcast = np.asarray(r_sub, dtype=np.int8)
            n_res1 = int(np.sum(r_sub_bcast == 1))
            n_res0 = int(np.sum(r_sub_bcast == 0))
            print(
                f"[sub10] setup ready: {N_cur} docs (res1={n_res1} res0={n_res0} meta={ms:.1f}s err={merr}), "
                f"{int(offs[-1, 1]) if N_cur else 0:,} ctok toks, "
                f"retok={retok_info['retok_s']:.1f}s pretag={pretag_s:.1f}s total_setup={time.perf_counter()-t0_all:.1f}s",
                flush=True,
            )
        if use_ddp:
            rbox = [r_sub_bcast]
            dist.broadcast_object_list(rbox, src=0)
            r_sub_bcast = rbox[0]
        meta_obj = (r_sub_bcast, cur_rks, [""] * N_cur)
    else:
        if rank == 0:
            try:
                meta_raw, ms, merr = meta_scanner.join()
                print(f"[ddp] metadata scan: {ms:.1f}s ok={meta_raw is not None} err={merr}; pretag={pretag_s:.1f}s", flush=True)
                if meta_raw is not None and len(doc_indices) < len(src_offs):
                    r_all, rp_all, in_all = meta_raw
                    meta_obj = (
                        r_all[doc_indices],
                        [rp_all[int(i)] for i in doc_indices],
                        [in_all[int(i)] for i in doc_indices],
                    )
                else:
                    meta_obj = meta_raw
            except BaseException as exc:
                traceback.print_exc()
                print(f"[ddp] metadata scan exception fallback -> None: {exc!r}", flush=True)
                meta_obj = None
        else:
            meta_obj = None
        if use_ddp:
            box = [meta_obj]
            dist.broadcast_object_list(box, src=0)
            meta_obj = box[0]

    try:
        prompt_hashes, sess_hashes, shard_ids, n_uniq_prompts, eff_shards = DU.compute_prompt_hashes_and_shards(
            toks, offs, tagger_local, n_shards=int(args.stratify_shards), seed=int(args.seed)
        )
        k_hold = int(args.k_holdout) if int(args.k_holdout) > 0 else (24 if bool(args.sub10_mode) else 64)
        holdout_docs = DU.pick_unseen_holdout_docs(offs, meta_obj, prompt_hashes, k_holdout=k_hold, seed=int(args.seed), seq_len=T)
        holdout_set = set(holdout_docs)
        swa_sel_docs, unseen_eval_docs = DU.split_holdout_ptr_cal(
            holdout_docs, meta_obj, k_cal=max(1, len(holdout_docs) // 2), seed=int(args.seed)
        )

        eff_one_win = bool(args.one_win_per_sess) and not bool(args.golden_tile)
        p_inc, repo_ids, sel_stats = DU.compute_selection_plan(
            offs, meta_obj, prompt_hashes, holdout_set,
            T=T, one_win_per_sess=eff_one_win,
            tier_a_frac=float(args.tier_a_frac), repo_alpha=float(args.repo_alpha),
            res0_rel=float(args.res0_rel), dup_rel=float(args.dup_rel),
            fix_res0_norm=bool(args.fix_res0_norm),
        )
        resampler = DU.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=int(args.seed))
        repo_slug_equiv = GB.RepoSlugEquiv(ctok, toks, eos_id=eos_id) if float(args.slug_p) > 0.0 else None
        if rank == 0:
            print(
                f"[ddp] holdout={len(holdout_docs)} (sel={len(swa_sel_docs)} unseen_eval={len(unseen_eval_docs)}) "
                f"sel_stats={sel_stats}",
                flush=True,
            )
            if repo_slug_equiv is not None:
                print(f"[ddp] {repo_slug_equiv.summary()}", flush=True)

        layer_windows = []
        for l_i in range(int(args.layers)):
            if w_sched:
                w_raw = int(w_sched[l_i % len(w_sched)])
                layer_windows.append(-1 if (w_raw < 0 or l_i == int(args.layers) - 1) else w_raw)
            else:
                pat = args.window_pattern.upper()
                is_long = (pat[l_i % len(pat)] == "L") or (l_i == int(args.layers) - 1)
                layer_windows.append(-1 if is_long else int(args.short_window))

        epoch_cache = {}
        def _pack_fn(cur_T: int, ep: int):
            return DU.pack_epoch_sharded_bins(
                offs, cur_T, shard_ids, eff_shards, resampler, sess_hashes,
                one_win_per_sess=eff_one_win, ctx_warmup=int(args.ctx_warmup), epoch=ep, layer_windows=layer_windows,
                golden_tile=bool(args.golden_tile),
            )

        loader = DU.StageLoader(
            toks, cats_mmap, T=T, B=B, rank=rank, world=world,
            data_seed=int(args.seed), bos_id=bos_id, eos_id=eos_id,
            work_match_block=int(args.work_match_block),
            epoch_cache=epoch_cache, pack_fn=_pack_fn,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            repo_slug_equiv=repo_slug_equiv, slug_p=float(args.slug_p), slug_start_ep=int(args.slug_start_ep),
        )

        extra_loader = None
        if resolved_extra_spec:
            extra_root = extra_root_resolved
            if extra_root and os.path.isdir(extra_root):
                excl_repo_keys = set()
                res1_train_repo_keys = set()
                if meta_obj is not None:
                    res_arr_m, repos_m = meta_obj[0], meta_obj[1]
                    for s_i in holdout_set:
                        rk = ES.canon_repo_key(repos_m[s_i])
                        if rk:
                            excl_repo_keys.add(rk)
                    for s_i in range(len(repos_m)):
                        if s_i not in holdout_set and int(res_arr_m[s_i]) == 1:
                            rk = ES.canon_repo_key(repos_m[s_i])
                            if rk:
                                res1_train_repo_keys.add(rk)
                if bool(args.sub10_mode) and bool(args.extra_excl_nonsub10) and nonsub10_repo_keys:
                    excl_repo_keys |= set(nonsub10_repo_keys)
                extra_loader = ES.ExtraStreamLoader(
                    extra_root=extra_root,
                    subset_spec=resolved_extra_spec,
                    ctok=ctok,
                    T=T,
                    B=B,
                    rank=rank,
                    world=world,
                    data_seed=int(args.seed) + 777,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    res_mode=str(args.extra_res_mode),
                    res0_keep_prob=float(args.extra_res0_keep),
                    orphan_damp=bool(args.orphan_damp),
                    orphan_prefix=int(args.orphan_prefix),
                    exclude_repos=excl_repo_keys,
                    res1_train_repos=res1_train_repo_keys,
                    max_docs_per_repo=int(args.extra_max_docs_cap),
                    target_eof_toks=(24_000_000 if bool(args.sub10_mode) else 52_000_000),
                    train_sys_prefix=train_sys_prefix,
                    autostart=True,
                )
                if rank == 0:
                    print(
                        f"[ddp] {extra_loader.summary()} root={extra_root} "
                        f"sched=[{args.extra_frac_start:.2f}->{args.extra_frac_end:.2f} "
                        f"over t={args.extra_anneal_start:.2f}..{args.extra_anneal_end:.2f}] "
                        f"exclude_repos={len(excl_repo_keys)} res1_train_repos={len(res1_train_repo_keys)}",
                        flush=True,
                    )
            elif rank == 0:
                print(f"[ddp] WARNING: extra_root={extra_root!r} not found; running core-only", flush=True)

        torch.manual_seed(int(args.seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(args.seed))

        model_cfg = {
            "vocab": V, "hidden": int(args.hidden), "layers": int(args.layers),
            "heads": int(args.heads), "kv_heads": int(args.kv_heads), "gate_groups": int(args.gate_groups),
            "head_dim": int(args.head_dim), "rope_dim": int(args.rope_dim), "rope_theta": float(args.rope_theta),
            "mlp_dim": int(args.mlp_dim), "eps": 1e-6, "seq_len": T, "eos_id": eos_id, "bos_id": bos_id, "eot_id": eot_id,
            "window_pattern": args.window_pattern, "short_window": int(args.short_window), "window_schedule": w_sched,
            "unet_skips": bool(args.unet_skips), "global_shift_nope": bool(args.global_shift_nope),
            "diag_beta_low": float(args.diag_beta_low), "diag_beta_high": float(args.diag_beta_high),
            "use_ctw_isocopy": bool(args.use_ctw_isocopy), "use_holo": bool(args.use_holo),
            "use_lexmix_v": bool(args.use_lexmix_v), "use_ssmax": bool(args.use_ssmax),
            "use_ptr_sink": bool(args.use_ptr_sink), "use_recency": bool(args.use_recency),
            "use_lexsym_init": bool(args.use_lexsym_init), "s_iso_init": float(args.s_iso_init),
            "ctw0_diag_init": float(args.ctw0_diag_init), "ctw0_bias_init": float(args.ctw0_bias_init),
            "holo_gammas": [float(x) for x in args.holo_gammas.split(",") if x.strip()],
            "atom_init": float(args.atom_init), "dropval_p": 0.0,
            "use_mlp_x0": bool(args.use_mlp_x0), "mlp_x0_init": float(args.mlp_x0_init),
            "logit_softcap": float(args.logit_softcap), "logit_temp": 1.0,
        }
        model = M.MHGAU(model_cfg).to(device)
        surf_rows = None
        if bool(args.use_dual_surface):
            sp_ids = (
                tuple(getattr(ctok, "special_tokens", {}).values())
                + tuple(getattr(ctok, "system_bodies", {}).values())
                + (bos_id, eos_id)
            )
            surf_rows = LEX.surface_rows(
                ctok.pb, tagger_local.canon_lut, specials=sp_ids
            ).to(device=device, dtype=torch.long)
            model.surface_rows = surf_rows
            model.head_surface_rows = surf_rows
            LEX.zero_non_owner_(model.embed.weight, surf_rows)
            LEX.zero_non_owner_(model.lm_head.weight, surf_rows)
        opt = OZ.ShardedSplitMuonH(
            model, rank=rank, world=world,
            momentum=0.95, beta1=0.9, beta2=0.98, muon_beta2=0.95,
            horizon_b2=bool(args.horizon_b2), max_grad_norm=1.0, mom_warm_steps=200,
            wd_emb=float(args.wd_emb), adamc=bool(args.adamc), zclip_z=float(args.zclip_z),
            zclip_alpha=float(args.zclip_alpha), zclip_warmup=int(args.zclip_warmup),
            head_row_eq=float(args.head_row_eq),
        )
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()
            opt.warmup_compiled_helpers()

        ce_ws = CK.DenseBF16CEWorkspace(
            min(int(args.ce_chunk), N_loc), V, int(args.hidden), device,
            world=world, surf_rows=surf_rows,
        )
        rope_cos, rope_sin = M.rope_tables(T, int(args.rope_dim), float(args.rope_theta), device)
        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, args.w_reply, args.w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0], dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w], dtype=torch.float32, device=device)
        if bool(args.ctx_only_conj):
            # CtxHomoConj (sr-26/exp04): exclude <tool_args> (cat 6,7,9) to avoid JSON quote leak
            conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True, False], dtype=torch.bool, device=device)
        else:
            conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool, device=device)
        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
        has_conj = (int(np.sum(phi_arr >= 0)) > 0) and (float(args.beta_conj_max) > 0.0)

        base_scale = (512.0 / float(args.hidden)) ** 0.5 * float(args.lr_mult)
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)
        logit_softcap = float(args.logit_softcap)
        z_loss_coeff = float(args.z_loss)
        model.emb_drop = float(args.emb_drop)
        model.drop_p = float(args.drop_p)
        head_drop = float(args.head_drop)

        pma = GB.SphericalPMAManager(int(args.pma_max_snaps), float(args.pma_mom_damp)) if args.use_pma else None
        last_swa_t = -1.0
        swa_start_t = float(args.swa_start)
        swa_interval = (1.0 - swa_start_t) / float(max(1, int(args.swa_snaps)))
        swa_alphas = [float(x) for x in str(args.swa_alphas).split(",") if x.strip()]
        if 0.0 not in swa_alphas:
            swa_alphas = [0.0] + swa_alphas
        pema_gammas = (
            [float(x) for x in str(args.pema_gammas).split(",") if x.strip()]
            if bool(args.pema_enabled)
            else []
        )
        last_pema_t = -1.0
        pema_start_t = float(args.pema_start)
        pema_interval = (1.0 - pema_start_t) / float(max(1, int(args.pema_snaps)))
        applied_llrd = False
        applied_sp_eps = set()
        recorded_pma_marks = set()
        llrd_muls = None
        if args.topdown_llrd:
            L = int(args.layers)
            top_start = (2 * L) // 3
            llrd_muls = [
                1.0 if l < top_start else 1.0 - (1.0 - float(args.llrd_min_mul)) * float(l - top_start + 1) / float(max(1, L - top_start))
                for l in range(L)
            ]

        t_loop0 = time.perf_counter()
        setup_s = t_loop0 - t0_all
        train_budget_s = max(30.0, float(args.target_total_train_s) - setup_s - float(args.post_eval_reserve_s))
        if use_ddp:
            tb_t = torch.tensor([train_budget_s], dtype=torch.float64, device=device)
            dist.broadcast(tb_t, src=0)
            train_budget_s = float(tb_t.item())
        max_steps = int(args.max_steps) if int(args.max_steps) > 0 else 10_000_000
        step = 0
        core_steps = 0
        extra_steps = 0
        extra_stopped = False
        args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)
        head_works = []
        ep_steps_est = max(1, loader.n_ep_steps)
        prev_ep_int = 0

        # Prepare DDP-sharded eval docs upfront on all ranks (100% 8-GPU parallel eval for mem_curve + post-eval)
        tok_byte_len = np.zeros(V, dtype=np.uint16)
        for tid in range(V):
            if tid == eos_id or tid == bos_id:
                tok_byte_len[tid] = 0
            else:
                try:
                    tok_byte_len[tid] = min(65535, len(ctok.decode([tid]).encode("utf-8", "ignore")))
                except Exception:
                    tok_byte_len[tid] = 1

        is_tiny_cpu = (int(args.max_steps) > 0 and int(args.max_steps) <= 8 and device.type != "cuda")
        max_ev = 4 if is_tiny_cpu else 32
        max_win_per_rank = 2 if is_tiny_cpu else max(4, (64 + world - 1) // world)
        max_doc_len = 1024 if is_tiny_cpu else 0

        def _mk_eval_docs(idx_list, max_n):
            out_d = []
            for s_i in idx_list[:max_n]:
                a, b = int(offs[s_i, 0]), int(offs[s_i, 1])
                if max_doc_len > 0 and (b - a) > max_doc_len:
                    c_full = np.asarray(cats_mmap[a:b], dtype=np.uint8)
                    arg_pos = np.flatnonzero((c_full == 6) | (c_full == 7))
                    if len(arg_pos) > 0:
                        lo = max(0, int(arg_pos[0]) - 256)
                        a = a + lo
                    b = min(b, a + max_doc_len)
                if b - a < 16:
                    continue
                arr = np.asarray(toks[a:b], dtype=np.int32)
                cats = np.asarray(cats_mmap[a:b], dtype=np.uint8)
                r_name = meta_obj[1][s_i] if (meta_obj is not None and meta_obj[1][s_i]) else f"doc_{s_i}"
                out_d.append({"ids": arr, "cats": cats, "bytes": tok_byte_len[arr], "repo": r_name})
            return out_d

        sel_docs = _mk_eval_docs(swa_sel_docs, max_ev)
        unseen_docs = _mk_eval_docs(unseen_eval_docs, max_ev)
        seen_cands = [i for i in range(len(offs)) if i not in holdout_set]
        stride_s = max(1, len(seen_cands) // max(1, min(16, max_ev)))
        seen_docs = _mk_eval_docs(seen_cands[::stride_s], min(16, max_ev))
        mem_curve_eps = set(int(x) for x in args.mem_curve_eps.split(",") if x.strip())
        mem_curve_log = []
        done_mem_eps = set()

        if rank == 0:
            n_params = sum(p.numel() for p in model.parameters())
            print(
                f"[ddp] start loop: params={n_params/1e6:.1f}M train_budget_s={train_budget_s:.1f}s "
                f"ep_steps_est={ep_steps_est} swa=[{swa_start_t:.2f}..1.00, {args.swa_snaps} snaps, alphas={swa_alphas}] "
                f"dualsurf={int(bool(args.use_dual_surface))} roweq={args.head_row_eq} z_loss={z_loss_coeff} "
                f"ctx_conj={int(bool(args.ctx_only_conj))} hdrop={head_drop} drop={args.drop_p}",
                flush=True,
            )

        try:
            while step < max_steps:
                elapsed = time.perf_counter() - t_loop0
                if use_ddp:
                    el_t = torch.tensor([elapsed], dtype=torch.float64, device=device)
                    dist.broadcast(el_t, src=0)
                    elapsed = float(el_t.item())
                if elapsed >= train_budget_s:
                    break
                t_wall = min(1.0, elapsed / max(1.0, train_budget_s))
                t_frac = max(t_wall, float(step) / float(max_steps)) if int(args.max_steps) > 0 else t_wall
                ep_float = float(core_steps) / float(ep_steps_est)
                ep_int = int(ep_float)

                if repo_slug_equiv is not None:
                    loader.slug_active_flag[0] = (t_frac < float(args.slug_stop_t))

                if ep_int > prev_ep_int:
                    prev_ep_int = ep_int
                    if pma is not None and ep_int >= 2 and t_frac < float(args.pma_stop_t):
                        pma.record_snapshot(model, opt)
                        pma.merge_into_live(model, opt)
                    if args.topdown_llrd and (not applied_llrd) and ep_int >= 1:
                        opt.set_layer_lr_scales(llrd_muls, float(args.llrd_head_mul), float(args.llrd_embed_mul))
                        applied_llrd = True
                    if float(args.head_sp_alpha) > 0.0 and ep_int in (2, 3, 4) and ep_int not in applied_sp_eps and t_frac < 0.78:
                        opt.apply_head_shrink_perturb(alpha=float(args.head_sp_alpha), seed=int(args.seed) + 5000 + ep_int)
                        applied_sp_eps.add(ep_int)
                    if ep_int in mem_curve_eps and ep_int not in done_mem_eps and unseen_docs:
                        done_mem_eps.add(ep_int)
                        saved_dv = model.dropval_p
                        model.dropval_p = 0.0
                        opt.sync_fp32_to_model()
                        u_mc = GB.decomposed_eval_docs_ddp(
                            model, unseen_docs, device, rank=rank, world=world, max_seq=T,
                            chunk_toks=4096, logit_softcap=logit_softcap, max_windows_per_rank=max_win_per_rank,
                        )
                        s_mc = GB.decomposed_eval_docs_ddp(
                            model, seen_docs, device, rank=rank, world=world, max_seq=T,
                            chunk_toks=4096, logit_softcap=logit_softcap, max_windows_per_rank=max_win_per_rank,
                        ) if seen_docs else None
                        model.dropval_p = saved_dv
                        if rank == 0:
                            gap_mc = (u_mc["args_bpb"] - s_mc["args_bpb"]) if s_mc else float("nan")
                            rec = {
                                "ep": ep_int, "step": step, "tokens_B": round(float(step * B * T) / 1e9, 4),
                                "elapsed_s": round(elapsed, 1),
                                "unseen_args_bpb": u_mc["args_bpb"], "unseen_synth_bpb": u_mc["args_synth_bpb"],
                                "unseen_copy_bpb": u_mc["args_copy_bpb"],
                                "seen_args_bpb": s_mc["args_bpb"] if s_mc else float("nan"), "gap": gap_mc,
                            }
                            mem_curve_log.append(rec)
                            print(
                                f"[mem_curve] ep={ep_int} step={step} tok={rec['tokens_B']:.3f}B el={elapsed:.1f}s "
                                f"unseen={u_mc['args_bpb']:.5f} (syn={u_mc['args_synth_bpb']:.5f} cpy={u_mc['args_copy_bpb']:.5f}) "
                                f"seen={rec['seen_args_bpb']:.5f} gap={gap_mc:+.5f}",
                                flush=True,
                            )

                if pma is not None and ep_float >= 1.50 and t_frac < float(args.pma_stop_t):
                    ep_rem = ep_float - ep_int
                    for q in (0.50, 0.75):
                        if ep_rem >= q and (ep_int, q) not in recorded_pma_marks:
                            recorded_pma_marks.add((ep_int, q))
                            pma.record_snapshot(model, opt)

                lr_cur, af_cur, mom_cd_cur = DU.clock_wsd_schedule(
                    step, t_frac, peak_lr, warmup_steps=int(args.warmup_steps),
                    wsd_decay=float(args.wsd_decay), min_lr_frac=float(args.min_lr_frac),
                    anneal_start=float(args.anneal_start), anneal_min=float(args.anneal_min),
                    mom_cooldown=bool(args.mom_cooldown),
                    lr_sched=str(args.lr_sched), air_c=float(args.air_c),
                )
                lr_frac_cur = lr_cur / max(1e-12, peak_lr)
                adam_lr_cur = peak_adam_lr * lr_frac_cur

                fbh_final = float(args.fball_head_final)
                if fbh_final < 0.9999:
                    d_w = max(1e-6, float(args.wsd_decay))
                    t0_w = max(0.0, 1.0 - d_w)
                    f_min_w = float(args.min_lr_frac)
                    a_tot_w = t0_w + 0.5 * d_w * (1.0 + f_min_w)
                    tf_c = max(0.0, min(1.0, float(t_frac)))
                    if tf_c <= t0_w:
                        a_cur_w = tf_c
                    else:
                        u_d = (tf_c - t0_w) / d_w
                        lr_rel_w = 1.0 - (1.0 - f_min_w) * u_d
                        a_cur_w = t0_w + (tf_c - t0_w) * 0.5 * (1.0 + lr_rel_w)
                    u_lr_int = max(0.0, min(1.0, a_cur_w / max(1e-9, a_tot_w)))
                    fbh_scale_cur = 1.0 - (1.0 - fbh_final) * u_lr_int
                else:
                    fbh_scale_cur = 1.0

                if float(args.dropval_p) > 0.0:
                    a0, a1 = float(args.dropval_anneal_start), float(args.dropval_anneal_end)
                    model.dropval_p = (
                        float(args.dropval_p) if t_frac <= a0
                        else (0.0 if t_frac >= a1 else float(args.dropval_p) * (1.0 - (t_frac - a0) / max(1e-6, a1 - a0)))
                    )
                else:
                    model.dropval_p = 0.0

                p_extra_cur = 0.0
                use_extra_step = False
                if extra_loader is not None and not extra_stopped:
                    p_extra_cur = ES.extra_frac_at(
                        t_frac,
                        float(args.extra_frac_start),
                        float(args.extra_frac_end),
                        float(args.extra_anneal_start),
                        float(args.extra_anneal_end),
                    )
                    if p_extra_cur <= 0.0 and t_frac >= float(args.extra_anneal_end) and float(args.extra_frac_end) <= 0.0:
                        extra_loader.stop()
                        extra_stopped = True
                    else:
                        use_extra_step = ES.deterministic_step_use_extra(step, int(args.seed) + 909, p_extra_cur)

                if use_extra_step:
                    ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = extra_loader.next(device)
                    extra_steps += 1
                else:
                    ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = loader.next(device)
                    core_steps += 1
                if t_frac <= args.anneal_start:
                    af_dead, af_src = 1.0, 1.0
                else:
                    ap = min(1.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start))
                    af_dead = 1.0 - (1.0 - float(args.anneal_min)) * ap
                    af_src = 1.0 - 0.50 * ap
                cal_start = float(args.wsd_decay)
                p_cal = min(1.0, max(0.0, (t_frac - cal_start) / max(1e-6, 1.0 - cal_start)))
                w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
                w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
                conj_end = max(cal_start + 1e-4, float(args.conj_end))
                p_conj = min(1.0, max(0.0, (t_frac - cal_start) / max(1e-6, conj_end - cal_start)))
                beta_conj_cur = float(args.beta_conj_max) * (1.0 - p_conj) if (has_conj and t_frac < conj_end) else 0.0

                c_idx = cat_tgt.long()
                vf = valid.to(torch.float32)
                w_tot = (
                    af_dead * w_dead_lut.index_select(0, c_idx)
                    + af_cur * w_ctx_lut.index_select(0, c_idx)
                    + af_src * w_src_lut.index_select(0, c_idx)
                    + w6_cur * w_synth_lut.index_select(0, c_idx)
                    + w7_cur * w_copy_lut.index_select(0, c_idx)
                ) * vf
                w_sum = w_tot.sum()
                w_work = dist.all_reduce(w_sum, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf
                conj_tgt = None
                if beta_conj_cur > 0.0:
                    c_phi = phi_lut_gpu.index_select(0, tgt)
                    c_elig = valid & conj_cat_lut.index_select(0, c_idx) & (c_phi >= 0)
                    conj_tgt = torch.where(c_elig, c_phi, torch.full_like(c_phi, -1))

                cos = rope_cos.index_select(0, pos_ids)
                sin = rope_sin.index_select(0, pos_ids)
                log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

                model.train()
                opt.zero_grads()
                head_works.clear()
                if use_direct_leaf:
                    h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local,
                                     bf16_layer_views=opt.bf16_layer_views, w_ve_all_leaf=opt.w_ve_all_leaf)
                else:
                    h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
                if head_drop > 0.0:
                    h = torch.nn.functional.dropout(h, p=head_drop, training=True)
                loss = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask, w_sum, w_work, 1.0,
                    ce_ws, opt.g_head_sh, head_works, args_stats_out, conj_tgt, beta_conj_cur, True, z_loss_coeff, None,
                )
                loss.backward()
                if not use_direct_leaf:
                    for l_idx, blk in enumerate(model.layers):
                        w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
                        w_uvqk_leaf.grad = torch.cat([blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0)
                        wo_leaf.grad = blk.w_o.weight.grad
                        if blk.mlp_dim > 0 and w_gu_leaf is not None:
                            w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                            w_down_leaf.grad = blk.w_down.weight.grad
                    if opt.w_ve_all_leaf is not None:
                        opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                    for p in opt.muon_params:
                        p.grad = None
                opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=1.0, lr_frac=lr_frac_cur, fball_head_scale=fbh_scale_cur,
                )
                step += 1

                if t_frac >= swa_start_t and (last_swa_t < 0.0 or (t_frac - last_swa_t) >= swa_interval):
                    last_swa_t = t_frac
                    opt.swa_update()
                if pema_gammas and t_frac >= pema_start_t and (last_pema_t < 0.0 or (t_frac - last_pema_t) >= pema_interval):
                    last_pema_t = t_frac
                    t_pema = min(
                        1.0,
                        max(1e-4, (t_frac - pema_start_t + pema_interval) / max(1e-4, 1.0 - pema_start_t + pema_interval)),
                    )
                    for g_pema in pema_gammas:
                        opt.pema_update(f"g{g_pema:.2f}", t_pema, g_pema)

                if rank == 0 and (step % max(1, int(args.log_every)) == 0 or step == 1):
                    ex_str = f" ex={extra_steps}/{step}({p_extra_cur:.2f})" if extra_loader is not None else ""
                    print(
                        f"[ddp] step={step:5d} ep={ep_float:5.2f} t={t_frac:4.2f} el={elapsed:6.1f}s "
                        f"loss={float(loss.detach().item()):.4f} lr={lr_cur:.5f} dv={model.dropval_p:.3f}{ex_str}",
                        flush=True,
                    )
        finally:
            loader.stop()
            if extra_loader is not None and not extra_stopped:
                extra_loader.stop()

        model.dropval_p = 0.0
        if pema_gammas and opt._pema:
            for g_pema in pema_gammas:
                tag_p = f"g{g_pema:.2f}"
                if tag_p in opt._pema:
                    opt.pema_update(tag_p, 1.0, g_pema)
        opt.sync_fp32_to_model()
        live_adam_bak = [p.detach().clone() for p in opt.adam_params]

        chosen_tag = "final"
        best_alpha = 0.0
        holdout_report = {
            "sub10_mode": bool(args.sub10_mode),
            "steps": int(step),
            "core_steps": int(core_steps),
            "extra_steps": int(extra_steps),
            "epochs_est": round(float(core_steps) / float(ep_steps_est), 3),
            "tokens_B": round(float(step * B * T) / 1e9, 4),
            "extra_subsets": str(args.extra_subsets),
            "extra_docs_scanned": int(extra_loader.docs_scanned) if extra_loader is not None else 0,
            "extra_docs_kept": int(extra_loader.docs_kept) if extra_loader is not None else 0,
            "extra_docs_deficit_kept": int(extra_loader.docs_deficit_kept) if extra_loader is not None else 0,
            "extra_excluded_holdout": int(extra_loader.docs_excluded_holdout) if extra_loader is not None else 0,
            "extra_empty_args_demoted": int(extra_loader.empty_args_demoted) if extra_loader is not None else 0,
            "n_sys_macros": len(ctok.system_bodies),
            "ctx_warmup": int(args.ctx_warmup),
            "lr_sched": str(args.lr_sched),
            "adamc": bool(args.adamc),
            "use_dual_surface": bool(args.use_dual_surface),
            "head_row_eq": float(args.head_row_eq),
            "z_loss": float(z_loss_coeff),
            "swa_n": int(opt.swa_count),
            "pema_gammas": list(pema_gammas),
            "swa_grid": {},
            "mem_curve": mem_curve_log,
        }

        if sel_docs:
            # Unified strictly OOS-gated selection across: final, tail Sphere-SWA, and EDM2 Power-EMA (chord + sphere)
            cand_specs = [("final", 0.0, False, "final")]
            if opt.swa_count >= 2:
                for a_try in swa_alphas:
                    if a_try > 0.0:
                        cand_specs.append(("swa", float(a_try), True, f"swa_{a_try:.2f}"))
            for g_pema in pema_gammas:
                tag_p = f"g{g_pema:.2f}"
                if tag_p in opt._pema and opt._pema[tag_p]["n"] >= 2:
                    cand_specs.append(("pema", tag_p, False, f"pema_{tag_p}_chord"))
                    cand_specs.append(("pema", tag_p, True, f"pema_{tag_p}_sph"))

            best_idx = 0
            best_sel_bpb = float("inf")
            base_sel_bpb = float("nan")
            for ci, (kind, val, sph, cname) in enumerate(cand_specs):
                if kind == "final":
                    opt.restore_live_model(live_adam_bak)
                elif kind == "swa":
                    opt.sync_swa_to_model(alpha=val, live_adam_backup=live_adam_bak)
                else:
                    opt.sync_pema_to_model(val, sphere=sph, live_adam_backup=live_adam_bak)
                sel_r = GB.decomposed_eval_docs_ddp(
                    model, sel_docs, device, rank=rank, world=world, max_seq=T,
                    chunk_toks=4096, logit_softcap=logit_softcap, max_windows_per_rank=max_win_per_rank,
                )
                a_bpb = float(sel_r["args_bpb"])
                holdout_report["swa_grid"][cname] = a_bpb
                if ci == 0:
                    base_sel_bpb = a_bpb
                if rank == 0:
                    d_str = f" (d={a_bpb - base_sel_bpb:+.5f})" if (ci > 0 and math.isfinite(base_sel_bpb)) else ""
                    print(
                        f"[eval cand={cname} swa_n={opt.swa_count}] sel={a_bpb:.5f}{d_str}",
                        flush=True,
                    )
                if math.isfinite(a_bpb) and a_bpb < best_sel_bpb:
                    best_sel_bpb = a_bpb
                    best_idx = ci

            if use_ddp:
                bi_t = torch.tensor([best_idx], dtype=torch.int64, device=device)
                dist.broadcast(bi_t, src=0)
                best_idx = int(bi_t.item())

            w_kind, w_val, w_sph, w_name = cand_specs[best_idx]
            if w_kind == "final":
                opt.restore_live_model(live_adam_bak)
                chosen_tag = "final"
                best_alpha = 0.0
            elif w_kind == "swa":
                opt.sync_swa_to_model(alpha=w_val, live_adam_backup=live_adam_bak)
                chosen_tag = f"swa(a={w_val:.2f},n={opt.swa_count})"
                best_alpha = float(w_val)
            else:
                opt.sync_pema_to_model(w_val, sphere=w_sph, live_adam_backup=live_adam_bak)
                chosen_tag = w_name
                best_alpha = -1.0
        elif opt.swa_count >= 2:
            opt.restore_live_model(live_adam_bak)

        opt.swa_free()
        del live_adam_bak

        # Compile away DualSurface bit-exactly into dense [V, D] embed & lm_head weights (0.000s eval cost)
        with torch.no_grad():
            if getattr(model, "surface_rows", None) is not None and model.surface_rows.numel() > 0:
                LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
                model.surface_rows = None
            if getattr(model, "head_surface_rows", None) is not None and model.head_surface_rows.numel() > 0:
                LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
                model.head_surface_rows = None
        holdout_report["chosen_avg"] = chosen_tag
        holdout_report["best_swa_alpha"] = float(best_alpha)

        if sel_docs:
            u_win = GB.decomposed_eval_docs_ddp(
                model, unseen_docs, device, rank=rank, world=world, max_seq=T,
                chunk_toks=4096, logit_softcap=logit_softcap, max_windows_per_rank=max_win_per_rank,
            ) if unseen_docs else None
            s_win = GB.decomposed_eval_docs_ddp(
                model, seen_docs, device, rank=rank, world=world, max_seq=T,
                chunk_toks=4096, logit_softcap=logit_softcap, max_windows_per_rank=max_win_per_rank,
            ) if seen_docs else None
            holdout_report["post_swa"] = {
                "best_alpha": float(best_alpha),
                "unseen_args_bpb": u_win["args_bpb"] if u_win else float("nan"),
                "unseen_synth_bpb": u_win["args_synth_bpb"] if u_win else float("nan"),
                "unseen_copy_bpb": u_win["args_copy_bpb"] if u_win else float("nan"),
                "seen_args_bpb": s_win["args_bpb"] if s_win else float("nan"),
                "gap": (u_win["args_bpb"] - s_win["args_bpb"]) if (u_win and s_win) else float("nan"),
            }
            if rank == 0:
                print(
                    f"[eval {chosen_tag} folded] unseen={holdout_report['post_swa']['unseen_args_bpb']:.5f} "
                    f"(syn={holdout_report['post_swa']['unseen_synth_bpb']:.5f} "
                    f"cpy={holdout_report['post_swa']['unseen_copy_bpb']:.5f}) "
                    f"seen={holdout_report['post_swa']['seen_args_bpb']:.5f} "
                    f"gap={holdout_report['post_swa']['gap']:+.5f}",
                    flush=True,
                )

            # Post-SWA Zero-FLOP lm_head Temperature Folding (Guo et al., ICML 2017) on already-folded weights
            if bool(args.cal_head_temp):
                t_cal = time.perf_counter()
                cal_info = GB.fit_head_temp_docs(
                    model, sel_docs, device, max_seq=T, chunk_toks=2048,
                    logit_softcap=logit_softcap, min_gain=float(args.cal_min_gain),
                    max_windows=48, rank=rank, world=world,
                )
                holdout_report["temp_cal"] = cal_info
                cal_apply = bool(cal_info["apply"])
                tau = float(cal_info["tau_star"])
                if use_ddp:
                    ct_t = torch.tensor([1.0 if cal_apply else 0.0, tau], dtype=torch.float64, device=device)
                    dist.broadcast(ct_t, src=0)
                    cal_apply = bool(ct_t[0].item() > 0.5)
                    tau = float(ct_t[1].item())
                if cal_apply:
                    if logit_softcap <= 0.0:
                        with torch.no_grad():
                            model.lm_head.weight.data.copy_(
                                model.lm_head.weight.data.float().mul(1.0 / tau).to(model.lm_head.weight.dtype)
                            )
                        model_cfg["logit_temp"] = 1.0
                    else:
                        model_cfg["logit_temp"] = tau
                        model.c["logit_temp"] = tau
                    u_cal = GB.decomposed_eval_docs_ddp(
                        model, unseen_docs, device, rank=rank, world=world, max_seq=T, chunk_toks=4096,
                        logit_softcap=logit_softcap, logit_temp=model_cfg["logit_temp"], max_windows_per_rank=max_win_per_rank,
                    ) if unseen_docs else None
                    s_cal = GB.decomposed_eval_docs_ddp(
                        model, seen_docs, device, rank=rank, world=world, max_seq=T, chunk_toks=4096,
                        logit_softcap=logit_softcap, logit_temp=model_cfg["logit_temp"], max_windows_per_rank=max_win_per_rank,
                    ) if seen_docs else None
                    holdout_report["post_cal"] = {
                        "tau_star": tau,
                        "unseen_args_bpb": u_cal["args_bpb"] if u_cal else float("nan"),
                        "unseen_synth_bpb": u_cal["args_synth_bpb"] if u_cal else float("nan"),
                        "unseen_copy_bpb": u_cal["args_copy_bpb"] if u_cal else float("nan"),
                        "seen_args_bpb": s_cal["args_bpb"] if s_cal else float("nan"),
                        "gap": (u_cal["args_bpb"] - s_cal["args_bpb"]) if (u_cal and s_cal) else float("nan"),
                    }
                    chosen_tag = f"{chosen_tag}+cal(tau={tau:.3f})"
                    if rank == 0:
                        print(
                            f"[eval post_cal] tau*={tau:.3f} sel_gain={cal_info['gain_bpb']:+.5f} ({time.perf_counter()-t_cal:.1f}s) "
                            f"unseen={holdout_report['post_cal']['unseen_args_bpb']:.5f} "
                            f"(syn={holdout_report['post_cal']['unseen_synth_bpb']:.5f} cpy={holdout_report['post_cal']['unseen_copy_bpb']:.5f}) "
                            f"seen={holdout_report['post_cal']['seen_args_bpb']:.5f} gap={holdout_report['post_cal']['gap']:+.5f}",
                            flush=True,
                        )
                elif rank == 0:
                    print(
                        f"[eval post_cal] skipped tau*={cal_info['tau_star']:.3f} sel_gain={cal_info['gain_bpb']:+.5f} ({time.perf_counter()-t_cal:.1f}s)",
                        flush=True,
                    )

        chosen_sd = _state_dict_compact(model)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if use_ddp:
            dist.barrier()
            dist.destroy_process_group()

        if rank == 0:
            holdout_report["chosen"] = chosen_tag
            os.makedirs(args.out, exist_ok=True)
            torch.save(chosen_sd, os.path.join(args.out, "model.pt"))
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model": model_cfg,
                        "dyn_eval": {"enabled": False, "lr_head": 0.0},
                    },
                    f,
                    indent=2,
                )
            with open(os.path.join(args.out, "ddp_holdout_report.json"), "w", encoding="utf-8") as f:
                json.dump(holdout_report, f, indent=2)
            print(
                f"[ddp] saved pure-static ({chosen_tag}) checkpoint -> {args.out} "
                f"(steps={step}, ep={holdout_report['epochs_est']:.2f}, tok={holdout_report['tokens_B']:.3f}B, "
                f"total {time.perf_counter()-t0_all:.1f}s)",
                flush=True,
            )
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if rank == 0 and retok_dir:
            DU._cleanup_retok_dir(retok_dir, rank)


def main():
    args = parse()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    if world > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        kw = {"timeout": datetime.timedelta(seconds=600)}
        if backend == "nccl":
            kw["device_id"] = device
        dist.init_process_group(backend, **kw)

    _run_ddp(args, rank, world, device)


if __name__ == "__main__":
    main()
