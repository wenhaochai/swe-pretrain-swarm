"""Preregistered 4-seed (`[0, 1]` discovery -> `[2, 3]` out-of-sample confirmation) repo-disjoint `/data/train`
factorial ablation for `sr-05/exp09` (`#f4f9805`) on top of `sr-26/exp04@b29b98d9` (`DualSurface` + `RowEq-AdamH=0.15`).

Strictly `/data/train` ONLY (`0` `/data/dev` reads).
Uses a 6-layer (`3` encoder + `3` U-Net decoder) scale-isomorphic proxy (`window_schedule=(64, 192, -1, 64, 192, -1)`):
  - `c00_sr26_ctrl` (`holo_mode=0`): masks `use_holo=False` on `L0` (Trunk Entry) and `L3` (U-Net Decoder Entry receiving `skip_2`) = `33.3%` OFF, exact 1:2 match to `12L` (`L0,1` + `L6,7` = `4/12 = 33.3%` OFF).
  - `c10_holo_all`  (`holo_mode=1`): unlocks `Holo-PPM*` + `1-Hop KeyShift` + `AtomBridge` on all layers (`100%` ON).
  - `c30_holo_dec`  (`holo_mode=3`): keeps Trunk Entry (`L0`) pure unshifted token-aligned, unlocks U-Net Decoder Entry (`L3`).
  - `c01_ssmax_glob`(`ssmax_mode=1`): zero-init `Scalable-Softmax` (`Nakanishi 2025`) on global layers (`window < 0`).
  - `c02_ssmax_all` (`ssmax_mode=2`): zero-init `Scalable-Softmax` on all sliding + global layers.
  - Joint arms `c11`, `c12`, `c32`.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import time
import warnings

_n_thr = os.environ.get("OMP_NUM_THREADS", "2")
os.environ["OMP_NUM_THREADS"] = _n_thr
os.environ["MKL_NUM_THREADS"] = _n_thr
os.environ["OPENBLAS_NUM_THREADS"] = _n_thr
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
warnings.filterwarnings("ignore", message=".*Sparse CSR.*")

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(int(_n_thr))
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

sys.path.insert(0, "/workspace/exp09")
import lexical as LEX
import model as M
import optim_zero1 as OZ
import train as TR

LN2 = math.log(2.0)

EXP09_ARMS = [
    ("c00_sr26_ctrl",       {"holo_mode": 0, "ssmax_mode": 0}),
    ("c10_holo_all",        {"holo_mode": 1, "ssmax_mode": 0}),
    ("c30_holo_dec",        {"holo_mode": 3, "ssmax_mode": 0}),
    ("c01_ssmax_glob",      {"holo_mode": 0, "ssmax_mode": 1}),
    ("c02_ssmax_all",       {"holo_mode": 0, "ssmax_mode": 2}),
    ("c11_holo_all_ssglob", {"holo_mode": 1, "ssmax_mode": 1}),
    ("c12_holo_all_ssall",  {"holo_mode": 1, "ssmax_mode": 2}),
    ("c32_holo_dec_ssall",  {"holo_mode": 3, "ssmax_mode": 2}),
]
ARM_MAP = dict(EXP09_ARMS)


def prepare_fast_cache(cache_path: str):
    t0 = time.perf_counter()
    tok_src_path = M.resolve_tokenizer_path(
        os.path.join("/data", "tokenizer", "tokenizer.json"),
        os.path.join("/data", "tokenizer.json"),
        "/data",
    )
    src_toks, src_offs = TR.load_source_tokens("/data/train")
    src_dec = TR.SourceDecoder(tok_src_path)

    n_total = len(src_offs)
    cand_indices = np.linspace(0, n_total - 1, 960, dtype=np.int64)
    docs = []
    eot_src = src_dec.eot_id
    for di in cand_indices:
        slo, shi = int(src_offs[di, 0]), int(src_offs[di, 1])
        L = shi - slo
        if L < 512:
            continue
        head_txt, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 6144))
        rh = TR._extract_repo_hash_str(head_txt)
        if eot_src is not None:
            eots_h = np.flatnonzero(src_toks[slo : min(shi, slo + 8192)] == eot_src)
            sys_skip = (int(eots_h[0]) + 1) if len(eots_h) > 0 else 0
        else:
            sys_skip = 0
        a = slo + min(sys_skip, max(0, L - 512))
        b = min(shi, a + 3072)
        s_txt, _, _ = src_dec.decode_body(src_toks, a, b)
        tc_pos = s_txt.find("<tool_call>")
        if tc_pos < 0 and shi > b:
            a2 = min(shi - 512, b - 256)
            s_txt, _, _ = src_dec.decode_body(src_toks, a2, min(shi, a2 + 3072))
            tc_pos = s_txt.find("<tool_call>")
        if tc_pos < 0:
            continue
        sh_anchor = s_txt.rfind("<|start_header_id|>", 0, max(1, tc_pos - 1200))
        if sh_anchor < 0:
            sh_anchor = s_txt.find("<|start_header_id|>")
        if sh_anchor > 0:
            s_txt = s_txt[sh_anchor:]
        if "<tool_call>" not in s_txt[:5000]:
            continue
        repo_key = (
            rh
            if rh != 0
            else int.from_bytes(hashlib.blake2b(head_txt[:1024].encode("utf-8", "ignore"), digest_size=8).digest(), "little")
        )
        docs.append((int(di), repo_key, True, s_txt))

    by_repo = collections.defaultdict(list)
    for rec in docs:
        by_repo[rec[1]].append(rec)

    rng_split = np.random.default_rng(20261202)
    repo_keys = sorted(by_repo.keys())
    rng_split.shuffle(repo_keys)

    val_repo_cands = set(repo_keys[:130])
    excl_src = {rec[0] for rk in val_repo_cands for rec in by_repo[rk]}
    ctok = TR.fit_copy_tokenizer(
        src_toks, src_offs, src_dec,
        target_vocab=2048, fit_docs=224, seed=0, exclude_src_set=excl_src, max_mb=4.0,
    )
    tagger = TR.ToolArgsTokenTagger(ctok)
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    surf_rows = LEX.surface_rows(
        ctok.pb,
        tagger.canon_lut,
        specials=(*ctok.special_tokens.values(), ctok.bos_id, ctok.eos_id),
    ).numpy()

    val_sessions = []
    used_val_repos = set()
    for rk in repo_keys[:130]:
        rec = by_repo[rk][0]
        _, _, hb, s_txt = rec
        ids = np.asarray(([ctok.bos_id] if hb else []) + ctok.encode(s_txt), dtype=np.int64)
        if len(ids) < 128:
            continue
        ids = ids[:512]
        cats = tagger.tag_session_slice(ids, 0, len(ids))
        tgt_cats = cats[1:]
        tgt_bytes = pb_lens[ids[1:]]
        args_bytes = int(tgt_bytes[(tgt_cats == 6) | (tgt_cats == 7)].sum())
        if args_bytes >= 48:
            val_sessions.append({
                "src_idx": rec[0],
                "repo_key": int(rk),
                "ids": ids,
                "cats": cats,
                "args_bytes": args_bytes,
                "c6_bytes": int(tgt_bytes[tgt_cats == 6].sum()),
                "c7_bytes": int(tgt_bytes[tgt_cats == 7].sum()),
            })
            used_val_repos.add(rk)
            if len(val_sessions) >= 48:
                break

    train_sessions = []
    train_repos = set()
    for rk in repo_keys:
        if rk in used_val_repos or rk in val_repo_cands:
            continue
        for rec in by_repo[rk][:2]:
            _, _, hb, s_txt = rec
            ids = np.asarray(([ctok.bos_id] if hb else []) + ctok.encode(s_txt) + [ctok.eos_id], dtype=np.int64)
            if len(ids) < 96:
                continue
            cats = np.zeros(len(ids), dtype=np.uint8)
            cats[:-1] = tagger.tag_session_slice(ids[:-1], 0, len(ids) - 1)
            train_sessions.append((ids, cats))
            train_repos.add(rk)
            if len(train_sessions) >= 360:
                break
        if len(train_sessions) >= 360:
            break

    assert len(used_val_repos & train_repos) == 0, "Repo leakage detected!"
    eot_tok = ctok.token_to_id("<|eot_id|>")
    tok_meta = {
        "vocab_size": int(ctok.vocab_size),
        "bos_id": int(ctok.bos_id),
        "eos_id": int(ctok.eos_id),
        "eot_id": -1 if eot_tok is None else int(eot_tok),
    }
    pack = {
        "tok_meta": tok_meta,
        "pb_lens": pb_lens,
        "surf_rows": surf_rows,
        "train_sessions": train_sessions,
        "val_sessions": val_sessions,
    }
    with open(cache_path, "wb") as f:
        pickle.dump(pack, f)
    print(
        f"[cache] saved {cache_path} in {time.perf_counter() - t0:.2f}s: V={tok_meta['vocab_size']} "
        f"train_sessions={len(train_sessions)} ({len(train_repos)} repos) "
        f"val_sessions={len(val_sessions)} ({len(used_val_repos)} strictly unseen repos, "
        f"args_bytes={sum(v['args_bytes'] for v in val_sessions):,})",
        flush=True,
    )


def build_packed_bins(train_sessions, T: int, seed: int):
    rng = np.random.default_rng((seed, 7717))
    order = rng.permutation(len(train_sessions))
    flat_ids = np.concatenate([train_sessions[i][0] for i in order])
    flat_cats = np.concatenate([train_sessions[i][1] for i in order])
    n_bins = len(flat_ids) // T
    ids_bins = flat_ids[: n_bins * T].reshape(n_bins, T).copy()
    cats_bins = flat_cats[: n_bins * T].reshape(n_bins, T).copy()
    elig_bins = np.ones_like(cats_bins, dtype=bool)
    return ids_bins, cats_bins, elig_bins


@torch.no_grad()
def eval_unseen_repos(model, pb_lens: np.ndarray, val_sessions, cos_tab, sin_tab, T_win: int = 512):
    model.eval()
    eos_id = int(model.c["eos_id"])
    eot_id = int(model.c.get("eot_id", -1))
    W_eval = (
        LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        if (model.head_surface_rows is not None and model.head_surface_rows.numel() > 0)
        else model.lm_head.weight
    )
    W_t = W_eval.float().t().contiguous()

    args_nll = c6_nll = c7_nll = asst_nll = 0.0
    args_b = c6_b = c7_b = asst_b = 0

    for j0 in range(0, len(val_sessions), 24):
        chunk = val_sessions[j0 : j0 + 24]
        pad_tok = 0 if eos_id != 0 else 1
        arr = np.full((len(chunk), T_win), pad_tok, dtype=np.int64)
        for bi, vs in enumerate(chunk):
            ids = vs["ids"][:T_win]
            arr[bi, : len(ids)] = ids
        ids_t = torch.from_numpy(arr)
        cu, mx, pos_t, dk_t = M.doc_boundaries_and_pos(ids_t, eos_id)
        ids_1d = ids_t.reshape(-1)
        lp_t = torch.log1p(pos_t.to(torch.float32) * (1.0 / 16.0))
        sk_loc = (~dk_t) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_t)
        h = model.hidden(ids_1d, cos_tab[pos_t], sin_tab[pos_t], dk_t, cu, mx, log_pos=lp_t, sink_local=sk_loc)
        logits = (h.float() @ W_t).view(len(chunk), T_win, -1)
        for bi, vs in enumerate(chunk):
            ids = vs["ids"][:T_win]
            L = len(ids)
            tcats = vs["cats"][1:L]
            tb = pb_lens[ids[1:L]]
            tgt = torch.from_numpy(ids[1:L])
            nll = F.cross_entropy(logits[bi, : L - 1], tgt, reduction="none").numpy()
            m_args = (tcats == 6) | (tcats == 7)
            m_c6 = tcats == 6
            m_c7 = tcats == 7
            m_asst = tcats >= 3
            args_nll += float(nll[m_args].sum())
            c6_nll += float(nll[m_c6].sum())
            c7_nll += float(nll[m_c7].sum())
            asst_nll += float(nll[m_asst].sum())
            args_b += int(tb[m_args].sum())
            c6_b += int(tb[m_c6].sum())
            c7_b += int(tb[m_c7].sum())
            asst_b += int(tb[m_asst].sum())

    return {
        "args_bpb": (args_nll / LN2) / max(1, args_b),
        "c6_bpb": (c6_nll / LN2) / max(1, c6_b),
        "c7_bpb": (c7_nll / LN2) / max(1, c7_b),
        "asst_bpb": (asst_nll / LN2) / max(1, asst_b),
    }


def run_one(pack: dict, arm_name: str, seed: int, out_json: str):
    if os.path.isfile(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                r = json.load(f)
            print(f"[cached] {arm_name:20s} s={seed} raw={r['raw']['args_bpb']:.5f} sph05={r['swa_sph05']['args_bpb']:.5f}", flush=True)
            return
        except Exception:
            pass

    tok_meta = pack["tok_meta"]
    pb_lens = pack["pb_lens"]
    surf_rows = torch.from_numpy(pack["surf_rows"]).long()
    train_sessions = pack["train_sessions"]
    val_sessions = pack["val_sessions"][:48]

    arm_overrides = ARM_MAP[arm_name]
    T, B, STEPS = 256, 2, 40
    ids_bins, cats_bins, elig_bins = build_packed_bins(train_sessions, T=T, seed=seed)
    n_bins = len(ids_bins)
    eos_id = tok_meta["eos_id"]
    eot_id = tok_meta["eot_id"]

    # Exact 6-layer (3 enc + 3 U-Net dec) isomorphic topology:
    # window_schedule=(64, 192, -1, 64, 192, -1) -> L0 (enc entry) & L3 (U-Net dec entry) masked OFF in c00!
    mcfg = dict(
        M.CONFIG,
        vocab=tok_meta["vocab_size"],
        bos_id=tok_meta["bos_id"],
        eos_id=eos_id,
        eot_id=eot_id,
        layers=6,
        hidden=128,
        mlp_dim=256,
        heads=4,
        kv_heads=4,
        head_dim=64,
        rope_dim=32,
        seq_len=T,
        window_schedule=(64, 192, -1, 64, 192, -1),
        use_holo=True,
        use_ssmax=bool(arm_overrides["ssmax_mode"] > 0),
        **arm_overrides,
    )
    torch.manual_seed(1000 + seed)
    model = M.MHGAU(mcfg)
    model.reset_parameters(1000 + seed)
    model.surface_rows = surf_rows.clone()
    LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    model.head_surface_rows = surf_rows.clone()
    LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

    holo_mask = [int(blk.use_holo) for blk in model.layers]
    ssmax_mask = [int(blk.use_ssmax) for blk in model.layers]

    opt = OZ.ShardedSplitMuonH(model, rank=0, world=1, horizon_b2=True, mom_warm_steps=15, head_row_eq=0.15)
    mtp = TR.ToolCallMTPAdapter(128)
    mtp.init_weights(1000 + seed)
    mtp_opt = torch.optim.AdamW(mtp.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.01)

    cos_tab, sin_tab = M.rope_tables(512, 32, 1e6, torch.device("cpu"))
    base_lut = torch.tensor([0.25, 0.05, 0.25, 0.65, 1.40, 2.20, 5.50, 3.00, 1.50, 1.20], dtype=torch.float32)
    swa_steps_grid = {28, 32, 36, 40}

    rng_b = np.random.default_rng((seed, 424242))
    perm = np.concatenate([rng_b.permutation(n_bins) for _ in range((STEPS * B // n_bins) + 2)])

    t0 = time.perf_counter()
    step1_loss = None

    for step in range(1, STEPS + 1):
        b_idx = perm[(step - 1) * B : step * B]
        ids_2d = ids_bins[b_idx]
        cats_2d = cats_bins[b_idx]
        elig_2d = elig_bins[b_idx]
        tgt_flat, cat_flat, val_flat = TR.build_dense_targets(ids_2d, cats_2d, elig_2d, eos_id)

        ids_t = torch.from_numpy(ids_2d)
        cu, mx, pos_t, dk_t = M.doc_boundaries_and_pos(ids_t, eos_id)
        ids_1d = ids_t.reshape(-1)
        lp_t = torch.log1p(pos_t.to(torch.float32) * (1.0 / 16.0))
        sk_loc = (~dk_t) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_t)
        tgt_t = torch.from_numpy(tgt_flat)
        cat_t = torch.from_numpy(cat_flat).long()
        val_t = torch.from_numpy(val_flat)

        t_frac = (step - 0.5) / float(STEPS)
        lr_cur, af_cur, mom_cd = TR.clock_wsd_schedule(
            step=step, t_frac=t_frac, peak_lr=0.022, warmup_steps=8,
            wsd_decay=0.78, min_lr_frac=0.015, anneal_start=0.70, anneal_min=0.30,
        )
        adam_lr_cur = 0.0025 * (lr_cur / 0.022)
        for pg in mtp_opt.param_groups:
            pg["lr"] = adam_lr_cur

        opt.zero_grads()
        mtp_opt.zero_grad(set_to_none=True)

        model.train()
        h = model.hidden(ids_1d, cos_tab[pos_t], sin_tab[pos_t], dk_t, cu, mx, log_pos=lp_t, sink_local=sk_loc)
        W_comp = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        logits = (h @ W_comp.t()).float()

        w_lut = torch.ones_like(base_lut) + af_cur * (base_lut - 1.0)
        w_lut[6] = base_lut[6]
        w_lut[7] = base_lut[7]
        tok_w = torch.where(val_t, w_lut[cat_t], torch.zeros_like(cat_t, dtype=torch.float32))
        ce_vec = F.cross_entropy(logits, tgt_t, reduction="none")
        main_loss = (ce_vec * tok_w).sum() / tok_w.sum().clamp(min=1.0)

        mtp_scale = 0.20 * max(0.0, (0.70 - t_frac) / 0.70) if t_frac < 0.70 else 0.0
        if mtp_scale > 1e-4:
            tc_mask = val_t[:-2] & val_t[1:-1] & ((cat_t[1:-1] == 5) | (cat_t[1:-1] == 6) | (cat_t[1:-1] == 7))
            tc_idx = torch.nonzero(tc_mask, as_tuple=False).squeeze(-1)
            if tc_idx.numel() > 0:
                if tc_idx.numel() > 128:
                    tc_idx = tc_idx[:128]
                emb_det = LEX.compose_vocab(model.embed.weight.detach(), model.surface_rows)
                W_det = W_comp.detach()
                e1 = emb_det.index_select(0, ids_1d[tc_idx + 1])
                h2 = mtp.head2(h[tc_idx], e1)
                loss_m2 = F.cross_entropy(h2 @ W_det.t(), ids_1d[tc_idx + 2])
                tc3 = tc_idx[tc_idx + 3 < ids_1d.numel()]
                if tc3.numel() > 0:
                    e1_3 = emb_det.index_select(0, ids_1d[tc3 + 1])
                    e2_3 = emb_det.index_select(0, ids_1d[tc3 + 2])
                    h3 = mtp.head3(h[tc3], e1_3, e2_3)
                    loss_m3 = F.cross_entropy(h3 @ W_det.t(), ids_1d[tc3 + 3])
                    mtp_loss = 0.625 * loss_m2 + 0.375 * loss_m3
                else:
                    mtp_loss = loss_m2
                tot_loss = main_loss + mtp_scale * mtp_loss
            else:
                tot_loss = main_loss
        else:
            tot_loss = main_loss

        if step == 1:
            step1_loss = float(main_loss.item())
            tot_loss.backward()
            none_grads = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
            assert not none_grads, f"Unused parameters with grad=None in {arm_name}: {none_grads}"
        else:
            tot_loss.backward()

        opt.g_head_sh[:opt.head_valid_rows].copy_(model.lm_head.weight.grad)
        opt.step(lr_cur, adam_lr_cur, model.lm_head.weight.grad, [], mom_cd_frac=mom_cd)
        mtp_opt.step()

        if step in swa_steps_grid:
            opt.swa_update()

    train_s = time.perf_counter() - t0
    opt.sync_fp32_to_model()
    ev_raw = eval_unseen_repos(model, pb_lens, val_sessions, cos_tab, sin_tab, T_win=512)

    live_bak = opt.sync_swa_to_model(alpha=0.5, live_adam_backup=None)
    ev_sph05 = eval_unseen_repos(model, pb_lens, val_sessions, cos_tab, sin_tab, T_win=512)
    opt.restore_live_model(live_bak)

    ss_gains_mean = [
        round(float(blk.ss_gain.detach().mean().item()), 5) if blk.ss_gain is not None else None
        for blk in model.layers
    ]
    res = {
        "arm": arm_name,
        "seed": seed,
        "holo_mask": holo_mask,
        "ssmax_mask": ssmax_mask,
        "step1_loss": round(step1_loss, 6),
        "train_s": round(train_s, 2),
        "raw": {k: round(v, 6) for k, v in ev_raw.items()},
        "swa_sph05": {k: round(v, 6) for k, v in ev_sph05.items()},
        "ss_gains_mean": ss_gains_mean,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(
        f"[done] {arm_name:20s} s={seed} mask={holo_mask} s1={step1_loss:.4f} "
        f"raw={ev_raw['args_bpb']:.5f} sph05={ev_sph05['args_bpb']:.5f} ({train_s:.1f}s)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard_idx", type=int, default=-1)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--cache", type=str, default="/tmp/exp09_ablation_cache.pkl")
    ap.add_argument("--seeds", type=str, default="0,1,2,3")
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument("--max_par", type=int, default=2)
    args = ap.parse_args()

    os.makedirs("/tmp/exp09_abl", exist_ok=True)
    if not os.path.isfile(args.cache):
        prepare_fast_cache(args.cache)

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arm_list = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else [a for a, _ in EXP09_ARMS]
    jobs = [(arm_name, s) for s in seeds for arm_name in arm_list]

    if args.shard_idx >= 0:
        with open(args.cache, "rb") as f:
            pack = pickle.load(f)
        for j_i, (arm_name, s) in enumerate(jobs):
            if j_i % args.num_shards == args.shard_idx:
                out_p = f"/tmp/exp09_abl/{arm_name}_s{s}.json"
                run_one(pack, arm_name, s, out_p)
        return

    t_all = time.perf_counter()
    if args.max_par <= 1 or len(jobs) == 1:
        with open(args.cache, "rb") as f:
            pack = pickle.load(f)
        for arm_name, s in jobs:
            run_one(pack, arm_name, s, f"/tmp/exp09_abl/{arm_name}_s{s}.json")
    else:
        n_sh = min(args.max_par, len(jobs))
        procs = []
        for sh in range(n_sh):
            env = dict(
                os.environ,
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                PYTHONUNBUFFERED="1",
                LOCAL_RANK=str(sh),
            )
            cmd = [
                sys.executable, "-I", os.path.abspath(__file__),
                "--shard_idx", str(sh), "--num_shards", str(n_sh),
                "--cache", args.cache, "--seeds", args.seeds,
            ]
            if args.arms:
                cmd.extend(["--arms", args.arms])
            procs.append((sh, subprocess.Popen(cmd, env=env)))
        for sh, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Shard {sh} failed rc={rc}")

    rows_by_arm = collections.defaultdict(dict)
    for arm_name in arm_list:
        for s in seeds:
            p_f = f"/tmp/exp09_abl/{arm_name}_s{s}.json"
            if os.path.isfile(p_f):
                with open(p_f, "r", encoding="utf-8") as f:
                    rows_by_arm[arm_name][s] = json.load(f)

    print(f"\n=== EXP09 REPO-DISJOINT ABLATION SUMMARY (wall={time.perf_counter() - t_all:.1f}s) ===")
    header = (
        f"{'Arm':20s} | {'Disc(0,1) sph05':>15s} | {'OOS(2,3) sph05':>15s} | "
        f"{'Mean raw':>10s} | {'Mean sph05':>12s} | {'d(sph05) vs c00':>15s} | {'Wins':>6s} | {'Mean c6':>9s} | {'Mean c7':>9s} | {'Time':>6s}"
    )
    print(header)
    print("-" * len(header))

    ctrl = rows_by_arm["c00_sr26_ctrl"]
    ctrl_sph05 = float(np.mean([ctrl[s]["swa_sph05"]["args_bpb"] for s in seeds]))

    summary_out = {}
    for arm_name in arm_list:
        rmap = rows_by_arm[arm_name]
        disc_s = [s for s in (0, 1) if s in rmap]
        oos_s = [s for s in (2, 3) if s in rmap]
        m_disc = float(np.mean([rmap[s]["swa_sph05"]["args_bpb"] for s in disc_s])) if disc_s else float("nan")
        m_oos = float(np.mean([rmap[s]["swa_sph05"]["args_bpb"] for s in oos_s])) if oos_s else float("nan")
        m_raw = float(np.mean([rmap[s]["raw"]["args_bpb"] for s in seeds]))
        m_sph05 = float(np.mean([rmap[s]["swa_sph05"]["args_bpb"] for s in seeds]))
        m_c6 = float(np.mean([rmap[s]["swa_sph05"]["c6_bpb"] for s in seeds]))
        m_c7 = float(np.mean([rmap[s]["swa_sph05"]["c7_bpb"] for s in seeds]))
        m_t = float(np.mean([rmap[s]["train_s"] for s in seeds]))
        wins = sum(1 for s in seeds if rmap[s]["swa_sph05"]["args_bpb"] < ctrl[s]["swa_sph05"]["args_bpb"])
        delta = m_sph05 - ctrl_sph05
        summary_out[arm_name] = {
            "disc_sph05": round(m_disc, 6) if not math.isnan(m_disc) else None,
            "oos_sph05": round(m_oos, 6) if not math.isnan(m_oos) else None,
            "mean_raw": round(m_raw, 6),
            "mean_sph05": round(m_sph05, 6),
            "mean_c6": round(m_c6, 6),
            "mean_c7": round(m_c7, 6),
            "delta_sph05_vs_c00": round(delta, 6),
            "wins_vs_c00": f"{wins}/{len(seeds)}",
            "mean_train_s": round(m_t, 2),
            "per_seed": rmap,
        }
        print(
            f"{arm_name:20s} | {m_disc:15.6f} | {m_oos:15.6f} | "
            f"{m_raw:10.6f} | {m_sph05:12.6f} | {delta:+15.6f} | {wins:2d}/{len(seeds):<3d} | {m_c6:9.6f} | {m_c7:9.6f} | {m_t:5.1f}s"
        )

    with open("/tmp/exp09_abl/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)


if __name__ == "__main__":
    main()
