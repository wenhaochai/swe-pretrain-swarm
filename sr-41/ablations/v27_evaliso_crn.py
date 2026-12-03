"""Phase-5 3-seed paired CRN ablation (`v27_evaliso_crn`):
Tests 3 strictly-orthogonal Group B data upgrades directly on top of our undisputed #1 `v25+v26` winner
(`14_AB_native_p36`, mean=2.92973, 3/3 wins, 100% native `{a,b1,b3,b4}`, `p_max=0.36`, `ibd=1.0`, `open_bins=8`)
across the exact same 3 seeds `[42, 1337, 2027]` and unseen `/data/train` repos (ZERO `<dev_split>`), measuring
BOTH exact `/task/nanotb/bpb.py` judge-isomorphic BPB (`[bos_id] + seg[:T-1]` on `pos > 0`) AND legacy BPB:
  - `22_base_native_p36`: exact `14_AB_native_p36` (+ `open_bins=8`) baseline
  - `23_D1_crop_bos`: Eval-Isomorphic Cropped-Window `[bos_id]` prepend (`train + extra`) matching `/task/nanotb/bpb.py:40,73`
  - `24_D2_win_copy`: Window-Scoped Copy Retagging (`retag_copy_in_window`) on cropped `lo > 0` windows
  - `25_D3_lrint_purecool`: WSD LR-integral stationary cooldown (`af_dead->0.01, af_cur->0.03, af_src->0.06, w6=w7=1.0` by `t=0.76`)
  - `26_D123_combo`: `D1 + D2 + D3` combined
"""
import concurrent.futures
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/workspace/dataref_sr41/challenger_v4")
import model as M
import train as T
import extra_stream as ES

DATA_DIR = "/tmp/dataref_crn_data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
OUT_ROOT = "/tmp/v23_dataref_runs_v2"
CACHE_DIR = os.path.join(OUT_ROOT, "cache_base_tw0")


class FastCausalLM(nn.Module):
    def __init__(self, vocab: int, d: int = 128, layers: int = 4, heads: int = 2, max_t: int = 512):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_t, d)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.RMSNorm(d),
                "qkv": nn.Linear(d, 3 * d, bias=False),
                "proj": nn.Linear(d, d, bias=False),
                "ln2": nn.RMSNorm(d),
                "w1": nn.Linear(d, 2 * d, bias=False),
                "w2": nn.Linear(d, 2 * d, bias=False),
                "w3": nn.Linear(2 * d, d, bias=False),
            })
            for _ in range(layers)
        ])
        self.ln_f = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight

    def init_weights(self, seed: int):
        g = torch.Generator().manual_seed(seed)
        nn.init.normal_(self.embed.weight, 0.0, 0.02, generator=g)
        nn.init.normal_(self.pos.weight, 0.0, 0.01, generator=g)
        for blk in self.blocks:
            for k in ("qkv", "proj", "w1", "w2", "w3"):
                nn.init.normal_(blk[k].weight, 0.0, 0.02, generator=g)

    def forward(self, ids_2d: torch.Tensor):
        B, S = ids_2d.shape
        pos_ids = torch.arange(S, device=ids_2d.device).unsqueeze(0)
        x = self.embed(ids_2d) + self.pos(pos_ids)
        for blk in self.blocks:
            h = blk["ln1"](x)
            qkv = blk["qkv"](h).view(B, S, 3, self.heads, self.hd)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + blk["proj"](a.transpose(1, 2).contiguous().view(B, S, self.d))
            h2 = blk["ln2"](x)
            x = x + blk["w3"](F.silu(blk["w1"](h2)) * blk["w2"](h2))
        return self.head(self.ln_f(x))


def retag_copy_in_window(ids_w: np.ndarray, cats_w: np.ndarray, canon_lut: np.ndarray) -> np.ndarray:
    """Vectorized window-scoped 2-gram copy retagging (`cat 6 vs cat 7`) strictly within `[0..len(ids_w))`."""
    n = len(ids_w)
    if n < 2 or not np.any(cats_w == 7):
        return cats_w
    arg_pos = np.flatnonzero((cats_w == 6) | (cats_w == 7))
    if len(arg_pos) == 0:
        return cats_w
    if arg_pos[0] == 0:
        cats_w[0] = 6
        arg_pos = arg_pos[1:]
        if len(arg_pos) == 0:
            return cats_w
    c_ids = canon_lut[ids_w]
    bg = (c_ids[:-1] << 16) | c_ids[1:]
    i_arg = arg_pos - 1
    uniq_k, inv_arg = np.unique(bg[i_arg], return_inverse=True)
    U = len(uniq_k)
    idx_c = np.searchsorted(uniq_k, bg)
    hit_c = (idx_c < U) & (uniq_k[np.minimum(idx_c, U - 1)] == bg)
    q_c = np.flatnonzero(hit_c)
    first_q = np.full(U, n + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, idx_c[q_c], q_c)
    is_copy = first_q[inv_arg] < i_arg
    cats_w[arg_pos] = np.where(is_copy, np.uint8(7), np.uint8(6))
    return cats_w


def wsd_lr_integral_frac(t: float, stable_end: float = 0.22, min_lr_frac: float = 0.015) -> float:
    """Exact normalized cumulative LR integral s(t) = int_0^t lr(u)du / int_0^1 lr(u)du for WSD schedule."""
    t = max(0.0, min(1.0, float(t)))
    s0 = float(stable_end)
    d = max(1e-6, 1.0 - s0)
    m = float(min_lr_frac)
    tot = s0 + 0.5 * (1.0 + m) * d
    if t <= s0:
        return t / tot
    u = (t - s0) / d
    part = s0 + d * (u - 0.5 * (1.0 - m) * u * u)
    return part / tot


def _apply_window_transforms(ids_2d, cats_2d, valid_2d, bos_id: int, eos_id: int, canon_lut, crop_bos: bool, win_copy: bool):
    """Applies Eval-Isomorphic Cropped-BOS and/or Window-Scoped Copy Retagging to cropped windows (those not starting with bos_id)."""
    B, T_seq = ids_2d.shape
    if not crop_bos and not win_copy:
        return ids_2d, cats_2d, valid_2d
    ids_out = ids_2d.copy()
    cats_out = cats_2d.copy()
    val_out = valid_2d.copy()
    for b in range(B):
        if int(ids_out[b, 0]) != bos_id:
            # Cropped window (`lo > 0`)!
            if crop_bos:
                ids_out[b, 1:] = ids_out[b, :-1]
                ids_out[b, 0] = bos_id
                cats_out[b, 1:] = cats_out[b, :-1]
                cats_out[b, 0] = 0
                val_out[b, 1:] = val_out[b, :-1]
                val_out[b, 0] = 0
            if win_copy:
                retag_copy_in_window(ids_out[b], cats_out[b], canon_lut)
    return ids_out, cats_out, val_out


def _eval_holdout_both(mdl, ctok, toks, cats_eval, offs, val_doc_ids, T_w: int):
    """Evaluates BOTH exact `/task/nanotb/bpb.py` judge-isomorphic BPB (prepend bos_id on pos>0) AND legacy BPB."""
    mdl.eval()
    pb_lens = ctok.pb_lens
    bos_id = int(ctok.bos_id)
    ln2 = math.log(2.0)

    def _run_mode(judge_bos: bool):
        tot_nll = tot_b = syn_nll = syn_b = cpy_nll = cpy_b = 0.0
        L_win = (T_w - 1) if judge_bos else T_w
        stride = max(1, L_win // 2)
        with torch.no_grad():
            for d in val_doc_ids:
                lo, hi = int(offs[d, 0]), int(offs[d, 1])
                n = hi - lo
                if n < 2:
                    continue
                pos = prev = nw = 0
                while pos < n and nw < 3:
                    end = min(n, pos + L_win)
                    seg_ids = np.asarray(toks[lo + pos : lo + end], dtype=np.int64)
                    seg_cats = np.asarray(cats_eval[lo + pos : lo + end], dtype=np.uint8)
                    prepend = judge_bos and not (pos == 0 and int(seg_ids[0]) == bos_id)
                    if prepend:
                        x_np = np.concatenate(([bos_id], seg_ids))
                        s_eff = max(prev, pos)
                        # logits at position (i - pos) predicts seg_ids[i - pos]
                        p_lo = s_eff - pos
                        p_hi = end - pos
                        if p_hi > p_lo:
                            logits = mdl(torch.from_numpy(x_np[:-1]).unsqueeze(0))[0]
                            tgt = torch.from_numpy(seg_ids[p_lo:p_hi])
                            nll = F.cross_entropy(logits[p_lo:p_hi], tgt, reduction="none").numpy()
                            c_tgt = seg_cats[p_lo:p_hi]
                            b_arr = pb_lens[seg_ids[p_lo:p_hi]]
                            arg_m = (c_tgt == 6) | (c_tgt == 7)
                            if arg_m.any():
                                tot_nll += float(nll[arg_m].sum())
                                tot_b += float(b_arr[arg_m].sum())
                                sm = (c_tgt == 6)
                                cm = (c_tgt == 7)
                                if sm.any():
                                    syn_nll += float(nll[sm].sum())
                                    syn_b += float(b_arr[sm].sum())
                                if cm.any():
                                    cpy_nll += float(nll[cm].sum())
                                    cpy_b += float(b_arr[cm].sum())
                    else:
                        L = len(seg_ids)
                        if L < 2:
                            break
                        logits = mdl(torch.from_numpy(seg_ids[:-1]).unsqueeze(0))[0]
                        tgt = torch.from_numpy(seg_ids[1:])
                        nll = F.cross_entropy(logits, tgt, reduction="none").numpy()
                        c_tgt = seg_cats[1:]
                        score_from = max(0, prev - pos - 1)
                        valid_m = np.zeros(L - 1, dtype=bool)
                        valid_m[score_from:] = True
                        arg_m = valid_m & ((c_tgt == 6) | (c_tgt == 7))
                        if arg_m.any():
                            b_arr = pb_lens[seg_ids[1:]]
                            tot_nll += float(nll[arg_m].sum())
                            tot_b += float(b_arr[arg_m].sum())
                            sm = valid_m & (c_tgt == 6)
                            cm = valid_m & (c_tgt == 7)
                            if sm.any():
                                syn_nll += float(nll[sm].sum())
                                syn_b += float(b_arr[sm].sum())
                            if cm.any():
                                cpy_nll += float(nll[cm].sum())
                                cpy_b += float(b_arr[cm].sum())
                    prev = end
                    pos += stride
                    nw += 1
        return (
            tot_nll / max(1.0, tot_b * ln2),
            syn_nll / max(1.0, syn_b * ln2),
            cpy_nll / max(1.0, cpy_b * ln2),
        )

    jb, js, jc = _run_mode(True)
    lb, ls, lc = _run_mode(False)
    mdl.train()
    return jb, js, jc, lb, ls, lc


def run_arm(cfg: dict, seed: int, steps: int = 260, T_seq: int = 512, B: int = 2, threads: int = 1):
    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    ctok = M.CopyTikTok.load(os.path.join(CACHE_DIR, "ctok.json"))
    offs = np.load(os.path.join(CACHE_DIR, "offs.npy"))
    toks = np.memmap(os.path.join(CACHE_DIR, "toks.u16"), dtype=np.uint16, mode="r")
    cats_mmap = np.memmap(os.path.join(CACHE_DIR, "cats_ng2.u8"), dtype=np.uint8, mode="r")
    meta_j = json.load(open(os.path.join(CACHE_DIR, "meta.json")))

    tagger = T.ToolArgsTokenTagger(ctok, ngram=2, ibd_tag=False)
    canon_lut = tagger.canon_lut

    holdout_docs = meta_j["holdout_docs"]
    holdout_set = set(holdout_docs)
    sess_hashes = np.asarray(meta_j["sess_hashes"], dtype=np.uint64)
    shard_of = np.asarray(meta_j["shard_of"], dtype=np.int64)
    eff_shards = int(meta_j["eff_shards"])
    p_inc = np.asarray(meta_j["p_inc"], dtype=np.float64)
    repo_ids = np.asarray(meta_j["repo_ids"], dtype=np.int64)
    resampler = T.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=seed + 777, force_one_per_repo=True)

    def pack_fn(T_stage, ep):
        return T.pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=True, ctx_warmup=64, epoch=ep,
            cats_mmap=cats_mmap, argdense_k=3,
        )

    epoch_cache = {(T_seq, 0): pack_fn(T_seq, 0)}

    twin_share = float(cfg.get("extra_twin_share", 0.0))
    crop_bos = bool(cfg.get("crop_bos", False))
    win_copy = bool(cfg.get("win_copy", False))
    lrint_pc = bool(cfg.get("lrint_purecool", False))

    disc = ES.auto_discover_subsets(TRAIN_DIR, allow_argkey_twins=(twin_share > 0.0), twin_share=twin_share)
    extra_stream = ES.ExtraWindowStream(
        train_dir=TRAIN_DIR, ctok=ctok, tagger=tagger,
        rank=0, world=1, seed=seed + 31337,
        subsets="auto", discovered_info=disc,
        exclude_repos_canon=meta_j["excl_repos"],
        max_queue=64, target_T=T_seq,
        require_res1=True, require_think=True,
        lang_sorted_stride=2, n_workers=1,
        allow_argkey_twins=(twin_share > 0.0),
        twin_share=twin_share,
        rewrite_aliases=False,
        antiloop=True, lang_balance=True,
        argdense_k=3,
        orphan_ramp_frac=0.125, orphan_ramp_lo=0.25,
        ibd_tag=False, use_mp=False, open_bins=8,
    )
    extra_stream.start()
    t_pf = time.perf_counter()
    while extra_stream.wins_produced < 24 and (time.perf_counter() - t_pf) < 12.0:
        time.sleep(0.05)

    loader = T.StageLoader(
        toks, cats_mmap, T_seq, B, 0, 1, seed + 1000,
        ctok.bos_id, ctok.eos_id, 64, epoch_cache, pack_fn,
        extra_stream=extra_stream,
        orphan_ramp_frac=0.125, orphan_ramp_lo=0.25,
        loader_no_skip=True,
    )

    torch.manual_seed(seed)
    mdl = FastCausalLM(ctok.vocab_size, d=128, layers=4, heads=2, max_t=T_seq)
    mdl.init_weights(seed)
    opt = torch.optim.AdamW(mdl.parameters(), lr=4e-3, betas=(0.9, 0.98), weight_decay=0.02)

    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0])
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0])
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42])
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    s_a0 = wsd_lr_integral_frac(0.35)
    s_a1 = wsd_lr_integral_frac(0.76)

    dev = torch.device("cpu")
    mdl.train()
    for step in range(1, steps + 1):
        t_frac = (step - 0.5) / float(steps)
        if t_frac < 0.12 or t_frac >= 0.76:
            pe = 0.0
        elif t_frac < 0.17:
            pe = 0.36 * (t_frac - 0.12) / 0.05
        elif t_frac <= 0.58:
            pe = 0.36
        else:
            pe = 0.36 * max(0.0, 1.0 - (t_frac - 0.58) / 0.18)
        extra_stream.set_prob(pe)

        ids, _, _, _, _, tgt, cat_tgt, valid = loader.next(dev)
        if crop_bos or win_copy:
            # Reconstruct pre-roll (ids_2d, cats_2d, elig_2d) cleanly for exact window transforms
            ids_2d = ids.view(B, T_seq).numpy()
            # Re-align unrolled cats and elig from rolled tgt/cat_tgt/valid
            # Note: StageLoader rolled by -1, so roll(+1) restores original token-aligned cats & elig on [1..T-1]
            cats_2d = np.roll(cat_tgt.view(B, T_seq).numpy(), 1, axis=1)
            cats_2d[:, 0] = 0
            elig_2d = np.roll(valid.view(B, T_seq).numpy(), 1, axis=1)
            elig_2d[:, 0] = 255 if (ids_2d[:, 0] == ctok.bos_id).all() else 64
            ids_2d, cats_2d, elig_2d = _apply_window_transforms(
                ids_2d, cats_2d, elig_2d, ctok.bos_id, ctok.eos_id, canon_lut, crop_bos, win_copy
            )
            tgt_np, cat_np, val_np = T.build_dense_targets(ids_2d, cats_2d, elig_2d, ctok.eos_id)
            ids = torch.from_numpy(ids_2d.reshape(-1))
            tgt = torch.from_numpy(tgt_np)
            cat_tgt = torch.from_numpy(cat_np)
            valid = torch.from_numpy(val_np)

        warm = min(1.0, step / 20.0)
        wsd_f = 1.0 if t_frac <= 0.22 else max(0.015, 1.0 - 0.985 * (t_frac - 0.22) / 0.78)
        lr_cur = 4e-3 * min(warm, wsd_f)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        if lrint_pc:
            s_cur = wsd_lr_integral_frac(t_frac)
            if s_cur <= s_a0:
                ap = 0.0
            else:
                ap = min(1.0, (s_cur - s_a0) / max(1e-6, s_a1 - s_a0))
            af_dead = 1.0 - 0.99 * ap  # -> 0.01 before t=0.76
            af_cur = 1.0 - 0.97 * ap   # -> 0.03 before t=0.76
            af_src = 1.0 - 0.94 * ap   # -> 0.06 before t=0.76
            w6 = (1.0 - ap) * 1.24 + ap * 1.0
            w7 = (1.0 - ap) * 0.96 + ap * 1.0
        else:
            if t_frac <= 0.60:
                af_cur = af_dead = af_src = 1.0
            else:
                ap = min(1.0, (t_frac - 0.60) / 0.40)
                af_cur = 1.0 - 0.85 * ap
                af_dead = 1.0 - 0.85 * ap
                af_src = 1.0 - 0.50 * ap
            p_cal = min(1.0, max(0.0, (t_frac - 0.65) / 0.20))
            w6 = (1.0 - p_cal) * 1.24 + p_cal * 1.0
            w7 = (1.0 - p_cal) * 0.96 + p_cal * 1.0

        w_lut = af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6 * w_synth_lut + w7 * w_copy_lut
        vf = valid.to(torch.float32) * (1.0 / 255.0)
        wt = w_lut.index_select(0, cat_tgt.long()) * vf
        logits = mdl(ids.view(B, T_seq))
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none")
        loss = (ce * wt.reshape(-1)).sum() / wt.sum().clamp_min(1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()

    extra_stream.stop()
    jb, js, jc, lb, ls, lc = _eval_holdout_both(mdl, ctok, toks, cats_mmap, offs, holdout_docs, T_seq)
    return dict(
        name=cfg["name"], seed=seed,
        jbpb=round(jb, 5), jsyn=round(js, 5), jcpy=round(jc, 5),
        lbpb=round(lb, 5), lsyn=round(ls, 5), lcpy=round(lc, 5),
        wall_s=round(time.perf_counter() - t0, 1),
    )


ARMS_V27 = [
    dict(name="22_base_native_p36", crop_bos=False, win_copy=False, lrint_purecool=False),
    dict(name="23_D1_crop_bos", crop_bos=True, win_copy=False, lrint_purecool=False),
    dict(name="24_D2_win_copy", crop_bos=False, win_copy=True, lrint_purecool=False),
    dict(name="25_D3_lrint_purecool", crop_bos=False, win_copy=False, lrint_purecool=True),
    dict(name="26_D123_combo", crop_bos=True, win_copy=True, lrint_purecool=True),
]


def main():
    seeds = [42, 1337, 2027]
    out_path = os.path.join(OUT_ROOT, "v27_results.json")
    results = []
    seen = set()
    if os.path.isfile(out_path):
        for r in json.load(open(out_path)):
            results.append(r)
            seen.add((r["name"], int(r["seed"])))

    jobs = [(a, s) for s in seeds for a in ARMS_V27 if (a["name"], int(s)) not in seen]
    print(f"Launching v27: {len(jobs)} jobs (3 workers)...", flush=True)
    t_all = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(run_arm, a, s, 260, 512, 2, 1): (a["name"], s) for (a, s) in jobs}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            print(
                f"  DONE {res['name']:24s} s={res['seed']:4d} | judge={res['jbpb']:.5f} "
                f"(syn={res['jsyn']:.5f}, cpy={res['jcpy']:.5f}) | leg={res['lbpb']:.5f} | {res['wall_s']:5.1f}s",
                flush=True,
            )

    by_arm = {}
    for r in results:
        by_arm.setdefault(r["name"], {})[int(r["seed"])] = r
    base = by_arm["22_base_native_p36"]
    print(f"\n=== v27 EVAL-ISO + WIN-COPY + LRINT-PURECOOL 3-SEED CRN SUMMARY ({time.perf_counter()-t_all:.1f}s) ===", flush=True)
    for a in ARMS_V27:
        nm = a["name"]
        if nm not in by_arm or len(by_arm[nm]) < len(seeds):
            continue
        rows = by_arm[nm]
        jds = [rows[s]["jbpb"] - base[s]["jbpb"] for s in seeds]
        lds = [rows[s]["lbpb"] - base[s]["lbpb"] for s in seeds]
        mj = float(np.mean([rows[s]["jbpb"] for s in seeds]))
        ms = float(np.mean([rows[s]["jsyn"] for s in seeds]))
        mc = float(np.mean([rows[s]["jcpy"] for s in seeds]))
        ml = float(np.mean([rows[s]["lbpb"] for s in seeds]))
        jw = sum(1 for d in jds if d < 0.0)
        jd_str = ", ".join(f"{d:+.5f}" for d in jds)
        print(
            f"  {nm:24s}: judge={mj:.5f} (d={float(np.mean(jds)):+.5f}, {jw}/3 [{jd_str}]) "
            f"| syn={ms:.5f} cpy={mc:.5f} | leg={ml:.5f} (d={float(np.mean(lds)):+.5f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
