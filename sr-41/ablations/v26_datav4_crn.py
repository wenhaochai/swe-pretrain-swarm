"""Phase-4 3-seed paired CRN ablation (`v26_datav4_crn`):
Tests our 4 brand-new Group B upgrades directly on top of the `v25` winner (`14_AB_native_p36`, mean=2.92973)
using the EXACT same cached `cache_base_tw0` corpus, 3 seeds `[42, 1337, 2027]`, 260 steps, and unseen
`/data/train` repos (ZERO `/data/dev`), PLUS post-run 4-fold repo-disjoint OOF `FoldedPieceTau-6` gain!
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


def _ensure_ibd_cats():
    ibd_path = os.path.join(CACHE_DIR, "cats_ng2_ibd.u8")
    if os.path.isfile(ibd_path):
        return ibd_path
    ctok = M.CopyTikTok.load(os.path.join(CACHE_DIR, "ctok.json"))
    toks = np.memmap(os.path.join(CACHE_DIR, "toks.u16"), dtype=np.uint16, mode="r")
    offs = np.load(os.path.join(CACHE_DIR, "offs.npy"))
    tagger = T.ToolArgsTokenTagger(ctok, ngram=2, ibd_tag=True)
    out = np.zeros(len(toks), dtype=np.uint8)
    for d in range(len(offs)):
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L <= 0:
            continue
        has_eos = int(toks[hi - 1]) == int(ctok.eos_id)
        ids_no = np.asarray(toks[lo : hi - int(has_eos)], dtype=np.int64)
        out[lo:hi] = tagger.tag_session_slice(ids_no, 0, L)
    out.tofile(ibd_path)
    n67 = int(np.count_nonzero((out == 6) | (out == 7)))
    n910 = int(np.count_nonzero((out == 9) | (out == 10)))
    print(f"[cache] built cats_ng2_ibd.u8: clean={n67}, ibd={n910} ({100.0*n910/max(1,n67+n910):.2f}%)", flush=True)
    return ibd_path


def _build_piece6_classes(ctok):
    V = int(ctok.vocab_size)
    spec_ids = (
        set(ctok.special_tokens.values())
        | set(getattr(ctok, "system_bodies", {}).values())
        | {int(ctok.bos_id), int(ctok.eos_id)}
    )
    punct = set(b"{}[]()\":,;=\n\r\t ")
    cls_list = []
    for tid in range(V):
        b = ctok.pb[tid] if tid < len(ctok.pb) else b""
        if tid in spec_ids or len(b) <= 1:
            cls_list.append(5)
        elif all(ch in (9, 10, 13, 32) for ch in b):
            cls_list.append(1)
        elif b[0] == 92:
            cls_list.append(3)
        elif all(ch in punct for ch in b):
            cls_list.append(2)
        else:
            core = b[1:] if b[0] == 32 else b
            if len(core) >= 3 and all(
                (65 <= ch <= 90) or (97 <= ch <= 122) or (48 <= ch <= 57) or ch == 95
                for ch in core
            ):
                cls_list.append(0)
            else:
                cls_list.append(4)
    return torch.tensor(cls_list, dtype=torch.long)


def _eval_holdout_and_piece6(mdl, ctok, toks, cats_eval, offs, val_doc_ids, repo_ids, T_w: int):
    """Exact `<tool_args>` BPB + 4-fold repo-disjoint OOF scalar `T*` & `FoldedPieceTau-6` evaluation."""
    mdl.eval()
    pb_lens = ctok.pb_lens
    tot_nll = tot_b = syn_nll = syn_b = cpy_nll = cpy_b = 0.0
    stride = T_w // 2
    cache_lg, cache_y, cache_c, cache_b, cache_f = [], [], [], [], []
    with torch.no_grad():
        for d in val_doc_ids:
            lo, hi = int(offs[d, 0]), int(offs[d, 1])
            n = hi - lo
            if n < 2:
                continue
            f_id = int(repo_ids[d]) % 4
            pos = prev = nw = 0
            while pos < n and nw < 3:
                end = min(n, pos + T_w)
                ids_np = np.asarray(toks[lo + pos : lo + end], dtype=np.int64)
                cats_np = np.asarray(cats_eval[lo + pos : lo + end], dtype=np.uint8)
                L = len(ids_np)
                if L < 2:
                    break
                inp = torch.from_numpy(ids_np[:-1]).unsqueeze(0)
                tgt = torch.from_numpy(ids_np[1:])
                logits = mdl(inp)[0]
                nll = F.cross_entropy(logits, tgt, reduction="none").numpy()
                c_tgt = cats_np[1:]
                score_from = max(0, prev - pos - 1)
                valid_m = np.zeros(L - 1, dtype=bool)
                valid_m[score_from:] = True
                arg_m = valid_m & ((c_tgt == 6) | (c_tgt == 7))
                if arg_m.any():
                    b_arr = pb_lens[ids_np[1:]]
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
                    idx_a = np.flatnonzero(arg_m)
                    cache_lg.append(logits[idx_a])
                    cache_y.append(tgt[idx_a])
                    cache_c.append(torch.from_numpy(c_tgt[idx_a].copy()))
                    cache_b.append(torch.from_numpy(b_arr[idx_a].copy()))
                    cache_f.append(torch.full((len(idx_a),), f_id, dtype=torch.uint8))
                prev = end
                pos += stride
                nw += 1

    ln2 = math.log(2.0)
    bpb = tot_nll / max(1.0, tot_b * ln2)
    syn = syn_nll / max(1.0, syn_b * ln2)
    cpy = cpy_nll / max(1.0, cpy_b * ln2)

    # 4-fold repo-disjoint OOF scalar vs PieceTau-6
    lg_all = torch.cat(cache_lg, dim=0)
    y_all = torch.cat(cache_y, dim=0)
    b_all = torch.cat(cache_b, dim=0).double()
    f_all = torch.cat(cache_f, dim=0)
    cls_t = _build_piece6_classes(ctok)
    K = 6
    oh_t = F.one_hot(cls_t, K).float()
    oof_sc_nll = 0.0
    oof_pc_nll = 0.0
    oof_b = float(b_all.sum().item())
    t_grid = [0.75 + 0.025 * i for i in range(21)]
    for fv in range(4):
        m_val = (f_all == fv)
        m_tr = ~m_val
        if not m_val.any() or not m_tr.any():
            continue
        lg_tr, y_tr = lg_all[m_tr], y_all[m_tr]
        lg_va, y_va = lg_all[m_val], y_all[m_val]
        best_a0 = 1.0
        best_l = 1e30
        for t in t_grid:
            lv = float(F.cross_entropy(lg_tr * (1.0 / t), y_tr, reduction="sum").item())
            if lv < best_l:
                best_l, best_a0 = lv, 1.0 / t
        oof_sc_nll += float(F.cross_entropy(lg_va * best_a0, y_va, reduction="sum").item())
        # Damped Newton-Raphson for PieceTau-6
        alpha = np.full(K, best_a0, dtype=np.float64)
        n_tr = float(len(y_tr))
        lam = 5e-4 * n_tr
        for _ in range(10):
            a_t = torch.tensor(alpha, dtype=torch.float32)[cls_t]
            z = lg_tr * a_t.unsqueeze(0)
            p = torch.softmax(z, dim=-1)
            plg = p * lg_tr
            S = (plg @ oh_t).double()
            Q = ((plg * lg_tr) @ oh_t).double()
            y_lg = lg_tr[torch.arange(len(y_tr)), y_tr].double()
            y_cls = cls_t[y_tr]
            g_y = torch.zeros(K, dtype=torch.float64)
            g_y.scatter_add_(0, y_cls, y_lg)
            g = (S.sum(dim=0) - g_y).numpy() + lam * (alpha - best_a0)
            H = (torch.diag(Q.sum(dim=0)) - S.t() @ S).numpy() + (lam + 1e-4 * n_tr) * np.eye(K)
            try:
                step_a = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            alpha = np.clip(alpha - step_a, 0.55, 1.85)
            if float(np.max(np.abs(step_a))) < 1e-4:
                break
        a_v = torch.tensor(alpha, dtype=torch.float32)[cls_t]
        oof_pc_nll += float(F.cross_entropy(lg_va * a_v.unsqueeze(0), y_va, reduction="sum").item())

    bpb_sc = oof_sc_nll / max(1.0, oof_b * ln2)
    bpb_pc = oof_pc_nll / max(1.0, oof_b * ln2)
    mdl.train()
    return bpb, syn, cpy, bpb_sc, bpb_pc


def run_arm(cfg: dict, seed: int, steps: int = 260, T_seq: int = 512, B: int = 2, threads: int = 1):
    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    ctok = M.CopyTikTok.load(os.path.join(CACHE_DIR, "ctok.json"))
    offs = np.load(os.path.join(CACHE_DIR, "offs.npy"))
    toks = np.memmap(os.path.join(CACHE_DIR, "toks.u16"), dtype=np.uint16, mode="r")
    meta_j = json.load(open(os.path.join(CACHE_DIR, "meta.json")))

    w_ibd = float(cfg.get("ibd_args_weight", 1.0))
    use_ibd = w_ibd < 0.999
    cats_path = os.path.join(CACHE_DIR, "cats_ng2_ibd.u8" if use_ibd else "cats_ng2.u8")
    cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r")
    cats_eval = np.memmap(os.path.join(CACHE_DIR, "cats_ng2.u8"), dtype=np.uint8, mode="r")
    tagger = T.ToolArgsTokenTagger(ctok, ngram=2, ibd_tag=use_ibd)

    holdout_docs = meta_j["holdout_docs"]
    holdout_set = set(holdout_docs)
    sess_hashes = np.asarray(meta_j["sess_hashes"], dtype=np.uint64)
    shard_of = np.asarray(meta_j["shard_of"], dtype=np.int64)
    eff_shards = int(meta_j["eff_shards"])
    p_inc = np.asarray(meta_j["p_inc"], dtype=np.float64)
    repo_ids = np.asarray(meta_j["repo_ids"], dtype=np.int64)
    resampler = T.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=seed + 777, force_one_per_repo=True)

    ad_k = int(cfg.get("argdense_k", 3))
    def pack_fn(T_stage, ep):
        return T.pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=True, ctx_warmup=64, epoch=ep,
            cats_mmap=cats_mmap, argdense_k=ad_k,
        )

    epoch_cache = {(T_seq, 0): pack_fn(T_seq, 0)}

    ex_p_max = float(cfg.get("extra_p_max", 0.36))
    ex_start = float(cfg.get("extra_start_frac", 0.12))
    ex_ramp = float(cfg.get("extra_ramp_frac", 0.05))
    ex_a0 = float(cfg.get("extra_anneal_start", 0.58))
    ex_a1 = float(cfg.get("extra_anneal_end", 0.76))
    twin_share = float(cfg.get("extra_twin_share", 0.0))
    open_bins = int(cfg.get("extra_open_bins", 8))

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
        argdense_k=int(cfg.get("extra_argdense_k", 3)),
        orphan_ramp_frac=0.125, orphan_ramp_lo=0.25,
        ibd_tag=use_ibd, use_mp=False, open_bins=open_bins,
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

    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0, 0.0, 0.0])
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42, 0.0, 0.0])
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, w_ibd, 0.0])
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, w_ibd])

    dev = torch.device("cpu")
    mdl.train()
    for step in range(1, steps + 1):
        t_frac = (step - 0.5) / float(steps)
        if t_frac < ex_start or t_frac >= ex_a1:
            pe = 0.0
        elif t_frac < ex_start + ex_ramp:
            pe = ex_p_max * (t_frac - ex_start) / max(1e-6, ex_ramp)
        elif t_frac <= ex_a0:
            pe = ex_p_max
        else:
            pe = ex_p_max * max(0.0, 1.0 - (t_frac - ex_a0) / max(1e-6, ex_a1 - ex_a0))
        extra_stream.set_prob(pe)

        ids, _, _, _, _, tgt, cat_tgt, valid = loader.next(dev)
        warm = min(1.0, step / 20.0)
        wsd_f = 1.0 if t_frac <= 0.22 else max(0.015, 1.0 - 0.985 * (t_frac - 0.22) / 0.78)
        lr_cur = 4e-3 * min(warm, wsd_f)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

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

    ex_str = f"read={extra_stream.docs_read} kept={extra_stream.docs_kept} prod={extra_stream.wins_produced} pop={extra_stream.wins_popped} miss={extra_stream.wins_missed}"
    extra_stream.stop()

    bpb, syn, cpy, bpb_sc, bpb_pc = _eval_holdout_and_piece6(
        mdl, ctok, toks, cats_eval, offs, holdout_docs, repo_ids, T_seq
    )
    return dict(
        name=cfg["name"], seed=seed, bpb=round(bpb, 5), syn=round(syn, 5), cpy=round(cpy, 5),
        bpb_sc=round(bpb_sc, 5), bpb_pc=round(bpb_pc, 5),
        pc_gain=round(bpb_sc - bpb_pc, 5),
        wall_s=round(time.perf_counter() - t0, 1), extra=ex_str,
    )


ARMS_V26 = [
    dict(name="18_AB_tiered25_p36_ob8", extra_twin_share=0.25, ibd_args_weight=1.0, extra_open_bins=8),
    dict(name="19_AB_tiered15_p36_ob8", extra_twin_share=0.15, ibd_args_weight=1.0, extra_open_bins=8),
    dict(name="20_AB_native_p36_ibd28_ob8", extra_twin_share=0.0, ibd_args_weight=0.28, extra_open_bins=8),
    dict(name="21_AB_tiered25_p36_ibd28_ob8", extra_twin_share=0.25, ibd_args_weight=0.28, extra_open_bins=8),
]


def main():
    seeds = [42, 1337, 2027]
    _ensure_ibd_cats()
    out_path = os.path.join(OUT_ROOT, "v26_results.json")
    v25 = json.load(open(os.path.join(OUT_ROOT, "v25_results.json")))
    results = list(v25)
    seen = {(r["name"], int(r["seed"])) for r in results}
    if os.path.isfile(out_path):
        for r in json.load(open(out_path)):
            if (r["name"], int(r["seed"])) not in seen:
                results.append(r)
                seen.add((r["name"], int(r["seed"])))

    jobs = [(a, s) for s in seeds for a in ARMS_V26 if (a["name"], int(s)) not in seen]
    print(f"Launching v26: {len(jobs)} jobs (3 workers)...", flush=True)
    t_all = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(run_arm, a, s, 260, 512, 2, 1): (a["name"], s) for (a, s) in jobs}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            print(
                f"  DONE {res['name']:28s} s={res['seed']:4d} | val={res['bpb']:.5f} "
                f"(syn={res['syn']:.5f}, cpy={res['cpy']:.5f}) | sc={res['bpb_sc']:.5f} pc6={res['bpb_pc']:.5f} "
                f"(d_pc={res['pc_gain']:+.5f}) | {res['wall_s']:5.1f}s | {res['extra']}",
                flush=True,
            )

    by_arm = {}
    for r in results:
        by_arm.setdefault(r["name"], {})[int(r["seed"])] = r
    ctrl = by_arm["00_ctrl_stock"]
    order = [
        "00_ctrl_stock", "01_A_ramp_ad3_noskip", "13_ABC_p40_clean", "14_AB_native_p36",
        "18_AB_tiered25_p36_ob8", "19_AB_tiered15_p36_ob8",
        "20_AB_native_p36_ibd28_ob8", "21_AB_tiered25_p36_ibd28_ob8",
    ]
    print(f"\n=== v26 DATA-V4 3-SEED CRN SUMMARY ({time.perf_counter()-t_all:.1f}s) ===", flush=True)
    for nm in order:
        if nm not in by_arm or len(by_arm[nm]) < len(seeds):
            continue
        rows = by_arm[nm]
        deltas = [rows[s]["bpb"] - ctrl[s]["bpb"] for s in seeds]
        m_val = float(np.mean([rows[s]["bpb"] for s in seeds]))
        m_syn = float(np.mean([rows[s]["syn"] for s in seeds]))
        m_cpy = float(np.mean([rows[s]["cpy"] for s in seeds]))
        m_d = float(np.mean(deltas))
        wins = sum(1 for d in deltas if d < 0.0)
        d_str = ", ".join(f"{d:+.5f}" for d in deltas)
        extra_pc = ""
        if "bpb_pc" in rows[seeds[0]]:
            m_sc = float(np.mean([rows[s]["bpb_sc"] for s in seeds]))
            m_pc = float(np.mean([rows[s]["bpb_pc"] for s in seeds]))
            extra_pc = f" | OOF sc={m_sc:.5f} pc6={m_pc:.5f} (d={m_pc-m_sc:+.5f})"
        print(
            f"  {nm:28s}: mean={m_val:.5f} (d={m_d:+.5f}, {wins}/3 [{d_str}]) "
            f"| syn={m_syn:.5f} cpy={m_cpy:.5f}{extra_pc}",
            flush=True,
        )


if __name__ == "__main__":
    main()
