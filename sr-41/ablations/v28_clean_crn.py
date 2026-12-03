#!/usr/bin/env python3
"""v28 Clean Phase-5 3-Seed Paired CRN (Direct challenger_v5 StageLoader + ExtraWindowStream, ZERO post-hoc roll):
Matched 1:1 to v25/v26/v27 settings (steps=260, T_seq=512, B=2, DATA_DIR=/tmp/dataref_crn_data/train, incremental checkpointing).
Tests clean crop_bos, win_scoped_copy, combo, and zero-aux pure cooldown (0.00/0.00/0.00 @ t>=0.76) on top of LRInt-PureCool!
Strictly on /data/train (+ /data/train/extra/), ZERO <dev_split> reads, seeds [42, 1337, 2027].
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

CHALLENGER_DIR = "/workspace/dataref_sr41/challenger_v5"
CACHE_DIR = "/tmp/v23_dataref_runs_v2/cache_base_tw0"
OUT_JSON = "/tmp/v23_dataref_runs_v2/v28_results.json"
TRAIN_DIR = "/tmp/dataref_crn_data/train" if os.path.isdir("/tmp/dataref_crn_data/train") else "/data/train"
SEEDS = [42, 1337, 2027]

ARMS = [
    (
        "27_D3_lrint_purecool",
        {"crop_bos": False, "win_copy": False, "a_min": 0.03, "a_dead": 0.01, "a_src": 0.06},
    ),
    (
        "28_D3_clean_cropbos",
        {"crop_bos": True, "win_copy": False, "a_min": 0.03, "a_dead": 0.01, "a_src": 0.06},
    ),
    (
        "29_D3_clean_wincopy",
        {"crop_bos": False, "win_copy": True, "a_min": 0.03, "a_dead": 0.01, "a_src": 0.06},
    ),
    (
        "30_D3_clean_both",
        {"crop_bos": True, "win_copy": True, "a_min": 0.03, "a_dead": 0.01, "a_src": 0.06},
    ),
    (
        "31_D3_zero_aux_76",
        {"crop_bos": False, "win_copy": False, "a_min": 0.00, "a_dead": 0.00, "a_src": 0.00},
    ),
]


class FastCausalLM(nn.Module):
    def __init__(self, vocab: int, d: int = 128, layers: int = 4, heads: int = 2, max_t: int = 512):
        super().__init__()
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.emb = nn.Embedding(vocab, d)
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
        self.head.weight = self.emb.weight

    def init_weights(self, seed: int):
        g = torch.Generator().manual_seed(seed)
        nn.init.normal_(self.emb.weight, 0.0, 0.02, generator=g)
        nn.init.normal_(self.pos.weight, 0.0, 0.01, generator=g)
        for blk in self.blocks:
            for k in ("qkv", "proj", "w1", "w2", "w3"):
                nn.init.normal_(blk[k].weight, 0.0, 0.02, generator=g)

    def forward_h(self, ids_2d: torch.Tensor) -> torch.Tensor:
        B, T = ids_2d.shape
        x = self.emb(ids_2d) + self.pos(torch.arange(T, device=ids_2d.device))[None, :, :]
        for blk in self.blocks:
            h = blk["ln1"](x)
            qkv = blk["qkv"](h).view(B, T, 3, self.heads, self.hd)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + blk["proj"](y.transpose(1, 2).contiguous().view(B, T, self.d))
            h2 = blk["ln2"](x)
            x = x + blk["w3"](F.silu(blk["w1"](h2)) * blk["w2"](h2))
        return self.ln_f(x)


@torch.no_grad()
def eval_model_both(mdl, toks, cats_mmap, offs, holdout_docs, ctok, T_eval=512):
    """Evaluate with BOTH exact nanotb/bpb.py judge slicing ([bos_id] + slice[:T-1]) AND legacy raw slicing."""
    mdl.eval()
    pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.float64)
    W = mdl.head.weight
    bos_id = int(ctok.bos_id)

    def _run_eval(judge_bos: bool):
        tot_nll = tot_b = syn_nll = syn_b = cpy_nll = cpy_b = 0.0
        L_win = (T_eval - 1) if judge_bos else T_eval
        stride = max(1, L_win // 2)
        for d in holdout_docs:
            lo, hi = int(offs[d, 0]), int(offs[d, 1])
            n = hi - lo
            if n < 2:
                continue
            pos = 0
            prev = 0
            nw = 0
            while pos < n and nw < 3:
                end = min(n, pos + L_win)
                ids_raw = np.asarray(toks[lo + pos : lo + end], dtype=np.int64)
                cats_raw = np.asarray(cats_mmap[lo + pos : lo + end], dtype=np.uint8)
                if judge_bos and not (pos == 0 and len(ids_raw) > 0 and ids_raw[0] == bos_id):
                    ids_np = np.concatenate([[bos_id], ids_raw])
                    cats_np = np.concatenate([[0], cats_raw])
                    score_from = max(1, prev - pos + 1)
                else:
                    ids_np = ids_raw
                    cats_np = cats_raw
                    score_from = max(1, prev - pos)
                if len(ids_np) >= 2 and score_from < len(ids_np):
                    tgt_cats = cats_np[score_from:]
                    elig_rel = np.flatnonzero((tgt_cats == 6) | (tgt_cats == 7))
                    if len(elig_rel) > 0:
                        ids_t = torch.from_numpy(ids_np[None, :])
                        h = mdl.forward_h(ids_t)[0]
                        h_sel = h[elig_rel + score_from - 1]
                        y_sel = torch.from_numpy(ids_np[elig_rel + score_from])
                        nll = F.cross_entropy(h_sel @ W.t(), y_sel, reduction="none").double().numpy()
                        e_cats = tgt_cats[elig_rel]
                        e_b = pb_lens[ids_np[elig_rel + score_from]]
                        tot_nll += float(nll.sum())
                        tot_b += float(e_b.sum())
                        ms = e_cats == 6
                        if np.any(ms):
                            syn_nll += float(nll[ms].sum())
                            syn_b += float(e_b[ms].sum())
                        mc = e_cats == 7
                        if np.any(mc):
                            cpy_nll += float(nll[mc].sum())
                            cpy_b += float(e_b[mc].sum())
                prev = end
                nw += 1
                if end >= n:
                    break
                pos += stride
        ln2 = math.log(2.0)
        return (
            tot_nll / (tot_b * ln2) if tot_b > 0 else 99.0,
            syn_nll / (syn_b * ln2) if syn_b > 0 else 99.0,
            cpy_nll / (cpy_b * ln2) if cpy_b > 0 else 99.0,
        )

    return _run_eval(True), _run_eval(False)


def run_one(arm_name: str, cfg: dict, seed: int):
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    sys.path.insert(0, CHALLENGER_DIR)
    import model as M
    import extra_stream as ES
    import train as T

    T_seq = 512
    B = 2
    steps = 260

    ctok = M.CopyTikTok.load(os.path.join(CACHE_DIR, "ctok.json"))
    offs = np.load(os.path.join(CACHE_DIR, "offs.npy"))
    toks = np.memmap(os.path.join(CACHE_DIR, "toks.u16"), dtype=np.uint16, mode="r")
    cats_mmap = np.memmap(os.path.join(CACHE_DIR, "cats_ng2.u8"), dtype=np.uint8, mode="r")
    meta_j = json.load(open(os.path.join(CACHE_DIR, "meta.json")))

    tagger = T.ToolArgsTokenTagger(ctok, ngram=2, ibd_tag=False)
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
    crop_bos = bool(cfg["crop_bos"])
    win_copy = bool(cfg["win_copy"])
    a_min = float(cfg["a_min"])
    a_dead = float(cfg["a_dead"])
    a_src = float(cfg["a_src"])

    disc = ES.auto_discover_subsets(TRAIN_DIR, allow_argkey_twins=False, twin_share=0.0)
    extra_stream = ES.ExtraWindowStream(
        train_dir=TRAIN_DIR, ctok=ctok, tagger=tagger,
        rank=0, world=1, seed=seed + 31337,
        subsets="auto", discovered_info=disc,
        exclude_repos_canon=meta_j["excl_repos"],
        max_queue=64, target_T=T_seq,
        require_res1=True, require_think=True,
        lang_sorted_stride=2, n_workers=1,
        allow_argkey_twins=False, twin_share=0.0,
        rewrite_aliases=False,
        antiloop=True, lang_balance=True,
        argdense_k=3,
        orphan_ramp_frac=0.125, orphan_ramp_lo=0.25,
        ibd_tag=False, use_mp=False, open_bins=8,
        crop_bos=crop_bos, win_scoped_copy=win_copy,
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
        crop_bos=crop_bos, win_scoped_copy=win_copy,
        canon_lut=tagger.canon_lut, tagger_ngram=2,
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

    s_a0 = T.wsd_lr_integral_frac(0.35, "linear", 0.78, 0.015)
    s_a1 = T.wsd_lr_integral_frac(0.76, "linear", 0.78, 0.015)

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

        warm = min(1.0, step / 20.0)
        wsd_f = 1.0 if t_frac <= 0.22 else max(0.015, 1.0 - 0.985 * (t_frac - 0.22) / 0.78)
        lr_cur = 4e-3 * min(warm, wsd_f)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        s_cur = T.wsd_lr_integral_frac(t_frac, "linear", 0.78, 0.015)
        ap = min(1.0, max(0.0, (s_cur - s_a0) / max(1e-6, s_a1 - s_a0)))
        af_dead = 1.0 - (1.0 - a_dead) * ap
        af_cur = 1.0 - (1.0 - a_min) * ap
        af_src = 1.0 - (1.0 - a_src) * ap
        w6 = (1.0 - ap) * 1.24 + ap * 1.0
        w7 = (1.0 - ap) * 0.96 + ap * 1.0

        w_lut = af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6 * w_synth_lut + w7 * w_copy_lut
        vf = valid.to(torch.float32) * (1.0 / 255.0)
        wt = w_lut.index_select(0, cat_tgt.long()) * vf
        ws = wt.sum().clamp_min(1.0)

        h = mdl.forward_h(ids.view(B, T_seq)).reshape(-1, mdl.d)
        logits = mdl.head(h)
        loss = (F.cross_entropy(logits, tgt.long(), reduction="none") * wt).sum() / ws
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()

    loader.stop()
    extra_stream.stop()

    (j_tot, j_syn, j_cpy), (l_tot, l_syn, l_cpy) = eval_model_both(
        mdl, toks, cats_mmap, offs, holdout_docs, ctok, T_eval=T_seq
    )
    dt = time.perf_counter() - t0
    return {
        "arm": arm_name,
        "seed": seed,
        "judge_bpb": round(j_tot, 6),
        "judge_syn": round(j_syn, 6),
        "judge_cpy": round(j_cpy, 6),
        "leg_bpb": round(l_tot, 6),
        "leg_syn": round(l_syn, 6),
        "leg_cpy": round(l_cpy, 6),
        "wall_s": round(dt, 1),
    }


def main():
    t0 = time.perf_counter()
    jobs = [(arm, cfg, s) for s in SEEDS for arm, cfg in ARMS]
    print(f"Launching v28 clean CRN (B=2 matched to v27): {len(jobs)} jobs (4 workers)...", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, arm, cfg, s) for arm, cfg, s in jobs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            with open(OUT_JSON, "w", encoding="utf-8") as f:
                json.dump({"raw": results}, f, indent=2)
            print(
                f"  DONE {r['arm']:24s} s={r['seed']:4d} | "
                f"judge={r['judge_bpb']:.5f} (syn={r['judge_syn']:.5f}, cpy={r['judge_cpy']:.5f}) | "
                f"leg={r['leg_bpb']:.5f} | {r['wall_s']:.1f}s",
                flush=True,
            )

    by_arm = {}
    for r in results:
        by_arm.setdefault(r["arm"], {})[r["seed"]] = r

    base_arm = ARMS[0][0]
    base_j = [by_arm[base_arm][s]["judge_bpb"] for s in SEEDS]
    base_l = [by_arm[base_arm][s]["leg_bpb"] for s in SEEDS]
    print(f"\n=== v28 CLEAN CRN SUMMARY ({time.perf_counter() - t0:.1f}s) ===", flush=True)
    summary = {}
    for arm, _ in ARMS:
        js = [by_arm[arm][s]["judge_bpb"] for s in SEEDS]
        syns = [by_arm[arm][s]["judge_syn"] for s in SEEDS]
        cpys = [by_arm[arm][s]["judge_cpy"] for s in SEEDS]
        ls = [by_arm[arm][s]["leg_bpb"] for s in SEEDS]
        dj = [js[i] - base_j[i] for i in range(len(SEEDS))]
        dl = [ls[i] - base_l[i] for i in range(len(SEEDS))]
        wins = sum(1 for x in dj if x < 0)
        summary[arm] = {
            "judge_mean": round(float(np.mean(js)), 6),
            "judge_delta": round(float(np.mean(dj)), 6),
            "judge_wins": f"{wins}/{len(SEEDS)}",
            "judge_deltas": [round(x, 6) for x in dj],
            "syn_mean": round(float(np.mean(syns)), 6),
            "cpy_mean": round(float(np.mean(cpys)), 6),
            "leg_mean": round(float(np.mean(ls)), 6),
            "leg_delta": round(float(np.mean(dl)), 6),
            "per_seed": by_arm[arm],
        }
        print(
            f"  {arm:24s}: judge={np.mean(js):.5f} (d={np.mean(dj):+.5f}, {wins}/3 [{', '.join(f'{x:+.5f}' for x in dj)}]) "
            f"| syn={np.mean(syns):.5f} cpy={np.mean(cpys):.5f} | leg={np.mean(ls):.5f} (d={np.mean(dl):+.5f})",
            flush=True,
        )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"arms": summary, "raw": results}, f, indent=2)


if __name__ == "__main__":
    main()
