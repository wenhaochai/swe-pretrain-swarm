"""Controlled 2-Seed 2x2 Factorial (`half_attn_init` x `dir_pmi_fball`) on `Inkling-2-VESmear` (`#2c7fad6`).

Tests two orthogonal enhancements on top of `Inkling-2-VESmear` (`use_ve=1, use_smear=1, use_surface_embed=1`)
on the exact same 2-seed (`seed in {17, 29}`) repo-disjoint `/data/train` panel as Claim `#9816d4b`:
  - Factor A (`half_attn_init`): `attn_out_init_scale = 0.5` on `blk.o_proj.weight` (`1.0` in control).
  - Factor B (`dir_pmi_fball`):
      1. Directed `+1` Positive-PMI Randomized SVD Init (`r = D // 4 = 24 <= D // 2 = 48`) strictly inside
         `SurfaceEmbedding`'s private `0 : D//2` spelling slice (`0` collision with shared `D//2 : D` morphological slices),
         charging 100% of `pmi_cpu_s` and `pmi_wall_s` into `cum_cpu` / `cum_wall` before step 1;
      2. Fused Cosine-WSD LR-Integral Contracting Frobenius-Ball Muon WD (`fball_final_scale = 0.85`).

Reports for all 4 cells `(0,0), (1,0), (0,1), (1,1)` across seeds `17, 29`:
  1. Equal-step unseen `<tool_args>` BPB (`S = 48`, raw final AND Frobenius-Sphere SWA),
  2. Equal-CPU compute unseen `<tool_args>` BPB (interpolated at `(0,0)` step-44 CPU budget, charging `pmi_cpu_s`),
  3. Equal-wall time unseen `<tool_args>` BPB (interpolated at `(0,0)` step-44 wall budget, charging `pmi_wall_s`),
  4. Seen-vs-unseen memorization gap (`unseen_bpb - seen_bpb`),
  5. Exact `SurfaceEmbedding` `fold_surface_rows()` parity (`fold_diff`).

Strictly uses `/data/train` only (`/data/dev` is never read).
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import json
import math
import multiprocessing as mp
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

sys.path.insert(0, "/workspace/exp04_vesmear_60m")
sys.path.append("/task")

from nanotb import bpb as NB
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

import data_pipeline as DP
import model as M
import optim_zero1 as OZ
import train as TR


def extract_intact_agentic_window(full_txt: str, max_chars: int = 2400) -> str | None:
    asst_hdr = "<|start_header_id|>assistant<|end_header_id|>"
    eot_tag = "<|eot_id|>"
    tr_open = "<tool_response>"
    tc_pos = full_txt.find("<tool_call>", 512)
    if tc_pos < 0:
        tc_pos = full_txt.find("<tool_call>")
    if tc_pos < 0:
        return None
    hdr_pos = full_txt.rfind(asst_hdr, 0, tc_pos)
    if hdr_pos < 0:
        return None
    eot_pos = full_txt.find(eot_tag, tc_pos)
    if eot_pos < 0:
        return None
    end_pos = eot_pos + len(eot_tag)
    prev_tr = full_txt.rfind(tr_open, max(0, hdr_pos - max_chars), hdr_pos)
    start_pos = prev_tr if prev_tr >= 0 else max(0, hdr_pos - (max_chars // 2))
    if end_pos - start_pos > max_chars:
        start_pos = max(0, end_pos - max_chars)
    sub = "<|begin_of_text|>" + full_txt[start_pos:end_pos]
    asst = assistant_spans(sub)
    tcalls = tool_call_spans(sub, asst)
    targs = tool_args_spans(sub, tcalls)
    if span_bytes(sub, targs) < 32:
        return None
    return sub


def fit_bpe_on_train_texts(train_texts: list[str], target_vocab: int = 1536) -> M.CopyTikTok:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    specials = list(DP.CANONICAL_SPECIALS)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(M.ISO_HOMO_COPY_BPE_PAT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=target_vocab,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(train_texts, trainer=trainer)
    raw = json.loads(tok.to_str())
    u2b = DP._bytes_to_unicode()
    vocab = raw["model"]["vocab"]
    added = raw.get("added_tokens", [])
    spec_map = {t["content"]: int(t["id"]) for t in added}
    merge_able = {}
    for k, idx in vocab.items():
        if k in spec_map:
            continue
        b = bytes(u2b[c] for c in k)
        merge_able[b] = int(idx)
    vocab_size = max(max(vocab.values()) + 1, max(spec_map.values()) + 1)
    ctok = M.CopyTikTok(
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        mergeable_ranks=merge_able,
        special_tokens=spec_map,
        vocab_size=vocab_size,
        bos_id=spec_map["<|begin_of_text|>"],
        eos_id=spec_map["<|end_of_text|>"],
    )
    for s in train_texts[:8]:
        ids = ctok.encode(s)
        arr = ctok.encode_array(s)
        assert arr.tolist() == ids, "encode_array mismatch vs encode!"
        assert ctok.decode(ids) == s
    return ctok


def prepare_eval_windows(texts: list[str], ctok: M.CopyTikTok, eval_L: int = 384) -> list[dict]:
    out = []
    for text in texts:
        ids_list = ctok.encode(text)
        tok_offs = ctok.token_offsets(text)
        tok_offs_arr = np.asarray(tok_offs, dtype=np.int64).reshape(-1, 2)
        asst = assistant_spans(text)
        tcalls = tool_call_spans(text, asst)
        targs = tool_args_spans(text, tcalls)
        ta_mask = np.asarray(model_output_mask(text, tok_offs_arr, targs), dtype=bool)
        all_mask = np.asarray(model_output_mask(text, tok_offs_arr, asst), dtype=bool)
        ta_bytes = float(span_bytes(text, targs))
        all_bytes = float(span_bytes(text, asst))
        wins = NB.plan(len(ids_list), eval_L, bos_id=None, first_id=int(ids_list[0]))
        out.append(
            {
                "ids": np.asarray(ids_list, dtype=np.int64),
                "ta_mask": ta_mask,
                "all_mask": all_mask,
                "ta_bytes": ta_bytes,
                "all_bytes": all_bytes,
                "wins": wins,
            }
        )
    return out


def build_seed_panel(seed: int, train_dir: str = "/data/train"):
    tok_src_path = M.resolve_tokenizer_path(
        "/data/tokenizer/tokenizer.json",
        "/data/tokenizer.json",
        train_dir,
    )
    src_toks, src_offs = DP.load_source_tokens(train_dir)
    src_dec = DP.SourceDecoder(tok_src_path)
    rng = np.random.default_rng(seed * 1009 + 7)
    perm = rng.permutation(len(src_offs))

    by_repo = {}
    for idx in perm:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if shi - slo < 256:
            continue
        body, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 16384))
        if not body:
            continue
        repo = DP._extract_repo_name_str(body)
        if not repo or repo in by_repo:
            continue
        win = extract_intact_agentic_window(body, max_chars=2200)
        if win is None:
            continue
        by_repo[repo] = win
        if len(by_repo) >= 32:
            break

    assert len(by_repo) == 32, f"Expected 32 disjoint repos, got {len(by_repo)}"
    repos = list(by_repo.keys())
    train_repos = repos[:24]
    unseen_repos = repos[24:32]
    assert set(train_repos).isdisjoint(set(unseen_repos))

    train_texts = [by_repo[r] for r in train_repos]
    unseen_texts = [by_repo[r] for r in unseen_repos]
    seen_eval_texts = train_texts[:8]

    ctok = fit_bpe_on_train_texts(train_texts, target_vocab=1536)
    tagger = DP.ToolArgsTokenTagger(ctok)
    eos_id = int(ctok.eos_id)
    V_raw = int(ctok.vocab_size)

    special_ids = (int(ctok.bos_id), eos_id, int(tagger.sh_id), int(tagger.eh_id), int(tagger.eot_id))
    pb_pad = list(ctok.pb) + [b""] * max(0, V_raw - len(ctok.pb))
    canon_pad = np.arange(V_raw, dtype=np.int64)
    canon_pad[:len(tagger.canon_lut)] = tagger.canon_lut
    surf_rows = M.build_surface_rows(pb_pad[:V_raw], canon_pad[:V_raw], specials=special_ids).numpy()

    stream_ids = []
    stream_cats = []
    offs_list = []
    cur_pos = 0
    for txt in train_texts:
        ids = np.asarray(ctok.encode_array(txt), dtype=np.int64)
        cats = tagger.tag_session_slice(ids, 0, len(ids)).astype(np.int64)
        seg = np.concatenate([ids, [eos_id]])
        stream_ids.append(seg)
        stream_cats.append(np.concatenate([cats, [0]]))
        offs_list.append((cur_pos, cur_pos + len(seg)))
        cur_pos += len(seg)
    train_toks_flat = np.concatenate(stream_ids).astype(np.uint32)
    train_offs_arr = np.asarray(offs_list, dtype=np.int64)

    N_batch = 384
    n_steps = 48
    batches = []
    rng_b = np.random.default_rng(seed * 31337 + 11)
    flat_order = []
    for _ in range(8):
        p = list(range(len(stream_ids)))
        rng_b.shuffle(p)
        flat_order.extend(p)
    full_ids = np.concatenate([stream_ids[i] for i in flat_order])
    full_cats = np.concatenate([stream_cats[i] for i in flat_order])

    stride = max(64, (len(full_ids) - N_batch - 2) // n_steps)
    for s in range(n_steps):
        off = (s * stride) % max(1, len(full_ids) - N_batch - 2)
        x = full_ids[off : off + N_batch].copy()
        y = full_ids[off + 1 : off + N_batch + 1].copy()
        c_y = full_cats[off + 1 : off + N_batch + 1].copy()
        valid = (x != eos_id)
        cu = [0, 192, N_batch]
        batches.append((x, y, c_y, valid, cu))

    unseen_eval = prepare_eval_windows(unseen_texts, ctok, eval_L=384)
    seen_eval = prepare_eval_windows(seen_eval_texts, ctok, eval_L=384)
    return {
        "seed": seed,
        "vocab": V_raw,
        "eos_id": eos_id,
        "special_ids": special_ids,
        "surf_rows": surf_rows,
        "train_toks_flat": train_toks_flat,
        "train_offs_arr": train_offs_arr,
        "batches": batches,
        "unseen_eval": unseen_eval,
        "seen_eval": seen_eval,
        "unseen_ta_bytes": sum(d["ta_bytes"] for d in unseen_eval),
        "seen_ta_bytes": sum(d["ta_bytes"] for d in seen_eval),
    }


def interp_at_budget(pts: list[tuple[float, float]], target_t: float) -> float:
    if target_t <= pts[0][0]:
        return pts[0][1]
    if target_t >= pts[-1][0]:
        return pts[-1][1]
    for (t0, v0), (t1, v1) in zip(pts[:-1], pts[1:]):
        if t0 <= target_t <= t1:
            alpha = (target_t - t0) / max(1e-9, t1 - t0)
            return v0 + alpha * (v1 - v0)
    return pts[-1][1]


def run_arm_worker(args_tuple):
    panel, half_attn_init, dir_pmi_fball = args_tuple
    torch.set_num_threads(1)
    device = torch.device("cpu")
    seed = int(panel["seed"])
    V_raw = int(panel["vocab"])
    V_pad = ((V_raw + 63) // 64) * 64
    eos_id = int(panel["eos_id"])
    D = 96

    o_scale = 0.5 if half_attn_init else 1.0
    pmi_rank = (D // 4) if dir_pmi_fball else 0
    fball_final = 0.85 if dir_pmi_fball else 1.0

    cfg = M.Inkling2VESmear.default_cfg(
        vocab=V_raw,
        padded_vocab=V_pad,
        hidden=D,
        inter=256,
        layers=6,
        heads=4,
        kv_heads=2,
        head_dim=24,
        d_rel=16,
        rel_extent=128,
        sliding_window_size=64,
        loop_start=1,
        loop_end=5,
        loop_num_passes=3,
        n_layers_per_attn_res_block=1,
        loop_gate_rank=12,
        eos_id=eos_id,
        use_ve=True,
        use_smear=True,
        smear_dim=24,
        use_surface_embed=True,
        surface_folded=False,
        attn_out_init_scale=o_scale,
        checkpoint_loop=False,
    )
    model = M.Inkling2VESmear(cfg).to(device)
    model.init_weights(seed=seed)
    model.set_surface_rows(torch.from_numpy(panel["surf_rows"]))
    model.act_dtype = torch.float32

    cum_cpu = 0.0
    cum_wall = 0.0
    pmi_cpu_s = 0.0
    pmi_wall_s = 0.0
    pmi_stats = None
    if pmi_rank > 0:
        w_pmi0 = time.perf_counter()
        p_pmi0 = time.process_time()
        pairs = M.sample_directed_pairs_from_corpus(
            panel["train_toks_flat"], panel["train_offs_arr"], set(),
            V_raw, eos_id, seed=seed + 8301, limit=2**18,
        )
        fitted, pmi_stats = M.compute_pmi_svd_factors(pairs, V_raw, pmi_rank, seed=seed + 8301)
        ni, no = M.install_pmi_init(
            model.embed.weight.data, model.lm_head.weight.data,
            fitted, special_ids=panel["special_ids"],
        )
        pmi_cpu_s = time.process_time() - p_pmi0
        pmi_wall_s = time.perf_counter() - w_pmi0
        cum_cpu += pmi_cpu_s
        cum_wall += pmi_wall_s
        pmi_stats["installed"] = (int(ni), int(no))

    opt = OZ.ShardedInklingMuonH(model, None, rank=0, world=1, embed_wd=0.0)
    w_lut = torch.tensor(TR.W_CAT_BASE, dtype=torch.float32)

    n_steps = len(panel["batches"])
    eval_milestones = {36, 42, 44, 48}
    swa_steps = {33, 37, 41, 45, 48}
    cpu_curve = []
    wall_curve = []
    unseen_raw_48 = None
    seen_raw_48 = None
    unseen_swa_48 = None
    seen_swa_48 = None

    for step_idx, (x_np, y_np, c_np, val_np, cu_list) in enumerate(panel["batches"], start=1):
        t_frac = step_idx / float(n_steps)
        lr_muon, _, _, cd_prog = TR.clock_wsd_schedule(
            step_idx, t_frac, peak_lr=0.014, warmup_steps=6, wsd_decay=0.30
        )
        lr_adam, _, _, _ = TR.clock_wsd_schedule(
            step_idx, t_frac, peak_lr=0.005, warmup_steps=6, wsd_decay=0.30
        )
        fball_cur = TR.fball_wsd_scale(
            t_frac, final_scale=fball_final, warmup_frac=6.0 / n_steps, wsd_decay=0.30, min_lr_frac=0.02
        )

        ids_b = torch.from_numpy(x_np)
        tgt_b = torch.from_numpy(y_np)
        cat_b = torch.from_numpy(c_np).clamp(0, len(TR.W_CAT_BASE) - 1)
        val_b = torch.from_numpy(val_np)
        cu_b = torch.tensor(cu_list, dtype=torch.int32)
        w_tok = torch.where(val_b, w_lut[cat_b], torch.zeros(1))
        w_sum = w_tok.sum().clamp_min(1e-6)

        w0 = time.perf_counter()
        p0 = time.process_time()
        opt.zero_grads()
        h = model.hidden(ids_b, cu_b, 192)
        W_leaf = opt.head_act[:V_raw].detach().float().requires_grad_(True)
        lg = F.linear(h.float(), W_leaf)
        ce = F.cross_entropy(lg, tgt_b, reduction="none")
        loss = (ce * w_tok).sum() / w_sum
        loss.backward()
        opt.g_head_sh[:V_raw].copy_(W_leaf.grad.float())
        opt.step(lr_muon, lr_adam, mom_cd_frac=cd_prog, fball_scale=fball_cur)
        if step_idx in swa_steps:
            opt.swa_accumulate(is_tail=(step_idx >= 41))
        cum_cpu += time.process_time() - p0
        cum_wall += time.perf_counter() - w0

        if step_idx in eval_milestones:
            opt.sync_fp32_to_model()
            res_u = TR.eval_docs_agentic_bpb(model, model.lm_head.weight, panel["unseen_eval"], device, False)
            u_bpb = float(res_u["tool_args_bpb"])
            cpu_curve.append((cum_cpu, u_bpb))
            wall_curve.append((cum_wall, u_bpb))
            if step_idx == n_steps:
                res_s = TR.eval_docs_agentic_bpb(model, model.lm_head.weight, panel["seen_eval"], device, False)
                unseen_raw_48 = u_bpb
                seen_raw_48 = float(res_s["tool_args_bpb"])
                # Also evaluate Frobenius-Sphere SWA at step 48
                if opt.swa_apply(reproject_sphere=True, use_tail=False, blend_final=0.0):
                    res_u_swa = TR.eval_docs_agentic_bpb(model, model.lm_head.weight, panel["unseen_eval"], device, False)
                    res_s_swa = TR.eval_docs_agentic_bpb(model, model.lm_head.weight, panel["seen_eval"], device, False)
                    unseen_swa_48 = float(res_u_swa["tool_args_bpb"])
                    seen_swa_48 = float(res_s_swa["tool_args_bpb"])
                else:
                    unseen_swa_48 = unseen_raw_48
                    seen_swa_48 = seen_raw_48

    # Verify SurfaceEmbedding fold_surface_rows() bitwise parity (`surf_rows is not None`!)
    x0, _, _, _, cu0 = panel["batches"][0]
    model.eval()
    with torch.no_grad():
        pre_fold = model.lm_head(model.hidden(torch.from_numpy(x0), torch.tensor(cu0, dtype=torch.int32), 192)).float()
        model.fold_surface_rows()
        assert bool(model.c.get("surface_folded")) is True
        post_fold = model.lm_head(model.hidden(torch.from_numpy(x0), torch.tensor(cu0, dtype=torch.int32), 192)).float()
        fold_diff = float((pre_fold - post_fold).abs().max().item())

    return {
        "cell": f"({int(half_attn_init)},{int(dir_pmi_fball)})",
        "half_attn_init": int(half_attn_init),
        "dir_pmi_fball": int(dir_pmi_fball),
        "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "pmi_cpu_s": pmi_cpu_s,
        "pmi_wall_s": pmi_wall_s,
        "pmi_stats": pmi_stats,
        "unseen_raw_48": unseen_raw_48,
        "seen_raw_48": seen_raw_48,
        "gap_raw_48": unseen_raw_48 - seen_raw_48,
        "unseen_swa_48": unseen_swa_48,
        "seen_swa_48": seen_swa_48,
        "gap_swa_48": unseen_swa_48 - seen_swa_48,
        "unseen_best_48": min(unseen_raw_48, unseen_swa_48),
        "cpu_s_48": cum_cpu,
        "wall_s_48": cum_wall,
        "cpu_curve": cpu_curve,
        "wall_curve": wall_curve,
        "fold_diff": fold_diff,
    }


def main():
    ctx = mp.get_context("spawn")
    arms = [(0, 0), (1, 0), (0, 1), (1, 1)]
    all_out = {}
    t_global = time.perf_counter()

    for seed in (17, 29):
        t_p = time.perf_counter()
        panel = build_seed_panel(seed)
        print(
            f"[seed={seed}] built disjoint panel in {time.perf_counter()-t_p:.2f}s: "
            f"V={panel['vocab']} unseen_bytes={panel['unseen_ta_bytes']:.0f} seen_bytes={panel['seen_ta_bytes']:.0f}",
            flush=True,
        )
        with ctx.Pool(processes=4) as pool:
            res_list = pool.map(run_arm_worker, [(panel, ha, pf) for ha, pf in arms])

        by_cell = {r["cell"]: r for r in res_list}
        ctrl_cpu_44 = by_cell["(0,0)"]["cpu_curve"][2][0]
        ctrl_wall_44 = by_cell["(0,0)"]["wall_curve"][2][0]

        seed_rows = []
        for cell in ("(0,0)", "(1,0)", "(0,1)", "(1,1)"):
            r = by_cell[cell]
            eq_cpu_bpb = interp_at_budget(r["cpu_curve"], ctrl_cpu_44)
            eq_wall_bpb = interp_at_budget(r["wall_curve"], ctrl_wall_44)
            row = {
                "cell": cell,
                "params_M": round(r["params_M"], 3),
                "pmi_wall_s": round(r["pmi_wall_s"], 3),
                "fold_diff": r["fold_diff"],
                "unseen_raw_48": r["unseen_raw_48"],
                "seen_raw_48": r["seen_raw_48"],
                "gap_raw_48": r["gap_raw_48"],
                "unseen_swa_48": r["unseen_swa_48"],
                "seen_swa_48": r["seen_swa_48"],
                "gap_swa_48": r["gap_swa_48"],
                "unseen_best_48": r["unseen_best_48"],
                "unseen_eq_cpu": eq_cpu_bpb,
                "unseen_eq_wall": eq_wall_bpb,
                "cpu_s_48": r["cpu_s_48"],
                "wall_s_48": r["wall_s_48"],
            }
            seed_rows.append(row)
            print(
                f"  {cell}: raw48={row['unseen_raw_48']:.5f} (Δ={row['unseen_raw_48']-by_cell['(0,0)']['unseen_raw_48']:+.5f}) "
                f"| swa48={row['unseen_swa_48']:.5f} (Δ={row['unseen_swa_48']-by_cell['(0,0)']['unseen_swa_48']:+.5f}) "
                f"| eq_wall={row['unseen_eq_wall']:.5f} (Δ={row['unseen_eq_wall']-by_cell['(0,0)']['wall_curve'][2][1]:+.5f}) "
                f"| gap_swa={row['gap_swa_48']:+.5f} pmi={row['pmi_wall_s']:.2f}s wall={row['wall_s_48']:.1f}s fold={row['fold_diff']:.1e}",
                flush=True,
            )
        all_out[str(seed)] = seed_rows

    # Print 2-seed summary table
    print("\n=== 2-SEED MEAN SUMMARY (seeds 17, 29) ===", flush=True)
    for cell in ("(0,0)", "(1,0)", "(0,1)", "(1,1)"):
        r17 = next(x for x in all_out["17"] if x["cell"] == cell)
        r29 = next(x for x in all_out["29"] if x["cell"] == cell)
        b17 = next(x for x in all_out["17"] if x["cell"] == "(0,0)")
        b29 = next(x for x in all_out["29"] if x["cell"] == "(0,0)")
        m_raw = 0.5 * (r17["unseen_raw_48"] + r29["unseen_raw_48"])
        m_swa = 0.5 * (r17["unseen_swa_48"] + r29["unseen_swa_48"])
        m_best = 0.5 * (r17["unseen_best_48"] + r29["unseen_best_48"])
        m_wall = 0.5 * (r17["unseen_eq_wall"] + r29["unseen_eq_wall"])
        m_gap = 0.5 * (r17["gap_swa_48"] + r29["gap_swa_48"])
        b_raw = 0.5 * (b17["unseen_raw_48"] + b29["unseen_raw_48"])
        b_swa = 0.5 * (b17["unseen_swa_48"] + b29["unseen_swa_48"])
        b_wall = 0.5 * (b17["unseen_eq_wall"] + b29["unseen_eq_wall"])
        print(
            f"  {cell}: mean_raw48={m_raw:.5f} ({m_raw-b_raw:+.5f}) | mean_swa48={m_swa:.5f} ({m_swa-b_swa:+.5f}) "
            f"| mean_best48={m_best:.5f} | mean_eq_wall={m_wall:.5f} ({m_wall-b_wall:+.5f}) | mean_gap_swa={m_gap:+.5f}",
            flush=True,
        )

    out_json = "/workspace/ablation_vesmear_pmi_oinit/results_2x2.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"[done] saved {out_json} in {time.perf_counter()-t_global:.1f}s", flush=True)


if __name__ == "__main__":
    main()
