"""Controlled 2-Seed 2x2 Factorial Ablation (`use_ve` x `use_smear`) on Real `/data/train` Disjoint Repos.

Evaluates Group A Claim #9816d4b (`Inkling-2-VESmear`) against stock `Inkling 2 Mini` (`(0, 0)`) at:
  1. Equal steps & equal tokens (`S = 48` updates, `18,432` packed tokens),
  2. Equal CPU compute (`time.process_time()` matched to `(0, 0)` at step 44),
  3. Equal wall time (`time.perf_counter()` matched to `(0, 0)` at step 44),
  4. Seen-vs-unseen memorization gap (`unseen_tool_args_bpb - seen_tool_args_bpb`).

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

sys.path.insert(0, "/workspace/exp03_vesmear")
sys.path.append("/task")

from nanotb import bpb as NB
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

import data_pipeline as DP
import model as M
import optim_zero1 as OZ
import train as TR


def extract_intact_agentic_window(full_txt: str, max_chars: int = 2400) -> str | None:
    """Extracts an intact `<tool_response> -> assistant <tool_call><tool_args>` window from a session."""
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
    # Include preceding `<tool_response>` context so both copy (`args_copy`) and synthesis (`args_synth`) fire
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
    for s in train_texts[:4]:
        ids = ctok.encode(s)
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
        # Decode prefix up to 16K source tokens for fast sampling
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

    # Encode and role-tag all 24 train documents with trailing `<eos>` for packed multi-doc batches
    stream_ids = []
    stream_cats = []
    for txt in train_texts:
        ids = np.asarray(ctok.encode(txt), dtype=np.int64)
        cats = tagger.tag_session_slice(ids, 0, len(ids)).astype(np.int64)
        stream_ids.append(np.concatenate([ids, [eos_id]]))
        stream_cats.append(np.concatenate([cats, [0]]))

    # Build S=48 deterministic packed batches (`N=384` tokens/step = `18,432` tokens total)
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
        # Build cu_seqlens splitting at midpoint (`max_seqlen = 192`) AND `<eos>` handled by `doc_boundaries`
        cu = [0, 192, N_batch]
        batches.append((x, y, c_y, valid, cu))

    unseen_eval = prepare_eval_windows(unseen_texts, ctok, eval_L=384)
    seen_eval = prepare_eval_windows(seen_eval_texts, ctok, eval_L=384)
    return {
        "seed": seed,
        "vocab": int(ctok.vocab_size),
        "eos_id": eos_id,
        "batches": batches,
        "unseen_eval": unseen_eval,
        "seen_eval": seen_eval,
        "unseen_ta_bytes": sum(d["ta_bytes"] for d in unseen_eval),
        "seen_ta_bytes": sum(d["ta_bytes"] for d in seen_eval),
    }


def interp_at_budget(pts: list[tuple[float, float]], target_t: float) -> float:
    """Linearly interpolates `(time, bpb)` curve at `target_t`."""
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
    panel, use_ve, use_smear = args_tuple
    torch.set_num_threads(1)
    device = torch.device("cpu")
    seed = int(panel["seed"])
    V_raw = int(panel["vocab"])
    V_pad = ((V_raw + 63) // 64) * 64
    eos_id = int(panel["eos_id"])

    cfg = M.Inkling2VESmear.default_cfg(
        vocab=V_raw,
        padded_vocab=V_pad,
        hidden=96,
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
        use_ve=bool(use_ve),
        use_smear=bool(use_smear),
        smear_dim=24,
        use_surface_embed=True,
        checkpoint_loop=False,
    )
    model = M.Inkling2VESmear(cfg).to(device)
    model.init_weights(seed=seed)
    model.act_dtype = torch.float32

    # Step-0 logit snapshot on batch 0 for step-0 identity check
    x0, _, _, _, cu0 = panel["batches"][0]
    with torch.no_grad():
        h0 = model.hidden(torch.from_numpy(x0), torch.tensor(cu0, dtype=torch.int32), 192)
        lg0 = model.lm_head(h0).float().numpy()

    opt = OZ.ShardedInklingMuonH(model, None, rank=0, world=1, embed_wd=0.0)
    w_lut = torch.tensor(TR.W_CAT_BASE, dtype=torch.float32)

    n_steps = len(panel["batches"])
    eval_milestones = {36, 42, 44, 48}
    cpu_curve = []
    wall_curve = []
    seen_at_end = None
    unseen_at_end = None
    cum_cpu = 0.0
    cum_wall = 0.0

    for step_idx, (x_np, y_np, c_np, val_np, cu_list) in enumerate(panel["batches"], start=1):
        lr_muon, _, _, cd_prog = TR.clock_wsd_schedule(
            step_idx, step_idx / float(n_steps), peak_lr=0.014, warmup_steps=6, wsd_decay=0.30
        )
        lr_adam, _, _, _ = TR.clock_wsd_schedule(
            step_idx, step_idx / float(n_steps), peak_lr=0.005, warmup_steps=6, wsd_decay=0.30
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
        opt.step(lr_muon, lr_adam)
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
                unseen_at_end = u_bpb
                seen_at_end = float(res_s["tool_args_bpb"])

    # Verify fold_surface_rows() bitwise parity at end of training
    model.eval()
    with torch.no_grad():
        pre_fold = model.lm_head(model.hidden(torch.from_numpy(x0), torch.tensor(cu0, dtype=torch.int32), 192)).float()
        model.fold_surface_rows()
        post_fold = model.lm_head(model.hidden(torch.from_numpy(x0), torch.tensor(cu0, dtype=torch.int32), 192)).float()
        fold_diff = float((pre_fold - post_fold).abs().max().item())

    return {
        "cell": f"({int(use_ve)},{int(use_smear)})",
        "use_ve": int(use_ve),
        "use_smear": int(use_smear),
        "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "lg0": lg0,
        "unseen_48": unseen_at_end,
        "seen_48": seen_at_end,
        "gap_48": unseen_at_end - seen_at_end,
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
            res_list = pool.map(run_arm_worker, [(panel, ve, sm) for ve, sm in arms])

        by_cell = {r["cell"]: r for r in res_list}
        lg0_base = by_cell["(0,0)"]["lg0"]
        # Step-44 time of `(0,0)` (`cpu_curve[2]` since milestones are 36, 42, 44, 48)
        ctrl_cpu_44 = by_cell["(0,0)"]["cpu_curve"][2][0]
        ctrl_wall_44 = by_cell["(0,0)"]["wall_curve"][2][0]

        seed_rows = []
        for cell in ("(0,0)", "(1,0)", "(0,1)", "(1,1)"):
            r = by_cell[cell]
            step0_diff = float(np.max(np.abs(r["lg0"] - lg0_base)))
            eq_cpu_bpb = interp_at_budget(r["cpu_curve"], ctrl_cpu_44)
            eq_wall_bpb = interp_at_budget(r["wall_curve"], ctrl_wall_44)
            row = {
                "cell": cell,
                "params_M": round(r["params_M"], 3),
                "step0_diff": step0_diff,
                "fold_diff": r["fold_diff"],
                "unseen_eq_step": r["unseen_48"],
                "seen_eq_step": r["seen_48"],
                "gap_eq_step": r["gap_48"],
                "unseen_eq_cpu": eq_cpu_bpb,
                "unseen_eq_wall": eq_wall_bpb,
                "cpu_s_48": r["cpu_s_48"],
                "wall_s_48": r["wall_s_48"],
            }
            seed_rows.append(row)
            print(
                f"  {cell}: eq_step={row['unseen_eq_step']:.5f} (Δ={row['unseen_eq_step']-by_cell['(0,0)']['unseen_48']:+.5f}) "
                f"| eq_cpu={row['unseen_eq_cpu']:.5f} (Δ={row['unseen_eq_cpu']-by_cell['(0,0)']['cpu_curve'][2][1]:+.5f}) "
                f"| eq_wall={row['unseen_eq_wall']:.5f} (Δ={row['unseen_eq_wall']-by_cell['(0,0)']['wall_curve'][2][1]:+.5f}) "
                f"| seen={row['seen_eq_step']:.5f} gap={row['gap_eq_step']:+.5f} "
                f"| cpu={row['cpu_s_48']:.1f}s wall={row['wall_s_48']:.1f}s fold_diff={row['fold_diff']:.1e}",
                flush=True,
            )
        all_out[str(seed)] = seed_rows

    out_json = "/workspace/ablation_vesmear_2x2/results_2x2.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"[done] saved {out_json} in {time.perf_counter()-t_global:.1f}s", flush=True)


if __name__ == "__main__":
    main()
