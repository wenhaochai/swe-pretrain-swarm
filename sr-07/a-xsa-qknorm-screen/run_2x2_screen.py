"""Preregistered Group A (#9ffb11f) 2-seed, repo-disjoint 2x2 factorial on real /data/train sessions:
Factors:
  - xsa_v in {0, 1}: Exclusive Self-Attention (Zhai et al. 2026, arXiv:2603.09078) on unit-RMS values
  - global_qknorm in {0, 1}: Unit-RMS QK-Norm vs ceiling-only l2_clip on global full-context visits
Control (0, 0): Laplace-32K Inkling 2 Mini (exact 12L -> 24-visit [3+3x6+3] topology, GQA=3).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import concurrent.futures as cf
import gzip
import json
import math
import sys
import tempfile
import time
import numpy as np
import torch

torch.set_num_threads(1)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if "/task" not in sys.path:
    sys.path.append("/task")

import count_init as CI
import lexical as LX
import model as M
import optim_zero1 as OZ
from nanotb.appl import decode_offsets
from nanotb.bpb import causal_check, stateless_probe_check, stateless_probe_init, token_bits
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers


def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_train_only_copy_tiktok(train_texts: list[str], target_vocab: int = 4096) -> M.CopyTikTok:
    specials = [
        "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
        "<|eot_id|>", "<|eom_id|>", "<think>", "</think>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    ]
    chunks = []
    for s in train_texts:
        sc = s
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])

    n_bpe = max(256, int(target_vocab) - len(specials))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(M.ISO_HOMO_COPY_BPE_PAT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe, min_frequency=2, special_tokens=[], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
    rt = json.loads(tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    ctok = M.CopyTikTok(
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )
    for s in train_texts[:6]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
    return ctok


def load_repo_pool(max_repos: int = 120):
    """Stream /data/train/sessions.jsonl.gz and collect 1 canonical post-system turn-aligned crop per distinct repo_key."""
    by_repo = {}
    eot = "<|eot_id|>"
    bot = "<|begin_of_text|>"
    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rk = r.get("repo_key") or r.get("repo") or ""
            if not rk or rk in by_repo:
                continue
            txt = r["text"]
            p0 = txt.find(eot)
            if p0 < 0:
                continue
            u_start = p0 + len(eot)
            pos = u_start
            best = None
            while True:
                p = txt.find(eot, pos)
                if p < 0 or (p + len(eot) - u_start) > 4500:
                    break
                best = p + len(eot)
                pos = best
            if best is None:
                continue
            sub = bot + txt[u_start:best]
            if len(sub) < 1200:
                continue
            spans = assistant_spans(sub)
            tcs = tool_call_spans(sub, spans)
            ags = tool_args_spans(sub, tcs)
            ab = span_bytes(sub, ags) if ags else 0
            if ab < 180:
                continue
            by_repo[rk] = {"id": r["id"], "repo_key": rk, "text": sub, "arg_bytes": ab}
            if len(by_repo) >= max_repos:
                break
    return list(by_repo.values())


def prepare_eval_sessions(eval_recs: list[dict], ctok: M.CopyTikTok) -> tuple[list[dict], list[int]]:
    """Run exact judge Phase-1 offset decoding (`nanotb.appl.decode_offsets`) once per seed."""
    dummy_wrap = M._M(M.Inkling2Mini(dict(M.CONFIG, vocab=ctok.vocab_size, layers=3, loop_start=1, loop_end=2,
                                          n_layers_per_attn_res_block=1, hidden=32, inter=64, heads=2, kv_heads=1,
                                          head_dim=16, loop_gate_rank=4)), ctok, torch.device("cpu"), 256)
    prepared = []
    probe_ids = []
    for r in eval_recs:
        txt = r["text"]
        ids = list(ctok.encode(txt))
        assert ctok.decode(ids) == txt, f"Roundtrip failed on {r['id']}"
        off = decode_offsets(dummy_wrap, ids, txt)
        assert off is not None and len(off) == len(ids), f"decode_offsets failed on {r['id']}"
        spans = assistant_spans(txt)
        tcs = tool_call_spans(txt, spans)
        ags = tool_args_spans(txt, tcs)
        mo = model_output_mask(txt, off, spans)
        mt = mo & model_output_mask(txt, off, tcs) if tcs else np.zeros(len(ids), bool)
        ma = mt & model_output_mask(txt, off, ags) if ags else np.zeros(len(ids), bool)
        mb = span_bytes(txt, spans)
        ab = span_bytes(txt, ags)
        prepared.append({"id": r["id"], "repo_key": r["repo_key"], "ids": ids, "mo": mo, "ma": ma, "mb": mb, "ab": ab})
        if len(ids) > len(probe_ids):
            probe_ids = ids
    return prepared, probe_ids


def run_single_arm(payload: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    t_start = time.perf_counter()
    dev = torch.device("cpu")

    seed = int(payload["seed"])
    xsa_v = bool(payload["xsa_v"])
    global_qknorm = bool(payload["global_qknorm"])
    tok_path = payload["tok_path"]
    prepared_eval = payload["prepared_eval"]
    probe_ids = payload["probe_ids"]
    batches_np = payload["batches_np"]   # [steps, B, T+1]
    surf_rows = payload["surf_rows"]
    ci_cpu = payload["ci_cpu"]
    steps = batches_np.shape[0]
    B, Tp1 = batches_np.shape[1], batches_np.shape[2]
    T = Tp1 - 1
    eval_ctx = int(payload.get("eval_ctx", 512))

    ctok = M.CopyTikTok.load(tok_path)
    V = ctok.vocab_size
    eos_id = ctok.eos_id

    cfg = dict(
        M.CONFIG,
        vocab=V,
        eos_id=eos_id,
        hidden=96,
        inter=256,
        layers=12,
        loop_start=3,
        loop_end=9,
        loop_num_passes=3,
        n_layers_per_attn_res_block=3,
        heads=6,
        kv_heads=2,
        head_dim=16,
        qk_l2_clip_threshold=2.0 * math.sqrt(16.0),
        sliding_window_size=64,
        rel_extent=64,
        seq_len=eval_ctx,
        loop_gate_rank=8,
        laplace_32k=True,
        kv_head_dilate=False,
        xsa_v=xsa_v,
        global_qknorm=global_qknorm,
        checkpoint_loop=False,
        emb_drop=0.0,
    )

    torch.manual_seed(seed)
    model = M.Inkling2Mini(cfg)
    model.init_weights(seed)
    model.attach_surface_rows(surf_rows)
    if ci_cpu is not None:
        CI.install(model.embed.weight, model.lm_head.weight, ci_cpu, special_ids=ctok.special_tokens.values())

    opt = OZ.ShardedInklingMuonH(model, rank=0, world=1, emb_wd=0.0, mom_warm_steps=8)
    model.train()

    losses = []
    warmup = 4
    decay_start = int(0.70 * steps)
    peak_muon_lr = 0.018
    peak_adam_lr = 0.0025

    for st in range(steps):
        if st < warmup:
            mult = float(st + 1) / float(warmup)
            cd_frac = 0.0
        elif st < decay_start:
            mult = 1.0
            cd_frac = 0.0
        else:
            cd_frac = float(st - decay_start + 1) / float(max(1, steps - decay_start))
            mult = max(0.05, 1.0 - 0.95 * cd_frac)

        batch_t = torch.from_numpy(batches_np[st]).long()
        x = batch_t[:, :T].contiguous()
        y = batch_t[:, 1:T + 1].contiguous()

        opt.zero_grads()
        cu, mx = M.doc_boundaries(x, eos_id=eos_id)
        h = model.hidden(x.reshape(-1), cu, mx)
        logits = model.lm_head(h)
        loss = torch.nn.functional.cross_entropy(logits, y.reshape(-1))
        loss.backward()
        opt.step(peak_muon_lr * mult, peak_adam_lr * mult, model.lm_head.weight.grad, [], mom_cd_frac=cd_frac)
        opt.sync_fp32_to_model()
        losses.append(float(loss.item()))

    train_s = time.perf_counter() - t_start

    # Export & reload pure static causal LM via official M.load(ckpt_dir, "cpu")
    with tempfile.TemporaryDirectory(prefix=f"exp05_s{seed}_{int(xsa_v)}{int(global_qknorm)}_") as ckpt_dir:
        with open(os.path.join(ckpt_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"model": cfg}, f)
        ctok.save(os.path.join(ckpt_dir, "custom_tok.json"))
        sd = model.export_folded_state_dict()
        torch.save(sd, os.path.join(ckpt_dir, "model.pt"))
        M_eval = M.load(ckpt_dir, dev)

    M_eval.eval()
    probe_slice = probe_ids[:min(len(probe_ids), eval_ctx)]
    probe = stateless_probe_init(M_eval, probe_slice, dev, max_window=eval_ctx)
    bits_out = 0.0
    bytes_out = 0
    bits_args = 0.0
    bytes_args = 0
    per_repo_args_bpb = {}
    for item in prepared_eval:
        b = token_bits(M_eval, item["ids"], dev, max_window=eval_ctx)
        ok = ~np.isnan(b)
        bo = float(b[ok & item["mo"]].sum())
        ba = float(b[ok & item["ma"]].sum())
        bits_out += bo
        bytes_out += int(item["mb"])
        bits_args += ba
        bytes_args += int(item["ab"])
        if item["ab"] > 0:
            per_repo_args_bpb[item["repo_key"]] = ba / float(item["ab"])

    st_res = stateless_probe_check(M_eval, probe, dev)
    c_res = causal_check(M_eval, probe_slice[:min(len(probe_slice), 256)], dev, seed=seed + 77, max_window=eval_ctx)

    return {
        "seed": seed,
        "xsa_v": int(xsa_v),
        "global_qknorm": int(global_qknorm),
        "bpb_tool_args": bits_args / max(1, bytes_args),
        "bpb_output": bits_out / max(1, bytes_out),
        "bytes_args": bytes_args,
        "bytes_out": bytes_out,
        "final_train_loss": losses[-1],
        "mean_last4_loss": float(np.mean(losses[-4:])),
        "causal_ok": bool(c_res["ok"]),
        "causal_max_diff": float(c_res["max_diff"]),
        "stateless_ok": bool(st_res["ok"]),
        "stateless_max_diff": float(st_res["max_diff"]),
        "train_s": train_s,
        "total_s": time.perf_counter() - t_start,
        "per_repo_args_bpb": per_repo_args_bpb,
    }


def main():
    t0 = time.perf_counter()
    pool = load_repo_pool(max_repos=120)
    print(f"[setup] Loaded {len(pool)} distinct repos from /data/train ({time.perf_counter()-t0:.2f}s)", flush=True)

    T = 256
    B = 2
    STEPS = 28
    SEEDS = (101, 202)
    all_results = []

    with tempfile.TemporaryDirectory(prefix="exp05_screen_work_") as work_dir:
        for seed in SEEDS:
            t_s0 = time.perf_counter()
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(pool))
            eval_recs = [pool[int(i)] for i in perm[:16]]
            train_recs = [pool[int(i)] for i in perm[16:]]

            eval_repos = {r["repo_key"] for r in eval_recs}
            train_repos = {r["repo_key"] for r in train_recs}
            assert eval_repos.isdisjoint(train_repos), "REPO OVERLAP DETECTED!"

            tok_path = os.path.join(work_dir, f"tok_s{seed}.json")
            ctok = build_train_only_copy_tiktok([r["text"] for r in train_recs], target_vocab=4096)
            ctok.save(tok_path)
            prepared_eval, probe_ids = prepare_eval_sessions(eval_recs, ctok)

            stream_chunks = []
            for r in train_recs:
                ids = ctok.encode(r["text"])
                stream_chunks.append(np.asarray(ids + [ctok.eos_id], dtype=np.int64))
            flat_train = np.concatenate(stream_chunks)

            _, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
            surf_rows = LX.surface_rows(ctok.pb, canon_lut, ctok.special_tokens.values())
            ci_offs = np.array([[0, len(flat_train)]], dtype=np.int64)
            ci_pairs = CI.sample_pairs(flat_train, ci_offs, set(), ctok.vocab_size, seed=seed + 2026,
                                       limit=min(1 << 16, len(flat_train) - 1), window=256)
            ci_cpu = CI.factors(ci_pairs, ctok.vocab_size, rank=16, seed=seed + 2027, device="cpu")

            tc_id = ctok.special_tokens.get("<tool_call>", -1)
            tc_pos = np.flatnonzero(flat_train == tc_id)
            batches = np.empty((STEPS, B, T + 1), dtype=np.int64)
            max_start = len(flat_train) - (T + 1)
            for st in range(STEPS):
                for b in range(B):
                    if len(tc_pos) > 0 and (b % 2 == 0):
                        anchor = int(tc_pos[int(rng.integers(0, len(tc_pos)))])
                        lo = max(0, min(max_start, anchor - int(rng.integers(32, T - 32))))
                    else:
                        lo = int(rng.integers(0, max_start + 1))
                    batches[st, b] = flat_train[lo:lo + T + 1]

            print(
                f"\n=== Seed {seed} (prep {time.perf_counter()-t_s0:.1f}s): {len(train_recs)} train repos ({len(flat_train)} toks) | "
                f"{len(eval_recs)} disjoint eval repos ({sum(r['ab'] for r in prepared_eval)} arg bytes) | "
                f"{STEPS} matched steps x ({B}x{T}) ===",
                flush=True,
            )
            arms = [(0, 0), (1, 0), (0, 1), (1, 1)]
            payloads = [
                {
                    "seed": seed,
                    "xsa_v": xv,
                    "global_qknorm": qk,
                    "tok_path": tok_path,
                    "prepared_eval": prepared_eval,
                    "probe_ids": probe_ids,
                    "batches_np": batches,
                    "surf_rows": surf_rows,
                    "ci_cpu": ci_cpu,
                    "eval_ctx": 512,
                }
                for (xv, qk) in arms
            ]
            with cf.ProcessPoolExecutor(max_workers=4) as ex:
                seed_res = list(ex.map(run_single_arm, payloads))

            ctrl = next(r for r in seed_res if r["xsa_v"] == 0 and r["global_qknorm"] == 0)
            for r in seed_res:
                d_args = r["bpb_tool_args"] - ctrl["bpb_tool_args"]
                d_out = r["bpb_output"] - ctrl["bpb_output"]
                wins = sum(
                    1 for rk, v in r["per_repo_args_bpb"].items()
                    if v < ctrl["per_repo_args_bpb"][rk]
                )
                n_s = len(r["per_repo_args_bpb"])
                print(
                    f"  seed={seed} (xsa_v={r['xsa_v']}, global_qknorm={r['global_qknorm']}): "
                    f"bpb_tool_args={r['bpb_tool_args']:.5f} (Δ={d_args:+.5f}, repo_wins={wins}/{n_s}) | "
                    f"bpb_out={r['bpb_output']:.5f} (Δ={d_out:+.5f}) | "
                    f"loss={r['mean_last4_loss']:.4f} | "
                    f"causal={r['causal_max_diff']:.1e} stateless={r['stateless_max_diff']:.1e} | "
                    f"train={r['train_s']:.1f}s total={r['total_s']:.1f}s",
                    flush=True,
                )
            all_results.extend(seed_res)

    print("\n=== TWO-SEED SUMMARY (vs (0, 0) Laplace-32K Control) ===", flush=True)
    by_arm = {}
    for r in all_results:
        by_arm.setdefault((r["xsa_v"], r["global_qknorm"]), []).append(r)
    ctrl_by_seed = {r["seed"]: r for r in by_arm[(0, 0)]}
    summary = {}
    for arm, rs in by_arm.items():
        deltas = [r["bpb_tool_args"] - ctrl_by_seed[r["seed"]]["bpb_tool_args"] for r in rs]
        means = float(np.mean([r["bpb_tool_args"] for r in rs]))
        mean_d = float(np.mean(deltas))
        both_win = all(d < 0.0 for d in deltas)
        promote = both_win and (mean_d <= -0.004)
        summary[f"{arm[0]}_{arm[1]}"] = {
            "arm": list(arm),
            "seed_bpb_tool_args": {str(r["seed"]): r["bpb_tool_args"] for r in rs},
            "seed_deltas": {str(r["seed"]): r["bpb_tool_args"] - ctrl_by_seed[r["seed"]]["bpb_tool_args"] for r in rs},
            "mean_bpb_tool_args": means,
            "mean_delta_bpb_tool_args": mean_d,
            "both_seeds_negative": both_win,
            "passes_preregistered_gate": promote,
        }
        print(
            f"  arm={arm}: mean_bpb_args={means:.5f} | seed_deltas={[round(d, 5) for d in deltas]} | "
            f"mean_Δ={mean_d:+.5f} | both_neg={both_win} | PROMOTE={promote}",
            flush=True,
        )
    out_json = os.path.join(HERE, "screen_2x2_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"results": all_results, "summary": summary}, f, indent=2)
    print(f"[done] Saved full receipts to {out_json} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
