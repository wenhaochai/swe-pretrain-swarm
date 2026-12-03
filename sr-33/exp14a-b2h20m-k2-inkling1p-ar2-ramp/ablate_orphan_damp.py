"""Controlled 4-arm x 2-seed unseen-repo ablation on /data/train for ctx_warmup & orphan_damp.

Compares mid-document window prefix handling under Exact Proportional Window Sampling:
  - A0_warm25     : ctx_warmup = T // 4 (25% hard-zeroed, exact current exp12/exp13 at 32K -> 8192)
  - A1_damp042    : ctx_warmup = T // 256 (128 at 32K) + constant orphan_scale=0.42 on [warm, T // 8)
  - A2_ramp25_100 : ctx_warmup = T // 256 + smooth linear ramp 0.25 -> 1.00 on [warm, T // 8)
  - A3_nodamp     : ctx_warmup = T // 256 + orphan_scale=1.00 (no damping)

Strictly reads /data/train ONLY (never /data/dev); evaluates on disjoint unseen repos.
"""
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

RECIPE_DIR = "/workspace/exp13_k_inkling1p_groupb/recipe"
sys.path.insert(0, RECIPE_DIR)
import model as M
import atomic_tagger as AT
import groupb_data as GB


def load_real_train_subset(max_docs: int = 320, min_len: int = 1600):
    import gzip
    train_dir = "/data/train"
    src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
    meta_path = os.path.join(train_dir, "sessions.jsonl.gz")

    # Select long trajectories (> min_len) across diverse repos so mid-doc windows dominate
    repo_docs = {}
    with gzip.open(meta_path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= len(src_offs):
                break
            lo, hi = int(src_offs[i, 0]), int(src_offs[i, 1])
            if hi - lo < min_len:
                continue
            m = json.loads(line)
            repo = str(m.get("repo") or m.get("repository") or f"r{i}")
            repo_docs.setdefault(repo, []).append((i, lo, hi))
            if sum(len(v) for v in repo_docs.values()) >= max_docs * 3 and len(repo_docs) >= 36:
                break

    repos = sorted(repo_docs.keys())
    assert len(repos) >= 24, f"Need >=24 repos, got {len(repos)}"
    # Disjoint repo split: last 10 repos held out as strictly unseen validation repos
    val_repos = set(repos[-10:])
    tr_repos = set(repos[:-10])

    src_tok_path = M.resolve_tokenizer_path("/data/tokenizer.json", "")
    from tokenizers import Tokenizer
    src_tok = Tokenizer.from_file(src_tok_path)

    # Pick up to 160 train docs and 48 unseen-repo val docs (capped at 4096 src toks each for fast CPU run)
    sel_tr, sel_va = [], []
    for r in sorted(tr_repos):
        for item in repo_docs[r][:8]:
            sel_tr.append(item)
            if len(sel_tr) >= 160:
                break
        if len(sel_tr) >= 160:
            break
    for r in sorted(val_repos):
        for item in repo_docs[r][:6]:
            sel_va.append(item)
            if len(sel_va) >= 48:
                break
        if len(sel_va) >= 48:
            break

    # Build a small CopyTikTok (V=1024) strictly on train docs (matching real pipeline!)
    tr_texts = [src_tok.decode(src_toks[lo:min(hi, lo + 3072)].tolist(), skip_special_tokens=False) for _, lo, hi in sel_tr]
    va_texts = [src_tok.decode(src_toks[lo:min(hi, lo + 3072)].tolist(), skip_special_tokens=False) for _, lo, hi in sel_va]

    # Fast byte-BPE fit via tokenizers on tr_texts
    from tokenizers import models, trainers, pre_tokenizers, decoders
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=1024,
        special_tokens=["<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
    )
    bpe.train_from_iterator(tr_texts[:100], trainer=trainer)

    eos_id = int(bpe.token_to_id("<|end_of_text|>"))
    bos_id = int(bpe.token_to_id("<|begin_of_text|>"))
    V = bpe.get_vocab_size()
    # Per-token byte length table
    pb_lens = np.ones(V, dtype=np.int32)
    for tid in range(V):
        s = bpe.decode([tid], skip_special_tokens=False)
        pb_lens[tid] = max(1, len(s.encode("utf-8")))

    import re
    tc_re = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
    arg_re = re.compile(r'"arguments"\s*:\s*(\{.*?\}|".*?")', re.DOTALL)

    def encode_split(texts):
        all_ids = []
        all_cats = []
        offs = []
        for txt in texts:
            enc = bpe.encode(txt)
            ids = enc.ids
            offsets = enc.offsets
            if len(ids) < 640:
                continue
            cats_np = np.ones(len(ids), dtype=np.uint8)
            arg_spans = []
            for m in tc_re.finditer(txt):
                sub = txt[m.start():m.end()]
                am = arg_re.search(sub)
                if am:
                    arg_spans.append((m.start() + am.start(1), m.start() + am.end(1)))
                else:
                    arg_spans.append((m.start(), m.end()))
            if arg_spans:
                si = 0
                for ti, (c0, c1) in enumerate(offsets):
                    while si < len(arg_spans) and arg_spans[si][1] <= c0:
                        si += 1
                    if si < len(arg_spans) and c1 > arg_spans[si][0] and c0 < arg_spans[si][1]:
                        cats_np[ti] = 6
            lo = len(all_ids)
            all_ids.extend(ids)
            all_cats.extend(cats_np.tolist())
            hi = len(all_ids)
            offs.append((lo, hi))
        return (
            np.asarray(all_ids, dtype=np.int64),
            np.asarray(all_cats, dtype=np.uint8),
            np.asarray(offs, dtype=np.int64),
        )

    tr_ids, tr_cats, tr_offs = encode_split(tr_texts)
    va_ids, va_cats, va_offs = encode_split(va_texts)
    arg_frac_tr = float(((tr_cats == 6) | (tr_cats == 7)).mean())
    arg_frac_va = float(((va_cats == 6) | (va_cats == 7)).mean())
    print(
        f"Loaded /data/train split: tr_docs={len(tr_offs)} ({len(tr_ids)/1e3:.1f}K toks, args={100*arg_frac_tr:.1f}%), "
        f"unseen_val_docs={len(va_offs)} ({len(va_ids)/1e3:.1f}K toks, args={100*arg_frac_va:.1f}%), V={V}",
        flush=True,
    )
    return (tr_ids, tr_cats, tr_offs), (va_ids, va_cats, va_offs), pb_lens, V, bos_id, eos_id


def make_arm_batches(tr_ids, tr_cats, tr_offs, T, B, arm, rng):
    S = T // 2
    warm_25 = T // 4
    warm_min = max(2, T // 256)
    orphan_end = T // 8

    # Build proportional window pool across all long docs
    doc_windows = []
    for di in range(len(tr_offs)):
        lo, hi = int(tr_offs[di, 0]), int(tr_offs[di, 1])
        n = hi - lo
        if n <= T:
            doc_windows.append([(lo, hi, False)])
            continue
        n_win = (n - T + S - 1) // S + 1
        wins = []
        for w in range(n_win):
            if w == 0:
                wins.append((lo, lo + T, False))
            elif w == n_win - 1:
                wins.append((hi - T, hi, True))
            else:
                wins.append((lo + w * S, lo + w * S + T, True))
        doc_windows.append(wins)

    def sample_batch():
        ids_b = np.full((B, T), 0, dtype=np.int64)
        w_b = np.zeros((B, T), dtype=np.float32)
        for bi in range(B):
            di = int(rng.integers(0, len(doc_windows)))
            wins = doc_windows[di]
            # Exact Proportional Window Sampling (alpha=0.15) on arg tokens
            if len(wins) > 1:
                scs = np.array(
                    [int(((tr_cats[a:b] == 6) | (tr_cats[a:b] == 7)).sum()) for (a, b, _) in wins],
                    dtype=np.float64,
                )
                probs = scs + 0.15 * max(1.0, float(scs.mean()))
                probs /= probs.sum()
                wi = int(rng.choice(len(wins), p=probs))
            else:
                wi = 0
            a, b, is_mid = wins[wi]
            L = b - a
            ids_b[bi, :L] = tr_ids[a:b]
            c = tr_cats[a:b]
            # Category weights matching exp12/13 (args=1.0, asst/ctx=0.25)
            wm = np.where((c == 6) | (c == 7), 1.0, np.where(c > 0, 0.25, 0.0)).astype(np.float32)
            if is_mid:
                if arm == "A0_warm25":
                    wm[:warm_25] = 0.0
                elif arm == "A1_damp042":
                    wm[:warm_min] = 0.0
                    wm[warm_min:orphan_end] *= 0.42
                elif arm == "A2_ramp25_100":
                    wm[:warm_min] = 0.0
                    span = max(1, orphan_end - warm_min)
                    ramp = np.linspace(0.25, 1.0, span, dtype=np.float32)
                    wm[warm_min:orphan_end] *= ramp
                elif arm == "A3_nodamp":
                    wm[:warm_min] = 0.0
            w_b[bi, :L] = wm
        return torch.from_numpy(ids_b), torch.from_numpy(w_b)

    return sample_batch


@torch.no_grad()
def eval_unseen_args_bpb(mdl, va_ids, va_cats, va_offs, pb_lens, T, eos_id):
    mdl.eval()
    S = T // 2
    tot_nll = 0.0
    tot_bytes = 0
    for di in range(len(va_offs)):
        lo, hi = int(va_offs[di, 0]), int(va_offs[di, 1])
        n = hi - lo
        pos = 0
        prev_end = 0
        while pos < n:
            end = min(n, pos + T)
            L = end - pos
            ids = torch.from_numpy(va_ids[lo + pos:lo + end].copy()).view(1, L)
            cu, mx = M.doc_boundaries(ids, eos_id=eos_id)
            h = mdl.hidden(ids.view(-1), cu, mx)
            z = F.linear(h.float(), mdl.lm_head.weight.float(), mdl.lm_head.bias.float() if mdl.lm_head.bias is not None else None)
            sf = max(1, prev_end - pos)
            if sf < L:
                cats_seg = va_cats[lo + pos + sf:lo + end]
                arg_rel = np.nonzero((cats_seg == 6) | (cats_seg == 7))[0] + sf
                if len(arg_rel) > 0:
                    p_idx = torch.from_numpy(arg_rel - 1).long()
                    tgt = torch.from_numpy(va_ids[lo + pos + arg_rel].copy()).long()
                    tot_nll += float(F.cross_entropy(z[p_idx], tgt, reduction="sum").item())
                    tot_bytes += int(pb_lens[va_ids[lo + pos + arg_rel]].sum())
            prev_end = end
            if end >= n:
                break
            pos += S
    mdl.train()
    return (tot_nll / math.log(2.0)) / max(1, tot_bytes)


def run_arm(arm, seed, tr_data, va_data, pb_lens, V, eos_id, T=256, B=2, steps=80):
    tr_ids, tr_cats, tr_offs = tr_data
    va_ids, va_cats, va_offs = va_data
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)

    mcfg = dict(M.CONFIG)
    mcfg.update({
        "vocab": V,
        "hidden": 96,
        "inter": 192,
        "layers": 4,
        "heads": 4,
        "kv_heads": 1,
        "head_dim": 24,
        "loop_num_passes": 1,
        "loop_start": 1,
        "loop_end": 3,
        "full_attn_every": 2,
        "full_attn_offset": 1,
        "sliding_window_size": 64,
        "d_rel": 8,
        "rel_extent": 64,
        "fourier_rel_near": 8,
        "fourier_rel_freqs": 4,
        "blex_gate_dim": 16,
        "eos_id": eos_id,
        "use_sublayer_scale": True,
        "use_smear": True,
        "checkpoint_loop": False,
        "seq_len": T,
    })
    mdl = M.Inkling2Mini(mcfg)
    opt = torch.optim.AdamW(mdl.parameters(), lr=4e-3, weight_decay=0.05)
    sampler = make_arm_batches(tr_ids, tr_cats, tr_offs, T, B, arm, rng)

    t0 = time.perf_counter()
    for st in range(steps):
        # WSD 0.78 linear decay matching exp12/13
        frac = st / max(1, steps - 1)
        if frac < 0.05:
            lrm = (frac + 1e-3) / 0.05
        elif frac < 0.22:
            lrm = 1.0
        else:
            lrm = max(0.05, 1.0 - (frac - 0.22) / 0.78)
        for pg in opt.param_groups:
            pg["lr"] = 4e-3 * lrm

        ids_b, w_b = sampler()
        cu, mx = M.doc_boundaries(ids_b, eos_id=eos_id)
        h = mdl.hidden(ids_b.reshape(-1), cu, mx).view(B, T, -1)
        z = F.linear(h[:, :-1].float(), mdl.lm_head.weight.float(), mdl.lm_head.bias.float() if mdl.lm_head.bias is not None else None)
        tgt = ids_b[:, 1:]
        wt = w_b[:, 1:]
        per_tok = F.cross_entropy(z.reshape(-1, V), tgt.reshape(-1), reduction="none").view(B, T - 1)
        loss = (per_tok * wt).sum() / wt.sum().clamp_min(1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()

    bpb = eval_unseen_args_bpb(mdl, va_ids, va_cats, va_offs, pb_lens, T, eos_id)
    dt = time.perf_counter() - t0
    print(f"  [{arm:<14}] seed={seed} unseen_args_bpb={bpb:.5f} ({dt:.1f}s)", flush=True)
    return bpb


if __name__ == "__main__":
    torch.set_num_threads(2)
    tr_data, va_data, pb_lens, V, bos_id, eos_id = load_real_train_subset()
    arms = ["A0_warm25", "A1_damp042", "A2_ramp25_100", "A3_nodamp"]
    results = {a: [] for a in arms}
    for seed in [42, 137, 271]:
        for arm in arms:
            results[arm].append(run_arm(arm, seed, tr_data, va_data, pb_lens, V, eos_id))
    print("\n=== SUMMARY (3-seed CRN on disjoint unseen /data/train repos) ===")
    base = float(np.mean(results["A0_warm25"]))
    for arm in arms:
        m = float(np.mean(results[arm]))
        wins = sum(1 for x, y in zip(results[arm], results["A0_warm25"]) if x < y)
        print(f"  {arm:<14}: mean={m:.5f}  delta={m - base:+.5f}  wins_vs_A0={wins}/3  per_seed={[round(x,5) for x in results[arm]]}")
