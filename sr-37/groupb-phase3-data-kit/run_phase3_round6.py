"""Round-6 CRN-paired Breadth & Zero-Repeat Session-Deck Ablation on 1-pass Inkling 2 Mini (T=512).

Tests three zero-hardcoding data-ordering/breadth upgrades directly on top of V2_sweet_w48 (3/3 static #1):
  - W1_T512_norepeat_deck  : Without-replacement shuffled epoch deck; best-of-K pops K candidates
                             and returns the K-1 losers to the deck so EVERY doc is visited before repeats.
  - W2_T512_seen_decay     : Soft novelty-discounted best-of-K: score = arg_dens / (1 + 0.5 * seen[doc]).
  - W3_T512_intra_doc_best3: Zero-skip without-replacement epoch deck (1 doc per draw) + intra-doc
                             best-of-K random window offsets inside that doc (100% repo/doc breadth!).
"""

import multiprocessing as mp
import pickle
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/group_b_phase3")
import run_phase3_round4 as R4
from run_phase3_round5 import SWEET_W48


class _EpochDeck:
    """Shuffled without-replacement index deck that supports returning unselected candidates."""

    def __init__(self, n: int, rng: np.random.Generator):
        self.n = max(1, int(n))
        self.rng = rng
        self.buf = list(rng.permutation(self.n).tolist())

    def _refill(self):
        self.buf = list(self.rng.permutation(self.n).tolist())

    def pop_one(self) -> int:
        if not self.buf:
            self._refill()
        return self.buf.pop()

    def pop_k(self, k: int):
        out = []
        seen = set()
        for _ in range(max(1, k)):
            if not self.buf:
                self._refill()
            idx = self.buf.pop()
            if idx in seen and self.buf:
                self.buf.insert(0, idx)
                idx = self.buf.pop()
            seen.add(idx)
            out.append(idx)
        return out

    def return_losers(self, losers):
        for idx in losers:
            pos = int(self.rng.integers(0, len(self.buf) + 1)) if self.buf else 0
            self.buf.insert(pos, idx)


def _crop_doc_window(doc, rng, T: int):
    L = len(doc["ids"])
    s = int(rng.integers(0, max(1, L - T)))
    seq = doc["ids"][s : s + T + 1]
    cat = doc["cat"][s : s + T + 1]
    dens = float(((cat[1:] == 6) | (cat[1:] == 7)).mean())
    return seq, cat, dens


def _run_w123(task):
    name, seed, mode = task
    ts = time.time()
    train_docs = R4._G_DATA["train"]
    val_docs = R4._G_DATA["val"]
    gold7_docs = R4._G_DATA["pools"]["gold7_bal"]
    steps, B, T = 180, 1, 512
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 30000)
    # Use independent RNG for deck shuffles so extra/primary coin flips match V2 CRN stream
    deck_rng = np.random.default_rng(seed + 90000)
    train_deck = _EpochDeck(len(train_docs), deck_rng)
    extra_deck = _EpochDeck(len(gold7_docs), deck_rng)
    seen_train = np.zeros(len(train_docs), dtype=np.int32)
    seen_extra = np.zeros(len(gold7_docs), dtype=np.int32)

    model = R4.Inkling1PassMini(vocab=4096, d=96, n_layers=4, n_heads=4, win=64)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, betas=(0.9, 0.95), weight_decay=0.05)

    arg_toks = 0
    tot_toks = 0
    w67_sum = 0.0
    wtot_sum = 0.0
    train_hits = np.zeros(len(train_docs), dtype=np.int32)
    extra_hits = np.zeros(len(gold7_docs), dtype=np.int32)

    for step in range(steps):
        frac = step / float(steps)
        if frac < 0.10:
            lr_m = (step + 1) / float(max(1, int(0.10 * steps)))
        elif frac < 0.70:
            lr_m = 1.0
        else:
            lr_m = max(0.05, 1.0 - 0.95 * (frac - 0.70) / 0.30)
        for pg in opt.param_groups:
            pg["lr"] = 4e-3 * lr_m
        k_cur = 3 if frac < 0.70 else 1
        if frac < 0.70:
            pe = 0.50
        elif frac < 0.85:
            pe = 0.50 * (1.0 - (frac - 0.70) / 0.15)
        else:
            pe = 0.0
        use_extra = (pe > 0.0 and rng.random() < pe)
        docs_cur = gold7_docs if use_extra else train_docs
        deck_cur = extra_deck if use_extra else train_deck
        seen_cur = seen_extra if use_extra else seen_train
        hits_cur = extra_hits if use_extra else train_hits

        if mode == "norepeat_deck":
            cand_idxs = deck_cur.pop_k(k_cur)
            best_i = -1
            best_sc = -1.0
            best_win = None
            for ci in cand_idxs:
                seq, cat, dens = _crop_doc_window(docs_cur[ci], rng, T)
                if dens > best_sc:
                    best_sc = dens
                    best_i = ci
                    best_win = (seq, cat)
            losers = [ci for ci in cand_idxs if ci != best_i]
            deck_cur.return_losers(losers)
            hits_cur[best_i] += 1
            seq, cat = best_win
        elif mode == "seen_decay":
            best_i = -1
            best_sc = -1.0
            best_win = None
            for _ in range(k_cur):
                ci = int(rng.integers(0, len(docs_cur)))
                seq, cat, dens = _crop_doc_window(docs_cur[ci], rng, T)
                sc = dens / (1.0 + 0.5 * float(seen_cur[ci]))
                if sc > best_sc:
                    best_sc = sc
                    best_i = ci
                    best_win = (seq, cat)
            seen_cur[best_i] += 1
            hits_cur[best_i] += 1
            seq, cat = best_win
        else:  # intra_doc_best3
            di = deck_cur.pop_one()
            best_sc = -1.0
            best_win = None
            for _ in range(k_cur):
                seq, cat, dens = _crop_doc_window(docs_cur[di], rng, T)
                if dens > best_sc:
                    best_sc = dens
                    best_win = (seq, cat)
            hits_cur[di] += 1
            seq, cat = best_win

        xb = torch.from_numpy(seq[:-1].astype(np.int64)).unsqueeze(0)
        yb = torch.from_numpy(seq[1:].astype(np.int64)).unsqueeze(0)
        cb = cat[1:][None, :]
        wb = torch.from_numpy(SWEET_W48[np.minimum(cb, len(SWEET_W48) - 1)].astype(np.float32))

        is_arg = (cb == 6) | (cb == 7)
        arg_toks += int(is_arg.sum())
        tot_toks += int(cb.size)
        wn = wb.numpy()
        w67_sum += float(wn[is_arg].sum())
        wtot_sum += float(wn.sum())

        model.train()
        logits = model(xb)
        per_tok = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), reduction="none").view(B, T)
        loss = (per_tok * wb).sum() / wb.sum().clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    val_m = R4.eval_bpb(model, val_docs, T=T)
    seen_m = R4.eval_bpb(model, train_docs[:24], T=T)
    return {
        "name": name,
        "seed": seed,
        "T": T,
        "unseen_args": val_m["args_bpb"],
        "unseen_synth": val_m["synth_bpb"],
        "unseen_copy": val_m["copy_bpb"],
        "unseen_all": val_m["all_bpb"],
        "seen_args": seen_m["args_bpb"],
        "mem_gap": val_m["args_bpb"] - seen_m["args_bpb"],
        "arg_pct": 100.0 * arg_toks / max(1, tot_toks),
        "w67_share": 100.0 * w67_sum / max(1e-6, wtot_sum),
        "train_cov": float((train_hits > 0).mean()),
        "train_max_hit": int(train_hits.max()),
        "extra_cov": float((extra_hits > 0).mean()),
        "wall": time.time() - ts,
    }


def main():
    seeds = [101, 202, 303]
    tasks = (
        [("W1_T512_norepeat_deck", s, "norepeat_deck") for s in seeds]
        + [("W2_T512_seen_decay", s, "seen_decay") for s in seeds]
        + [("W3_T512_intra_doc_best3", s, "intra_doc_best3") for s in seeds]
    )
    print(f"Running Round-6 CRN Breadth/Zero-Repeat Test W1..W3 ({len(tasks)} runs, 6 workers)...", flush=True)
    with mp.Pool(6, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_w123, tasks))
    for r in res:
        print(
            f"  [s={r['seed']}] {r['name']:24s} args={r['unseen_args']:.5f} all={r['unseen_all']:.5f} "
            f"(syn={r['unseen_synth']:.4f} cpy={r['unseen_copy']:.4f}) "
            f"arg%={r['arg_pct']:4.1f}% cov={100*r['train_cov']:5.1f}%(max={r['train_max_hit']}) "
            f"gap={r['mem_gap']:+.4f} [{r['wall']:.1f}s]",
            flush=True,
        )

    p = "/workspace/group_b_phase3/ablation_round4_results.pkl"
    with open(p, "rb") as f:
        d = pickle.load(f)
    for nm in ("W1_T512_norepeat_deck", "W2_T512_seen_decay", "W3_T512_intra_doc_best3"):
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    v2 = d["V2_T512_sweet_w48"]
    u0 = d["U0_T512_crn_base"]
    print("\n=== ROUND-6 CRN CONTRASTS vs V2_T512_sweet_w48 (3/3 static #1) & U0 ===", flush=True)
    for nm in ("V2_T512_sweet_w48", "W1_T512_norepeat_deck", "W2_T512_seen_decay", "W3_T512_intra_doc_best3"):
        rs = d[nm]
        dv = [rs[i]["unseen_args"] - v2[i]["unseen_args"] for i in range(3)]
        d0 = [rs[i]["unseen_args"] - u0[i]["unseen_args"] for i in range(3)]
        ds = [rs[i]["unseen_synth"] - v2[i]["unseen_synth"] for i in range(3)]
        dc = [rs[i]["unseen_copy"] - v2[i]["unseen_copy"] for i in range(3)]
        dg = [rs[i]["mem_gap"] - v2[i]["mem_gap"] for i in range(3)]
        wv = sum(x < 0 for x in dv)
        print(
            f"  {nm:24s} args={np.mean([x['unseen_args'] for x in rs]):.5f} "
            f"(vs V2:{np.mean(dv):+.5f} {wv}/3 | vs U0:{np.mean(d0):+.5f}) "
            f"syn={np.mean(ds):+.4f} cpy={np.mean(dc):+.4f} gap={np.mean(dg):+.4f} "
            f"arg%={np.mean([x['arg_pct'] for x in rs]):.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
