"""Train-only exact-length chimeric `/workspace/<org>__<repo>__` invariance (RepoSlug-Equiv).

Inspired by sr-38 (#f55ddda): 97%+ of `/data/train` sessions broadcast their repository slug
`/workspace/<org>__<repo>__1.0` ~80-100x across observations and `<tool_call>`s with 100% exact
CopyTikTok subsequence recall. Across multi-epoch training (epochs 2..5), experts/FFNs can memorize
static `slug -> repo_files` associations that transfer 0% to repository-disjoint unseen repos.

On `epoch >= 1` and before cooldown (`t_frac < 0.78`), replaces every occurrence of a document's
dominant `/workspace/<org>__<repo>` inner token span `(org_part, '__', repo_part)` inside each
packed window with a freshly drawn exact-length chimeric donor `(org_A, '__', repo_B)` harvested
strictly from `/data/train` training docs.

Properties:
  - Exact same token length -> preserves `cu_seqlens`, `cats`, and `<tool_args>` masks bit-exactly.
  - Strictly valid BPE tokenization (`org_A` starts with '/', `dunder_id == '__'`, `repo_B` valid).
  - 100% training-only: `0.000 s` inference overhead and strictly OFF on epoch 0 and cooldown.
"""
from __future__ import annotations

import numpy as np


class RepoSlugEquiv:
    """Fast exact-length chimeric repository-slug replacement bank built strictly from `/data/train`."""

    def __init__(self, tok, toks: np.ndarray, offs: np.ndarray, train_docs: np.ndarray, scan_head: int = 8192):
        self.ws_ids = np.array(
            [i for i, b in enumerate(tok.pb) if b.endswith(b"workspace")],
            dtype=np.int64,
        )
        self.ws_set = set(int(x) for x in self.ws_ids.tolist())
        self.ws_lut = np.zeros(len(tok.pb), dtype=np.bool_)
        if self.ws_ids.size > 0:
            self.ws_lut[self.ws_ids] = True
        # Identify exact "__" token(s) and tokens containing "__"
        self.dunder_exact = set(i for i, b in enumerate(tok.pb) if b == b"__")
        self.dunder_any = set(i for i, b in enumerate(tok.pb) if b"__" in b)
        self.slash_start = set(i for i, b in enumerate(tok.pb) if b.startswith(b"/"))

        # Donor banks indexed by exact token length:
        #   org_bank[L1]  -> list of np.ndarray(L1, int64) (each starts with '/')
        #   repo_bank[L2] -> list of np.ndarray(L2, int64)
        self.org_bank: dict[int, list[np.ndarray]] = {}
        self.repo_bank: dict[int, list[np.ndarray]] = {}
        # Precomputed dominant slug per doc_id: (org_tuple, dunder_id, repo_tuple) or None
        self.doc_slug: dict[int, tuple[tuple[int, ...], int, tuple[int, ...]]] = {}

        if not self.ws_set or not self.dunder_exact:
            return

        org_seen: dict[int, set[tuple[int, ...]]] = {}
        repo_seen: dict[int, set[tuple[int, ...]]] = {}

        # Scan head of every train doc (fast O(1) LUT: ~0.5s for 48k docs)
        for d in train_docs:
            d_i = int(d)
            s0, s1 = int(offs[d_i, 0]), int(offs[d_i, 1])
            hi = min(s1, s0 + int(scan_head))
            if hi - s0 < 8:
                continue
            seg = toks[s0:hi]
            # Fast O(1) LUT locate of ws_ids inside seg
            hits = np.nonzero(self.ws_lut[seg])[0]
            if hits.size == 0:
                continue
            best_counts: dict[tuple[tuple[int, ...], int, tuple[int, ...]], int] = {}
            seg_len = int(seg.shape[0])
            for pos in hits.tolist():
                if pos + 4 >= seg_len:
                    continue
                first_t = int(seg[pos + 1])
                if first_t not in self.slash_start:
                    continue
                # Find first exact "__" and next "__"-containing token within +16 tokens
                mid_j = -1
                end_j = -1
                lim = min(seg_len, pos + 18)
                for j in range(pos + 2, lim):
                    tj = int(seg[j])
                    if mid_j < 0:
                        if tj in self.dunder_exact:
                            mid_j = j
                    else:
                        if tj in self.dunder_any:
                            end_j = j
                            break
                if mid_j > pos + 1 and end_j > mid_j + 1:
                    L1 = mid_j - (pos + 1)
                    L2 = end_j - (mid_j + 1)
                    if 1 <= L1 <= 8 and 1 <= L2 <= 8:
                        org_t = tuple(int(x) for x in seg[pos + 1:mid_j])
                        rep_t = tuple(int(x) for x in seg[mid_j + 1:end_j])
                        key = (org_t, int(seg[mid_j]), rep_t)
                        best_counts[key] = best_counts.get(key, 0) + 1
            if best_counts:
                dom = max(best_counts.items(), key=lambda kv: kv[1])[0]
                self.doc_slug[d_i] = dom
                org_t, _, rep_t = dom
                L1, L2 = len(org_t), len(rep_t)
                s1_set = org_seen.setdefault(L1, set())
                if org_t not in s1_set:
                    s1_set.add(org_t)
                    self.org_bank.setdefault(L1, []).append(np.array(org_t, dtype=np.int64))
                s2_set = repo_seen.setdefault(L2, set())
                if rep_t not in s2_set:
                    s2_set.add(rep_t)
                    self.repo_bank.setdefault(L2, []).append(np.array(rep_t, dtype=np.int64))

    def summary(self) -> dict:
        return {
            "n_docs_with_slug": len(self.doc_slug),
            "n_org_donors": sum(len(v) for v in self.org_bank.values()),
            "n_repo_donors": sum(len(v) for v in self.repo_bank.values()),
            "org_lens": sorted(self.org_bank.keys()),
            "repo_lens": sorted(self.repo_bank.keys()),
        }

    def apply_inplace(self, seg_ids: np.ndarray, doc_id: int, rng: np.random.Generator) -> int:
        """Replace all exact occurrences of `doc_id`'s dominant `/workspace/<org>__<repo>` span in `seg_ids`."""
        dom = self.doc_slug.get(int(doc_id))
        if dom is None:
            return 0
        org_t, dunder_id, rep_t = dom
        L1, L2 = len(org_t), len(rep_t)
        orgs = self.org_bank.get(L1)
        reps = self.repo_bank.get(L2)
        if not orgs or not reps or (len(orgs) < 2 and len(reps) < 2):
            return 0

        # Draw chimeric donor distinct from original
        new_org = orgs[int(rng.integers(0, len(orgs)))]
        if len(orgs) >= 2 and tuple(new_org.tolist()) == org_t:
            new_org = orgs[(int(rng.integers(0, len(orgs) - 1)) + 1) % len(orgs)]
        new_rep = reps[int(rng.integers(0, len(reps)))]
        if len(reps) >= 2 and tuple(new_rep.tolist()) == rep_t:
            new_rep = reps[(int(rng.integers(0, len(reps) - 1)) + 1) % len(reps)]

        orig_span = np.array((*org_t, dunder_id, *rep_t), dtype=np.int64)
        new_span = np.concatenate([new_org, np.array([dunder_id], dtype=np.int64), new_rep])
        L_tot = int(orig_span.shape[0])

        hits = np.nonzero(self.ws_lut[seg_ids])[0]
        if hits.size == 0:
            return 0
        n_rep = 0
        seg_len = int(seg_ids.shape[0])
        for pos in hits.tolist():
            a = pos + 1
            b = a + L_tot
            if b <= seg_len and np.array_equal(seg_ids[a:b], orig_span):
                seg_ids[a:b] = new_span
                n_rep += 1
        return n_rep
