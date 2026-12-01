"""Group B Pure-Static Anti-Memorization Toolkit (`sr-38/exp06-groupb-antimem`).

Implements zero-eval-overhead anti-memorization mechanisms strictly grounded in `/data/train`
forensics and verified literature (ZERO copy/pointer/copy-mixer/TTA modules):
  1. `RepoSlugEquiv`: Session-consistent exact-length chimeric `/workspace/<orgA>__<repoB>`
     token-subsequence aliasing on `epoch >= 1` (`t < 0.80`), breaking static FFN `slug -> repo`
     memorization while preserving exact token length, `cu_seqlens`, `cats`, and in-context copying.
  2. `SphericalPMAManager`: Active Periodic Model Averaging (ByteDance Seed 2025, arXiv:2505.12082)
     adapted to the Hyperball Frobenius sphere (Su 2026) with live optimizer reload & momentum damping.
  3. `CooldownSWA`: Pure-static late-cooldown weight averaging (Frobenius-sphere preserving for 2D).
  4. `decomposed_eval_docs` & `paired_repo_bootstrap_ci`: Fast exact AgenticBPB evaluation with
     `args_synth (cat=6)` / `args_copy (cat=7)` decomposition and paired repo-level bootstrap 95% CIs.
"""
from collections import Counter, defaultdict
import math
import numpy as np
import torch
import torch.nn.functional as F

from model import rope_tables

LN2 = math.log(2.0)


class RepoSlugEquiv:
    """Session-consistent exact-length chimeric `/workspace/<orgA>__<repoB>` BPE aliaser.

    Built exclusively from `/data/train` tokens and `CopyTikTok` vocab (zero `/data/dev` access).
    """

    def __init__(self, ctok, train_tokens: np.ndarray, eos_id: int, max_scan_tokens: int = 25_000_000):
        self.eos_id = int(eos_id)
        vocab = int(ctok.vocab_size)
        self.ws_lut = np.zeros(vocab, dtype=np.bool_)
        self.dunder_lut = np.zeros(vocab, dtype=np.bool_)
        self.exact_dunder_id = -1

        for tid in range(vocab):
            if tid == self.eos_id:
                continue
            try:
                s = ctok.decode([tid])
            except Exception:
                continue
            if not s:
                continue
            if s.endswith("workspace"):
                self.ws_lut[tid] = True
            if "__" in s:
                self.dunder_lut[tid] = True
                if s == "__":
                    self.exact_dunder_id = tid

        # Build donor banks strictly from `train_tokens`
        org_sets = defaultdict(set)    # L1 -> set of tuple(ids[j+1 : d1]) when ids[d1] == exact_dunder_id
        repo_sets = defaultdict(set)   # L2 -> set of tuple(ids[d1+1 : d2])
        span_sets = defaultdict(set)   # L  -> set of tuple(ids[j+1 : d2]) fallback

        n_scan = min(len(train_tokens), int(max_scan_tokens))
        arr = train_tokens[:n_scan]
        hits = np.flatnonzero(self.ws_lut[arr])
        n_parsed = 0
        for idx in hits:
            j = int(idx)
            end = min(n_scan, j + 18)
            d1 = -1
            d2 = -1
            for k in range(j + 1, end):
                tk = int(arr[k])
                if tk == self.eos_id:
                    break
                if self.dunder_lut[tk]:
                    if d1 < 0:
                        d1 = k
                    else:
                        d2 = k
                        break
            if d2 < 0:
                continue
            L = d2 - (j + 1)
            if L < 3 or L > 15:
                continue
            span = tuple(int(x) for x in arr[j + 1:d2])
            if self.eos_id in span:
                continue
            span_sets[L].add(span)
            n_parsed += 1
            if self.exact_dunder_id >= 0 and int(arr[d1]) == self.exact_dunder_id:
                l1 = d1 - (j + 1)
                l2 = d2 - (d1 + 1)
                if l1 >= 1 and l2 >= 1:
                    org_sets[l1].add(span[:l1])
                    repo_sets[l2].add(span[l1 + 1:])

        self.org_bank = {k: [np.asarray(t, dtype=np.int32) for t in sorted(v)] for k, v in org_sets.items() if len(v) >= 2}
        self.repo_bank = {k: [np.asarray(t, dtype=np.int32) for t in sorted(v)] for k, v in repo_sets.items() if len(v) >= 2}
        self.span_bank = {k: [np.asarray(t, dtype=np.int32) for t in sorted(v)] for k, v in span_sets.items() if len(v) >= 2}
        self.n_parsed = n_parsed
        self.n_unique_spans = sum(len(v) for v in span_sets.values())
        self.n_unique_orgs = sum(len(v) for v in org_sets.values())
        self.n_unique_repos = sum(len(v) for v in repo_sets.values())
        self.chimeric_space = sum(
            len(self.org_bank[l1]) * len(self.repo_bank[l2])
            for l1 in self.org_bank
            for l2 in self.repo_bank
        )
        self.total_segments_seen = 0
        self.total_segments_aliased = 0
        self.total_occurrences_aliased = 0

    def summary(self) -> str:
        return (
            f"RepoSlugEquiv(parsed={self.n_parsed:,}, uniq_spans={self.n_unique_spans}, "
            f"orgs={self.n_unique_orgs}, repos={self.n_unique_repos}, "
            f"chimeric_combos={self.chimeric_space:,}, exact_dunder={self.exact_dunder_id})"
        )

    def _sample_alias(self, orig_span: np.ndarray, l1: int, l2: int, rng: np.random.Generator):
        L = len(orig_span)
        if (
            self.exact_dunder_id >= 0
            and l1 >= 1
            and l2 >= 1
            and l1 in self.org_bank
            and l2 in self.repo_bank
        ):
            orgs = self.org_bank[l1]
            repos = self.repo_bank[l2]
            orig_o = orig_span[:l1]
            orig_r = orig_span[l1 + 1:]
            o_cand = orgs[int(rng.integers(0, len(orgs)))]
            if len(orgs) > 1 and np.array_equal(o_cand, orig_o):
                o_cand = orgs[(int(rng.integers(0, len(orgs) - 1)) + 1) % len(orgs)]
            r_cand = repos[int(rng.integers(0, len(repos)))]
            if len(repos) > 1 and np.array_equal(r_cand, orig_r):
                r_cand = repos[(int(rng.integers(0, len(repos) - 1)) + 1) % len(repos)]
            out = np.empty(L, dtype=np.int32)
            out[:l1] = o_cand
            out[l1] = self.exact_dunder_id
            out[l1 + 1:] = r_cand
            return out
        spans = self.span_bank.get(L)
        if spans and len(spans) >= 2:
            idx = int(rng.integers(0, len(spans)))
            cand = spans[idx]
            if np.array_equal(cand, orig_span):
                cand = spans[(idx + 1) % len(spans)]
            return cand
        return None

    def apply_to_windows_inplace(
        self,
        tok_wins: np.ndarray,
        rng: np.random.Generator,
        p_apply: float = 0.85,
    ) -> int:
        """Apply session-consistent exact-length slug aliasing to `(B, T+1)` int array IN-PLACE.

        Splitting `x = tok_wins[:, :-1], y = tok_wins[:, 1:]` AFTER calling this guarantees
        100% alignment between inputs, targets, `cu_seqlens`, and `cats`.
        """
        if p_apply <= 0.0 or not self.span_bank:
            return 0
        B, N = tok_wins.shape
        replaced_occ = 0
        ws_lut = self.ws_lut
        dunder_lut = self.dunder_lut
        eos = self.eos_id
        exact_d = self.exact_dunder_id

        for b in range(B):
            row = tok_wins[b]
            eos_pos = np.flatnonzero(row == eos)
            # Build doc-segment boundaries `[s0, s1)`
            starts = [0] + [int(p) + 1 for p in eos_pos if int(p) + 1 < N]
            ends = [int(p) for p in eos_pos] + [N]
            if len(eos_pos) > 0 and int(eos_pos[-1]) + 1 == N:
                ends = ends[:-1]

            for s0, s1 in zip(starts, ends):
                seg_len = s1 - s0
                if seg_len < 32:
                    continue
                self.total_segments_seen += 1
                if rng.random() >= p_apply:
                    continue
                seg = row[s0:s1]
                hits = np.flatnonzero(ws_lut[seg])
                if len(hits) == 0:
                    continue

                # Find the dominant slug span within this doc segment
                cand_counts = Counter()
                cand_meta = {}
                for h in hits[:16]:  # inspect up to first 16 workspace hits (fast O(1))
                    j = int(h)
                    lim = min(seg_len, j + 18)
                    d1 = -1
                    d2 = -1
                    for k in range(j + 1, lim):
                        if dunder_lut[int(seg[k])]:
                            if d1 < 0:
                                d1 = k
                            else:
                                d2 = k
                                break
                    if d2 < 0:
                        continue
                    L = d2 - (j + 1)
                    if L < 3 or L > 15:
                        continue
                    key = tuple(int(x) for x in seg[j + 1:d2])
                    cand_counts[key] += 1
                    if key not in cand_meta:
                        if exact_d >= 0 and int(seg[d1]) == exact_d:
                            cand_meta[key] = (d1 - (j + 1), d2 - (d1 + 1))
                        else:
                            cand_meta[key] = (-1, -1)

                if not cand_counts:
                    continue
                dom_key, _ = cand_counts.most_common(1)[0]
                l1, l2 = cand_meta[dom_key]
                orig_arr = np.asarray(dom_key, dtype=np.int32)
                L = len(orig_arr)
                repl_arr = self._sample_alias(orig_arr, l1, l2, rng)
                if repl_arr is None:
                    continue

                seg_occ = 0
                for h in hits:
                    j = int(h)
                    if j + 1 + L <= seg_len and np.array_equal(seg[j + 1:j + 1 + L], orig_arr):
                        seg[j + 1:j + 1 + L] = repl_arr
                        seg_occ += 1
                if seg_occ > 0:
                    self.total_segments_aliased += 1
                    self.total_occurrences_aliased += seg_occ
                    replaced_occ += seg_occ
        return replaced_occ


class SphericalPMAManager:
    """Active Periodic Model Averaging on the Hyperball Frobenius Sphere (ByteDance Seed 2025 + Su 2026)."""

    def __init__(self, max_snapshots: int = 3, mom_damp: float = 0.5):
        self.max_snapshots = max(2, int(max_snapshots))
        self.mom_damp = float(mom_damp)
        self.snapshots = []
        self.n_merges = 0

    @torch.no_grad()
    def record_snapshot(self, model, opt):
        """Sync exact FP32 master weights to `model` and append a pinned-free CPU FP32 snapshot."""
        opt.sync_fp32_to_model()
        snap = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
        self.snapshots.append(snap)
        if len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)

    @torch.no_grad()
    def merge_into_live(self, model, opt) -> bool:
        """Frobenius-sphere merge of stored snapshots loaded back into live training model + damped 1st moments."""
        if len(self.snapshots) < 2:
            return False
        K = len(self.snapshots)
        latest = self.snapshots[-1]
        merged = {}
        for k, v_lat in latest.items():
            acc = torch.zeros_like(v_lat, dtype=torch.float32)
            for sn in self.snapshots:
                acc.add_(sn[k])
            acc.mul_(1.0 / float(K))
            # Exact Hyperball Frobenius sphere reprojection for 2D weight matrices (excluding embed)
            if v_lat.ndim == 2 and not k.endswith("embed.weight"):
                tgt_norm = v_lat.double().norm()
                cur_norm = acc.double().norm().clamp(min=1e-12)
                acc.mul_((tgt_norm / cur_norm).float())
            merged[k] = acc
        dev = model.embed.weight.device
        sd_cur = model.state_dict()
        for k, v in merged.items():
            sd_cur[k].copy_(v.to(device=dev, dtype=sd_cur[k].dtype))
        opt.load_merged_weights_from_model(mom_damp=self.mom_damp)
        self.n_merges += 1
        # Keep only the merged state as the fresh anchor for the next cycle
        self.snapshots = [merged]
        return True


class CooldownSWA:
    """Pure-static late-cooldown weight averaging (Frobenius-sphere preserving for 2D Hyperball matrices)."""

    def __init__(self, spherical_2d: bool = True):
        self.spherical_2d = bool(spherical_2d)
        self.acc = None
        self.latest_norms = {}
        self.n = 0

    @torch.no_grad()
    def update(self, model, opt):
        opt.sync_fp32_to_model()
        sd = model.state_dict()
        if self.acc is None:
            self.acc = {k: v.detach().float().cpu().clone() for k, v in sd.items()}
        else:
            for k, v in sd.items():
                self.acc[k].add_(v.detach().float().cpu())
        for k, v in sd.items():
            if v.ndim == 2 and not k.endswith("embed.weight"):
                self.latest_norms[k] = float(v.detach().double().norm().item())
        self.n += 1

    @torch.no_grad()
    def apply_to_model(self, model) -> bool:
        if self.acc is None or self.n < 1:
            return False
        dev = model.embed.weight.device
        sd = model.state_dict()
        inv_n = 1.0 / float(self.n)
        for k, v_sum in self.acc.items():
            avg = v_sum * inv_n
            if self.spherical_2d and k in self.latest_norms:
                cur_n = float(avg.double().norm().item())
                if cur_n > 1e-12:
                    avg.mul_(self.latest_norms[k] / cur_n)
            sd[k].copy_(avg.to(device=dev, dtype=sd[k].dtype))
        model._ws_dirty = True
        return True


@torch.no_grad()
def decomposed_eval_docs(
    model,
    docs: list,
    device: torch.device,
    max_seq: int = 32768,
    chunk_toks: int = 4096,
    logit_softcap: float = 0.0,
) -> dict:
    """Exact pure-static AgenticBPB evaluation with `args_synth (cat=6)` & `args_copy (cat=7)` decomposition.

    Each item in `docs` is a dict with keys:
      `ids` (np.ndarray int32), `cats` (np.ndarray uint8), `bytes` (np.ndarray uint8/uint16),
      `repo` (str).
    Mirrors `nanotb.score`'s 32K sliding/chunked causal evaluation with zero state across windows.
    """
    was_training = model.training
    model.eval()
    sc = float(logit_softcap if logit_softcap > 0.0 else model.c.get("logit_softcap", 0.0))
    rope_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_base = float(model.c.get("rope_base", 10000.0))
    cos_all, sin_all = rope_tables(max_seq, rope_dim, rope_base, device)
    eos_id = int(model.c.get("eos_id", 0))
    use_bf16 = (device.type == "cuda")
    w_head = model.lm_head.weight.detach()
    w_head_cast = w_head.to(torch.bfloat16 if use_bf16 else torch.float32)

    tot_args_nll = 0.0
    tot_args_bytes = 0.0
    tot_synth_nll = 0.0
    tot_synth_bytes = 0.0
    tot_copy_nll = 0.0
    tot_copy_bytes = 0.0
    tot_asst_nll = 0.0
    tot_asst_bytes = 0.0
    tot_all_nll = 0.0
    tot_all_bytes = 0.0
    repo_stats = {}  # repo -> [args_nll, args_bytes, synth_nll, synth_bytes, copy_nll, copy_bytes]

    for doc in docs:
        ids_np = doc["ids"]
        cats_np = doc["cats"]
        byt_np = doc["bytes"]
        repo = doc.get("repo", "unknown")
        N_doc = len(ids_np)
        if N_doc < 2:
            continue

        # Evaluate in independent <= max_seq windows (matching `nanotb.score` stateless 32K windows)
        pos = 0
        doc_args_nll = 0.0
        doc_args_byt = 0.0
        doc_syn_nll = 0.0
        doc_syn_byt = 0.0
        doc_cpy_nll = 0.0
        doc_cpy_byt = 0.0
        while pos < N_doc - 1:
            end = min(N_doc, pos + max_seq + 1)
            win = ids_np[pos:end]
            T = len(win) - 1
            if T < 1:
                break
            x = torch.from_numpy(win[:-1].astype(np.int64)).to(device=device)
            y = torch.from_numpy(win[1:].astype(np.int64)).to(device=device)
            cats_t = torch.from_numpy(cats_np[pos + 1:end].astype(np.int64)).to(device=device)
            byt_t = torch.from_numpy(byt_np[pos + 1:end].astype(np.float32)).to(device=device)

            doc_keep = (x != eos_id)
            doc_keep[0] = False
            cu = torch.tensor([0, T], dtype=torch.int32, device=device)
            h = model.hidden(x, cos_all[:T], sin_all[:T], doc_keep, cu, T)
            h_cast = h.to(w_head_cast.dtype)

            nll_vec = torch.empty(T, dtype=torch.float32, device=device)
            for c0 in range(0, T, chunk_toks):
                c1 = min(T, c0 + chunk_toks)
                z = F.linear(h_cast[c0:c1], w_head_cast).float()
                if sc > 0.0:
                    z = sc * torch.tanh(z * (1.0 / sc))
                nll_vec[c0:c1] = F.cross_entropy(z, y[c0:c1], reduction="none")

            m_syn = (cats_t == 6)
            m_cpy = (cats_t == 7)
            m_args = m_syn | m_cpy
            m_asst = (cats_t >= 4)

            if m_args.any():
                a_nll = float(nll_vec[m_args].sum().item())
                a_byt = float(byt_t[m_args].sum().item())
                doc_args_nll += a_nll
                doc_args_byt += a_byt
                tot_args_nll += a_nll
                tot_args_bytes += a_byt
            if m_syn.any():
                s_nll = float(nll_vec[m_syn].sum().item())
                s_byt = float(byt_t[m_syn].sum().item())
                doc_syn_nll += s_nll
                doc_syn_byt += s_byt
                tot_synth_nll += s_nll
                tot_synth_bytes += s_byt
            if m_cpy.any():
                c_nll = float(nll_vec[m_cpy].sum().item())
                c_byt = float(byt_t[m_cpy].sum().item())
                doc_cpy_nll += c_nll
                doc_cpy_byt += c_byt
                tot_copy_nll += c_nll
                tot_copy_bytes += c_byt
            if m_asst.any():
                tot_asst_nll += float(nll_vec[m_asst].sum().item())
                tot_asst_bytes += float(byt_t[m_asst].sum().item())
            tot_all_nll += float(nll_vec.sum().item())
            tot_all_bytes += float(byt_t.sum().item())
            pos += max_seq

        rs = repo_stats.get(repo)
        if rs is None:
            repo_stats[repo] = [doc_args_nll, doc_args_byt, doc_syn_nll, doc_syn_byt, doc_cpy_nll, doc_cpy_byt]
        else:
            rs[0] += doc_args_nll
            rs[1] += doc_args_byt
            rs[2] += doc_syn_nll
            rs[3] += doc_syn_byt
            rs[4] += doc_cpy_nll
            rs[5] += doc_cpy_byt

    if was_training:
        model.train()

    def _bpb(nll, byt):
        return (nll / (LN2 * byt)) if byt > 0.0 else float("nan")

    return {
        "args_bpb": _bpb(tot_args_nll, tot_args_bytes),
        "args_synth_bpb": _bpb(tot_synth_nll, tot_synth_bytes),
        "args_copy_bpb": _bpb(tot_copy_nll, tot_copy_bytes),
        "asst_bpb": _bpb(tot_asst_nll, tot_asst_bytes),
        "all_bpb": _bpb(tot_all_nll, tot_all_bytes),
        "args_bytes": tot_args_bytes,
        "synth_bytes": tot_synth_bytes,
        "copy_bytes": tot_copy_bytes,
        "n_docs": len(docs),
        "n_repos": len(repo_stats),
        "repo_stats": repo_stats,
    }


def paired_repo_bootstrap_ci(
    arm_repo_stats: dict,
    ctrl_repo_stats: dict,
    n_boot: int = 1000,
    seed: int = 1337,
) -> dict:
    """Paired cluster bootstrap over unique unseen repos (`arm - ctrl`; negative = arm beats ctrl)."""
    common = sorted(set(arm_repo_stats.keys()) & set(ctrl_repo_stats.keys()))
    if not common:
        return {"delta": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_arm_better": float("nan"), "n_repos": 0}
    a_nll = np.array([arm_repo_stats[r][0] for r in common], dtype=np.float64)
    a_byt = np.array([arm_repo_stats[r][1] for r in common], dtype=np.float64)
    c_nll = np.array([ctrl_repo_stats[r][0] for r in common], dtype=np.float64)
    c_byt = np.array([ctrl_repo_stats[r][1] for r in common], dtype=np.float64)
    point = (a_nll.sum() / (LN2 * max(1.0, a_byt.sum()))) - (c_nll.sum() / (LN2 * max(1.0, c_byt.sum())))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    a_bpb = a_nll[idx].sum(axis=1) / (LN2 * np.maximum(1.0, a_byt[idx].sum(axis=1)))
    c_bpb = c_nll[idx].sum(axis=1) / (LN2 * np.maximum(1.0, c_byt[idx].sum(axis=1)))
    deltas = a_bpb - c_bpb
    return {
        "delta": float(point),
        "ci_lo": float(np.percentile(deltas, 2.5)),
        "ci_hi": float(np.percentile(deltas, 97.5)),
        "p_arm_better": float(np.mean(deltas < 0.0)),
        "n_repos": len(common),
    }
