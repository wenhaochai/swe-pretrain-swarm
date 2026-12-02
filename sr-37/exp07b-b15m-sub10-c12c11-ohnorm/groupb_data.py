"""Group B Data-Efficiency Modules (`sr-37`):
  1. `StemIdPermuter` (`MultiEpoch-IdPerm`): Epoch/visit-gated, 5-canonical-prefix-coupled,
     frequency-matched, whole-identifier bijective aliasing (0% extra FLOPs, 0.0s eval cost).
  2. `MemoDownReweighter` (`MemoDown`): Zero-cost online Pass-1-normalized relative memorization
     collapse downweighting (both epoch-level replay sampling and within-batch sequence weighting,
     annealed back to uniform during cooldown; 0% extra FLOPs, 0.0s eval cost).

All statistics are derived strictly from `/data/train` inside the timed run. Zero `/data/dev` access.
"""
import collections
import re
import time

import numpy as np
import torch


# Language keywords, stdlib builtins, common shell/git commands, and tool-call schema keys
# that must NEVER be aliased.
IDENT_STOPWORDS = frozenset({
    "def", "class", "return", "import", "from", "pass", "break", "continue", "raise", "except",
    "finally", "try", "with", "yield", "async", "await", "lambda", "global", "nonlocal", "assert",
    "del", "elif", "else", "for", "while", "if", "and", "or", "not", "in", "is", "none", "true",
    "false", "self", "cls", "args", "kwargs", "int", "str", "float", "bool", "list", "dict", "set",
    "tuple", "bytes", "object", "type", "super", "len", "range", "print", "open", "isinstance",
    "issubclass", "hasattr", "getattr", "setattr", "property", "staticmethod", "classmethod",
    "enumerate", "zip", "map", "filter", "sorted", "sum", "min", "max", "any", "all",
    "exception", "valueerror", "typeerror", "keyerror", "indexerror", "attributeerror",
    "runtimeerror", "oserror", "notimplementederror", "importerror", "assertionerror",
    "filenotfounderror", "function", "const", "let", "var", "export", "default", "interface",
    "extends", "implements", "public", "private", "protected", "static", "readonly", "null",
    "undefined", "this", "new", "typeof", "instanceof", "switch", "case", "throw", "catch", "void",
    "struct", "enum", "impl", "trait", "pub", "mut", "fn", "match", "mod", "use", "crate", "where",
    "func", "package", "defer", "chan", "select", "go", "nil", "err", "error", "string", "byte",
    "rune", "option", "some", "result", "ok", "bash", "python", "pytest", "git", "grep", "sed",
    "awk", "find", "cat", "echo", "ls", "cd", "rm", "cp", "mv", "mkdir", "chmod", "diff", "status",
    "log", "show", "checkout", "branch", "commit", "add", "reset", "head", "tail", "wc", "sort",
    "uniq", "old", "new", "path", "command", "file", "view", "insert", "replace", "editor",
    "execute", "finish", "name", "arguments", "create", "undo", "edit", "message", "content",
    "role", "user", "assistant", "system", "tool", "test", "tests", "src", "lib", "bin", "tmp",
    "var", "etc", "usr", "opt", "home", "utf", "json", "yaml", "toml", "xml", "html", "http",
    "https", "url", "uri", "api", "sql", "csv", "txt", "md", "py", "js", "ts", "rs", "go", "java",
    "php", "init", "main", "run", "get", "set", "put", "post", "delete", "update", "read", "write",
    "close", "start", "stop", "data", "line", "lines", "text", "code", "value", "values", "key",
    "keys", "item", "items", "index", "count", "size", "length", "results", "output", "input",
    "errors", "info", "debug", "warn", "warning", "check", "valid", "format", "parse", "config",
    "options", "params", "state", "context", "node", "tree", "root", "child", "parent", "next",
    "prev", "first", "last", "left", "right", "end", "begin", "num", "idx", "pos", "buf", "ret",
    "res", "val", "obj", "the", "for", "that", "with", "have", "are", "but", "all", "can", "was",
    "one", "out", "into", "when", "will", "should", "would", "could", "only", "also", "more",
    "than", "then", "each", "other", "such", "here", "there", "which",
})

# Five canonical identifier prefixes under ISO_HOMO_COPY_BPE_PAT: bare, space, underscore, dot, slash.
_CANON_STEM_RE = re.compile(rb"^([ _./]?)([A-Za-z]{3,})$")


def _stem_shape(core: bytes):
    s = core.decode("ascii")
    if s.islower():
        case = "lo"
    elif s.isupper():
        case = "up"
    elif s[0].isupper() and s[1:].islower():
        case = "Ti"
    elif s[0].isupper():
        case = "Pa"
    else:
        case = "ca"
    L = len(s)
    lbin = 0 if L <= 4 else (1 if L <= 7 else (2 if L <= 11 else 3))
    return (case, lbin)


def _freq_bin(frac: float) -> int:
    if frac <= 0.01:
        return 0
    if frac <= 0.04:
        return 1
    if frac <= 0.12:
        return 2
    if frac <= 0.25:
        return 3
    return 4


class StemIdPermuter:
    """Epoch/visit-gated, 5-canonical-prefix-coupled whole-identifier bijective LUT bank."""

    def __init__(
        self,
        vocab_size: int,
        cls_mats: list,
        p_sym: float = 0.30,
        min_visits: int = 1,
        end_frac: float = 0.80,
        bank_size: int = 256,
        mask_first: bool = True,
        seed: int = 1337,
        stats: dict = None,
    ):
        self.vocab_size = int(vocab_size)
        self.cls_mats = cls_mats  # list of np.ndarray shape (n_stems, n_prefs), dtype=np.int32
        self.p_sym = float(p_sym)
        self.min_visits = int(min_visits)
        self.end_frac = float(end_frac)
        self.bank_size = max(2, int(bank_size))
        self.mask_first = bool(mask_first)
        self.seed = int(seed)
        self.stats = dict(stats or {})
        self._bank_epoch = -1
        self._bank_gpu = None
        self._bank_device = None

        # Dense per-token stem ID table (`0` = non-eligible, `1..n_stems` = eligible stem)
        # Enables O(T) stem-level first-sight masking across ALL 5 canonical prefixes (`.x` -> `"x"` kept!).
        tid_to_stem = np.zeros(self.vocab_size, dtype=np.int64)
        sid = 1
        for mat in self.cls_mats:
            for ri in range(mat.shape[0]):
                tid_to_stem[mat[ri]] = sid
                sid += 1
        self._tid_to_stem_np = tid_to_stem
        self._n_stem_slots = sid  # 0..sid-1
        self._tid_to_stem_gpu = None
        self._pos_cache = {}

    @classmethod
    def build_from_corpus(
        cls,
        ctok,
        toks: np.ndarray,
        offs: np.ndarray,
        train_doc_ids,
        phi_arr: np.ndarray = None,
        p_sym: float = 0.30,
        min_visits: int = 1,
        end_frac: float = 0.80,
        bank_size: int = 256,
        mask_first: bool = True,
        max_probe_docs: int = 3000,
        max_df_frac: float = 0.40,
        min_occ: int = 3,
        min_cls: int = 6,
        seed: int = 1337,
        smoke_mode: bool = False,
    ):
        """Derives clean whole-identifier prefix-coupled equivalence classes strictly from `/data/train`."""
        t0 = time.perf_counter()
        V = int(ctok.vocab_size)
        pb = ctok.pb
        special_ids = set((getattr(ctok, "special_tokens", None) or {}).values())
        ends_alpha = np.array(
            [bool(b) and (65 <= b[-1] <= 90 or 97 <= b[-1] <= 122) for b in pb], dtype=bool
        )
        starts_alpha = np.array(
            [bool(b) and (65 <= b[0] <= 90 or 97 <= b[0] <= 122) for b in pb], dtype=bool
        )

        # 1. Identify candidate tokens matching 5 canonical prefixes + ASCII alpha stem >= 3 chars,
        #    excluding special tokens, stopwords, and JSON-escape conjugate tokens (phi_arr >= 0).
        stem_to_tids = collections.defaultdict(dict)
        tid_to_stem_idx = np.full(V, -1, dtype=np.int32)
        stem_list = []
        stem_index = {}
        for tid in range(V):
            if tid in special_ids:
                continue
            if phi_arr is not None and tid < len(phi_arr) and int(phi_arr[tid]) >= 0:
                continue
            m = _CANON_STEM_RE.match(pb[tid])
            if not m:
                continue
            pref, core = m.group(1), m.group(2)
            if core.decode("ascii").lower() in IDENT_STOPWORDS:
                continue
            stem_to_tids[core][pref] = tid
            si = stem_index.get(core)
            if si is None:
                si = len(stem_list)
                stem_index[core] = si
                stem_list.append(core)
            tid_to_stem_idx[tid] = si

        # 2. Probe /data/train docs strictly inside train_doc_ids for exact word-boundary & doc-freq stats
        doc_arr = np.asarray(train_doc_ids, dtype=np.int64)
        if len(doc_arr) > max_probe_docs:
            pick = np.linspace(0, len(doc_arr) - 1, max_probe_docs, dtype=np.int64)
            probe_docs = doc_arr[pick]
        else:
            probe_docs = doc_arr
        n_probe = max(1, len(probe_docs))

        tot_occ = np.zeros(V, dtype=np.int64)
        after_alpha = np.zeros(V, dtype=np.int64)
        before_alpha = np.zeros(V, dtype=np.int64)
        stem_df = np.zeros(len(stem_list), dtype=np.int64)

        for d_i in probe_docs:
            slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
            if shi <= slo:
                continue
            # Cap per-doc scan at 32768 tokens for bounded O(1s) setup
            ids = np.asarray(toks[slo:min(shi, slo + 32768)], dtype=np.int32)
            if len(ids) == 0:
                continue
            bc = np.bincount(ids, minlength=V)
            tot_occ += bc
            if len(ids) > 1:
                aa = ends_alpha[ids[:-1]]
                if np.any(aa):
                    after_alpha += np.bincount(ids[1:][aa], minlength=V)
                ba = starts_alpha[ids[1:]]
                if np.any(ba):
                    before_alpha += np.bincount(ids[:-1][ba], minlength=V)
            st = tid_to_stem_idx[np.flatnonzero(bc)]
            st = st[st >= 0]
            if len(st) > 0:
                stem_df[np.unique(st)] += 1

        eff_min_occ = 1 if smoke_mode else int(min_occ)
        eff_min_cls = 2 if smoke_mode else int(min_cls)

        # 3. Filter mid-word BPE continuations and partition stems by (prefix_sig, shape, freq_bin)
        clean_stem_to_tids = collections.defaultdict(dict)
        for core, pmap in stem_to_tids.items():
            for pref, tid in pmap.items():
                n = int(tot_occ[tid])
                if n < eff_min_occ:
                    continue
                p_aa = after_alpha[tid] / float(n)
                p_ba = before_alpha[tid] / float(n)
                if pref == b"":
                    if p_aa <= 0.10 and p_ba <= 0.20:
                        clean_stem_to_tids[core][pref] = tid
                else:
                    if p_ba <= 0.20:
                        clean_stem_to_tids[core][pref] = tid

        classes = collections.defaultdict(list)
        for core, pmap in clean_stem_to_tids.items():
            si = stem_index[core]
            df_frac = float(stem_df[si]) / float(n_probe)
            if df_frac > max_df_frac:
                continue
            sig = tuple(sorted(pmap.keys()))
            classes[(sig, _stem_shape(core), _freq_bin(df_frac))].append(core)

        cls_mats = []
        n_stems = 0
        n_tokens = 0
        n_multi_pref = 0
        for cls_key in sorted(classes.keys()):
            cores = sorted(classes[cls_key])
            if len(cores) < eff_min_cls:
                continue
            prefs = cls_key[0]
            mat = np.empty((len(cores), len(prefs)), dtype=np.int32)
            for ri, c in enumerate(cores):
                pm = clean_stem_to_tids[c]
                for ci, p in enumerate(prefs):
                    mat[ri, ci] = pm[p]
            cls_mats.append(mat)
            n_stems += len(cores)
            n_tokens += len(cores) * len(prefs)
            if len(prefs) >= 2:
                n_multi_pref += len(cores)

        stats = {
            "n_probe_docs": int(n_probe),
            "n_classes": len(cls_mats),
            "n_stems": int(n_stems),
            "n_tokens": int(n_tokens),
            "n_multi_pref_stems": int(n_multi_pref),
            "p_sym": float(p_sym),
            "min_visits": int(min_visits),
            "end_frac": float(end_frac),
            "mask_first": bool(mask_first),
            "build_s": round(time.perf_counter() - t0, 3),
        }
        return cls(
            vocab_size=V,
            cls_mats=cls_mats,
            p_sym=p_sym,
            min_visits=min_visits,
            end_frac=end_frac,
            bank_size=bank_size,
            mask_first=mask_first,
            seed=seed,
            stats=stats,
        )

    def ensure_bank(self, epoch: int, device: torch.device):
        """Builds or refreshes the GPU bijection bank (`bank[0] = identity`, `bank[1..B-1]` = derangements)."""
        if self._bank_gpu is not None and self._bank_epoch == int(epoch) and self._bank_device == device:
            return
        V = self.vocab_size
        B = self.bank_size
        bank_np = np.broadcast_to(np.arange(V, dtype=np.int64), (B, V)).copy()
        if self.cls_mats and self.p_sym > 0.0:
            rng = np.random.default_rng((self.seed, int(epoch), 51509))
            for b in range(1, B):
                lut = bank_np[b]
                for mat in self.cls_mats:
                    n = mat.shape[0]
                    idx = np.flatnonzero(rng.random(n) < self.p_sym)
                    k = len(idx)
                    if k >= 2:
                        rng.shuffle(idx)
                        dst = np.roll(idx, 1)
                        lut[mat[idx]] = mat[dst]
        self._bank_gpu = torch.from_numpy(bank_np).to(device=device, dtype=torch.long)
        self._bank_epoch = int(epoch)
        self._bank_device = device
        if self._tid_to_stem_gpu is None or self._tid_to_stem_gpu.device != device:
            self._tid_to_stem_gpu = torch.from_numpy(self._tid_to_stem_np).to(device=device, dtype=torch.long)

    def _first_sight_keep_1d(
        self,
        ids_new: torch.Tensor,
        tgt_orig: torch.Tensor,
        tgt_new: torch.Tensor,
        valid: torch.Tensor,
        T: int,
        doc_keep_1d: torch.Tensor = None,
    ) -> torch.Tensor:
        """Returns bool mask (`False` ONLY for first-sight actually-aliased target stems).

        When `doc_keep_1d` is provided (multi-doc FFD-packed bins), computes `first_pos`
        independently per packed document segment so a later document never inherits
        first-sight status across a causal `<|end_of_text|>` boundary.
        """
        dev = ids_new.device
        key = (dev, T)
        pos_idx = self._pos_cache.get(key)
        if pos_idx is None:
            pos_idx = torch.arange(T, dtype=torch.int32, device=dev)
            self._pos_cache[key] = pos_idx
        stem_in = self._tid_to_stem_gpu.index_select(0, ids_new)
        tgt_safe = tgt_new.clamp_min(0)
        stem_tgt = self._tid_to_stem_gpu.index_select(0, tgt_safe)
        if doc_keep_1d is not None:
            seg_id = (~doc_keep_1d).to(torch.long).cumsum(dim=0)
            n_segs = int(seg_id[-1].item()) + 1 if T > 0 else 1
            if n_segs > 1:
                stride = self._n_stem_slots
                key_in = seg_id * stride + stem_in
                key_tgt = seg_id * stride + stem_tgt
                first_pos = torch.full((n_segs * stride,), T, dtype=torch.int32, device=dev)
                first_pos.scatter_reduce_(0, key_in, pos_idx, reduce="amin", include_self=True)
                changed = valid & (tgt_new != tgt_orig)
                seen_before = first_pos.index_select(0, key_tgt) <= pos_idx
                return ~(changed & (~seen_before))
        first_pos = torch.full((self._n_stem_slots,), T, dtype=torch.int32, device=dev)
        first_pos.scatter_reduce_(0, stem_in, pos_idx, reduce="amin", include_self=True)
        changed = valid & (tgt_new != tgt_orig)
        seen_before = first_pos.index_select(0, stem_tgt) <= pos_idx
        return ~(changed & (~seen_before))

    def apply_batch_gpu(
        self,
        ids_flat: torch.Tensor,
        tgt_flat: torch.Tensor,
        valid_flat: torch.Tensor,
        doc_ids_loc,
        doc_visits: np.ndarray,
        t_frac: float,
        step: int,
        rank: int,
        cur_ep: int,
        T: int,
        doc_keep_flat: torch.Tensor = None,
    ):
        """Applies consistent per-sequence bijective stem aliasing on GPU (`<0.05 ms`).

        Returns `(ids_out, tgt_out, keep_mask_or_None, n_aliased_seqs)`.
        When `mask_first=True`, `keep_mask` zeroes loss weight ONLY at first-sight aliased
        stems (where no canonical prefix variant of the stem appeared earlier in the same
        causal document segment).
        """
        if (
            self.p_sym <= 0.0
            or not self.cls_mats
            or float(t_frac) >= self.end_frac
            or doc_ids_loc is None
        ):
            return ids_flat, tgt_flat, None, 0

        bl = len(doc_ids_loc)
        if bl <= 0 or ids_flat.numel() != bl * T:
            return ids_flat, tgt_flat, None, 0

        lut_indices = []
        n_active = 0
        B_avail = self.bank_size - 1
        for j in range(bl):
            d_i = int(doc_ids_loc[j])
            vis = int(doc_visits[d_i]) if (0 <= d_i < len(doc_visits)) else 0
            if vis >= self.min_visits:
                h = (int(step) * 1000003 + int(rank) * 9176 + j * 131 + int(cur_ep) * 31337) % B_avail
                lut_indices.append(1 + int(h))
                n_active += 1
            else:
                lut_indices.append(0)

        if n_active == 0:
            return ids_flat, tgt_flat, None, 0

        self.ensure_bank(cur_ep, ids_flat.device)
        if bl == 1:
            lut = self._bank_gpu[lut_indices[0]]
            ids_out = lut.index_select(0, ids_flat)
            tgt_safe = tgt_flat.clamp_min(0)
            tgt_mapped = lut.index_select(0, tgt_safe)
            tgt_out = torch.where(valid_flat, tgt_mapped, tgt_flat)
            keep_m = (
                self._first_sight_keep_1d(ids_out, tgt_flat, tgt_out, valid_flat, T, doc_keep_flat)
                if self.mask_first else None
            )
            return ids_out, tgt_out, keep_m, 1

        ids_2d = ids_flat.view(bl, T).clone()
        tgt_orig_2d = tgt_flat.view(bl, T)
        tgt_2d = tgt_orig_2d.clone()
        val_2d = valid_flat.view(bl, T)
        dk_2d = doc_keep_flat.view(bl, T) if doc_keep_flat is not None else None
        keep_2d = torch.ones((bl, T), dtype=torch.bool, device=ids_flat.device) if self.mask_first else None
        for j, li in enumerate(lut_indices):
            if li == 0:
                continue
            lut = self._bank_gpu[li]
            ids_2d[j] = lut.index_select(0, ids_2d[j])
            t_safe = tgt_2d[j].clamp_min(0)
            tgt_2d[j] = torch.where(val_2d[j], lut.index_select(0, t_safe), tgt_2d[j])
            if keep_2d is not None:
                dk_j = dk_2d[j] if dk_2d is not None else None
                keep_2d[j] = self._first_sight_keep_1d(ids_2d[j], tgt_orig_2d[j], tgt_2d[j], val_2d[j], T, dk_j)
        return ids_2d.reshape(-1), tgt_2d.reshape(-1), (keep_2d.reshape(-1) if keep_2d is not None else None), n_active


class MemoDownReweighter:
    """Zero-cost online Pass-1-normalized relative memorization collapse reweighter.

    Tracks per-doc `visits`, Pass-1 normalized loss `z_p1[d] = loss_p1 / med(step)`, and
    online normalized loss `ema_z[d]`. Relative collapse `c_d = ema_z[d] / max(z_p1[d], 0.25)`
    separates *multi-epoch memorization* (`c_d << 1`) from *intrinsically easy sessions* (`c_d ~ 1`).

    Synchronized bit-identically across all DDP ranks via `all_gather` of `(doc_id, args_nll, args_cnt)`.
    Epoch-level sampling multipliers are frozen deterministically on the main thread before each
    new epoch starts so `StageLoader`'s background thread never races.
    """

    def __init__(
        self,
        n_docs: int,
        gamma: float = 0.0,
        w_min: float = 0.25,
        w_max: float = 1.50,
        ema_alpha: float = 0.50,
        end_frac: float = 0.80,
        sample_share: float = 1.0,
        weight_share: float = 0.0,
        min_args_cnt: float = 16.0,
    ):
        self.n_docs = int(n_docs)
        self.gamma = float(gamma)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.ema_alpha = float(ema_alpha)
        self.end_frac = float(end_frac)
        self.sample_share = float(sample_share)
        self.weight_share = float(weight_share)
        self.min_args_cnt = float(min_args_cnt)

        self.visits = np.zeros(self.n_docs, dtype=np.int32)
        self.z_p1 = np.zeros(self.n_docs, dtype=np.float32)
        self.ema_z = np.zeros(self.n_docs, dtype=np.float32)
        self.running_med_loss = 1.0
        self._med_inited = False
        self._frozen_epoch_mult = {}
        self.total_updates = 0

    def eff_gamma(self, t_frac: float) -> float:
        if self.gamma <= 0.0 or float(t_frac) >= self.end_frac:
            return 0.0
        # Smooth linear ramp-down in the final 10% before end_frac to avoid abrupt jump
        ramp_start = max(0.0, self.end_frac - 0.10)
        if float(t_frac) <= ramp_start:
            return self.gamma
        frac_left = (self.end_frac - float(t_frac)) / max(1e-6, self.end_frac - ramp_start)
        return self.gamma * max(0.0, min(1.0, frac_left))

    def collapse_ratio(self, d_i: int) -> float:
        if d_i < 0 or d_i >= self.n_docs:
            return 1.0
        if self.visits[d_i] < 1 or self.z_p1[d_i] <= 0.0 or self.ema_z[d_i] <= 0.0:
            return 1.0
        return float(self.ema_z[d_i]) / max(float(self.z_p1[d_i]), 0.25)

    def seq_loss_weights(self, doc_ids_loc, t_frac: float) -> np.ndarray:
        """Returns per-sequence loss weights (`float32[bl]`) before global batch mean normalization."""
        bl = len(doc_ids_loc)
        w = np.ones(bl, dtype=np.float32)
        g_w = self.eff_gamma(t_frac) * self.weight_share
        if g_w <= 0.0:
            return w
        for j, d_i in enumerate(doc_ids_loc):
            d = int(d_i)
            if 0 <= d < self.n_docs and self.visits[d] >= 1 and self.z_p1[d] > 0.0:
                c_d = self.collapse_ratio(d)
                w[j] = float(np.clip(c_d, self.w_min, self.w_max) ** g_w)
        return w

    def update_from_step(
        self,
        all_doc_ids,
        all_args_nll,
        all_args_cnt,
        is_exact_per_doc: bool = True,
        exact_flags=None,
    ):
        """Updates `visits`, `z_p1`, and `ema_z` identically across all ranks."""
        valid_nlls = [
            float(nll)
            for nll, cnt in zip(all_args_nll, all_args_cnt)
            if float(cnt) >= self.min_args_cnt and np.isfinite(nll) and float(nll) > 0.0
        ]
        if valid_nlls:
            step_med = float(np.median(valid_nlls))
            if not self._med_inited:
                self.running_med_loss = max(0.05, step_med)
                self._med_inited = True
            else:
                self.running_med_loss = max(0.05, 0.95 * self.running_med_loss + 0.05 * step_med)

        denom = max(0.05, self.running_med_loss)
        for idx_u, (d_i, nll, cnt) in enumerate(zip(all_doc_ids, all_args_nll, all_args_cnt)):
            d = int(d_i)
            if d < 0 or d >= self.n_docs:
                continue
            ex_i = bool(exact_flags[idx_u]) if exact_flags is not None else bool(is_exact_per_doc)
            a_ema = self.ema_alpha if ex_i else (0.35 * self.ema_alpha)
            if float(cnt) >= self.min_args_cnt and np.isfinite(nll) and float(nll) > 0.0:
                z = float(np.clip(float(nll) / denom, 0.20, 5.0))
                if self.visits[d] == 0 or self.z_p1[d] <= 0.0:
                    self.z_p1[d] = z
                    self.ema_z[d] = z
                else:
                    self.ema_z[d] = (1.0 - a_ema) * float(self.ema_z[d]) + a_ema * z
            self.visits[d] += 1
        self.total_updates += 1

    def freeze_epoch_mult(self, target_ep: int, t_frac: float, active_mask: np.ndarray = None):
        """Deterministically freezes an immutable replay-sampling multiplier vector for `target_ep`."""
        target_ep = int(target_ep)
        if target_ep in self._frozen_epoch_mult:
            return
        g_s = self.eff_gamma(t_frac) * self.sample_share
        if g_s <= 0.0:
            self._frozen_epoch_mult[target_ep] = None
            return
        mult = np.ones(self.n_docs, dtype=np.float32)
        seen = (self.visits >= 1) & (self.z_p1 > 0.0) & (self.ema_z > 0.0)
        if np.any(seen):
            c = self.ema_z[seen] / np.maximum(self.z_p1[seen], 0.25)
            mult[seen] = np.clip(c, self.w_min, self.w_max) ** g_s
            if active_mask is not None and np.any(active_mask):
                mean_m = float(np.mean(mult[active_mask]))
                if mean_m > 1e-6:
                    mult /= mean_m
        self._frozen_epoch_mult[target_ep] = mult.copy()

    def get_frozen_epoch_mult(self, ep: int):
        """Thread-safe read of immutable epoch replay multiplier (None -> uniform baseline)."""
        return self._frozen_epoch_mult.get(int(ep), None)

    def summary(self, active_mask: np.ndarray = None) -> dict:
        if active_mask is not None and len(active_mask) == self.n_docs and np.any(active_mask):
            am = np.asarray(active_mask, dtype=bool)
            mean_visits = float(np.mean(self.visits[am]))
            seen = am & (self.visits >= 1) & (self.z_p1 > 0.0) & (self.ema_z > 0.0)
            rep = am & (self.visits >= 2) & seen
        else:
            mean_visits = float(np.mean(self.visits)) if self.n_docs > 0 else 0.0
            seen = (self.visits >= 1) & (self.z_p1 > 0.0) & (self.ema_z > 0.0)
            rep = (self.visits >= 2) & seen
        out = {
            "gamma": float(self.gamma),
            "n_seen": int(seen.sum()),
            "n_repeated": int(rep.sum()),
            "mean_visits": round(mean_visits, 3),
            "max_visits": int(self.visits.max()) if self.n_docs > 0 else 0,
            "running_med_loss": round(float(self.running_med_loss), 4),
            "frozen_epochs": sorted(int(k) for k, v in self._frozen_epoch_mult.items() if v is not None),
        }
        if np.any(rep):
            c = self.ema_z[rep] / np.maximum(self.z_p1[rep], 0.25)
            out["collapse_p10"] = round(float(np.percentile(c, 10)), 4)
            out["collapse_p50"] = round(float(np.percentile(c, 50)), 4)
            out["p10_collapse"] = out["collapse_p10"]
            out["med_collapse"] = out["collapse_p50"]
            out["collapse_p90"] = round(float(np.percentile(c, 90)), 4)
        return out
