"""Zero-idle runtime-discovered `/data/train/extra/` async builder + zero-copy dual-slab corpus view (`§1.2` compliant).

1. **Dynamic Target Profiling & Two-Tier Subset Discovery (`0` hardcoded subset, tool, or path names)**:
   - Profiles primary `<train_dir>/sessions.jsonl.gz` at runtime (`train_sys_body`, `target_think_rate`, `target_tools`,
     tool argument key signatures, workspace path template, and response banner rate).
   - Probes `<train_dir>/extra/*/sessions.jsonl.gz` in the background builder subprocess (`0.0s` GPU stall) and classifies
     compatible subsets into:
     * **Tier-0 (`tier=0, cnorm=False`)**: matching system prompt (`>= 80%`) & native tool schema (`>= 90%`), automatically
       setting `r2_py_stride = 1` on multilingual-rich subsets (`non_py_r >= 0.30`).
     * **Tier-1 (`tier=1, cnorm=True`)**: off-target system prompt (`< 80%`) with compatible raw or signature-mapped
       tool schema (`>= 90%`).
2. **Lossless Runtime Structural Normalization (`_normalize_openhands_twin` + `_demote_empty_args_cats_`)**:
   - Unifies off-target system prompts with primary `train_sys_body` (`100%` `SystemBodyMacro` 1-token compression).
   - Maps single-signature foreign tool names via runtime-learned `sig_to_tool`, strips foreign all-caps `<tool_response>`
     banners when absent in primary `<train_dir>`, aligns foreign container root paths to the primary workspace template,
     truncates empty-argument (`{}`) foreign terminal review loops, and demotes residual `<= 2`-token `"{}"` spans to `cat 1`.
3. **Strict `§1.2` & `Cause N6` Safety**:
   - Never inspects parent `--data` (`dev_access == 0`); only reads `<train_dir>/extra` and `<train_dir>/sessions.jsonl.gz`.
   - Places large `extra/` memmaps on disk-backed storage (`allow_shm = min_free_gb <= 2.5`) so `/dev/shm` never hits cgroup OOM.
"""
import collections
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

_VERSION_SUF_RE = re.compile(r"__\d+(?:\.\d+)*$")
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TOOL_CALL_SPAN_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_EMPTY_ARG_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_TR_BANNER_RE = re.compile(r"<tool_response>([A-Z][A-Z0-9_ ]{2,24}:\r?\n)")
_ABS_ROOT_SEG_RE = re.compile(r"(?<![A-Za-z0-9_.-])/([a-z][a-z0-9_-]{2,15})(?=/([A-Za-z0-9_.-]+))")
_STD_OS_ROOTS = frozenset({
    "bin", "boot", "dev", "etc", "home", "lib", "lib64", "media", "mnt",
    "opt", "proc", "root", "run", "sbin", "srv", "sys", "tmp", "usr", "var",
})
_BOS_TAG = "<|begin_of_text|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_TOOL_HDR = "<|start_header_id|>tool<|end_header_id|>"


def canon_repo_key(rk: str) -> str:
    s = str(rk or "").strip().lower()
    if not s:
        return ""
    s = _VERSION_SUF_RE.sub("", s)
    return s.replace("/", "_").replace("__", "_")


def hash_repo_key(rk: str) -> int:
    c = canon_repo_key(rk)
    rh_b = c.encode("utf-8", "ignore")
    rh = int.from_bytes(hashlib.blake2b(rh_b, digest_size=8, person=b"e_repo").digest(), "little") & 0x7FFFFFFFFFFFFFFF
    return 1 if rh == 0 else rh


class DualCorpusView:
    """Zero-copy two-slab memmap view (`base` in `[0, n0)` and `extra` in `[n0, n0 + n1)`)."""

    def __init__(self, base: np.ndarray, extra: np.ndarray):
        self.base = base
        self.extra = extra
        self.n0 = int(len(base))
        self.n1 = int(len(extra))
        self.dtype = base.dtype

    def __len__(self) -> int:
        return self.n0 + self.n1

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            lo = 0 if idx.start is None else int(idx.start)
            hi = (self.n0 + self.n1) if idx.stop is None else int(idx.stop)
            if hi <= self.n0:
                return self.base[lo:hi]
            if lo >= self.n0:
                return self.extra[lo - self.n0 : hi - self.n0]
            return np.concatenate([self.base[lo : self.n0], self.extra[0 : hi - self.n0]])
        i = int(idx)
        return self.base[i] if i < self.n0 else self.extra[i - self.n0]


def resolve_extra_root(train_split_dir: str) -> str:
    """Finds `<train_split_dir>/extra` strictly inside `/data/train` (`dev_access == 0`, zero hardcoded subset names)."""
    for cand in (
        os.path.join(str(train_split_dir), "extra"),
        os.path.join(str(train_split_dir), "train", "extra"),
    ):
        if not os.path.isdir(cand):
            continue
        try:
            for sub_n in os.listdir(cand):
                if os.path.isfile(os.path.join(cand, sub_n, "sessions.jsonl.gz")):
                    return cand
        except OSError:
            continue
    return ""


def _resolve_primary_sessions_gz(train_split_dir: str) -> str:
    for cand in (
        os.path.join(str(train_split_dir), "sessions.jsonl.gz"),
        os.path.join(str(train_split_dir), "train", "sessions.jsonl.gz"),
    ):
        if os.path.isfile(cand):
            return cand
    return ""


def _pick_extra_dir(prefer_dir: str, fallback_dir: str, min_free_gb: float = 10.0) -> str:
    """Places large `extra/` mmaps on disk-backed storage (evictable page cache) to prevent Cause N6 `/dev/shm` cgroup RAM OOM."""
    need = int(min_free_gb * (1 << 30))
    allow_shm = min_free_gb <= 2.5
    cands = []
    if prefer_dir and (allow_shm or not str(prefer_dir).startswith("/dev/shm")):
        cands.append(prefer_dir)
    if allow_shm:
        cands.append("/dev/shm")
    cands.extend([tempfile.gettempdir(), fallback_dir])
    for base in cands:
        if not base:
            continue
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free >= need:
                    return tempfile.mkdtemp(prefix="nanotb_extra_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_extra_", dir=fallback_dir)


def compute_tiered_extra_plan(
    offs_all: np.ndarray,
    N_base: int,
    p_base: np.ndarray,
    repo_ids_base: np.ndarray,
    extra_tiers: np.ndarray,
    extra_repo_hashes: np.ndarray,
    holdout_set: set,
    T: int,
    one_win_per_sess: bool,
    f_base: float,
    f_t0: float,
    f_t1: float,
    repo_alpha: float = 0.25,
    holdout_repo_hashes: set = None,
):
    """Builds combined `(p_inc_all, repo_ids_all, stats)` over `[0 .. N_base + N_extra)` matching target token shares."""
    N_tot = len(offs_all)
    N_ext = N_tot - int(N_base)
    if N_ext <= 0:
        return p_base.copy(), repo_ids_base.copy(), {"n_extra": 0}

    lens = (offs_all[:, 1] - offs_all[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, int(T)).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)

    base_max_rid = int(repo_ids_base.max()) + 1 if len(repo_ids_base) > 0 else 1
    repo_ids_all = np.empty(N_tot, dtype=np.int32)
    repo_ids_all[:N_base] = repo_ids_base
    ext_rmap = {}
    for j in range(N_ext):
        rh = int(extra_repo_hashes[j])
        rid = ext_rmap.get(rh)
        if rid is None:
            rid = base_max_rid + len(ext_rmap)
            ext_rmap[rh] = rid
        repo_ids_all[N_base + j] = rid

    p_raw_base = p_base.astype(np.float64).copy()
    for h_i in holdout_set:
        if 0 <= int(h_i) < N_base:
            p_raw_base[int(h_i)] = 0.0

    if float(f_t0) <= 1e-6 and float(f_t1) <= 1e-6:
        p_all = np.zeros(N_tot, dtype=np.float32)
        p_all[:N_base] = np.clip(p_raw_base, 0.0, 1.0).astype(np.float32)
        real_b = float(np.sum(p_all[:N_base] * eff_L[:N_base]))
        return p_all, repo_ids_all, {
            "n_base": int(N_base),
            "n_extra": int(N_ext),
            "n_t0": int((extra_tiers == 0).sum()),
            "n_t1": int((extra_tiers == 1).sum()),
            "n_ext_repos": int(len(ext_rmap)),
            "ep_eff_M": round(real_b / 1e6, 2),
            "shares": (1.0, 0.0, 0.0),
            "scales": (1.0, 0.0, 0.0),
        }

    n_ext_repos = max(1, len(ext_rmap))
    ext_local_rid = repo_ids_all[N_base:] - base_max_rid
    ext_rtoks = np.bincount(ext_local_rid, weights=eff_L[N_base:], minlength=n_ext_repos)
    pos_rt = ext_rtoks[ext_rtoks > 0]
    med_rt = float(np.median(pos_rt)) if len(pos_rt) > 0 else 1.0
    ext_rw = np.clip((np.maximum(ext_rtoks, 1.0) / max(1.0, med_rt)) ** (-float(repo_alpha)), 0.20, 2.50)
    q_ext = np.minimum(1.0, ext_rw[ext_local_rid] / float(np.max(ext_rw)))
    if holdout_repo_hashes:
        for j in range(N_ext):
            if int(extra_repo_hashes[j]) in holdout_repo_hashes:
                q_ext[j] = 0.0

    t0_mask = (extra_tiers == 0)
    t1_mask = (extra_tiers == 1)
    p_raw_t0 = np.where(t0_mask, q_ext, 0.0)
    p_raw_t1 = np.where(t1_mask, q_ext, 0.0)

    E_base = float(np.sum(p_raw_base * eff_L[:N_base]))
    E_t0 = float(np.sum(p_raw_t0 * eff_L[N_base:]))
    E_t1 = float(np.sum(p_raw_t1 * eff_L[N_base:]))

    w_b = max(0.0, float(f_base)) if E_base > 0.0 else 0.0
    w_0 = max(0.0, float(f_t0)) if E_t0 > 0.0 else 0.0
    w_1 = max(0.0, float(f_t1)) if E_t1 > 0.0 else 0.0
    w_sum = w_b + w_0 + w_1
    if w_sum <= 1e-9:
        p_out = np.zeros(N_tot, dtype=np.float32)
        p_out[:N_base] = p_raw_base.astype(np.float32)
        return p_out, repo_ids_all, {"n_extra": N_ext, "fallback": True}
    w_b, w_0, w_1 = w_b / w_sum, w_0 / w_sum, w_1 / w_sum

    caps = []
    if w_b > 1e-6 and E_base > 0.0:
        caps.append(E_base / w_b)
    if w_0 > 1e-6 and E_t0 > 0.0:
        caps.append(E_t0 / w_0)
    if w_1 > 1e-6 and E_t1 > 0.0:
        caps.append(E_t1 / w_1)
    M_tot = min(caps) if caps else E_base

    s_b = min(1.0, (w_b * M_tot) / max(1.0, E_base)) if w_b > 1e-6 else 0.0
    s_0 = min(1.0, (w_0 * M_tot) / max(1.0, E_t0)) if w_0 > 1e-6 else 0.0
    s_1 = min(1.0, (w_1 * M_tot) / max(1.0, E_t1)) if w_1 > 1e-6 else 0.0

    p_all = np.zeros(N_tot, dtype=np.float32)
    p_all[:N_base] = np.clip(p_raw_base * s_b, 0.0, 1.0).astype(np.float32)
    p_all[N_base:] = np.clip(p_raw_t0 * s_0 + p_raw_t1 * s_1, 0.0, 1.0).astype(np.float32)

    real_b = float(np.sum(p_all[:N_base] * eff_L[:N_base]))
    real_0 = float(np.sum(p_all[N_base:][t0_mask] * eff_L[N_base:][t0_mask]))
    real_1 = float(np.sum(p_all[N_base:][t1_mask] * eff_L[N_base:][t1_mask]))
    real_sum = max(1.0, real_b + real_0 + real_1)

    stats = {
        "n_base": int(N_base),
        "n_extra": int(N_ext),
        "n_t0": int(t0_mask.sum()),
        "n_t1": int(t1_mask.sum()),
        "n_ext_repos": int(len(ext_rmap)),
        "ep_eff_M": round(real_sum / 1e6, 2),
        "shares": (round(real_b / real_sum, 3), round(real_0 / real_sum, 3), round(real_1 / real_sum, 3)),
        "scales": (round(s_b, 3), round(s_0, 3), round(s_1, 3)),
    }
    return p_all, repo_ids_all, stats


# ------------------------------------------------------------ Subprocess Worker Entrypoint (`python3 extra_curated.py <cfg>`)
_STREAM_WORKER_CTX = None


def _extract_tc_name_and_sig(tc_json_str: str):
    try:
        obj = json.loads(tc_json_str)
        if not isinstance(obj, dict):
            return "", None
        nm = str(obj.get("name") or "")
        args = obj.get("arguments")
        if isinstance(args, str):
            args = json.loads(args)
        if isinstance(args, dict):
            return nm, tuple(sorted(str(k) for k in args.keys()))
    except Exception:
        pass
    return "", None


def _format_ws_dir(rk_canon: str, ws_root: str, ws_sep: str, ws_suffix: str) -> str:
    if not rk_canon or not ws_root:
        return ""
    slug = rk_canon.replace("_", ws_sep, 1) if ("_" in rk_canon and ws_sep != "_") else rk_canon
    return f"/{ws_root}/{slug}{ws_suffix}"


def _normalize_openhands_twin(
    txt: str,
    rk_canon: str,
    train_sys_body: str,
    target_profile: dict = None,
    foreign_root: str = "",
    sub_name: str = "",
) -> str:
    """Zero-hardcoded-string structural schema alignment to runtime-profiled `<train_dir>` conventions (`§1.2` compliant)."""
    if not txt:
        return txt
    _ = sub_name
    prof = target_profile or {}
    target_tools = prof.get("target_tools") or set()
    sig_to_tool = prof.get("sig_to_tool") or {}
    strip_tr_banner = bool(prof.get("strip_tr_banner", False))
    ends_on_asst = bool(prof.get("ends_on_asst", True))
    ws_root = str(prof.get("ws_root") or "")
    ws_sep = str(prof.get("ws_sep") or "__")
    ws_suffix = str(prof.get("ws_suffix") or "")

    if train_sys_body:
        has_bos = txt.startswith(_BOS_TAG)
        st = len(_BOS_TAG) if has_bos else 0
        eot0 = txt.find("<|eot_id|>", st, st + 24576)
        if eot0 > st:
            cur_sys = txt[st : eot0 + 10]
            if cur_sys != train_sys_body:
                txt = (_BOS_TAG if has_bos else "") + train_sys_body + txt[eot0 + 10 :]

    if strip_tr_banner and "<tool_response>" in txt:
        txt = _TR_BANNER_RE.sub("<tool_response>", txt)

    if sig_to_tool and "<tool_call>" in txt:
        def _remap_tc(m):
            full = m.group(0)
            nm, sig = _extract_tc_name_and_sig(m.group(1))
            if nm and (nm not in target_tools) and sig and (sig in sig_to_tool):
                tgt = sig_to_tool[sig]
                return re.sub(
                    r'("name"\s*:\s*)"' + re.escape(nm) + r'"',
                    lambda mr: mr.group(1) + '"' + tgt + '"',
                    full,
                    count=1,
                )
            return full
        txt = _TOOL_CALL_SPAN_RE.sub(_remap_tc, txt)

    ws_target = _format_ws_dir(rk_canon, ws_root, ws_sep, ws_suffix)
    if ws_target:
        if foreign_root and foreign_root != ws_root and f"/{foreign_root}" in txt:
            txt = re.sub(
                rf"(?<![A-Za-z0-9_.-])/{re.escape(foreign_root)}(?=/|\"|'|\s|$)",
                ws_target,
                txt,
            )
        elif "_" in rk_canon and f"/{ws_root}/" in txt:
            repo_short = rk_canon.split("_", 1)[1]
            if repo_short and f"/{ws_root}/{repo_short}" in txt and ws_target not in txt:
                txt = re.sub(
                    rf"/{re.escape(ws_root)}/{re.escape(repo_short)}(?![A-Za-z0-9_\-])",
                    ws_target,
                    txt,
                )

    if ends_on_asst:
        last_hdr = max(txt.rfind(_ASST_HDR), txt.rfind(_TOOL_HDR))
        if last_hdr >= 0 and txt.startswith(_TOOL_HDR, last_hdr):
            txt = txt[:last_hdr]

    sys_end = txt.find("<|eot_id|>", 0, 24576)
    search_lo = (sys_end + 10) if sys_end > 0 else 0
    if "{}" in txt and target_tools:
        for m_term in _EMPTY_ARG_TC_RE.finditer(txt, search_lo):
            nm_empty = m_term.group(1)
            has_later_asst = txt.find(_ASST_HDR, m_term.end()) >= 0
            if (nm_empty not in target_tools) or has_later_asst:
                first_asst = txt.rfind(_ASST_HDR, search_lo, m_term.start())
                if first_asst >= search_lo:
                    txt = txt[:first_asst]
                else:
                    txt = txt[: m_term.start()].rstrip() + "<|eot_id|>"
                break
    return txt


def _demote_empty_args_cats_(arr: np.ndarray, cats: np.ndarray, ctok) -> int:
    """Demotes any `<= 2`-token empty-dict `"{}"` `<tool_args>` span (`cat 6/7`) to `cat 1` (`sys`, w=0.04)."""
    is_arg = (cats == 6) | (cats == 7)
    if not np.any(is_arg):
        return 0
    padded = np.empty(len(is_arg) + 2, dtype=np.bool_)
    padded[0] = False
    padded[-1] = False
    padded[1:-1] = is_arg
    diff = np.flatnonzero(padded[1:] != padded[:-1])
    demoted = 0
    for k in range(0, len(diff), 2):
        r0, r1 = int(diff[k]), int(diff[k + 1])
        if (r1 - r0) <= 2:
            s = ctok.decode(arr[r0:r1].tolist()).strip()
            if s == "{}":
                cats[r0:r1] = 1
                demoted += 1
    return demoted


def _detect_subset_foreign_root(docs: list, target_ws_root: str) -> str:
    """Finds a container root `/<root>/...` shared across `>= 40%` of sampled docs (distinct from OS roots & `target_ws_root`)."""
    doc_cnt = collections.Counter()
    sample = docs[:32]
    if not sample:
        return ""
    for txt in sample:
        seen_in_doc = set()
        for m_tc in _TOOL_CALL_SPAN_RE.finditer(txt):
            seg_txt = m_tc.group(1)
            for m_p in _ABS_ROOT_SEG_RE.finditer(seg_txt):
                rseg = m_p.group(1)
                if rseg not in _STD_OS_ROOTS and rseg != target_ws_root:
                    seen_in_doc.add(rseg)
        for rseg in seen_in_doc:
            doc_cnt[rseg] += 1
    if not doc_cnt:
        return ""
    top_root, top_docs = doc_cnt.most_common(1)[0]
    return top_root if top_docs >= max(6, int(0.40 * len(sample))) else ""


def _scan_primary_repo_index(primary_gz: str, doc_indices_path: str, known_repo_hashes=(), max_scan_s: float = 2.5):
    """Profiles `<train_dir>/sessions.jsonl.gz` at runtime (`0` hardcoded tool names, workspace roots, or banners)."""
    train_sys_body = ""
    target_think_rate = 0.0
    target_tools = set()
    target_profile = {
        "target_tools": set(),
        "sig_to_tool": {},
        "strip_tr_banner": False,
        "ends_on_asst": True,
        "ws_root": "",
        "ws_sep": "__",
        "ws_suffix": "",
        "non_think_tools": True,
    }
    res1_hashes = set(int(x) for x in known_repo_hashes if int(x) != 0)
    if not primary_gz or not os.path.isfile(primary_gz):
        return train_sys_body, target_think_rate, target_tools, target_profile, res1_hashes
    active_idx_set = None
    if not res1_hashes and doc_indices_path and os.path.isfile(doc_indices_path):
        try:
            di = np.load(doc_indices_path)
            active_idx_set = set(int(x) for x in di.tolist())
        except Exception:
            active_idx_set = None
    try:
        import pyarrow as pa
        sys_cnt = collections.Counter()
        tool_cnt = collections.Counter()
        sig_tool_cnt = collections.defaultdict(collections.Counter)
        ws_tmpl_cnt = collections.Counter()
        think_hits = 0
        end_asst_hits = 0
        tr_tot, tr_banner_hits = 0, 0
        n_probe = 0
        with gzip.open(primary_gz, "rt", encoding="utf-8") as fg0:
            for _ in range(40):
                ln0 = fg0.readline()
                if not ln0:
                    break
                try:
                    obj0 = json.loads(ln0)
                except Exception:
                    continue
                t0_txt = str(obj0.get("text") or "")
                if not t0_txt:
                    continue
                n_probe += 1
                s0 = t0_txt[len(_BOS_TAG) :] if t0_txt.startswith(_BOS_TAG) else t0_txt
                eot0 = s0.find("<|eot_id|>", 0, 24576)
                if eot0 > 0:
                    sys_cnt[s0[: eot0 + 10]] += 1
                if "<think>" in t0_txt:
                    think_hits += 1
                last_h = max(t0_txt.rfind(_ASST_HDR), t0_txt.rfind(_TOOL_HDR))
                if last_h >= 0 and t0_txt.startswith(_ASST_HDR, last_h):
                    end_asst_hits += 1
                tr_tot += t0_txt.count("<tool_response>")
                tr_banner_hits += len(_TR_BANNER_RE.findall(t0_txt))

                rk0 = canon_repo_key(obj0.get("repo_key") or obj0.get("repo") or "")
                repo_tail = rk0.split("_", 1)[1] if "_" in rk0 else rk0
                for m_tc in _TOOL_CALL_SPAN_RE.finditer(t0_txt):
                    tc_body = m_tc.group(1)
                    nm, sig = _extract_tc_name_and_sig(tc_body)
                    if nm:
                        tool_cnt[nm] += 1
                        if sig is not None and len(sig) > 0:
                            sig_tool_cnt[sig][nm] += 1
                    if repo_tail and len(repo_tail) >= 3:
                        for m_p in _ABS_ROOT_SEG_RE.finditer(tc_body):
                            rseg, subseg = m_p.group(1), m_p.group(2)
                            if rseg in _STD_OS_ROOTS:
                                continue
                            low_sub = subseg.lower()
                            pos_tail = low_sub.find(repo_tail)
                            if pos_tail >= 0:
                                sep_s = "__" if "__" in subseg[: max(2, pos_tail)] else "_"
                                suf_s = subseg[pos_tail + len(repo_tail) :]
                                ws_tmpl_cnt[(rseg, sep_s, suf_s)] += 1

        if sys_cnt:
            train_sys_body = sys_cnt.most_common(1)[0][0]
        if n_probe > 0:
            target_think_rate = float(think_hits) / float(n_probe)
        target_tools = {k for k, v in tool_cnt.items() if v >= 2} or set(tool_cnt.keys())

        sig_to_tool = {}
        for sig, cnt_map in sig_tool_cnt.items():
            valid = [(nm, c) for nm, c in cnt_map.items() if nm in target_tools]
            if len(valid) == 1:
                sig_to_tool[sig] = valid[0][0]
            elif len(valid) > 1:
                valid.sort(key=lambda kv: -kv[1])
                if valid[0][1] >= 4 * valid[1][1]:
                    sig_to_tool[sig] = valid[0][0]

        ws_root, ws_sep, ws_suffix = "", "__", ""
        if ws_tmpl_cnt:
            (ws_root, ws_sep, ws_suffix), _ = ws_tmpl_cnt.most_common(1)[0]

        target_profile = {
            "target_tools": set(target_tools),
            "sig_to_tool": sig_to_tool,
            "strip_tr_banner": (float(tr_banner_hits) / float(max(1, tr_tot))) < 0.10,
            "ends_on_asst": (float(end_asst_hits) / float(max(1, n_probe))) >= 0.80,
            "ws_root": ws_root,
            "ws_sep": ws_sep,
            "ws_suffix": ws_suffix,
        }

        if not res1_hashes and max_scan_s > 0.0:
            t_scan0 = time.perf_counter()
            stream = pa.input_stream(primary_gz, compression="gzip", buffer_size=4 << 20)
            buf = bytearray()
            row_idx = 0
            while (time.perf_counter() - t_scan0) < max_scan_s:
                chunk = stream.read(2 << 20)
                if not chunk:
                    break
                pos = 0
                while True:
                    nl = chunk.find(b"\n", pos)
                    if nl < 0:
                        buf.extend(chunk[pos:])
                        break
                    if buf:
                        buf.extend(chunk[pos:nl])
                        raw_ln = bytes(buf)
                        buf.clear()
                    else:
                        raw_ln = chunk[pos:nl]
                    pos = nl + 1
                    if not raw_ln:
                        continue
                    cur_i = row_idx
                    row_idx += 1
                    if active_idx_set is not None and cur_i not in active_idx_set:
                        continue
                    p_t = raw_ln.find(b'"text"', 0, 512)
                    hdr_b = raw_ln[:p_t] if p_t > 0 else raw_ln[:400]
                    if b'"resolved": 1' not in hdr_b and b'"resolved": true' not in hdr_b:
                        continue
                    if p_t > 2:
                        try:
                            h_obj = json.loads(raw_ln[: p_t - 2] + b"}")
                            rk = h_obj.get("repo_key") or h_obj.get("repo") or ""
                            if rk:
                                res1_hashes.add(hash_repo_key(rk))
                        except Exception:
                            pass
    except Exception:
        pass
    return train_sys_body, target_think_rate, target_tools, target_profile, res1_hashes


def _sample_extra_subset_gz(gz_path: str, max_keep: int = 36, max_scan: int = 180):
    import pyarrow as pa
    docs, langs = [], []
    scanned, r1_cnt = 0, 0
    fh = None
    try:
        fh = pa.input_stream(gz_path, compression="gzip", buffer_size=512 << 10)
        buf = b""
        while len(docs) < max_keep and scanned < max_scan:
            ch = fh.read(512 << 10)
            if not ch:
                break
            buf += ch
            lines = buf.split(b"\n")
            buf = lines.pop()
            for raw in lines:
                if not raw:
                    continue
                scanned += 1
                hdr = raw[:512]
                is_r1 = (b'"resolved": 1' in hdr) or (b'"resolved":1' in hdr) or (b'"resolved": true' in hdr)
                if is_r1:
                    r1_cnt += 1
                if (not is_r1) and scanned < (max_scan // 2):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                rv = obj.get("resolved")
                if rv is True or rv == 1 or str(rv) == "1" or scanned >= (max_scan // 2):
                    t = obj.get("text") or ""
                    if t:
                        docs.append(t)
                        langs.append(str(obj.get("language") or "python").strip().lower())
                        if len(docs) >= max_keep:
                            break
    except Exception:
        pass
    finally:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
    return docs, langs, r1_cnt


def _discover_extra_specs(
    extra_root: str,
    train_sys_body: str,
    target_think_rate: float,
    target_tools: set,
    target_profile: dict,
    max_toks_eff: int,
    max_docs_per: int,
    budget_s: float,
    enc_t: int,
    min_free_bytes: int,
    r2_stride_t0: int,
    r2_stride_t1: int,
    r2_stride_c8: int,
    max_subs: int = 7,
) -> list:
    """`§1.2`-compliant runtime subset admission & tiering (`0` hardcoded subset, tool, or path names)."""
    if not extra_root or not os.path.isdir(extra_root):
        return []
    req_think = target_think_rate >= 0.50
    req_tools = len(target_tools) > 0
    sig_to_tool = (target_profile or {}).get("sig_to_tool") or {}
    ws_root = str((target_profile or {}).get("ws_root") or "")

    cand_subs = []
    for sub_n in sorted(os.listdir(extra_root)):
        gz_p = os.path.join(extra_root, sub_n, "sessions.jsonl.gz")
        if os.path.isfile(gz_p):
            cand_subs.append((sub_n, gz_p))
    if not cand_subs:
        return []

    with ThreadPoolExecutor(max_workers=min(8, len(cand_subs))) as ex_probe:
        sampled_list = list(ex_probe.map(lambda item: _sample_extra_subset_gz(item[1], max_keep=32, max_scan=160), cand_subs))

    t0_cands, t1a_cands, t1b_cands, fallback_cands = [], [], [], []
    for (sub_n, gz_p), (docs, langs, r1_cnt) in zip(cand_subs, sampled_list):
        if not docs:
            continue
        fallback_cands.append((sub_n, gz_p, ""))
        if r1_cnt <= 0:
            continue
        foreign_root = _detect_subset_foreign_root(docs, ws_root)
        sys_m, th_m, sys_len_sum = 0, 0, 0
        raw_tc_tot, raw_tc_hit, norm_tc_hit = 0, 0, 0
        non_py = sum(1 for lg in langs if lg != "python")
        for txt in docs:
            s = txt[len(_BOS_TAG) :] if txt.startswith(_BOS_TAG) else txt
            if train_sys_body and s.startswith(train_sys_body):
                sys_m += 1
            eot0 = s.find("<|eot_id|>", 0, 24576)
            if eot0 > 0:
                sys_len_sum += eot0
            has_th = "<think>" in txt
            if has_th:
                th_m += 1
            if req_think and not has_th:
                continue
            for m_tc in _TOOL_CALL_SPAN_RE.finditer(txt):
                nm, sig = _extract_tc_name_and_sig(m_tc.group(1))
                if not nm:
                    continue
                raw_tc_tot += 1
                if nm in target_tools:
                    raw_tc_hit += 1
                    norm_tc_hit += 1
                elif sig == () or (sig is not None and sig in sig_to_tool):
                    norm_tc_hit += 1
        n_d = float(len(docs))
        sys_r = sys_m / n_d
        th_r = th_m / n_d
        non_py_r = non_py / n_d
        avg_sys_len = sys_len_sum / n_d
        raw_tc_r = (raw_tc_hit / float(raw_tc_tot)) if raw_tc_tot > 0 else (0.0 if req_tools else 1.0)
        norm_tc_r = (norm_tc_hit / float(raw_tc_tot)) if raw_tc_tot > 0 else (0.0 if req_tools else 1.0)

        if req_think and th_r < 0.80:
            continue
        if sys_r >= 0.80 and ((not req_tools) or raw_tc_r >= 0.90):
            r2_st = 1 if non_py_r >= 0.30 else r2_stride_t0
            t0_cands.append((sub_n, gz_p, 0, False, 3.0, r2_st, foreign_root))
        elif sys_r < 0.80 and ((not req_tools) or raw_tc_r >= 0.90):
            t1a_cands.append((sub_n, gz_p, 1, True, 2.4, r2_stride_t1, foreign_root))
        elif sys_r < 0.80 and ((not req_tools) or norm_tc_r >= 0.90) and avg_sys_len >= 1500.0:
            r2_st = r2_stride_c8 if non_py_r >= 0.10 else r2_stride_t1
            t1b_cands.append((sub_n, gz_p, 1, True, 1.5, r2_st, foreign_root))

    chosen = (t0_cands + t1a_cands + t1b_cands)[: max(1, int(max_subs))]
    if not chosen and fallback_cands:
        chosen = [(sub_n, gz_p, 0, True, 1.0, 1, froot) for (sub_n, gz_p, froot) in fallback_cands[: max(1, int(max_subs))]]
    if not chosen:
        return []

    w_sum = max(1e-9, sum(float(x[4]) for x in chosen))
    specs = []
    for sub_n, gz_p, tier_i, is_cn, w_i, r2_st, froot in chosen:
        frac_tok = float(w_i) / w_sum
        specs.append({
            "subset": sub_n,
            "tier": int(tier_i),
            "cnorm": bool(is_cn),
            "foreign_root": str(froot or ""),
            "r2_py_stride": int(r2_st),
            "gz_path": gz_p,
            "max_toks": max(500_000, int(round(max_toks_eff * frac_tok))),
            "max_docs": int(max_docs_per),
            "budget_s": float(budget_s),
            "enc_threads": int(enc_t),
            "min_free_bytes": int(min_free_bytes),
        })
    return specs


def _stream_subset_worker(spec: dict) -> dict:
    """Streams, byte-header filters (`R0/R1`/non-Py priority), normalizes, encodes, and tags one `extra/<sub_name>` file."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import pyarrow as pa

    code_dir, tok_pkl_path, out_dir, train_sys_body, target_profile, req_think, res1_hashes, holdout_hashes = _STREAM_WORKER_CTX
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import model as M
    from data_pipeline import ToolArgsTokenTagger, _find_first_asst_pos

    sub_name = str(spec["subset"])
    tier = int(spec["tier"])
    is_cnorm = bool(spec.get("cnorm", False))
    foreign_root = str(spec.get("foreign_root") or "")
    r2_py_stride = max(1, int(spec.get("r2_py_stride", 2)))
    gz_path = str(spec["gz_path"])
    max_toks = int(spec["max_toks"])
    max_docs = int(spec["max_docs"])
    budget_s = float(spec["budget_s"])
    enc_threads = max(1, int(spec["enc_threads"]))
    min_free_bytes = int(spec.get("min_free_bytes", 5 << 30))

    t0 = time.perf_counter()
    ctok = M.CopyTikTok.load_file(tok_pkl_path)
    tagger = ToolArgsTokenTagger(ctok)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    eot_id = getattr(tagger, "eot_id", None)
    use_native_np = getattr(ctok._enc, "encode_to_numpy", None) is not None
    enc_pool = ThreadPoolExecutor(max_workers=enc_threads) if (use_native_np and enc_threads > 1) else None

    u16_path = os.path.join(out_dir, f"part_{sub_name}.u16")
    u8_path = os.path.join(out_dir, f"part_{sub_name}.u8")
    meta_path = os.path.join(out_dir, f"part_{sub_name}.npz")

    lens_list, ph_list, sh_list, rh_list = [], [], [], []
    written_toks = 0
    kept_docs = 0
    scanned_docs = 0
    kept_non_py = 0
    kept_comp = 0
    r2_py_seen = 0

    batch_texts, batch_rhashes = [], []
    BATCH_SZ = 32

    def _flush_batch(f_u16, f_u8):
        nonlocal written_toks, kept_docs
        if not batch_texts:
            return True
        try:
            if shutil.disk_usage(out_dir).free < min_free_bytes:
                batch_texts.clear()
                batch_rhashes.clear()
                return False
        except OSError:
            pass
        if enc_pool is not None:
            enc_list = list(enc_pool.map(ctok.encode_native, batch_texts))
        elif use_native_np:
            enc_list = [ctok.encode_native(t_s) for t_s in batch_texts]
        else:
            enc_list = ctok.encode_batch(batch_texts, num_threads=enc_threads)
        u16_parts, u8_parts = [], []
        for ids, rh in zip(enc_list, batch_rhashes):
            n_ids = len(ids)
            n_i = n_ids + 2
            if n_i < 64:
                continue
            arr = np.empty(n_i, dtype=np.uint16)
            arr[0] = bos_id
            if n_ids:
                arr[1 : 1 + n_ids] = ids
            arr[-1] = eos_id

            ids_no_eos = arr[:-1].astype(np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
            _demote_empty_args_cats_(arr, c_arr, ctok)

            head = arr[: min(n_i, 4096)]
            end_u = _find_first_asst_pos(head, tagger)
            if end_u <= 0:
                if eot_id is not None:
                    eots = np.flatnonzero(head == eot_id)
                    end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
                else:
                    end_u = min(len(head), 512)
            ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
            sess_span = head[end_u : min(len(head), end_u + 1024)] if end_u < len(head) else head[: min(len(head), 1024)]
            sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")

            u16_parts.append(arr)
            u8_parts.append(c_arr)
            lens_list.append(n_i)
            ph_list.append(np.uint64(ph))
            sh_list.append(np.uint64(sh))
            rh_list.append(np.int64(rh))
            written_toks += n_i
            kept_docs += 1
            if written_toks >= max_toks or (max_docs > 0 and kept_docs >= max_docs):
                break

        if u16_parts:
            f_u16.write(np.concatenate(u16_parts).tobytes())
            f_u8.write(np.concatenate(u8_parts).tobytes())
        batch_texts.clear()
        batch_rhashes.clear()
        return (written_toks < max_toks) and (max_docs <= 0 or kept_docs < max_docs)

    try:
        with open(u16_path, "wb") as f_u16, open(u8_path, "wb") as f_u8:
            stream = pa.input_stream(gz_path, compression="gzip", buffer_size=8 << 20)
            buf = bytearray()
            stop_now = False
            while not stop_now:
                if time.perf_counter() - t0 >= budget_s:
                    break
                chunk = stream.read(2 << 20)
                if not chunk:
                    break
                pos = 0
                while True:
                    nl = chunk.find(b"\n", pos)
                    if nl < 0:
                        buf.extend(chunk[pos:])
                        break
                    if buf:
                        buf.extend(chunk[pos:nl])
                        raw_line = bytes(buf)
                        buf.clear()
                    else:
                        raw_line = chunk[pos:nl]
                    pos = nl + 1
                    if not raw_line:
                        continue
                    scanned_docs += 1

                    p_txt = raw_line.find(b'"text"', 0, 220)
                    hdr_slice = raw_line[:p_txt] if p_txt > 0 else raw_line[:180]
                    if b'"resolved": 1' not in hdr_slice and b'"resolved": true' not in hdr_slice:
                        continue

                    rk_canon = ""
                    lang = "python"
                    rh = 0
                    is_comp = True
                    if p_txt > 2:
                        try:
                            h_obj = json.loads(raw_line[: p_txt - 2] + b"}")
                            rk_canon = canon_repo_key(h_obj.get("repo_key") or h_obj.get("repo") or "")
                            lang = str(h_obj.get("language") or "python").strip().lower()
                        except Exception:
                            rk_canon = ""
                    if rk_canon:
                        rh = hash_repo_key(rk_canon)
                        if rh in holdout_hashes:
                            continue
                        is_comp = (rh not in res1_hashes)
                    else:
                        rh = hash_repo_key(f"__ext_{sub_name}_{scanned_docs}__")

                    is_non_py = (lang != "python")
                    if not is_comp and not is_non_py and r2_py_stride > 1:
                        r2_py_seen += 1
                        if (r2_py_seen % r2_py_stride) != 1:
                            continue

                    if b"<tool_call>" not in raw_line:
                        continue
                    if req_think and b"<think>" not in raw_line:
                        continue
                    try:
                        obj = json.loads(raw_line)
                    except Exception:
                        continue
                    rv = obj.get("resolved")
                    if rv is not True and rv != 1 and str(rv) != "1":
                        continue
                    txt = obj.get("text")
                    if not txt or (req_think and "<think>" not in txt):
                        continue
                    if txt.startswith("<|begin_of_text|>"):
                        txt = txt[17:]
                    if txt.endswith("<|end_of_text|>"):
                        txt = txt[:-15]
                    if is_cnorm:
                        txt = _normalize_openhands_twin(
                            txt,
                            rk_canon,
                            train_sys_body,
                            target_profile=target_profile,
                            foreign_root=foreign_root,
                            sub_name=sub_name,
                        )

                    if is_non_py:
                        kept_non_py += 1
                    if is_comp:
                        kept_comp += 1
                    batch_texts.append(txt)
                    batch_rhashes.append(rh)
                    if len(batch_texts) >= BATCH_SZ:
                        if not _flush_batch(f_u16, f_u8):
                            stop_now = True
                            break
                        if time.perf_counter() - t0 >= budget_s:
                            stop_now = True
                            break
            if not stop_now and batch_texts and (time.perf_counter() - t0 < budget_s + 2.0):
                _flush_batch(f_u16, f_u8)
    finally:
        if enc_pool is not None:
            enc_pool.shutdown(wait=True)

    np.savez(
        meta_path,
        lens=np.asarray(lens_list, dtype=np.int64),
        prompt_hashes=np.asarray(ph_list, dtype=np.uint64),
        sess_hashes=np.asarray(sh_list, dtype=np.uint64),
        repo_hashes=np.asarray(rh_list, dtype=np.int64),
        tier=np.full(len(lens_list), tier, dtype=np.int8),
    )
    return {
        "subset": sub_name,
        "tier": tier,
        "cnorm": is_cnorm,
        "scanned": scanned_docs,
        "kept": kept_docs,
        "non_py": kept_non_py,
        "comp_r01": kept_comp,
        "toks": written_toks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "u16_path": u16_path,
        "u8_path": u8_path,
        "meta_path": meta_path,
    }


def _run_builder_main(cfg_path: str):
    global _STREAM_WORKER_CTX
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    t0 = time.perf_counter()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    code_dir = str(cfg["code_dir"])
    tok_pkl_path = str(cfg["tok_pkl_path"])
    out_dir = str(cfg["out_dir"])
    done_json = str(cfg["done_json"])
    extra_root = str(cfg.get("extra_root") or "")
    primary_gz = str(cfg.get("primary_gz") or "")
    doc_indices_path = str(cfg.get("doc_indices_path") or "")
    holdout_hashes = set(int(x) for x in cfg.get("holdout_hashes", []))
    known_repo_hashes = cfg.get("primary_repo_hashes", [])

    train_sys_body, target_think_rate, target_tools, target_profile, res1_hashes = _scan_primary_repo_index(
        primary_gz, doc_indices_path, known_repo_hashes=known_repo_hashes
    )
    req_think = bool(target_think_rate >= 0.50)
    specs = list(cfg.get("specs") or [])
    if not specs and extra_root:
        specs = _discover_extra_specs(
            extra_root=extra_root,
            train_sys_body=train_sys_body,
            target_think_rate=target_think_rate,
            target_tools=target_tools,
            target_profile=target_profile,
            max_toks_eff=int(cfg["max_toks_eff"]),
            max_docs_per=int(cfg["max_docs_per"]),
            budget_s=float(cfg["budget_s"]),
            enc_t=int(cfg["enc_t"]),
            min_free_bytes=int(cfg["min_free_bytes"]),
            r2_stride_t0=int(cfg["r2_stride_t0"]),
            r2_stride_t1=int(cfg["r2_stride_t1"]),
            r2_stride_c8=int(cfg["r2_stride_c8"]),
            max_subs=int(cfg.get("max_subs", 7)),
        )
    if not specs:
        tmp_done = done_json + ".tmp"
        with open(tmp_done, "w", encoding="utf-8") as fd:
            json.dump({"ok": False, "reason": "no_compatible_extra_subsets", "total_docs": 0, "total_toks": 0}, fd)
        os.replace(tmp_done, done_json)
        return
    _STREAM_WORKER_CTX = (code_dir, tok_pkl_path, out_dir, train_sys_body, target_profile, req_think, res1_hashes, holdout_hashes)
    n_workers = min(len(specs), max(1, int(cfg.get("n_workers", len(specs)))))
    if n_workers <= 1:
        part_infos = [_stream_subset_worker(sp) for sp in specs]
    else:
        mp_ctx = multiprocessing.get_context("fork")
        pool = mp_ctx.Pool(processes=n_workers)
        try:
            part_infos = pool.map(_stream_subset_worker, specs)
        finally:
            pool.close()
            pool.join()

    merged_u16 = os.path.join(out_dir, "extra_toks.u16")
    merged_u8 = os.path.join(out_dir, "extra_cats.u8")
    merged_meta = os.path.join(out_dir, "extra_meta.npz")

    lens_all, ph_all, sh_all, rh_all, tier_all = [], [], [], [], []
    total_toks = 0
    with open(merged_u16, "wb") as fo16, open(merged_u8, "wb") as fo8:
        for pi in part_infos:
            if int(pi["kept"]) <= 0 or int(pi["toks"]) <= 0:
                for k_rm in ("u16_path", "u8_path", "meta_path"):
                    if os.path.exists(pi[k_rm]):
                        try:
                            os.unlink(pi[k_rm])
                        except OSError:
                            pass
                continue
            with open(pi["u16_path"], "rb") as fi16:
                shutil.copyfileobj(fi16, fo16, length=16 << 20)
            with open(pi["u8_path"], "rb") as fi8:
                shutil.copyfileobj(fi8, fo8, length=16 << 20)
            m = np.load(pi["meta_path"])
            lens_all.append(m["lens"])
            ph_all.append(m["prompt_hashes"])
            sh_all.append(m["sess_hashes"])
            rh_all.append(m["repo_hashes"])
            tier_all.append(m["tier"])
            total_toks += int(pi["toks"])
            for k_rm in ("u16_path", "u8_path", "meta_path"):
                try:
                    os.unlink(pi[k_rm])
                except OSError:
                    pass

    if lens_all:
        lens_cat = np.concatenate(lens_all)
        ends = np.cumsum(lens_cat, dtype=np.int64)
        starts = np.empty_like(ends)
        starts[0] = 0
        starts[1:] = ends[:-1]
        rel_offs = np.stack([starts, ends], axis=1)
        ph_cat = np.concatenate(ph_all)
        sh_cat = np.concatenate(sh_all)
        rh_cat = np.concatenate(rh_all)
        tier_cat = np.concatenate(tier_all)
    else:
        rel_offs = np.zeros((0, 2), dtype=np.int64)
        ph_cat = np.zeros(0, dtype=np.uint64)
        sh_cat = np.zeros(0, dtype=np.uint64)
        rh_cat = np.zeros(0, dtype=np.int64)
        tier_cat = np.zeros(0, dtype=np.int8)

    np.savez(
        merged_meta,
        rel_offs=rel_offs,
        prompt_hashes=ph_cat,
        sess_hashes=sh_cat,
        repo_hashes=rh_cat,
        tiers=tier_cat,
    )
    summary = {
        "ok": True,
        "out_dir": out_dir,
        "u16_path": merged_u16,
        "u8_path": merged_u8,
        "meta_path": merged_meta,
        "total_docs": int(len(rel_offs)),
        "total_toks": int(total_toks),
        "n_primary_res1_repos": int(len(res1_hashes)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parts": [{k: v for k, v in p.items() if k not in ("u16_path", "u8_path", "meta_path")} for p in part_infos],
    }
    tmp_done = done_json + ".tmp"
    with open(tmp_done, "w", encoding="utf-8") as fd:
        json.dump(summary, fd)
    os.replace(tmp_done, done_json)


class AsyncExtraCuratedBuilder:
    """Rank-0 background subprocess builder for curated `/data/train/extra/` (`0.0s` GPU wait, zero CUDA/NCCL fork)."""

    def __init__(
        self,
        train_split_dir: str,
        tok_pkl_path: str,
        prefer_tmp_dir: str,
        fallback_dir: str,
        target_train_wall: float,
        max_toks: int,
        smoke_small: bool = False,
        mode: int = 2,
        holdout_hashes=(),
        primary_repo_hashes=(),
    ):
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._t0 = time.perf_counter()
        self._proc = None
        self.extra_dir = None
        self.done_json = None

        extra_root = resolve_extra_root(train_split_dir)
        if not extra_root:
            self.error = "no_extra_dir"
            return

        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        if smoke_small:
            budget_s = 8.0
            max_toks_eff = min(int(max_toks), 4_000_000)
            max_docs_per = 8
            n_workers = 2
            enc_t = 1
            min_free_gb = 2.0
            r2_stride_t0 = 1
            r2_stride_t1 = 1
            r2_stride_c8 = 1
        else:
            wall_ref = float(target_train_wall) if float(target_train_wall) > 60.0 else 3600.0
            budget_s = min(260.0, max(30.0, 0.085 * wall_ref))
            max_toks_eff = max(64_000_000, int(max_toks))
            max_docs_per = 0
            max_pool_w = 7 if int(mode) >= 2 else 5
            n_workers = min(max_pool_w, max(1, n_cpu // 4))
            enc_t = max(1, min(3, n_cpu // 20))
            min_free_gb = max(8.0, (max_toks_eff * 3.2) / float(1 << 30) + 4.0)
            r2_stride_t0 = 3 if wall_ref <= 1200.0 else 2
            r2_stride_t1 = 6 if wall_ref <= 1200.0 else 5
            r2_stride_c8 = 3 if wall_ref <= 1200.0 else 2

        self.timeout_s = budget_s + 45.0
        self.extra_dir = _pick_extra_dir(
            os.path.dirname(prefer_tmp_dir) if prefer_tmp_dir else tempfile.gettempdir(), fallback_dir, min_free_gb
        )
        self.done_json = os.path.join(self.extra_dir, "done.json")
        cfg_path = os.path.join(self.extra_dir, "builder_cfg.json")

        max_subs = 9 if int(mode) >= 2 else 5
        min_free_bytes = 5 << 30 if not smoke_small else 512 << 20
        code_dir = os.path.dirname(os.path.abspath(__file__))
        doc_indices_p = os.path.join(prefer_tmp_dir, "doc_indices.npy") if prefer_tmp_dir else ""
        with open(cfg_path, "w", encoding="utf-8") as fc:
            json.dump({
                "code_dir": code_dir,
                "tok_pkl_path": os.path.abspath(tok_pkl_path),
                "out_dir": self.extra_dir,
                "done_json": self.done_json,
                "extra_root": extra_root,
                "primary_gz": _resolve_primary_sessions_gz(train_split_dir),
                "doc_indices_path": doc_indices_p if os.path.isfile(doc_indices_p) else "",
                "holdout_hashes": [int(x) for x in holdout_hashes if int(x) != 0],
                "primary_repo_hashes": [int(x) for x in primary_repo_hashes if int(x) != 0],
                "n_workers": n_workers,
                "max_toks_eff": max_toks_eff,
                "max_docs_per": max_docs_per,
                "budget_s": budget_s,
                "enc_t": enc_t,
                "min_free_bytes": min_free_bytes,
                "r2_stride_t0": r2_stride_t0,
                "r2_stride_t1": r2_stride_t1,
                "r2_stride_c8": r2_stride_c8,
                "max_subs": max_subs,
            }, fc)

        self._proc = subprocess.Popen(
            [sys.executable, "-I", os.path.abspath(__file__), cfg_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def try_join(self, max_wait_s: float = 0.0, force_kill: bool = False):
        if self.result is not None or (self._proc is None and self.error is not None):
            return self.result, self.elapsed_s, self.error
        if self._proc is None:
            return None, 0.0, "not_started"
        if max_wait_s <= 0.0 and not force_kill and self._proc.poll() is None:
            return None, time.perf_counter() - self._t0, "running"
        try:
            wait_t = max(0.05, float(max_wait_s))
            try:
                _, err_b = self._proc.communicate(timeout=wait_t)
            except subprocess.TimeoutExpired:
                if not force_kill and (time.perf_counter() - self._t0) < self.timeout_s:
                    return None, time.perf_counter() - self._t0, "running"
                self._proc.kill()
                self._proc.wait()
                self._proc = None
                self.error = f"timeout>{self.timeout_s:.0f}s"
                return None, time.perf_counter() - self._t0, self.error
            rc = self._proc.returncode
            self._proc = None
            self.elapsed_s = time.perf_counter() - self._t0
            if rc != 0:
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:200]}"
                return None, self.elapsed_s, self.error
            if not self.done_json or not os.path.isfile(self.done_json):
                self.error = "missing_done_json"
                return None, self.elapsed_s, self.error
            with open(self.done_json, "r", encoding="utf-8") as fd:
                self.result = json.load(fd)
            return self.result, self.elapsed_s, None
        except Exception as exc:
            self._proc = None
            self.error = f"join_exc:{type(exc).__name__}:{exc}"
            return None, time.perf_counter() - self._t0, self.error

    def close(self, rank: int = 0):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None
        if rank == 0 and self.extra_dir and os.path.isdir(self.extra_dir):
            try:
                shutil.rmtree(self.extra_dir, ignore_errors=True)
            except Exception:
                pass
            self.extra_dir = None


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        _run_builder_main(sys.argv[1])
