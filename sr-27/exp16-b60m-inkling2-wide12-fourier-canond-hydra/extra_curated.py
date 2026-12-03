"""Zero-idle curated `<data>/train/extra/` async background builder + zero-copy dual-slab corpus view.

100% runtime-adaptive (`README.md §1.2` zero-hardcoding compliant):
1. **Dynamic Subset Discovery & Harness Bijection (`discover_curated_extra_pools`)**:
   Profiles `<data>/train` at runtime (system prompt body, workspace root, tool names & argument-key signatures,
   `<think>` rate, `<tool_response>` prefix, empty-`{}` argument rate, modal language) and compares every candidate
   `<data>/train/extra/*/sessions.jsonl.gz` against those empirical statistics:
   - **Tier 0 (`cnorm=False`)**: exact system-prompt + workspace + tool-schema twins, ranked by lowest tool-signature
     Jensen-Shannon divergence and multilingual diversity.
   - **Tier 1 (`cnorm=True`)**: multi-tool compatible harnesses normalized losslessly via runtime-derived tool-name
     bijection, `<tool_response>` prefix stripping, workspace-root rewriting, system-body swapping, and empty terminal
     call stripping.
2. **Whole-File Multilingual EOF Pacing (`zlib.crc32` 180-Byte Header Pre-Thinning)**:
   Detects prefix language-sorted subsets (`head_modal_lang != ""`) vs byte-0 shuffled subsets and calibrates
   deterministic header keep probabilities from `stats.json` / file size so workers stream `0 -> EOF` instead of
   stopping inside a single-language prefix, harvesting tail multilingual (`go/ts/js/rust/java/php/cpp`) repositories.
3. **Dynamic Empty-`{}` `<tool_args>` Demotion**:
   When primary `<data>/train` has near-zero empty `{}` tool arguments (`< 1%`), demotes `<tool_args>{}</tool_args>`
   tokens in `extra/` from `args_synth`/`args_copy` (`cat=6/7`) to `sys` (`cat=1`, `w_sys=0.04`).
4. **100% Pure Target-Agent WSD Cooldown Annealing (`Stage 3: f_base = 1.0, f_t0 = 0.0, f_t1 = 0.0`)**:
   Concentrates WSD LR decay and Frobenius-Sphere SWA strictly on primary `<data>/train`.
"""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

_VERSION_SUF_RE = re.compile(r"__\d+(?:\.\d+)*$")
_TC_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_WS_ROOT_RE = re.compile(r"(/(?:workspace|testbed|repo|app|code|src))(?:/|\b)")
_OBS_PREF_RE = re.compile(r"<tool_response>([A-Z][A-Z0-9_]{2,19}:\r?\n)")
_TRUNC_MARKER_RE = re.compile(r"\[\.\.\.[^\]]{5,80}\.\.\.\]")

_LANG_ALIASES = {
    "py": "python",
    "python3": "python",
    "ts": "typescript",
    "tsx": "typescript",
    "js": "javascript",
    "jsx": "javascript",
    "golang": "go",
    "rs": "rust",
    "c++": "cpp",
    "cxx": "cpp",
    "c#": "csharp",
    "rb": "ruby",
}


def canon_lang(lang: str) -> str:
    s = str(lang or "").strip().lower()
    if not s:
        return "unknown"
    return _LANG_ALIASES.get(s, s)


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
                return self.extra[lo - self.n0:hi - self.n0]
            return np.concatenate([self.base[lo:self.n0], self.extra[0:hi - self.n0]])
        i = int(idx)
        return self.base[i] if i < self.n0 else self.extra[i - self.n0]


def resolve_extra_root(data_dir: str) -> str:
    """Finds `<data>/train/extra` or `<data>/extra` strictly relative to `--data` with zero hardcoded subset names."""
    for cand in (
        os.path.join(str(data_dir), "train", "extra"),
        os.path.join(str(data_dir), "extra"),
    ):
        if not os.path.isdir(cand):
            continue
        try:
            for entry in os.listdir(cand):
                p_sub = os.path.join(cand, entry, "sessions.jsonl.gz")
                if os.path.isfile(p_sub):
                    return cand
        except OSError:
            continue
    return ""


def _resolve_primary_sessions_gz(data_dir: str) -> str:
    for cand in (
        os.path.join(str(data_dir), "train", "sessions.jsonl.gz"),
        os.path.join(str(data_dir), "sessions.jsonl.gz"),
    ):
        if os.path.isfile(cand):
            return cand
    return ""


def _pick_extra_dir(prefer_dir: str, fallback_dir: str, min_free_gb: float = 10.0) -> str:
    """Places `extra/` mmaps strictly on disk-backed storage (evictable page cache) to prevent Cause N6 RAM OOM."""
    need = int(min_free_gb * (1 << 30))
    cands = []
    if prefer_dir:
        cands.append(prefer_dir)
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
    min_s_base: float = 1.0,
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
    if w_0 > 0.0 and E_t0 <= 0.0 and E_t1 > 0.0:
        w_1 += w_0
        w_0 = 0.0
    elif w_1 > 0.0 and E_t1 <= 0.0 and E_t0 > 0.0:
        w_0 += w_1
        w_1 = 0.0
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
    if float(min_s_base) > 0.0 and w_b > 1e-6 and E_base > 0.0:
        M_tot = max(M_tot, (min(1.0, float(min_s_base)) * E_base) / w_b)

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


# ------------------------------------------------------------ Runtime Statistical Profiling (`README.md §1.2` Zero-Hardcoding)
def _js_divergence(cnt_a: Counter, cnt_b: Counter) -> float:
    tot_a = float(sum(cnt_a.values()))
    tot_b = float(sum(cnt_b.values()))
    if tot_a <= 0.0 or tot_b <= 0.0:
        return 1.0
    keys = set(cnt_a.keys()) | set(cnt_b.keys())
    kl_am, kl_bm = 0.0, 0.0
    for k in keys:
        p = cnt_a.get(k, 0) / tot_a
        q = cnt_b.get(k, 0) / tot_b
        m = 0.5 * (p + q)
        if p > 1e-12 and m > 1e-12:
            kl_am += p * math.log(p / m)
        if q > 1e-12 and m > 1e-12:
            kl_bm += q * math.log(q / m)
    return max(0.0, 0.5 * (kl_am + kl_bm) / math.log(2.0))


def _estimate_subset_res1_toks(gz_path: str, sample_res1_frac: float) -> float:
    sub_dir = os.path.dirname(gz_path)
    st_path = os.path.join(sub_dir, "stats.json")
    if os.path.isfile(st_path):
        try:
            with open(st_path, "r", encoding="utf-8") as fs:
                st = json.load(fs)
            tot_toks = float(st.get("tokens") or 0.0)
            n_sess = float(st.get("sessions") or 0.0)
            if tot_toks > 0.0:
                rv_st = st.get("resolved")
                if isinstance(rv_st, dict) and n_sess > 0.0:
                    r_cnt = float(rv_st.get("1", 0) or 0) + float(rv_st.get("true", 0) or 0)
                    r_frac = max(0.02, min(1.0, r_cnt / n_sess))
                elif isinstance(rv_st, (int, float)) and n_sess > 0.0:
                    r_frac = max(0.02, min(1.0, float(rv_st) / n_sess))
                else:
                    r_frac = max(0.05, min(1.0, sample_res1_frac))
                # Successful sessions average ~0.68x the mean session length (since failed sessions hit max-turn loops)
                len_adj = 0.68 if r_frac < 0.85 else 1.0
                return max(1.0, tot_toks * r_frac * len_adj)
        except Exception:
            pass
    try:
        f_sz = float(os.path.getsize(gz_path))
    except OSError:
        f_sz = 1e8
    return max(1.0, f_sz * 0.72 * max(0.05, min(1.0, sample_res1_frac)))


def _profile_rendered_gz(gz_path: str, max_elig: int = 24, forbidden_tools: set = None) -> dict:
    """Profiles a `sessions.jsonl.gz` stream in ~25ms using `stats.json` + `pyarrow` byte-header pre-check."""
    if not gz_path or not os.path.isfile(gz_path):
        return {"ok": False, "gz_path": gz_path}

    # Instant fast-reject when `stats.json` explicitly reports zero resolved trajectories (`d1`, `d2`: 0.05ms vs 10s!)
    st_path = os.path.join(os.path.dirname(gz_path), "stats.json")
    if os.path.isfile(st_path):
        try:
            with open(st_path, "r", encoding="utf-8") as fs:
                st = json.load(fs)
            rv_st = st.get("resolved")
            if isinstance(rv_st, dict):
                r_cnt = int(rv_st.get("1", 0) or 0) + int(rv_st.get("true", 0) or 0)
                if r_cnt == 0 and sum(int(v or 0) for v in rv_st.values()) > 0:
                    return {"ok": True, "gz_path": gz_path, "n_elig": 0, "require_resolved": True, "est_res1_toks": 0.0}
            elif isinstance(rv_st, (int, float)) and int(rv_st) == 0 and int(st.get("sessions") or 0) > 0:
                return {"ok": True, "gz_path": gz_path, "n_elig": 0, "require_resolved": True, "est_res1_toks": 0.0}
        except Exception:
            pass

    forb = set(forbidden_tools or ())
    total_seen = 0
    any_res_field = False
    elig_docs = []
    raw_lines_checked = 0
    max_lines = max(24, max_elig * 4)

    try:
        import pyarrow as pa
        stream = pa.input_stream(gz_path, compression="gzip", buffer_size=512 << 10)
        buf = bytearray()
        done_read = False
        while not done_read:
            chunk = stream.read(256 << 10)
            if not chunk:
                break
            pos = 0
            while True:
                nl = chunk.find(b"\n", pos)
                if nl < 0:
                    buf.extend(chunk[pos:])
                    if len(buf) > (16 << 20) and raw_lines_checked >= 4 and len(elig_docs) == 0:
                        done_read = True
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
                raw_lines_checked += 1
                if raw_lines_checked > max_lines or (raw_lines_checked > 16 and len(elig_docs) == 0 and any_res_field):
                    done_read = True
                    break
                hdr = (raw_ln[:512] + raw_ln[-512:]) if len(raw_ln) > 1024 else raw_ln
                if b'"resolved":' in hdr:
                    any_res_field = True
                    total_seen += 1
                    if b'"resolved": 1' not in hdr and b'"resolved": true' not in hdr and b'"resolved": "1"' not in hdr:
                        continue
                try:
                    obj = json.loads(raw_ln)
                except Exception:
                    continue
                if b'"resolved":' not in hdr:
                    total_seen += 1
                    if "resolved" in obj and obj["resolved"] is not None:
                        any_res_field = True
                        rv = obj["resolved"]
                        if not (rv is True or rv == 1 or str(rv) == "1"):
                            continue
                elig_docs.append(obj)
                if len(elig_docs) >= max_elig:
                    done_read = True
                    break
    except Exception:
        return {"ok": False, "gz_path": gz_path}

    n_elig = len(elig_docs)
    sample_res1_frac = (float(n_elig) / float(max(1, total_seen))) if any_res_field else 1.0
    if n_elig == 0:
        return {
            "ok": True,
            "gz_path": gz_path,
            "n_elig": 0,
            "require_resolved": any_res_field,
            "est_res1_toks": 0.0,
        }

    sys_counter = Counter()
    ws_counter = Counter()
    ws_ver_hits = 0
    ws_sess_hits = 0
    obs_counter = Counter()
    trunc_counter = Counter()
    total_tr = 0
    lang_counter = Counter()
    think_clean_hits = 0
    tool_sigs = defaultdict(Counter)
    tool_totals = Counter()
    tool_end_hits = Counter()
    nonterm_calls = 0
    nonterm_empty = 0

    for obj in elig_docs:
        txt = str(obj.get("text") or "")
        if not txt:
            continue
        lang_counter[canon_lang(obj.get("language") or "unknown")] += 1
        s_body = txt[17:] if txt.startswith("<|begin_of_text|>") else txt
        eot0 = s_body.find("<|eot_id|>")
        if 0 < eot0 < 24576:
            sys_counter[s_body[:eot0 + 10]] += 1

        head_txt = txt[:16384]
        ws_matches = _WS_ROOT_RE.findall(head_txt)
        if ws_matches:
            ws_sess_hits += 1
            for w in ws_matches:
                ws_counter[w] += 1
            if re.search(r"/(?:workspace|testbed|repo|app|code|src)/[A-Za-z0-9_.\-]+__\d+\.\d+", head_txt):
                ws_ver_hits += 1

        n_tr = txt.count("<tool_response>")
        total_tr += n_tr
        if n_tr > 0:
            for om in _OBS_PREF_RE.findall(txt):
                obs_counter[om] += 1
            if "[..." in txt:
                trunc_counter.update(_TRUNC_MARKER_RE.findall(txt))

        calls_in_doc = []
        for m in _TC_BLOCK_RE.finditer(txt):
            try:
                co = json.loads(m.group(1))
                nm = str(co.get("name") or "")
                ag = co.get("arguments")
                if isinstance(ag, str):
                    ag = json.loads(ag)
                if nm and isinstance(ag, dict):
                    sig = tuple(sorted(str(k) for k in ag.keys()))
                    calls_in_doc.append((nm, sig, len(ag) == 0))
            except Exception:
                continue

        has_forb_call = any(nm in forb for nm, _, _ in calls_in_doc)
        if "<think>" in txt and len(calls_in_doc) > 0 and not has_forb_call:
            think_clean_hits += 1

        for idx_c, (nm, sig, is_emp) in enumerate(calls_in_doc):
            tool_sigs[nm][sig] += 1
            tool_totals[nm] += 1
            is_last = idx_c == (len(calls_in_doc) - 1)
            if is_last:
                tool_end_hits[nm] += 1
            else:
                nonterm_calls += 1
                if is_emp:
                    nonterm_empty += 1

    modal_sys = sys_counter.most_common(1)[0][0] if sys_counter else ""
    modal_ws = ws_counter.most_common(1)[0][0] if ws_counter else ""
    ws_has_ver = bool(ws_sess_hits > 0 and (ws_ver_hits / float(ws_sess_hits)) >= 0.40)
    modal_obs = ""
    if total_tr > 0 and obs_counter:
        top_obs, top_obs_cnt = obs_counter.most_common(1)[0]
        if (top_obs_cnt / float(total_tr)) >= 0.25:
            modal_obs = top_obs
    modal_trunc = ""
    if trunc_counter:
        top_tr_m, top_tr_n = trunc_counter.most_common(1)[0]
        if top_tr_n >= 2:
            modal_trunc = top_tr_m

    top_lang, top_lang_cnt = lang_counter.most_common(1)[0] if lang_counter else ("unknown", n_elig)
    max_lang_share = float(top_lang_cnt) / float(max(1, n_elig))
    head_modal_lang = top_lang if (top_lang != "unknown" and max_lang_share >= 0.68) else ""

    return {
        "ok": True,
        "gz_path": gz_path,
        "n_elig": n_elig,
        "require_resolved": any_res_field,
        "sys_body": modal_sys,
        "ws_root": modal_ws,
        "ws_has_ver": ws_has_ver,
        "obs_prefix": modal_obs,
        "trunc_marker": modal_trunc,
        "think_clean_rate": float(think_clean_hits) / float(max(1, n_elig)),
        "empty_nonterm_args_rate": float(nonterm_empty) / float(max(1, nonterm_calls)),
        "modal_lang": top_lang,
        "head_modal_lang": head_modal_lang,
        "non_modal_lang_rate": max(0.0, 1.0 - max_lang_share),
        "tool_sigs": {k: dict(v) for k, v in tool_sigs.items()},
        "tool_totals": dict(tool_totals),
        "tool_end_hits": dict(tool_end_hits),
        "est_res1_toks": _estimate_subset_res1_toks(gz_path, sample_res1_frac),
    }


def _profile_worker_entry(args):
    sub_name, gz_path, max_elig, forb_list = args
    prof = _profile_rendered_gz(gz_path, max_elig=max_elig, forbidden_tools=set(forb_list))
    prof["subset"] = sub_name
    return prof


def discover_curated_extra_pools(
    primary_gz: str,
    extra_root: str,
    mode: int,
    max_toks_eff: int,
    budget_s: float,
    enc_t: int,
    max_docs_per: int,
    min_free_bytes: int,
    r2_stride_t0: int,
    r2_stride_t1: int,
    smoke_small: bool = False,
    n_workers: int = 4,
):
    """Runtime-adaptive subset discovery, schema bijection, and EOF pacing (`0` hardcoded subset/tool/prompt names)."""
    p_raw = _profile_rendered_gz(primary_gz, max_elig=20 if smoke_small else 40)
    if not p_raw.get("ok") or int(p_raw.get("n_elig", 0)) == 0:
        return [], {}

    n_p = max(1, int(p_raw["n_elig"]))
    p_totals = p_raw["tool_totals"]
    p_end = p_raw["tool_end_hits"]
    p_sigs_raw = {t: Counter(s_map) for t, s_map in p_raw["tool_sigs"].items()}

    # Rare legacy/auxiliary tools (`<0.25` calls/session in primary, e.g. standalone `think` tool when `<think>` tags are used)
    forbidden_tools = sorted(t for t, cnt in p_totals.items() if (float(cnt) / float(n_p)) < 0.25)
    if forbidden_tools:
        p_prof = _profile_rendered_gz(
            primary_gz, max_elig=20 if smoke_small else 40, forbidden_tools=set(forbidden_tools)
        )
    else:
        p_prof = p_raw

    p_totals = p_prof["tool_totals"]
    p_end = p_prof["tool_end_hits"]
    p_sigs = {t: Counter(s_map) for t, s_map in p_prof["tool_sigs"].items() if t not in forbidden_tools}
    sum_p_calls = max(1, sum(cnt for t, cnt in p_totals.items() if t not in forbidden_tools))

    terminal_tools = set()
    workhorse_tools = {}
    workhorse_modal_sig = {}
    p_workhorse_sig_dist = Counter()

    for t, s_cnt in p_sigs.items():
        cnt = int(p_totals.get(t, 0))
        end_cnt = int(p_end.get(t, 0))
        if (float(cnt) / float(n_p)) <= 2.2 and end_cnt >= 0.50 * cnt:
            terminal_tools.add(t)
        elif cnt >= max(2, int(0.03 * sum_p_calls)):
            common_sigs = {sig for sig, c in s_cnt.items() if c >= max(1, int(0.02 * cnt))}
            workhorse_tools[t] = common_sigs
            workhorse_modal_sig[t] = s_cnt.most_common(1)[0][0]
            for sig, c in s_cnt.items():
                p_workhorse_sig_dist[(t, sig)] += c

    require_think = bool(p_prof["think_clean_rate"] >= 0.50)
    demote_empty_args = bool(p_prof["empty_nonterm_args_rate"] < 0.01)

    cand_tasks = []
    try:
        for sub_name in sorted(os.listdir(extra_root)):
            p_gz = os.path.join(extra_root, sub_name, "sessions.jsonl.gz")
            if os.path.isfile(p_gz):
                cand_tasks.append((sub_name, p_gz, 12 if smoke_small else 24, forbidden_tools))
    except OSError:
        return [], {}

    if not cand_tasks:
        return [], {}

    prof_workers = min(len(cand_tasks), max(1, int(n_workers)))
    if prof_workers <= 1:
        sub_profs = [_profile_worker_entry(tk) for tk in cand_tasks]
    else:
        mp_ctx = multiprocessing.get_context("fork")
        pool = mp_ctx.Pool(processes=prof_workers)
        try:
            sub_profs = pool.map(_profile_worker_entry, cand_tasks)
        finally:
            pool.close()
            pool.join()

    t0_cands = []
    t1_cands = []
    rejected = {}
    min_elig = 2 if smoke_small else 4

    for sp in sub_profs:
        s_name = str(sp.get("subset") or "")
        if not sp.get("ok") or int(sp.get("n_elig", 0)) < min_elig:
            rejected[s_name] = "too_few_eligible"
            continue
        if require_think and float(sp.get("think_clean_rate", 0.0)) < 0.50:
            rejected[s_name] = f"low_think:{sp.get('think_clean_rate', 0.0):.2f}"
            continue

        s_totals = sp["tool_totals"]
        s_sigs = {t: Counter(s_map) for t, s_map in sp["tool_sigs"].items() if t not in forbidden_tools}
        sum_s_calls = max(1, sum(s_totals.get(t, 0) for t in s_sigs))

        tool_rename_map = {}
        strip_empty_terms = []
        covered_workhorse = set()
        s_mapped_sig_dist = Counter()
        incompatible = False

        for t, s_cnt in s_sigs.items():
            cnt = int(s_totals.get(t, 0))
            if cnt < max(2, int(0.02 * sum_s_calls)):
                continue
            modal_sig = s_cnt.most_common(1)[0][0]
            s_common = {sig for sig, c in s_cnt.items() if c >= max(1, int(0.02 * cnt))}

            # Zero-arg terminal tool (`finish{}` / `submit{}`) when primary's terminal tool uses non-empty args
            if modal_sig == () and t not in workhorse_tools:
                p_term_sigs = p_sigs.get(t, Counter())
                if () not in p_term_sigs:
                    strip_empty_terms.append(t)
                continue

            if t in p_sigs and (s_common & set(p_sigs[t].keys())):
                if t in workhorse_tools:
                    covered_workhorse.add(t)
                    for sig, c in s_cnt.items():
                        s_mapped_sig_dist[(t, sig)] += c
                continue

            # Unique 1-to-1 modal argument-key signature bijection onto a primary workhorse tool
            matches = [pt for pt, psig in workhorse_modal_sig.items() if psig == modal_sig and pt not in s_sigs]
            if len(matches) == 1:
                pt = matches[0]
                tool_rename_map[t] = pt
                covered_workhorse.add(pt)
                for sig, c in s_cnt.items():
                    s_mapped_sig_dist[(pt, sig)] += c
            else:
                incompatible = True
                break

        if incompatible:
            rejected[s_name] = "incompatible_tool_schema"
            continue
        if workhorse_tools and covered_workhorse != set(workhorse_tools.keys()):
            rejected[s_name] = f"partial_workhorse:{sorted(covered_workhorse)}"
            continue

        same_sys = bool(sp["sys_body"] and sp["sys_body"] == p_prof["sys_body"])
        same_ws = bool((not sp["ws_root"]) or (not p_prof["ws_root"]) or (sp["ws_root"] == p_prof["ws_root"]))
        same_obs = bool(sp["obs_prefix"] == p_prof["obs_prefix"])
        is_exact_t0 = bool(same_sys and same_ws and same_obs and not tool_rename_map and not strip_empty_terms)

        js_d = _js_divergence(p_workhorse_sig_dist, s_mapped_sig_dist) if p_workhorse_sig_dist else 0.0
        non_mod_rate = float(sp.get("non_modal_lang_rate", 0.0))
        est_toks = float(sp.get("est_res1_toks", 1.0))

        cand_info = {
            "subset": s_name,
            "gz_path": sp["gz_path"],
            "js_div": round(js_d, 4),
            "non_modal_lang_rate": round(non_mod_rate, 3),
            "head_modal_lang": sp["head_modal_lang"],
            "est_res1_toks": est_toks,
            "require_resolved": bool(sp["require_resolved"]),
            "tool_rename_map": tool_rename_map,
            "strip_empty_terms": sorted(set(strip_empty_terms)),
            "sub_obs_prefix": sp["obs_prefix"] if sp["obs_prefix"] != p_prof["obs_prefix"] else "",
            "sub_ws_root": sp["ws_root"],
            "rank_t0": js_d - 0.08 * non_mod_rate,
            "rank_t1": js_d - 0.08 * non_mod_rate - 0.015 * math.log1p(est_toks / 1e8),
        }
        if is_exact_t0:
            t0_cands.append(cand_info)
        else:
            t1_cands.append(cand_info)

    t0_cands.sort(key=lambda x: (x["rank_t0"], x["subset"]))
    t1_cands.sort(key=lambda x: (x["rank_t1"], x["subset"]))

    max_t0 = 3 if int(mode) >= 2 else 2
    max_t1 = 4 if int(mode) >= 2 else 3
    sel_t0 = t0_cands[:max_t0]
    sel_t1 = t1_cands[:max_t1]

    if sel_t0 and sel_t1:
        share_t0_tot, share_t1_tot = (0.58, 0.42) if int(mode) >= 2 else (0.54, 0.46)
    elif sel_t0:
        share_t0_tot, share_t1_tot = 1.0, 0.0
    elif sel_t1:
        share_t0_tot, share_t1_tot = 0.0, 1.0
    else:
        return [], {"rejected": rejected}

    specs = []
    for tier_i, sel_list, tier_share in ((0, sel_t0, share_t0_tot), (1, sel_t1, share_t1_tot)):
        if not sel_list or tier_share <= 0.0:
            continue
        raw_w = [1.0 / (0.18 + max(0.0, float(c["js_div"]))) for c in sel_list]
        sum_w = sum(raw_w)
        for c, w_i in zip(sel_list, raw_w):
            frac_tok = tier_share * (w_i / max(1e-9, sum_w))
            sub_max_toks = max(500_000, int(round(float(max_toks_eff) * frac_tok)))
            is_shuf_multiling = (c["head_modal_lang"] == "" and c["non_modal_lang_rate"] >= 0.30)
            if tier_i == 0:
                r2_st = 1 if is_shuf_multiling else int(r2_stride_t0)
            else:
                r2_st = max(1, int(r2_stride_t0)) if is_shuf_multiling else int(r2_stride_t1)
            specs.append({
                "subset": c["subset"],
                "tier": tier_i,
                "cnorm": bool(tier_i == 1),
                "r2_py_stride": r2_st,
                "gz_path": c["gz_path"],
                "max_toks": sub_max_toks,
                "max_docs": int(max_docs_per),
                "budget_s": float(budget_s),
                "enc_threads": int(enc_t),
                "min_free_bytes": int(min_free_bytes),
                "require_resolved": c["require_resolved"],
                "head_modal_lang": c["head_modal_lang"],
                "primary_modal_lang": p_prof["modal_lang"],
                "est_res1_toks": float(c["est_res1_toks"]),
                "smoke_small": bool(smoke_small),
                "demote_empty_args": demote_empty_args,
                "forbidden_tools": forbidden_tools,
                "norm_rules": {
                    "swap_sys": bool(tier_i == 1 and p_prof["sys_body"]),
                    "tool_rename_map": c["tool_rename_map"],
                    "obs_prefix": c["sub_obs_prefix"],
                    "sub_ws_root": c["sub_ws_root"],
                    "primary_ws_root": p_prof["ws_root"],
                    "primary_ws_has_ver": bool(p_prof["ws_has_ver"]),
                    "trunc_marker": p_prof.get("trunc_marker") or "",
                    "strip_empty_terms": c["strip_empty_terms"],
                },
            })

    disc_meta = {
        "primary_modal_lang": p_prof["modal_lang"],
        "primary_ws_root": p_prof["ws_root"],
        "primary_workhorse_tools": sorted(workhorse_tools.keys()),
        "primary_terminal_tools": sorted(terminal_tools),
        "forbidden_tools": forbidden_tools,
        "demote_empty_args": demote_empty_args,
        "selected_t0": [c["subset"] for c in sel_t0],
        "selected_t1": [c["subset"] for c in sel_t1],
        "rejected_count": len(rejected),
    }
    return specs, disc_meta


# ------------------------------------------------------------ Subprocess Worker Entrypoint (`python3 extra_curated.py <cfg>`)
_STREAM_WORKER_CTX = None


_TR_JSON_BLOCK_RE = re.compile(r"<tool_response>(\s*\{.*?\}\s*)</tool_response>", re.DOTALL)


def _unwrap_json_tool_responses(txt: str, trunc_marker: str = "") -> str:
    if '<tool_response>{' not in txt and '<tool_response>\n{' not in txt:
        return txt

    def _repl(m):
        raw_j = m.group(1)
        try:
            obj = json.loads(raw_j)
        except Exception:
            return m.group(0)
        if not isinstance(obj, dict):
            return m.group(0)
        if "output" in obj and isinstance(obj["output"], str):
            return f"<tool_response>{obj['output']}</tool_response>"
        if "output_head" in obj or "output_tail" in obj:
            oh = str(obj.get("output_head") or "")
            ot = str(obj.get("output_tail") or "")
            sep = f"\n{trunc_marker}\n" if trunc_marker else "\n...\n"
            mid = sep if (oh and ot) else ""
            return f"<tool_response>{oh}{mid}{ot}</tool_response>"
        return m.group(0)

    return _TR_JSON_BLOCK_RE.sub(_repl, txt)


def _normalize_harness_twin(txt: str, rk_canon: str, train_sys_body: str, norm_rules: dict) -> str:
    """Losslessly normalizes compatible Tier-1 harnesses into `<data>/train` format using runtime-derived rules."""
    if norm_rules.get("swap_sys") and train_sys_body:
        eot0 = txt.find("<|eot_id|>")
        if 0 < eot0 < 24576:
            txt = train_sys_body + txt[eot0 + 10:]

    for src_t, dst_t in (norm_rules.get("tool_rename_map") or {}).items():
        if src_t in txt:
            txt = re.sub(
                r'(<tool_call>\s*\{\s*"name"\s*:\s*")' + re.escape(src_t) + r'(")',
                rf"\g<1>{dst_t}\g<2>",
                txt,
            )

    obs_pref = norm_rules.get("obs_prefix") or ""
    if obs_pref:
        full_obs = f"<tool_response>{obs_pref}"
        if full_obs in txt:
            txt = txt.replace(full_obs, "<tool_response>")
        else:
            txt = re.sub(r"<tool_response>[ \t]*" + re.escape(obs_pref), "<tool_response>", txt)

    if norm_rules.get("unwrap_json_tr", True):
        txt = _unwrap_json_tool_responses(txt, str(norm_rules.get("trunc_marker") or ""))

    p_ws = norm_rules.get("primary_ws_root") or ""
    s_ws = norm_rules.get("sub_ws_root") or ""
    ver_suf = "__1.0" if norm_rules.get("primary_ws_has_ver", True) else ""
    if rk_canon and p_ws:
        ws_slug = rk_canon.replace("_", "__", 1) if "_" in rk_canon else rk_canon
        target_ws = f"{p_ws}/{ws_slug}{ver_suf}"
        if s_ws and s_ws != p_ws and s_ws in txt:
            txt = txt.replace(s_ws, target_ws)
        elif p_ws in txt and ver_suf and "_" in rk_canon:
            repo_short = rk_canon.split("_", 1)[1]
            bare_ws = f"{p_ws}/{repo_short}"
            if repo_short and bare_ws in txt and f"{p_ws}/{ws_slug}" not in txt:
                txt = re.sub(
                    rf"{re.escape(bare_ws)}(?![A-Za-z0-9_\-])",
                    target_ws,
                    txt,
                )

    asst_hdr = "<|start_header_id|>assistant<|end_header_id|>"
    eot_sys = txt.find("<|eot_id|>")
    search_lo = (eot_sys + 10) if (0 < eot_sys < 24576) else 0
    for term_t in (norm_rules.get("strip_empty_terms") or ()):
        if term_t not in txt:
            continue
        pat = re.compile(
            r'<tool_call>\s*\{\s*"name"\s*:\s*"'
            + re.escape(term_t)
            + r'"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
        )
        m_ef = pat.search(txt, search_lo)
        if m_ef is not None and m_ef.start() > search_lo:
            ef_idx = m_ef.start()
            turn_idx = txt.rfind(asst_hdr, search_lo, ef_idx)
            if turn_idx >= search_lo and "</tool_call>" not in txt[turn_idx:ef_idx]:
                txt = txt[:turn_idx]
            else:
                txt = txt[:ef_idx].rstrip() + "<|eot_id|>"
    return txt


def _scan_primary_repo_index(primary_gz: str, doc_indices_path: str):
    """Scans primary `sessions.jsonl.gz` headers in ~0.35s to extract `train_sys_body` + active `res=1` repo hashes."""
    train_sys_body = ""
    res1_hashes = set()
    if not primary_gz or not os.path.isfile(primary_gz):
        return train_sys_body, res1_hashes
    active_idx_set = None
    if doc_indices_path and os.path.isfile(doc_indices_path):
        try:
            di = np.load(doc_indices_path)
            active_idx_set = set(int(x) for x in di.tolist())
        except Exception:
            active_idx_set = None
    try:
        import pyarrow as pa
        with gzip.open(primary_gz, "rt", encoding="utf-8") as fg0:
            first_obj = json.loads(fg0.readline())
            t0_txt = str(first_obj.get("text") or "")
            if t0_txt.startswith("<|begin_of_text|>"):
                t0_txt = t0_txt[17:]
            eot0 = t0_txt.find("<|eot_id|>")
            if eot0 > 0:
                train_sys_body = t0_txt[:eot0 + 10]

        stream = pa.input_stream(primary_gz, compression="gzip", buffer_size=4 << 20)
        buf = bytearray()
        row_idx = 0
        while True:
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
                if b'"resolved":' in hdr_b and (b'"resolved": 1' not in hdr_b and b'"resolved": true' not in hdr_b):
                    continue
                if p_t > 2:
                    try:
                        h_obj = json.loads(raw_ln[:p_t - 2] + b"}")
                        rk = h_obj.get("repo_key") or h_obj.get("repo") or ""
                        if rk:
                            res1_hashes.add(hash_repo_key(rk))
                    except Exception:
                        pass
    except Exception:
        pass
    return train_sys_body, res1_hashes


def _stream_subset_worker(spec: dict) -> dict:
    """Streams `0 -> EOF` with language-balanced header pre-thinning, normalizes, encodes, and tags one subset."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import pyarrow as pa

    code_dir, tok_json_path, out_dir, train_sys_body, res1_hashes, holdout_hashes, shared_ctok, shared_tagger = _STREAM_WORKER_CTX
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import model as M
    from train import ToolArgsTokenTagger, _find_first_asst_pos

    sub_name = str(spec["subset"])
    tier = int(spec["tier"])
    is_cnorm = bool(spec.get("cnorm", False))
    r2_py_stride = max(1, int(spec.get("r2_py_stride", 2)))
    gz_path = str(spec["gz_path"])
    max_toks = int(spec["max_toks"])
    max_docs = int(spec["max_docs"])
    budget_s = float(spec["budget_s"])
    enc_threads = max(1, int(spec["enc_threads"]))
    min_free_bytes = int(spec.get("min_free_bytes", 5 << 30))
    require_resolved = bool(spec.get("require_resolved", True))
    head_modal_lang = str(spec.get("head_modal_lang") or "")
    primary_modal_lang = str(spec.get("primary_modal_lang") or "python")
    est_res1_toks = max(1.0, float(spec.get("est_res1_toks", float(max_toks))))
    smoke_small = bool(spec.get("smoke_small", False))
    demote_empty_args = bool(spec.get("demote_empty_args", False))
    forb_bytes = [f'"name": "{ft}"'.encode("utf-8") for ft in (spec.get("forbidden_tools") or ())]
    norm_rules = dict(spec.get("norm_rules") or {})

    # Whole-file `0 -> EOF` deterministic header pre-thinning probabilities:
    # Prevents prefix-sorted files (`head_modal_lang != ""`) from exhausting `max_toks` before reaching tail languages.
    crc_seed = zlib.crc32(sub_name.encode("utf-8")) & 0xFFFFFFFF
    use_eof_pacing = (not smoke_small) and (est_res1_toks > 1.05 * float(max_toks))
    if use_eof_pacing:
        ratio = float(max_toks) / est_res1_toks
        if head_modal_lang:
            p_nonmodal = min(1.0, 1.38 * ratio)
            p_modal_comp = min(1.0, 0.72 * ratio)
            p_modal_r2 = min(1.0 / float(r2_py_stride), 0.34 * ratio)
        else:
            p_nonmodal = min(1.0, 1.45 * ratio)
            p_modal_comp = min(1.0, 1.05 * ratio)
            p_modal_r2 = min(1.0 / float(r2_py_stride), 0.50 * ratio)
    else:
        p_nonmodal = 1.0
        p_modal_comp = 1.0
        p_modal_r2 = 1.0 / float(r2_py_stride)

    thr_nonmodal = int(round(p_nonmodal * 4294967296.0))
    thr_modal_comp = int(round(p_modal_comp * 4294967296.0))
    thr_modal_r2 = int(round(p_modal_r2 * 4294967296.0))
    ref_modal_lang = head_modal_lang if head_modal_lang else primary_modal_lang

    t0 = time.perf_counter()
    ctok = shared_ctok if shared_ctok is not None else M.CopyTikTok.load(tok_json_path)
    tagger = shared_tagger if shared_tagger is not None else ToolArgsTokenTagger(ctok)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    eot_id = getattr(tagger, "eot_id", None)

    u16_path = os.path.join(out_dir, f"part_{sub_name}.u16")
    u8_path = os.path.join(out_dir, f"part_{sub_name}.u8")
    meta_path = os.path.join(out_dir, f"part_{sub_name}.npz")

    lens_list, ph_list, sh_list, rh_list = [], [], [], []
    written_toks = 0
    kept_docs = 0
    scanned_docs = 0
    kept_non_modal = 0
    kept_comp = 0
    reached_eof = False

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
        enc_list = ctok.encode_batch(batch_texts, num_threads=enc_threads)
        u16_parts, u8_parts = [], []
        for ids, rh in zip(enc_list, batch_rhashes):
            n_i = len(ids) + 2
            if n_i < 64:
                continue
            arr = np.empty(n_i, dtype=np.uint16)
            arr[0] = bos_id
            if ids:
                arr[1:1 + len(ids)] = ids
            arr[-1] = eos_id

            ids_no_eos = arr[:-1].astype(np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i, demote_empty_args=demote_empty_args)

            head = arr[:min(n_i, 4096)]
            end_u = _find_first_asst_pos(head, tagger)
            if end_u <= 0:
                if eot_id is not None:
                    eots = np.flatnonzero(head == eot_id)
                    end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
                else:
                    end_u = min(len(head), 512)
            ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
            sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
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

    with open(u16_path, "wb") as f_u16, open(u8_path, "wb") as f_u8:
        stream = pa.input_stream(gz_path, compression="gzip", buffer_size=8 << 20)
        buf = bytearray()
        stop_now = False
        while not stop_now:
            if time.perf_counter() - t0 >= budget_s:
                break
            chunk = stream.read(2 << 20)
            if not chunk:
                reached_eof = True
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

                # 1. Key-order-invariant head+tail JSON byte filter + EOF language-balanced `crc32` pre-thinning BEFORE `json.loads`!
                p_txt = raw_line.find(b'"text"', 0, 512)
                hdr_slice = raw_line[:p_txt] if p_txt > 0 else raw_line[:320]
                res_probe = (raw_line[:512] + raw_line[-512:]) if len(raw_line) > 1024 else raw_line
                if require_resolved and (
                    b'"resolved": 1' not in res_probe
                    and b'"resolved": true' not in res_probe
                    and b'"resolved": "1"' not in res_probe
                ):
                    continue

                rk_canon = ""
                lang = ref_modal_lang
                rh = 0
                is_comp = True
                if p_txt > 2:
                    try:
                        h_obj = json.loads(raw_line[:p_txt - 2] + b"}")
                        rk_canon = canon_repo_key(h_obj.get("repo_key") or h_obj.get("repo") or "")
                        lang = canon_lang(h_obj.get("language") or ref_modal_lang)
                    except Exception:
                        rk_canon = ""
                if rk_canon:
                    rh = hash_repo_key(rk_canon)
                    if rh in holdout_hashes:
                        continue
                    is_comp = (rh not in res1_hashes)
                else:
                    rh = hash_repo_key(f"__ext_{sub_name}_{scanned_docs}__")

                is_non_modal = bool(ref_modal_lang and lang != "unknown" and lang != ref_modal_lang)
                thr = thr_nonmodal if is_non_modal else (thr_modal_comp if is_comp else thr_modal_r2)
                if thr < 4294967296:
                    h32 = zlib.crc32(hdr_slice, crc_seed) & 0xFFFFFFFF
                    if h32 >= thr:
                        continue

                if b"<think>" not in raw_line or b"<tool_call>" not in raw_line:
                    continue
                if any(fb in raw_line for fb in forb_bytes):
                    continue
                try:
                    obj = json.loads(raw_line)
                except Exception:
                    continue
                if require_resolved:
                    rv = obj.get("resolved")
                    if rv is not True and rv != 1 and str(rv) != "1":
                        continue
                txt = obj.get("text")
                if not txt or "<think>" not in txt:
                    continue
                if txt.startswith("<|begin_of_text|>"):
                    txt = txt[17:]
                if txt.endswith("<|end_of_text|>"):
                    txt = txt[:-15]
                if is_cnorm:
                    txt = _normalize_harness_twin(txt, rk_canon, train_sys_body, norm_rules)

                if is_non_modal:
                    kept_non_modal += 1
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
        "eof": reached_eof,
        "kept": kept_docs,
        "non_py": kept_non_modal,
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
    tok_json_path = str(cfg["tok_json_path"])
    out_dir = str(cfg["out_dir"])
    done_json = str(cfg["done_json"])
    extra_root = str(cfg["extra_root"])
    primary_gz = str(cfg.get("primary_gz") or "")
    doc_indices_path = str(cfg.get("doc_indices_path") or "")
    holdout_hashes = set(int(x) for x in cfg.get("holdout_hashes", []))
    n_workers_req = max(1, int(cfg.get("n_workers", 4)))

    specs, disc_meta = discover_curated_extra_pools(
        primary_gz=primary_gz,
        extra_root=extra_root,
        mode=int(cfg.get("mode", 1)),
        max_toks_eff=int(cfg.get("max_toks_eff", 500_000_000)),
        budget_s=float(cfg.get("budget_s", 60.0)),
        enc_t=int(cfg.get("enc_t", 1)),
        max_docs_per=int(cfg.get("max_docs_per", 0)),
        min_free_bytes=int(cfg.get("min_free_bytes", 5 << 30)),
        r2_stride_t0=int(cfg.get("r2_stride_t0", 2)),
        r2_stride_t1=int(cfg.get("r2_stride_t1", 5)),
        smoke_small=bool(cfg.get("smoke_small", False)),
        n_workers=n_workers_req,
    )

    train_sys_body, res1_hashes = _scan_primary_repo_index(primary_gz, doc_indices_path)
    shared_ctok, shared_tagger = None, None
    if specs:
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        import model as M
        from train import ToolArgsTokenTagger
        shared_ctok = M.CopyTikTok.load(tok_json_path)
        shared_tagger = ToolArgsTokenTagger(shared_ctok)
    _STREAM_WORKER_CTX = (
        code_dir, tok_json_path, out_dir, train_sys_body, res1_hashes, holdout_hashes, shared_ctok, shared_tagger
    )
    if not specs:
        part_infos = []
    else:
        n_workers = min(len(specs), n_workers_req)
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
                        os.unlink(pi[k_rm])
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
        "discovery": disc_meta,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parts": [{k: v for k, v in p.items() if k not in ("u16_path", "u8_path", "meta_path")} for p in part_infos],
    }
    tmp_done = done_json + ".tmp"
    with open(tmp_done, "w", encoding="utf-8") as fd:
        json.dump(summary, fd)
    os.replace(tmp_done, done_json)


class AsyncExtraCuratedBuilder:
    """Rank-0 background subprocess builder for curated `<data>/train/extra/` (`0.0s` GPU wait, zero CUDA/NCCL fork)."""

    def __init__(
        self,
        data_dir: str,
        tok_json_path: str,
        prefer_tmp_dir: str,
        fallback_dir: str,
        target_train_wall: float,
        max_toks: int,
        smoke_small: bool = False,
        is_k2: bool = False,
        mode: int = 1,
    ):
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._t0 = time.perf_counter()
        self._proc = None
        self.extra_dir = None
        self.done_json = None

        extra_root = resolve_extra_root(data_dir)
        if not extra_root:
            self.error = "no_extra_dir"
            return

        primary_gz = _resolve_primary_sessions_gz(data_dir)
        if not primary_gz:
            self.error = "no_primary_sessions_gz"
            return

        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        if smoke_small:
            budget_s = 25.0
            max_toks_eff = min(int(max_toks), 4_000_000)
            max_docs_per = 4
            n_workers = 2
            enc_t = 1
            min_free_gb = 2.0
            r2_stride_t0 = 1
            r2_stride_t1 = 1
        else:
            wall_ref = float(target_train_wall) if float(target_train_wall) > 60.0 else 900.0
            if int(mode) >= 2 and wall_ref <= 1200.0:
                budget_s = min(72.0, max(25.0, (0.075 if is_k2 else 0.090) * wall_ref))
            else:
                budget_s = min(260.0, max(25.0, (0.085 if is_k2 else 0.125) * wall_ref))
            max_toks_eff = max(64_000_000, int(max_toks))
            max_docs_per = 0
            max_pool_w = 7 if int(mode) >= 2 else 5
            n_workers = min(max_pool_w, max(1, n_cpu // 4))
            enc_t = max(1, min(3, n_cpu // 20))
            min_free_gb = max(8.0, (max_toks_eff * 3.2) / float(1 << 30) + 4.0)
            r2_stride_t0 = 3 if wall_ref <= 1200.0 else 2
            r2_stride_t1 = 6 if wall_ref <= 1200.0 else 5

        self.timeout_s = budget_s + 30.0
        self.extra_dir = _pick_extra_dir(
            os.path.dirname(prefer_tmp_dir) if prefer_tmp_dir else tempfile.gettempdir(), fallback_dir, min_free_gb
        )
        self.done_json = os.path.join(self.extra_dir, "done.json")
        cfg_path = os.path.join(self.extra_dir, "builder_cfg.json")

        code_dir = os.path.dirname(os.path.abspath(__file__))
        doc_indices_p = os.path.join(prefer_tmp_dir, "doc_indices.npy") if prefer_tmp_dir else ""
        with open(cfg_path, "w", encoding="utf-8") as fc:
            json.dump({
                "code_dir": code_dir,
                "tok_json_path": os.path.abspath(tok_json_path),
                "out_dir": self.extra_dir,
                "done_json": self.done_json,
                "extra_root": extra_root,
                "primary_gz": primary_gz,
                "doc_indices_path": doc_indices_p if os.path.isfile(doc_indices_p) else "",
                "mode": int(mode),
                "max_toks_eff": int(max_toks_eff),
                "budget_s": float(budget_s),
                "enc_t": int(enc_t),
                "max_docs_per": int(max_docs_per),
                "min_free_bytes": int(5 << 30 if not smoke_small else 512 << 20),
                "r2_stride_t0": int(r2_stride_t0),
                "r2_stride_t1": int(r2_stride_t1),
                "smoke_small": bool(smoke_small),
                "n_workers": int(n_workers),
            }, fc)

        self._proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), cfg_path],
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
