"""Dynamic §1.2-Compliant DSIR-Extra Sub-Corpus Discovery, End-to-End Reservoir Streaming,
and Policy-Decoupled Action/World Loss Weighting (`PDLW`).

Literature grounding:
  - Xie et al., "Data Selection for Language Models via Importance Resampling (DSIR)", NeurIPS 2023.
  - Thrush et al., "Pretraining Data Mixtures Correlation / Distribution Alignment", 2024.
  - Levine et al., "Offline Reinforcement Learning: Tutorial, Review, and Perspectives", 2020
    (separating invariant environment dynamics / grounded state-copying from off-policy behavior priors).

Zero-hardcoding guarantee (`README.md` §1.2):
  - Discovers candidate extra sub-corpora dynamically at run time from filesystem structure.
  - Builds target trajectory feature distributions dynamically from primary training sessions.
  - Never hardcodes directory names, file counts, system-prompt hashes/lengths, or repo lists.
  - Strictly training-split only; zero evaluation-split reads.
"""
import glob
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import random
import re
import time
import traceback
import zlib

import numpy as np

try:
    import pyarrow as pa
    _HAS_PA = True
except Exception:
    pa = None
    _HAS_PA = False

_SYS_RE = re.compile(
    r"<\|start_header_id\|>system<\|end_header_id\|>\s*(.*?)<\|eot_id\|>",
    re.DOTALL,
)
_ASST_RE = re.compile(
    r"<\|start_header_id\|>assistant<\|end_header_id\|>\s*(.*?)(?:<\|eot_id\|>|\Z)",
    re.DOTALL,
)
_THINK_RE = re.compile(r"<think>\s*\S.*?</think>", re.DOTALL)
_TC_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TC_ARGS_RE = re.compile(
    r'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_EMPTY_ANY_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_FULL_TC_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_ASST_HDR_STR = "<|start_header_id|>assistant<|end_header_id|>"
_USER_HDR_STR = "<|start_header_id|>user<|end_header_id|>"
_EOT_STR = "<|eot_id|>"
_USER_HDR_BYTES = b"<|start_header_id|>user<|end_header_id|>"
_EOT_BYTES = b"<|eot_id|>"
_RES1_BYTES_RE = re.compile(rb'"resolved"\s*:\s*(?:1|true)\b')
_GZIP_MAGIC = b"\x1f\x8b\x08"
_INST_PR_RE = re.compile(r"^([a-z0-9._-]+?)-\d+$")


def first_user_prompt_crc32_str(txt: str) -> int:
    """Computes canonical whitespace-normalized CRC32 of the first user turn (`0` if absent/tiny)."""
    if not txt:
        return 0
    i = txt.find(_USER_HDR_STR, 0, 65536)
    if i < 0:
        return 0
    st = i + len(_USER_HDR_STR)
    en = txt.find(_EOT_STR, st, st + 8192)
    sub = txt[st : (en if en > st else st + 4096)]
    norm = " ".join(sub.split())[:1536]
    if len(norm) < 24:
        return 0
    return (zlib.crc32(norm.encode("utf-8", "ignore")) & 0xFFFFFFFF) or 1


def first_user_prompt_crc32_raw_json(ln: bytes) -> int:
    """Bit-exact fast raw-JSON-line counterpart of `first_user_prompt_crc32_str` (~190 us/line,
    avoids full 200 KB `json.loads` during streaming reservoir admission)."""
    i = ln.find(_USER_HDR_BYTES, 0, 98304)
    if i < 0:
        return 0
    st = i + len(_USER_HDR_BYTES)
    en = ln.find(_EOT_BYTES, st, st + 12288)
    raw = ln[st : (en if en > st else st + 6144)]
    if raw.endswith(b"\\"):
        raw = raw[:-1]
    sub = ""
    for cut in range(0, 7):
        try:
            sub = json.loads(b'"' + (raw if cut == 0 else raw[:-cut]) + b'"')
            break
        except Exception:
            continue
    if not sub:
        return 0
    norm = " ".join(sub.split())[:1536]
    if len(norm) < 24:
        return 0
    return (zlib.crc32(norm.encode("utf-8", "ignore")) & 0xFFFFFFFF) or 1


def canon_repo_key(rk: str) -> str:
    """Canonicalize repository identifiers across `org/repo`, `org__repo__ver`,
    `org__repo-issue`, and git URL formats without dataset-specific constants."""
    if not rk:
        return ""
    s = str(rk).strip().lower()
    if "://" in s:
        s = s.split("://", 1)[1]
        if "/" in s:
            s = s.split("/", 1)[1]
    for sep in ("@", ":"):
        if sep in s:
            s = s.split(sep, 1)[0]
    if s.endswith(".git"):
        s = s[:-4]
    if "__" in s:
        parts = [p for p in s.split("__") if p]
        if len(parts) >= 2:
            org, repo = parts[0], parts[1]
            m_pr = _INST_PR_RE.match(repo)
            if m_pr:
                repo = m_pr.group(1)
            s = f"{org}/{repo}"
    return s.strip("/")

# PDLW 16-entry uint8 category remap LUTs (`0.000 ms` GPU overhead):
# Primary categories:
#   0=w_tool, 1=w_sys, 2=w_user, 3=w_think, 4=w_reply,
#   5=w_tc_shell, 6=w_args_synth, 7=w_args_copy, 8=w_copy_src, 9=orphan_copy
# Remapped extra categories (`--extra_mode dsir_pdlw`):
#   10 = extra_tc_reply   (off-policy reply / tool-call framing damped to 0.30x, MTP=0)
#   11 = extra_synth_near (same-harness ungrounded synthesis damped to 0.72x)
#   12 = extra_synth_far  (cross-harness ungrounded synthesis damped to 0.35x)
#   13 = alien_sys        (mismatched system prompt masked to 0.0x)
_PDLW_LUT_NEAR = np.array(
    [0, 1, 2, 3, 10, 10, 11, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype=np.uint8
)
_PDLW_LUT_FAR = np.array(
    [0, 13, 2, 3, 10, 10, 12, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype=np.uint8
)


def remap_pdlw_cats(c_arr: np.ndarray, exact_sys: bool) -> np.ndarray:
    lut = _PDLW_LUT_NEAR if exact_sys else _PDLW_LUT_FAR
    return lut[np.minimum(c_arr, 15)]


def _open_byte_reader(path: str, buf_size: int = 1 << 20):
    if _HAS_PA:
        try:
            return io.BufferedReader(pa.input_stream(path, buffer_size=buf_size), buffer_size=buf_size)
        except Exception:
            pass
    if path.endswith(".gz"):
        return io.BufferedReader(gzip.open(path, "rb"), buffer_size=buf_size)
    return open(path, "rb", buffering=buf_size)


def _kl_div_masked(p: np.ndarray, m: np.ndarray) -> float:
    mask = (p > 1e-12) & (m > 1e-12)
    if not np.any(mask):
        return 0.0
    return float(np.sum(p[mask] * np.log2(p[mask] / m[mask])))


def js_div_arrays(p: np.ndarray, q: np.ndarray) -> float:
    ps = float(p.sum())
    qs = float(q.sum())
    if ps <= 0.0 or qs <= 0.0:
        return 1.0
    pn = p.astype(np.float64) / ps
    qn = q.astype(np.float64) / qs
    m = 0.5 * (pn + qn)
    return max(0.0, 0.5 * _kl_div_masked(pn, m) + 0.5 * _kl_div_masked(qn, m))


def js_div_dicts(d1: dict, d2: dict) -> float:
    keys = sorted(set(d1.keys()) | set(d2.keys()))
    if not keys:
        return 0.0
    p = np.array([float(d1.get(k, 0.0)) for k in keys], dtype=np.float64)
    q = np.array([float(d2.get(k, 0.0)) for k in keys], dtype=np.float64)
    return js_div_arrays(p, q)


def hist_overlap_dicts(d1: dict, d2: dict) -> float:
    s1 = float(sum(d1.values()))
    s2 = float(sum(d2.values()))
    if s1 <= 0.0:
        return 1.0
    if s2 <= 0.0:
        return 0.0
    keys = set(d1.keys()) & set(d2.keys())
    return float(sum(min(d1[k] / s1, d2[k] / s2) for k in keys))


def _accumulate_text_stats(text: str, st: dict):
    st["n_docs"] += 1
    st["total_chars"] += len(text)
    ms = _SYS_RE.search(text)
    if ms:
        norm_sys = ms.group(1).strip()
        if norm_sys:
            h = hashlib.sha1(norm_sys.encode("utf-8", errors="ignore")).hexdigest()[:12]
            st["sys_hashes"][h] = st["sys_hashes"].get(h, 0) + 1
            if "sys_spans" in st and h not in st["sys_spans"] and len(ms.group(0)) <= 32768:
                st["sys_spans"][h] = ms.group(0)
    asst_turns = _ASST_RE.findall(text)
    if asst_turns:
        st["n_with_asst"] += 1
    for turn in asst_turns:
        st["n_asst_turns"] += 1
        if _THINK_RE.search(turn):
            st["n_think_turns"] += 1
        for tname in _TC_NAME_RE.findall(turn):
            st["tools"][tname] = st["tools"].get(tname, 0) + 1
        for arg_s in _TC_ARGS_RE.findall(turn):
            st["n_tc"] += 1
            if arg_s.strip() == "{}":
                st["n_empty_tc"] += 1
            ab = arg_s.encode("utf-8", errors="ignore")
            if ab:
                arr_u8 = np.frombuffer(ab, dtype=np.uint8)
                st["arg_bytes"] += np.bincount(arr_u8, minlength=256)


def _new_stats_acc(track_spans: bool = False) -> dict:
    acc = {
        "n_docs": 0,
        "total_chars": 0,
        "n_with_asst": 0,
        "n_asst_turns": 0,
        "n_think_turns": 0,
        "n_tc": 0,
        "n_empty_tc": 0,
        "sys_hashes": {},
        "tools": {},
        "arg_bytes": np.zeros(256, dtype=np.int64),
    }
    if track_spans:
        acc["sys_spans"] = {}
    return acc


def _finalize_profile(st: dict) -> dict:
    n_docs = max(1, int(st["n_docs"]))
    n_asst = max(1, int(st["n_asst_turns"]))
    arg_b = st["arg_bytes"].astype(np.float64)
    if arg_b.sum() > 0:
        arg_b = arg_b / arg_b.sum()
    else:
        arg_b = np.full(256, 1.0 / 256.0, dtype=np.float64)
    tot_t = float(sum(st["tools"].values()))
    tool_dist = {k: float(v) / tot_t for k, v in st["tools"].items()} if tot_t > 0 else {}
    n_tc = int(st.get("n_tc", 0))
    empty_rate = float(st.get("n_empty_tc", 0)) / float(max(1, n_tc)) if n_tc > 0 else 0.0
    dom_sys_span = ""
    if "sys_spans" in st and st["sys_hashes"] and int(st["n_docs"]) >= 8:
        top_h, top_cnt = max(st["sys_hashes"].items(), key=lambda kv: kv[1])
        sys_tot = max(1, sum(st["sys_hashes"].values()))
        if float(top_cnt) / float(sys_tot) >= 0.75:
            dom_sys_span = str(st["sys_spans"].get(top_h, ""))
    out = {
        "n_docs": int(st["n_docs"]),
        "avg_chars": float(st["total_chars"]) / float(n_docs),
        "asst_rate": float(st["n_with_asst"]) / float(n_docs),
        "think_rate": float(st["n_think_turns"]) / float(n_asst) if st["n_asst_turns"] > 0 else 0.0,
        "empty_args_rate": empty_rate,
        "sys_hashes": dict(st["sys_hashes"]),
        "tool_dist": tool_dist,
        "arg_byte_dist": arg_b.tolist(),
    }
    if dom_sys_span:
        out["dominant_sys_span"] = dom_sys_span
    return out


def build_target_profile(primary_texts: list) -> dict:
    st = _new_stats_acc(track_spans=True)
    for txt in primary_texts:
        if txt:
            _accumulate_text_stats(txt, st)
    return _finalize_profile(st)


def _discover_candidate_groups(extra_root: str) -> list:
    if not extra_root or not os.path.isdir(extra_root):
        return []
    groups = []
    direct_files = sorted(
        p for p in glob.glob(os.path.join(extra_root, "*.jsonl*")) if os.path.isfile(p)
    )
    if direct_files:
        groups.append(("_root", direct_files))
    for entry in sorted(os.listdir(extra_root)):
        sub_p = os.path.join(extra_root, entry)
        if not os.path.isdir(sub_p):
            continue
        sh_files = sorted(
            p for p in glob.glob(os.path.join(sub_p, "*.jsonl*")) if os.path.isfile(p)
        )
        if sh_files:
            groups.append((entry, sh_files))
    return groups


def _find_gzip_member_in_range(
    fp, start_off: int, limit_off: int, file_sz: int, max_s: float = 2.5
) -> int:
    """Finds the first valid concatenated gzip member header starting in `[start_off, limit_off)`
    using sequential 8 MiB reads and in-memory zlib header verification (zero random seeks).
    """
    if start_off <= 0:
        return 0
    t_find0 = time.perf_counter()
    fp.seek(start_off)
    CHUNK = 8 << 20
    CARRY = 65536
    pos = start_off
    carry = b""
    while pos < limit_off and (time.perf_counter() - t_find0) < max_s:
        to_read = min(CHUNK, max(0, file_sz - pos))
        if to_read <= 0:
            break
        buf = fp.read(to_read)
        if not buf:
            break
        data = carry + buf
        base = pos - len(carry)
        pos += len(buf)
        is_eof = (pos >= file_sz) or (base + len(data) >= limit_off + CARRY)
        max_local = len(data) if is_eof else max(0, len(data) - CARRY)
        idx = 0
        search_end = min(len(data), max_local + 3)
        while idx < max_local:
            p = data.find(_GZIP_MAGIC, idx, search_end)
            if p < 0 or base + p >= limit_off:
                break
            if p + 18 <= len(data) and (data[p + 3] & 0xE0) == 0:
                try:
                    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    out = d.decompress(memoryview(data)[p : min(len(data), p + 32768)], 1024)
                    if len(out) >= 32 and (out[:1] == b"{" or b'\n{"' in out):
                        return base + p
                except Exception:
                    pass
            idx = p + 1
        if base + max_local >= limit_off:
            break
        carry = data[max_local:]
    return -1


def _has_multiple_gzip_members(path: str) -> bool:
    if not path.endswith(".gz"):
        return False
    try:
        sz = os.path.getsize(path)
        if sz < (64 << 20):
            return False
        probe_lo = sz // 3
        probe_hi = min(sz, probe_lo + (256 << 20))
        with open(path, "rb") as fp:
            sync = _find_gzip_member_in_range(fp, probe_lo, probe_hi, sz, max_s=2.5)
        return sync >= probe_lo
    except Exception:
        return False


def _iter_gzip_member_lines(fp, sync_lo: int, raw_hi: int, t0: float, max_s: float):
    fp.seek(sync_lo)
    comp_pos = sync_lo
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    rem_line = b""
    pending_comp = b""
    CHUNK = 4 << 20
    done_members = False
    while not done_members and (time.perf_counter() - t0) < max_s:
        out = b""
        if not pending_comp:
            buf = fp.read(CHUNK)
            if not buf:
                out = dec.flush()
            else:
                pending_comp = buf
        if pending_comp:
            out = dec.decompress(pending_comp, 8 << 20)
            consumed = len(pending_comp) - len(dec.unconsumed_tail) - len(dec.unused_data)
            comp_pos += consumed
            if dec.eof:
                unused = dec.unused_data
                if comp_pos >= raw_hi or not unused:
                    done_members = True
                    pending_comp = b""
                else:
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    pending_comp = unused
            else:
                pending_comp = dec.unconsumed_tail
        if out:
            parts = (rem_line + out).split(b"\n")
            rem_line = parts.pop()
            for ln in parts:
                if ln:
                    yield ln
        elif not pending_comp:
            if rem_line:
                yield rem_line
                rem_line = b""
            break


def _probe_one_group(args_tup):
    name, files, max_res1, max_scan_lines = args_tup
    st = _new_stats_acc()
    n_scanned = 0
    probe_files = files[:4]
    per_file_cap = max(8, (max_res1 + len(probe_files) - 1) // max(1, len(probe_files)))
    per_file_scan = max(64, max_scan_lines // max(1, len(probe_files)))
    for fp_path in probe_files:
        try:
            sz = os.path.getsize(fp_path)
            if fp_path.endswith(".gz") and sz >= (128 << 20):
                with open(fp_path, "rb") as raw_fp:
                    # Probe s_off=0 FIRST in a single pass with its own dedicated timer so single-member
                    # archives never starve or re-decompress from byte 0; then add a fast mid-file sample
                    # when multi-member gzip boundaries exist.
                    got_h = 0
                    sc_h = 0
                    t_h = time.perf_counter()
                    for ln in _iter_gzip_member_lines(raw_fp, 0, sz, t_h, 4.5):
                        sc_h += 1
                        n_scanned += 1
                        if b'"resolved"' in ln and not _RES1_BYTES_RE.search(ln):
                            if sc_h >= per_file_scan:
                                break
                            continue
                        try:
                            obj = json.loads(ln)
                        except Exception:
                            continue
                        res_v = obj.get("resolved", 1)
                        if res_v is not None and res_v not in (1, True):
                            if sc_h >= per_file_scan:
                                break
                            continue
                        txt = obj.get("text", "")
                        if txt:
                            _accumulate_text_stats(txt, st)
                            got_h += 1
                        if got_h >= per_file_cap or sc_h >= per_file_scan:
                            break
                    if got_h > 0:
                        mid_sync = _find_gzip_member_in_range(
                            raw_fp, sz // 2, min(sz, (sz // 2) + (220 << 20)), sz, max_s=0.9
                        )
                        if mid_sync > 0:
                            mid_cap = max(8, per_file_cap // 2)
                            mid_scan = max(32, per_file_scan // 2)
                            got_m = 0
                            sc_m = 0
                            t_m = time.perf_counter()
                            for ln in _iter_gzip_member_lines(raw_fp, mid_sync, sz, t_m, 3.5):
                                sc_m += 1
                                n_scanned += 1
                                if b'"resolved"' in ln and not _RES1_BYTES_RE.search(ln):
                                    if sc_m >= mid_scan:
                                        break
                                    continue
                                try:
                                    obj = json.loads(ln)
                                except Exception:
                                    continue
                                res_v = obj.get("resolved", 1)
                                if res_v is not None and res_v not in (1, True):
                                    if sc_m >= mid_scan:
                                        break
                                    continue
                                txt = obj.get("text", "")
                                if txt:
                                    _accumulate_text_stats(txt, st)
                                    got_m += 1
                                if got_m >= mid_cap or sc_m >= mid_scan:
                                    break
            else:
                got_f = 0
                sc_f = 0
                with _open_byte_reader(fp_path, buf_size=1 << 20) as rd:
                    while got_f < per_file_cap and sc_f < per_file_scan:
                        ln = rd.readline()
                        if not ln:
                            break
                        sc_f += 1
                        n_scanned += 1
                        if b'"resolved"' in ln and not _RES1_BYTES_RE.search(ln):
                            continue
                        try:
                            obj = json.loads(ln)
                        except Exception:
                            continue
                        res_v = obj.get("resolved", 1)
                        if res_v is not None and res_v not in (1, True):
                            continue
                        txt = obj.get("text", "")
                        if not txt:
                            continue
                        _accumulate_text_stats(txt, st)
                        got_f += 1
        except Exception:
            continue
    prof = _finalize_profile(st)
    prof["name"] = name
    prof["files"] = files
    prof["n_scanned"] = n_scanned
    return prof


def discover_and_rank_extra(
    extra_root: str,
    tgt_profile: dict,
    probe_res1_per_dir: int = 64,
    min_res1: int = 16,
    max_js_score: float = 0.15,
    max_corpora: int = 6,
    temp: float = 0.04,
) -> tuple:
    groups = _discover_candidate_groups(extra_root)
    if not groups:
        return [], []
    tasks = [(nm, fls, probe_res1_per_dir, probe_res1_per_dir * 8) for nm, fls in groups]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(len(tasks), 8)) as ex:
        probed = list(ex.map(_probe_one_group, tasks))

    tgt_sys = set(tgt_profile.get("sys_hashes", {}).keys())
    tgt_asst = float(tgt_profile.get("asst_rate", 1.0))
    tgt_think = float(tgt_profile.get("think_rate", 0.0))
    tgt_tools = tgt_profile.get("tool_dist", {})
    tgt_arg_b = np.asarray(tgt_profile.get("arg_byte_dist", np.full(256, 1.0 / 256.0)), dtype=np.float64)

    all_reports = []
    compatible = []
    for pr in probed:
        n_res1 = int(pr["n_docs"])
        n_scan = int(pr["n_scanned"])
        eff_min = min(int(min_res1), max(1, n_scan // 2)) if n_scan > 0 else int(min_res1)
        tool_ov = hist_overlap_dicts(tgt_tools, pr["tool_dist"])
        arg_js = js_div_arrays(tgt_arg_b, np.asarray(pr["arg_byte_dist"], dtype=np.float64))
        tool_js = js_div_dicts(tgt_tools, pr["tool_dist"])
        score = 0.65 * arg_js + 0.35 * tool_js
        sys_tot = max(1, sum(pr["sys_hashes"].values()))
        sys_match = sum(v for k, v in pr["sys_hashes"].items() if k in tgt_sys) / float(sys_tot) if tgt_sys else 1.0
        exact_sys = bool(sys_match >= 0.50)

        is_compat = (
            n_res1 >= eff_min
            and pr["asst_rate"] >= 0.80 * tgt_asst
            and pr["think_rate"] >= 0.50 * tgt_think
            and (tool_ov >= 0.35 or not tgt_tools)
            and score <= float(max_js_score)
        )
        rec = {
            "name": pr["name"],
            "files": pr["files"],
            "n_res1": n_res1,
            "n_scanned": n_scan,
            "avg_chars": float(pr["avg_chars"]),
            "asst_rate": round(float(pr["asst_rate"]), 4),
            "think_rate": round(float(pr["think_rate"]), 4),
            "tool_ov": round(float(tool_ov), 4),
            "arg_js": round(float(arg_js), 5),
            "tool_js": round(float(tool_js), 5),
            "score": round(float(score), 5),
            "sys_match": round(float(sys_match), 4),
            "exact_sys": exact_sys,
            "compatible": bool(is_compat),
        }
        all_reports.append(rec)
        if is_compat:
            compatible.append(rec)

    compatible.sort(key=lambda r: (r["score"], r["name"]))
    selected = compatible[: max(1, int(max_corpora))]
    if selected:
        s_min = min(r["score"] for r in selected)
        t_eff = max(1e-4, float(temp))
        raw_w = [math.exp(-(r["score"] - s_min) / t_eff) for r in selected]
        w_sum = sum(raw_w)
        for r, w in zip(selected, raw_w):
            r["weight"] = float(w / w_sum)
    return selected, all_reports


_ENC_STATE = {}


def _prepare_encode_state(
    ctok_json_path: str,
    extra_mode: str,
    exclude_repos: set,
    exclude_prompt_crcs: set | None = None,
    demote_empty_args: bool = False,
    target_tools: set | None = None,
    dominant_sys_span: str = "",
):
    import sys
    code_dir = os.path.dirname(os.path.abspath(__file__))
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import model as M
    from train import ToolArgsTokenTagger

    ctok = M.CopyTikTok.load(ctok_json_path)
    tagger = ToolArgsTokenTagger(ctok)
    _ENC_STATE["ctok"] = ctok
    _ENC_STATE["tagger"] = tagger
    _ENC_STATE["extra_mode"] = str(extra_mode)
    _ENC_STATE["exclude_repos"] = exclude_repos
    _ENC_STATE["exclude_prompt_crcs"] = set(exclude_prompt_crcs) if exclude_prompt_crcs else set()
    _ENC_STATE["demote_empty_args"] = bool(demote_empty_args)
    _ENC_STATE["target_tools"] = set(target_tools) if target_tools else set()
    _ENC_STATE["dominant_sys_span"] = str(dominant_sys_span or "")


def _iter_spec_lines(fp_path: str, raw_lo: int, raw_hi: int, spec_mode, t0: float, max_s: float):
    if spec_mode == "gz_exact":
        with open(fp_path, "rb", buffering=4 << 20) as raw_fp:
            yield from _iter_gzip_member_lines(raw_fp, int(raw_lo), int(raw_hi), t0, max_s)
        return

    if spec_mode == "gz_stripe":
        sz = os.path.getsize(fp_path)
        with open(fp_path, "rb", buffering=8 << 20) as raw_fp:
            yield from _iter_gzip_member_lines(raw_fp, 0, sz, t0, max_s)
        return

    if spec_mode is True or spec_mode == "gz_range":
        sz = os.path.getsize(fp_path)
        with open(fp_path, "rb", buffering=4 << 20) as raw_fp:
            sync_lo = _find_gzip_member_in_range(
                raw_fp, int(raw_lo), min(sz, max(int(raw_hi), int(raw_lo) + (256 << 20))), sz, max_s=2.5
            )
            if sync_lo < 0:
                return
            yield from _iter_gzip_member_lines(raw_fp, sync_lo, max(int(raw_hi), sync_lo + 1), t0, max_s)
        return

    if fp_path.endswith(".gz"):
        sz = os.path.getsize(fp_path)
        with open(fp_path, "rb", buffering=8 << 20) as raw_fp:
            yield from _iter_gzip_member_lines(raw_fp, 0, sz, t0, max_s)
        return

    sz = os.path.getsize(fp_path)
    if raw_lo > 0 or raw_hi < sz:
        with open(fp_path, "rb", buffering=4 << 20) as rd:
            if raw_lo > 0:
                rd.seek(raw_lo)
                rd.readline()
            while rd.tell() < raw_hi and (time.perf_counter() - t0) < max_s:
                ln = rd.readline()
                if not ln:
                    break
                ln = ln.rstrip(b"\r\n")
                if ln:
                    yield ln
        return

    CHUNK = 4 << 20
    rem = b""
    with _open_byte_reader(fp_path, buf_size=CHUNK) as rd:
        while (time.perf_counter() - t0) < max_s:
            blk = rd.read(CHUNK)
            if not blk:
                if rem:
                    yield rem
                break
            parts = (rem + blk).split(b"\n")
            rem = parts.pop()
            for ln in parts:
                if ln:
                    yield ln


def _scan_and_encode_task(args_tup):
    """Fused 1-wave range reservoir scan + CopyTikTok/AtomicTagger binary encoder.
    Eliminates all multi-GB raw JSON IPC across multiprocessing pipes.
    """
    (
        task_id,
        specs,
        cap_k,
        scan_cap_res1,
        tok_quota,
        max_scan_s,
        exact_sys,
        corpus_name,
        tmp_dir,
        seed,
    ) = args_tup
    t0 = time.perf_counter()
    rng = random.Random((int(seed) * 1315423911 + int(task_id) * 2654435761) & 0xFFFFFFFFFFFFFFFF)
    reservoir = []
    n_seen_res1 = 0
    n_lines = 0
    cap_k = max(1, int(cap_k))
    scan_cap_res1 = max(cap_k, int(scan_cap_res1))
    exclude_prompt_crcs = _ENC_STATE.get("exclude_prompt_crcs") or set()
    seen_crcs = set()
    specs = list(specs)
    if len(specs) > 1:
        rng.shuffle(specs)

    for fp_path, raw_lo, raw_hi, spec_mode in specs:
        if n_seen_res1 >= scan_cap_res1 or (time.perf_counter() - t0) >= max_scan_s:
            break
        is_stripe = (spec_mode == "gz_stripe" and int(raw_hi) > 1)
        stripe_mod = int(raw_hi) if is_stripe else 1
        stripe_rem = int(raw_lo) if is_stripe else 0
        try:
            for ln in _iter_spec_lines(fp_path, raw_lo, raw_hi, spec_mode, t0, max_scan_s):
                n_lines += 1
                if b'"resolved"' in ln and not _RES1_BYTES_RE.search(ln):
                    continue
                c_pr = first_user_prompt_crc32_raw_json(ln)
                if c_pr and c_pr in exclude_prompt_crcs:
                    continue
                if is_stripe and ((c_pr if c_pr else n_lines) % stripe_mod) != stripe_rem:
                    continue
                if c_pr:
                    if c_pr in seen_crcs:
                        continue
                    seen_crcs.add(c_pr)
                n_seen_res1 += 1
                if len(reservoir) < cap_k:
                    reservoir.append(ln)
                else:
                    j = rng.randrange(n_seen_res1)
                    if j < cap_k:
                        reservoir[j] = ln
                if n_seen_res1 >= scan_cap_res1:
                    break
        except Exception:
            continue

    seen_crcs.clear()
    t_scan_done = time.perf_counter() - t0
    rng.shuffle(reservoir)

    ctok = _ENC_STATE["ctok"]
    tagger = _ENC_STATE["tagger"]
    extra_mode = _ENC_STATE["extra_mode"]
    exclude_repos = _ENC_STATE["exclude_repos"]
    demote_empty_args = bool(_ENC_STATE.get("demote_empty_args", False))
    target_tools = _ENC_STATE.get("target_tools") or set()
    dominant_sys_span = _ENC_STATE.get("dominant_sys_span") or ""
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    do_pdlw = (extra_mode == "dsir_pdlw")

    tok_path = os.path.join(tmp_dir, f"_ex_tok_{task_id:04d}.u16")
    cat_path = os.path.join(tmp_dir, f"_ex_cat_{task_id:04d}.u8")
    lens = []
    tok_parts = []
    cat_parts = []
    buf_n = 0
    toks_written = 0

    with open(tok_path, "wb") as ft, open(cat_path, "wb") as fc:
        for ln in reservoir:
            if toks_written >= tok_quota and len(lens) >= 4:
                break
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            res_v = obj.get("resolved", 1)
            if res_v is not None and res_v not in (1, True):
                continue
            raw_rk = obj.get("repo_key") or obj.get("repo") or obj.get("instance_id") or ""
            if raw_rk and exclude_repos and canon_repo_key(raw_rk) in exclude_repos:
                continue
            txt = obj.get("text", "")
            if not txt:
                continue
            if exclude_prompt_crcs:
                c_txt = first_user_prompt_crc32_str(txt)
                if c_txt and c_txt in exclude_prompt_crcs:
                    continue
            if demote_empty_args and target_tools and "{}" in txt and "<tool_call>" in txt:
                sys_end = txt.find("<|eot_id|>", 0, 32768)
                search_lo = (sys_end + 10) if sys_end > 0 else 0
                for m_term in _EMPTY_ANY_TC_RE.finditer(txt, search_lo):
                    if m_term.group(1) not in target_tools:
                        first_asst = txt.rfind(_ASST_HDR_STR, search_lo, m_term.start())
                        if first_asst >= search_lo:
                            txt = txt[:first_asst]
                        break
                if not txt:
                    continue
            if "<tool_call>" in txt:
                sys_end_lp = txt.find("<|eot_id|>", 0, 32768)
                lp_lo = (sys_end_lp + 10) if sys_end_lp > 0 else 0
                tc_seen_counts = {}
                for m_tc in _FULL_TC_RE.finditer(txt, lp_lo):
                    tc_key = " ".join(m_tc.group(1).split())
                    cnt_prev = tc_seen_counts.get(tc_key, 0)
                    if cnt_prev >= 2:
                        cut_asst = txt.rfind(_ASST_HDR_STR, lp_lo, m_tc.start())
                        if cut_asst > lp_lo and "</tool_call>" in txt[lp_lo:cut_asst]:
                            txt = txt[:cut_asst]
                        break
                    tc_seen_counts[tc_key] = cnt_prev + 1
            last_tc_end = txt.rfind("</tool_call>")
            if last_tc_end >= 0:
                eot_after_tc = txt.find("<|eot_id|>", last_tc_end + 12)
                if eot_after_tc > 0:
                    txt = txt[: eot_after_tc + 10]
            elif target_tools and tok_quota >= 1000000:
                continue
            sess_exact_sys = bool(exact_sys)
            if (not sess_exact_sys) and dominant_sys_span and target_tools and last_tc_end >= 0:
                ms_lead = _SYS_RE.search(txt, 0, 32768)
                if ms_lead is not None and ms_lead.start() <= 32:
                    tc_names = _TC_NAME_RE.findall(txt)
                    if tc_names and all((tn in target_tools) for tn in tc_names):
                        txt = txt[: ms_lead.start()] + dominant_sys_span + txt[ms_lead.end() :]
                        sess_exact_sys = True
            ids = ctok.encode_np(txt)
            n_ids = int(len(ids))
            if n_ids == 0:
                continue
            need_bos = int(int(ids[0]) != bos_id)
            n_tot = n_ids + need_bos + 1
            arr = np.empty(n_tot, dtype=np.uint16)
            p = 0
            if need_bos:
                arr[0] = bos_id
                p = 1
            arr[p : p + n_ids] = ids
            arr[p + n_ids] = eos_id

            ids_no_eos = np.asarray(arr[:-1], dtype=np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_tot, demote_empty_args=demote_empty_args)
            if do_pdlw:
                c_arr = remap_pdlw_cats(c_arr, exact_sys=sess_exact_sys)

            lens.append(n_tot)
            tok_parts.append(arr)
            cat_parts.append(c_arr)
            buf_n += n_tot
            toks_written += n_tot
            if buf_n >= (2 << 20):
                ft.write(np.concatenate(tok_parts).tobytes())
                fc.write(np.concatenate(cat_parts).tobytes())
                tok_parts.clear()
                cat_parts.clear()
                buf_n = 0
        if tok_parts:
            ft.write(np.concatenate(tok_parts).tobytes())
            fc.write(np.concatenate(cat_parts).tobytes())
    reservoir.clear()
    return task_id, corpus_name, t_scan_done, lens, tok_path, cat_path


def _build_corpus_specs(files: list, n_slots: int, multi_gz_map: dict) -> list:
    """Partitions a corpus's files into `n_slots` parallel work specs dynamically,
    handling multi-file directories, concatenated multi-member `.jsonl.gz` (pre-resolving
    member boundaries so wide ~200 MiB members never drop slots), striped single-member
    `.jsonl.gz` archives, and `.jsonl`.
    """
    n_slots = max(1, int(n_slots))
    if len(files) >= n_slots:
        buckets = [[] for _ in range(n_slots)]
        for idx, fp in enumerate(files):
            sz = os.path.getsize(fp)
            buckets[idx % n_slots].append((fp, 0, sz, False))
        return [b for b in buckets if b]

    splittable = []
    unsplittable = []
    for fp in files:
        sz = os.path.getsize(fp)
        can_split = (not fp.endswith(".gz") and sz >= (32 << 20)) or bool(multi_gz_map.get(fp, False))
        if can_split:
            splittable.append((fp, sz, fp.endswith(".gz")))
        else:
            unsplittable.append((fp, sz))

    specs_out = []
    if unsplittable:
        # Allocate deterministic prompt-CRC striped workers to large single-member `.gz` files
        # so JSON parsing + CopyTikTok encoding + tagging run in parallel across CPU cores.
        avail_unsp = max(len(unsplittable), n_slots - len(splittable))
        tot_u_bytes = max(1, sum(sz for _, sz in unsplittable))
        u_alloc = [
            min(4, max(1, int(round(avail_unsp * sz / tot_u_bytes)))) if (fp.endswith(".gz") and sz >= (128 << 20)) else 1
            for fp, sz in unsplittable
        ]
        while sum(u_alloc) > avail_unsp and max(u_alloc) > 1:
            idx_m = max(range(len(u_alloc)), key=lambda i: u_alloc[i])
            u_alloc[idx_m] -= 1
        for (fp, sz), k_u in zip(unsplittable, u_alloc):
            if k_u <= 1:
                specs_out.append([(fp, 0, sz, False)])
            else:
                for w in range(k_u):
                    specs_out.append([(fp, w, k_u, "gz_stripe")])

    rem_slots = max(len(splittable), n_slots - len(specs_out))
    if splittable:
        tot_sp_bytes = max(1, sum(sz for _, sz, _ in splittable))
        alloc = [max(1, int(round(rem_slots * sz / tot_sp_bytes))) for _, sz, _ in splittable]
        while sum(alloc) > rem_slots and max(alloc) > 1:
            idx_m = max(range(len(alloc)), key=lambda i: alloc[i])
            alloc[idx_m] -= 1
        while sum(alloc) < rem_slots:
            idx_m = max(range(len(alloc)), key=lambda i: splittable[i][1] / max(1, alloc[i]))
            alloc[idx_m] += 1
        for (fp, sz, is_gz), k_sp in zip(splittable, alloc):
            if k_sp <= 1:
                specs_out.append([(fp, 0, sz, False)])
            elif is_gz:
                pts = [0]
                try:
                    with open(fp, "rb") as raw_fp:
                        for w in range(1, k_sp):
                            lo_cand = max(pts[-1] + 1, (sz * w) // k_sp)
                            if lo_cand >= sz:
                                break
                            hi_cand = min(sz, lo_cand + max(sz // k_sp, 256 << 20))
                            s_pt = _find_gzip_member_in_range(raw_fp, lo_cand, hi_cand, sz, max_s=2.0)
                            if s_pt > pts[-1]:
                                pts.append(int(s_pt))
                except Exception:
                    pts = [0]
                if len(pts) <= 1:
                    specs_out.append([(fp, 0, sz, False)])
                else:
                    for i_pt, lo_pt in enumerate(pts):
                        hi_pt = pts[i_pt + 1] if (i_pt + 1) < len(pts) else sz
                        specs_out.append([(fp, lo_pt, hi_pt, "gz_exact")])
            else:
                for w in range(k_sp):
                    lo = (sz * w) // k_sp
                    hi = (sz * (w + 1)) // k_sp
                    specs_out.append([(fp, lo, hi, False)])
    return specs_out


def run_dsir_extra_worker(
    extra_root: str,
    ctok_json_path: str,
    tgt_profile: dict,
    exclude_repos_list: list,
    out_dir: str,
    extra_mode: str = "dsir_pdlw",
    target_tokens: int = 360_000_000,
    seed: int = 1337,
    num_workers: int = 24,
    max_js_score: float = 0.15,
    temp: float = 0.04,
    max_scan_s: float = 0.0,
    exclude_prompt_crcs_path: str = "",
):
    """Background spawned process entrypoint: discovers compatible extra sub-corpora,
    runs 1-wave stratified parallel range reservoir sampling + fused CopyTikTok/AtomicTagger
    encoding, and writes atomic `extra_ready.json` + binary memmaps.
    """
    t0 = time.perf_counter()
    try:
        os.nice(10)
    except Exception:
        pass
    ready_path = os.path.join(out_dir, "extra_ready.json")
    try:
        os.makedirs(out_dir, exist_ok=True)
        selected, all_reports = discover_and_rank_extra(
            extra_root=extra_root,
            tgt_profile=tgt_profile,
            max_js_score=max_js_score,
            temp=temp,
        )
        t_probe = time.perf_counter() - t0
        if not selected:
            info = {
                "ok": False,
                "reason": "no_compatible_extra_corpora",
                "probe_s": round(t_probe, 3),
                "all_reports": all_reports,
            }
            tmp_p = ready_path + ".tmp"
            with open(tmp_p, "w") as f:
                json.dump(info, f)
            os.replace(tmp_p, ready_path)
            return

        # Probe large `.gz` files in parallel to detect multi-member splittable archives
        cand_gz = []
        for rec in selected:
            if len(rec["files"]) < max(2, int(num_workers) // max(1, len(selected))):
                for fp in rec["files"]:
                    if fp.endswith(".gz"):
                        cand_gz.append(fp)
        multi_gz_map = {}
        if cand_gz:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(len(cand_gz), 8)) as ex:
                flags = list(ex.map(_has_multiple_gzip_members, cand_gz))
            multi_gz_map = dict(zip(cand_gz, flags))

        eff_workers = max(len(selected), min(int(num_workers), max(4, (os.cpu_count() or 32) // 3)))
        slot_alloc = [max(1, int(round(eff_workers * float(r["weight"])))) for r in selected]
        while sum(slot_alloc) > eff_workers and max(slot_alloc) > 1:
            idx_m = max(range(len(slot_alloc)), key=lambda i: slot_alloc[i])
            slot_alloc[idx_m] -= 1
        while sum(slot_alloc) < eff_workers:
            idx_m = max(
                range(len(slot_alloc)),
                key=lambda i: float(selected[i]["weight"]) / max(1, slot_alloc[i]),
            )
            slot_alloc[idx_m] += 1

        eff_scan_s = float(max_scan_s) if float(max_scan_s) > 0.0 else (16.0 if int(target_tokens) >= 50_000_000 else 8.0)
        tasks = []
        tid = 0
        for rec, n_slots in zip(selected, slot_alloc):
            w_c = float(rec["weight"])
            avg_chars = max(4096.0, float(rec.get("avg_chars", 120000.0)))
            est_toks_per_doc = max(1024.0, avg_chars / 4.6)
            specs_list = _build_corpus_specs(rec["files"], n_slots, multi_gz_map)
            n_sp = max(1, len(specs_list))
            bud_c = float(target_tokens) * w_c
            tok_quota_sp = max(16384, int(math.ceil((bud_c * 1.04) / n_sp)))
            cap_k_sp = max(8, int(math.ceil((bud_c * 1.25) / (est_toks_per_doc * n_sp))))
            scan_cap_sp = max(32, int(math.ceil(cap_k_sp * 2.2)))
            for sp in specs_list:
                tasks.append(
                    (
                        tid,
                        sp,
                        cap_k_sp,
                        scan_cap_sp,
                        tok_quota_sp,
                        eff_scan_s,
                        bool(rec["exact_sys"]),
                        rec["name"],
                        out_dir,
                        int(seed),
                    )
                )
                tid += 1

        excl_set = {canon_repo_key(r) for r in exclude_repos_list if r} if exclude_repos_list else set()
        excl_set.discard("")
        excl_crcs_set = set()
        if exclude_prompt_crcs_path and os.path.isfile(exclude_prompt_crcs_path):
            try:
                crc_arr = np.load(exclude_prompt_crcs_path)
                excl_crcs_set = {int(x) for x in crc_arr.tolist() if int(x) != 0}
            except Exception:
                excl_crcs_set = set()
        tgt_empty_rate = float(tgt_profile.get("empty_args_rate", 1.0)) if isinstance(tgt_profile, dict) else 1.0
        tgt_tools_set = set((tgt_profile.get("tool_dist") or {}).keys()) if isinstance(tgt_profile, dict) else set()
        dom_sys_span = str(tgt_profile.get("dominant_sys_span", "")) if isinstance(tgt_profile, dict) else ""
        demote_empty = (tgt_empty_rate < 0.005)
        _prepare_encode_state(
            ctok_json_path,
            extra_mode,
            excl_set,
            exclude_prompt_crcs=excl_crcs_set,
            demote_empty_args=demote_empty,
            target_tools=tgt_tools_set,
            dominant_sys_span=dom_sys_span,
        )
        ctx = mp.get_context("fork")
        try:
            with ctx.Pool(processes=min(eff_workers, len(tasks))) as pool:
                task_out = pool.map(_scan_and_encode_task, tasks)
        finally:
            _ENC_STATE.clear()

        task_out.sort(key=lambda x: x[0])
        t_scan_max = max((float(x[2]) for x in task_out), default=0.0)
        tok_final = os.path.join(out_dir, "extra_toks.u16")
        cat_final = os.path.join(out_dir, "extra_cats.u8")
        offs_final = os.path.join(out_dir, "extra_offs.npy")

        all_lens = []
        corpus_counts = {}
        with open(tok_final, "wb") as ft_out, open(cat_final, "wb") as fc_out:
            for _, cname, _, c_lens, tp, cp in task_out:
                if c_lens:
                    corpus_counts[cname] = corpus_counts.get(cname, 0) + len(c_lens)
                    all_lens.extend(c_lens)
                    with open(tp, "rb") as f_in:
                        while True:
                            b = f_in.read(8 << 20)
                            if not b:
                                break
                            ft_out.write(b)
                    with open(cp, "rb") as f_in:
                        while True:
                            b = f_in.read(8 << 20)
                            if not b:
                                break
                            fc_out.write(b)
                for p_rm in (tp, cp):
                    try:
                        os.remove(p_rm)
                    except OSError:
                        pass

        n_docs = len(all_lens)
        if n_docs == 0:
            raise RuntimeError("DSIR-Extra encoded 0 valid sessions")

        lens_arr = np.asarray(all_lens, dtype=np.int64)
        ends = np.cumsum(lens_arr)
        starts = np.empty_like(ends)
        starts[0] = 0
        starts[1:] = ends[:-1]
        offs = np.stack([starts, ends], axis=1)

        # Permute `offs` rows deterministically so `near` and `far` corpora & slices are interleaved doc-by-doc!
        perm_rng = np.random.default_rng(int(seed) + 7919)
        perm = perm_rng.permutation(n_docs)
        offs = np.ascontiguousarray(offs[perm], dtype=np.int64)
        np.save(offs_final, offs)

        total_toks = int(ends[-1])
        t_done = time.perf_counter() - t0
        summary_sel = [
            {
                "name": r["name"],
                "score": r["score"],
                "weight": round(r["weight"], 4),
                "exact_sys": r["exact_sys"],
                "sampled_docs": int(corpus_counts.get(r["name"], 0)),
            }
            for r in selected
        ]
        info = {
            "ok": True,
            "extra_mode": str(extra_mode),
            "n_docs": int(n_docs),
            "total_tokens": int(total_toks),
            "probe_s": round(t_probe, 3),
            "scan_s": round(t_scan_max, 3),
            "encode_s": round(max(0.0, t_done - t_probe - t_scan_max), 3),
            "wall_s": round(t_done, 3),
            "selected": summary_sel,
        }
        tmp_p = ready_path + ".tmp"
        with open(tmp_p, "w") as f:
            json.dump(info, f)
        os.replace(tmp_p, ready_path)
    except BaseException:
        err_str = traceback.format_exc()
        print(f"[dsir-extra worker error]\n{err_str}", flush=True)
        try:
            tmp_p = ready_path + ".tmp"
            with open(tmp_p, "w") as f:
                json.dump({"ok": False, "error": err_str}, f)
            os.replace(tmp_p, ready_path)
        except Exception:
            pass


if __name__ == "__main__":
    import sys as _sys

    with open(_sys.argv[1], "r", encoding="utf-8") as _f:
        _kw = json.load(_f)
    run_dsir_extra_worker(**_kw)
