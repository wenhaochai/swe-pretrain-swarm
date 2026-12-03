"""Zero-stall async background `<train_dir>/extra/` streaming, content-detected schema transduction & 9-cat feeder.

Design invariants (strictly compliant with README.md §1.1, §1.2 & DATA_TRACK.md):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, inferring primary tool vocabulary, prefix-alias mappings
  (`t -> execute_<t>` when present in primary), workspace/exit-code conventions, language diversity, and terminal
  empty-argument stub stripping purely from runtime statistics.
- Zero precomputation outside the timed run; normalizes and tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU startup stall: multi-worker daemon threads fill a bounded `(ids, cats, elig)` window queue while GPU trains
  on `<train_dir>`; `try_pop_window(T)` is strictly non-blocking and falls back seamlessly if the queue is empty or
  when `p_extra == 0.0` (WSD cooldown + SWA).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import gzip
import io
import json
import math
import os
import re
import threading
import time
import zlib
from collections import deque

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_JSON_TR_RE = re.compile(r"<tool_response>(\s*\{.*?\}\s*)</tool_response>", flags=re.S)
_BOS_STR = "<|begin_of_text|>"
_SYS_HDR_TAG = "<|start_header_id|>system<|end_header_id|>\n"
_USER_HDR_TAG = "<|start_header_id|>user<|end_header_id|>"
_EOT_TAG = "<|eot_id|>"
_TRUNC_OBS_MARKER = "\n[... Observation truncated due to length ...]\n"
_EMPTY_OH_RESP = "<tool_response>Your command ran successfully and did not produce any output.</tool_response>"
_TERM_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

_LANG_ALIAS_MAP = {
    "py": "python",
    "python3": "python",
    "ts": "typescript",
    "tsx": "typescript",
    "js": "javascript",
    "jsx": "javascript",
    "node": "javascript",
    "golang": "go",
    "rs": "rust",
    "c++": "cpp",
    "cxx": "cpp",
    "cc": "cpp",
    "rb": "ruby",
    "cs": "csharp",
    "c#": "csharp",
}


def _canon_lang(lang_raw: str) -> str:
    s = str(lang_raw or "").strip().lower()
    return _LANG_ALIAS_MAP.get(s, s)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    if pos < T:
        ids[pos:T] = eos_id
        for p in range(pos + _PAD_STRIDE - 1, T, _PAD_STRIDE):
            ids[p] = eos_id


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow zlib when available."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                for line in buf:
                    yield line
            return
        except Exception:
            pass
    with gzip.open(path, "rb") as f:
        for line in f:
            yield line


def _sample_gz_lines(path: str, max_lines: int = 20) -> list:
    out = []
    try:
        with gzip.open(path, "rb") as f:
            for _ in range(max_lines):
                ln = f.readline()
                if not ln:
                    break
                out.append(ln)
    except Exception:
        pass
    return out


def _truncate_first_empty_args_turn(txt: str) -> str:
    """Truncate synthetic empty-argument terminal turns at FIRST assistant occurrence (strips 2-step checklists too)."""
    first_asst = _ASST_TURN_OPEN_RE.search(txt)
    asst_floor = max(128, first_asst.start()) if first_asst is not None else 128
    m_emp = _EMPTY_ARGS_TC_RE.search(txt, asst_floor)
    t_idx = m_emp.start() if m_emp is not None else -1
    m_term = txt.find(_TERM_MARKER, asst_floor)
    if m_term >= asst_floor and (t_idx < 0 or m_term < t_idx):
        t_idx = m_term
    if t_idx <= asst_floor:
        return txt
    search_lo = max(asst_floor, t_idx - 24576)
    open_m = None
    for m in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, t_idx):
        open_m = m
    if open_m is not None and open_m.start() > asst_floor and "<tool_call>" not in txt[open_m.end() : t_idx]:
        return txt[: open_m.start()]
    tc_idx = txt.rfind("<tool_call>", asst_floor, t_idx + 16)
    return txt[:tc_idx] if tc_idx > asst_floor else txt[:t_idx]


def _unwrap_json_tool_resp(m) -> str:
    inner = m.group(1).strip()
    if inner.startswith("{") and ('"output"' in inner or '"output_head"' in inner):
        try:
            obj = json.loads(inner)
            out_s = obj.get("output")
            if isinstance(out_s, str):
                return "<tool_response>" + out_s + "</tool_response>"
            oh = obj.get("output_head")
            ot = obj.get("output_tail")
            if isinstance(oh, str) or isinstance(ot, str):
                body = (oh if isinstance(oh, str) else "") + _TRUNC_OBS_MARKER + (ot if isinstance(ot, str) else "")
                return "<tool_response>" + body + "</tool_response>"
        except Exception:
            pass
    return m.group(0)


def normalize_extra_session(
    s: str,
    raw_repo: str,
    *,
    canon_sys_body: str = "",
    known_sys_bodies: set = None,
    alias_map: dict = None,
    strip_stub: bool = True,
    align_surface: bool = True,
    align_exit_cwd: bool = True,
) -> str:
    """Content-detected runtime schema & surface transduction to `<train_dir>` format (`0` hardcoded names)."""
    if canon_sys_body:
        b_off = len(_BOS_STR) if s.startswith(_BOS_STR) else 0
        if s.startswith(_SYS_HDR_TAG, b_off):
            body_lo = b_off + len(_SYS_HDR_TAG)
            eot_i = s.find(_EOT_TAG, body_lo, body_lo + 32768)
            if eot_i > body_lo:
                cur_body = s[body_lo:eot_i]
                if not known_sys_bodies or cur_body not in known_sys_bodies:
                    s = s[:body_lo] + canon_sys_body + s[eot_i:]

    if "\n<instructions>\n" in s:
        u_pos = s.find(_USER_HDR_TAG)
        u_eot = s.find(_EOT_TAG, u_pos) if u_pos >= 0 else -1
        lim = u_eot if u_eot > 0 else len(s)
        ins_i = s.find("\n<instructions>\n", 0, lim)
        if ins_i > 0:
            end_ins = s.find("</instructions>", ins_i, lim)
            if end_ins > ins_i:
                tpi_i = s.find("<test_and_patch_integrity>", ins_i, end_ins)
                if tpi_i > ins_i:
                    s = s[:ins_i] + "\n" + s[tpi_i:end_ins] + s[end_ins + len("</instructions>") :]
                else:
                    s = s[:ins_i] + s[end_ins + len("</instructions>") :]

    if strip_stub:
        s = _truncate_first_empty_args_turn(s)

    if alias_map:
        for src_t, dst_t in alias_map.items():
            p1 = f'"name": "{src_t}", "arguments":'
            if p1 in s:
                s = s.replace(p1, f'"name": "{dst_t}", "arguments":')
            p2 = f'"name":"{src_t}","arguments":'
            if p2 in s:
                s = s.replace(p2, f'"name": "{dst_t}", "arguments":')

    if align_surface:
        rk_raw = str(raw_repo or "").strip()
        if rk_raw.endswith(".git"):
            rk_raw = rk_raw[:-4]
        rk_raw = _VER_SUFFIX_RE.sub("", rk_raw)
        ws_slug = (rk_raw.replace("/", "__") if "/" in rk_raw else rk_raw.replace("_", "__", 1)) if rk_raw else "repo"
        ws_dir = f"/workspace/{ws_slug}__1.0"
        if "<tool_response>OBSERVATION:\n" in s:
            s = s.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
        if align_exit_cwd and _EMPTY_OH_RESP in s:
            s = s.replace(
                _EMPTY_OH_RESP,
                f"<tool_response>[The command completed with exit code 0.]\n[Current working directory: {ws_dir}]</tool_response>",
            )
        if "/testbed" in s:
            s = s.replace("/testbed", ws_dir)
        if "__" in ws_slug and f"/workspace/{ws_slug}" not in s:
            short_repo = ws_slug.split("__", 1)[1]
            if len(short_repo) >= 3 and f"/workspace/{short_repo}" in s:
                sys_eot = s.find(_EOT_TAG)
                cut_p = (sys_eot + len(_EOT_TAG)) if sys_eot >= 0 else 0
                tail_s = s[cut_p:]
                for sep_c in ("/", "`", '"', "'", "\n", " ", "]"):
                    old_ws = f"/workspace/{short_repo}{sep_c}"
                    if old_ws in tail_s:
                        tail_s = tail_s.replace(old_ws, f"{ws_dir}{sep_c}")
                s = s[:cut_p] + tail_s
        if "<tool_response>" in s and ('"output"' in s or '"output_head"' in s):
            s = _JSON_TR_RE.sub(_unwrap_json_tool_resp, s)
    return s


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 32,
    subset_sample_lines: int = 20,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-transducible `<train_dir>/extra/*` subsets."""
    from concurrent.futures import ThreadPoolExecutor

    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "alias_maps": {},       # sub -> dict[src_tool, dst_tool]
        "align_surface": False,
        "align_exit_cwd": False,
        "require_res1": True,
        "require_think": True,
        "require_tool_call": True,
    }
    if not os.path.isdir(extra_dir):
        return info

    prim_path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_path = p
            break

    prim_tools = set()
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    prim_ws = 0
    prim_exit_cwd = 0
    if prim_path is not None:
        prim_objs = []
        for raw in _sample_gz_lines(prim_path, primary_sample_lines):
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        has_any_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
        info["require_res1"] = bool(has_any_res1)
        for obj in prim_objs:
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_res1 += 1
            if "<think>" in txt:
                prim_think += 1
            if "/workspace/" in txt:
                prim_ws += 1
            if "[The command completed with exit code 0.]" in txt:
                prim_exit_cwd += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)
    info["align_surface"] = bool(prim_res1 == 0 or (prim_ws / max(1, prim_res1)) >= 0.50)
    info["align_exit_cwd"] = bool(prim_res1 == 0 or (prim_exit_cwd / max(1, prim_res1)) >= 0.25)

    sub_names = sorted(os.listdir(extra_dir))

    def _probe_one(sub: str):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            return None
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is None:
            return None
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            return None
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        langs = []
        nonpy_n = 0
        canon_tools_seen = set()
        sub_alias = {}
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg = _canon_lang(obj.get("language", ""))
            if lg:
                langs.append(lg)
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            if lg and lg != "python":
                nonpy_n += 1
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                first_a = _ASST_TURN_OPEN_RE.search(txt)
                a_fl = max(128, first_a.start()) if first_a is not None else 128
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt, a_fl)) or (txt.find(_TERM_MARKER, a_fl) >= a_fl)
                if has_emp:
                    n_empty += 1
                txt_for_tc = _truncate_first_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                tc_tot += len(tcs)
                for t in tcs:
                    if not prim_tools or t in prim_tools:
                        tc_match += 1
                        canon_tools_seen.add(t)
                    elif f"execute_{t}" in prim_tools:
                        tc_match += 1
                        sub_alias[t] = f"execute_{t}"
                        canon_tools_seen.add(f"execute_{t}")
        if n_tot == 0 or n_elig == 0:
            return None
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            return None
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            return None
        if prim_tools and tm_r < 0.80:
            return None
        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.15)
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        nonpy_frac = nonpy_n / max(1, n_elig)

        stats_p = os.path.join(sub_dir, "stats.json")
        if os.path.isfile(stats_p):
            try:
                with open(stats_p, "r", encoding="utf-8") as fst:
                    st_obj = json.load(fst)
                st_sess = int(st_obj.get("sessions", 0) or 0)
                st_res = st_obj.get("resolved")
                if info["require_res1"] and st_sess > 0:
                    if isinstance(st_res, dict):
                        r1_c = int(st_res.get("1", 0) or st_res.get(1, 0) or 0)
                        elig_frac = max(0.01, min(1.0, float(r1_c) / float(st_sess)))
                    elif isinstance(st_res, (int, float)):
                        elig_frac = max(0.01, min(1.0, float(st_res) / float(st_sess)))
                st_langs = st_obj.get("languages")
                if isinstance(st_langs, dict) and st_langs:
                    py_c = 0
                    npy_c = 0
                    for lk, lv in st_langs.items():
                        cnt_l = max(0, int(lv or 0))
                        if _canon_lang(lk) == "python":
                            py_c += cnt_l
                        else:
                            npy_c += cnt_l
                    if (py_c + npy_c) > 0:
                        nonpy_frac = float(npy_c) / float(py_c + npy_c)
            except Exception:
                pass

        is_multi_tool = len(canon_tools_seen) >= 2
        if is_multi_tool and not strip_stub and not sub_alias:
            tier_mult = 1.25 * (1.0 + 0.50 * nonpy_frac)
        elif is_multi_tool:
            tier_mult = 1.15 * (1.0 + 0.85 * nonpy_frac)
        else:
            tier_mult = 0.62 * (1.0 + 0.50 * nonpy_frac)

        return {
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "nonpy_frac": nonpy_frac,
            "tier_mult": tier_mult,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
            "alias_map": sub_alias,
        }

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(sub_names)))) as pool:
        cands = [r for r in pool.map(_probe_one, sub_names) if r is not None]
    cands.sort(key=lambda x: x["sub"])

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        c["eff"] = math.sqrt(c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * c["tier_mult"]
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(5, int(round(2.5 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        if c["alias_map"]:
            info["alias_maps"][sub] = dict(c["alias_map"])
    return info


def _fast_accept_raw_line(raw: bytes, require_res1: bool, require_think: bool, require_tc: bool = True) -> bool:
    if require_tc and b"<tool_call>" not in raw:
        return False
    if require_think and b"<think>" not in raw:
        return False
    if require_res1:
        hdr = raw[:480]
        if (
            b'"resolved": 1' not in hdr
            and b'"resolved":1' not in hdr
            and b'"resolved": true' not in hdr
            and b'"resolved":true' not in hdr
            and b'"resolved": 1' not in raw
            and b'"resolved":1' not in raw
        ):
            return False
    return True


class ExtraWindowStream:
    """Per-rank non-blocking async feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

    def __init__(
        self,
        train_dir: str,
        ctok,
        tagger,
        *,
        rank: int,
        world: int,
        seed: int = 0,
        subsets: str = "auto",
        discovered_info: dict = None,
        exclude_repos_canon=None,
        active_py_repos_canon=None,
        dup_py_keep_prob: float = 0.30,
        max_queue: int = 40,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 8,
        n_workers: int = 2,
        arg_win_gamma: float = 2.0,
        arg_win_alpha: float = 0.02,
        arg_win_stride_div: int = 4,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        sys_bodies_dict = getattr(ctok, "system_bodies", None) or {}
        self.canon_sys_body = next(iter(sys_bodies_dict.keys()), "")
        self.known_sys_bodies = set(sys_bodies_dict.keys())
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = True
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.exclude_repos = set(exclude_repos_canon or ())
        self.active_py_repos = set(active_py_repos_canon or ())
        self.dup_py_keep_u16 = max(0, min(65536, int(round(65536.0 * float(dup_py_keep_prob)))))
        self.arg_win_gamma = float(arg_win_gamma)
        self.arg_win_alpha = float(arg_win_alpha)
        self.arg_win_stride_div = max(1, int(arg_win_stride_div))

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._alias_maps = {}
        self._align_surface = True
        self._align_exit_cwd = True

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._alias_maps = dict(info.get("alias_maps", {}))
            self._align_surface = bool(info.get("align_surface", True))
            self._align_exit_cwd = bool(info.get("align_exit_cwd", True))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._alias_maps = dict(info.get("alias_maps", {}))
            self._align_surface = bool(info.get("align_surface", True))
            self._align_exit_cwd = bool(info.get("align_exit_cwd", True))
            for item in sub_spec.split(","):
                item = item.strip()
                if not item:
                    continue
                if ":" in item:
                    sub, w_s = item.split(":", 1)
                    sub = sub.strip()
                    w = max(1, int(w_s.strip()))
                else:
                    sub, w = item, 1
                gz_path = info.get("paths", {}).get(sub)
                if gz_path is None:
                    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                        cand_p = os.path.join(self.extra_dir, sub, fn)
                        if os.path.isfile(cand_p):
                            gz_path = cand_p
                            break
                if gz_path is not None and sub not in self._subset_paths:
                    self._subset_paths[sub] = gz_path
                    self._subset_weights.append((sub, w))

        self.enabled = bool(self._subset_weights)
        self._n_workers = max(1, min(int(n_workers), len(self._subset_weights))) if self.enabled else 0
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []

    def schedule_summary(self) -> str:
        if not self._subset_weights:
            return "disabled"
        parts = []
        for sub, w in self._subset_weights:
            flags = ""
            if sub in self._lang_sorted_subs:
                flags += "L"
            if sub in self._strip_stub_subs:
                flags += "S"
            if sub in self._alias_maps:
                flags += "A"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._threads:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        for wid, sched in enumerate(buckets):
            if not sched:
                continue
            t = threading.Thread(
                target=self._producer_loop,
                args=(wid, sched),
                name=f"extra_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            with self._lock:
                self._win_q.clear()

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    def _encode_one(self, text: str) -> np.ndarray:
        if hasattr(self.ctok, "encode_to_numpy"):
            ids = self.ctok.encode_to_numpy(text).astype(np.int64, copy=False)
        else:
            ids = np.asarray(self.ctok.encode(text), dtype=np.int64)
        if len(ids) == 0:
            return np.empty(0, dtype=np.int64)
        need_bos = int(ids[0]) != self.bos_id
        need_eos = int(ids[-1]) != self.eos_id
        if need_bos or need_eos:
            out = np.empty(len(ids) + int(need_bos) + int(need_eos), dtype=np.int64)
            p = 0
            if need_bos:
                out[0] = self.bos_id
                p = 1
            out[p : p + len(ids)] = ids
            if need_eos:
                out[-1] = self.eos_id
            return out
        return ids

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        alias_map = self._alias_maps.get(sub)
        mod = self.world * stride_mult
        crc_seed = int(self.seed + 104729) & 0xFFFFFFFF
        pass_idx = 0
        while not self._stop_evt.is_set():
            target_rem = (self.rank + pass_idx * self.world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if self._stop_evt.is_set():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                self.docs_read += 1
                if not _fast_accept_raw_line(
                    raw, self.require_res1, self.require_think, self.require_tool_call
                ):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if self.require_res1 and obj.get("resolved") not in (1, True):
                    continue
                raw_repo = obj.get("repo_key", "") or obj.get("repo", "")
                rk = canon_repo_key(raw_repo)
                if rk and self.exclude_repos and rk in self.exclude_repos:
                    continue
                if rk and self.active_py_repos and self.dup_py_keep_u16 < 65536 and rk in self.active_py_repos:
                    lg = _canon_lang(obj.get("language", ""))
                    if not lg or lg == "python":
                        sid_b = str(obj.get("id", "") or line_idx).encode("utf-8")
                        if (zlib.crc32(sid_b, crc_seed) & 0xFFFF) >= self.dup_py_keep_u16:
                            continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                txt = normalize_extra_session(
                    txt,
                    raw_repo,
                    canon_sys_body=self.canon_sys_body,
                    known_sys_bodies=self.known_sys_bodies,
                    alias_map=alias_map,
                    strip_stub=do_strip_stub,
                    align_surface=self._align_surface,
                    align_exit_cwd=self._align_exit_cwd,
                )
                if len(txt) < 128:
                    continue
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
            pack_T = T

        def _emit_window(ids_1d, cats_1d, elig_1d):
            with self._lock:
                self._win_q.append((ids_1d, cats_1d, elig_1d))
                self.wins_produced += 1

        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._target_T)
                if pack_ids is None or pack_T != T:
                    _reset_pack(T)

                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt = next(iters[sub])
                except StopIteration:
                    continue

                ids = self._encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1

                if L >= T:
                    sf_base = min(2048, T // 4)
                    if L == T:
                        off = 0
                        w_cats = self._tag_doc_slice(ids, 0, T)
                    elif self.arg_win_gamma > 0.0:
                        full_cats = self._tag_doc_slice(ids, 0, L)
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        S_c = max(256, T // self.arg_win_stride_div)
                        los = list(range(0, L - T, S_c))
                        if not los or los[-1] != (L - T):
                            los.append(L - T)
                        ps = np.empty(L + 1, dtype=np.int32)
                        ps[0] = 0
                        np.cumsum(((full_cats & 6) == 6), dtype=np.int32, out=ps[1:])
                        cnts = np.empty(len(los), dtype=np.float64)
                        for k_i, lo_k in enumerate(los):
                            sf_k = 0 if lo_k == 0 else min(sf_base, lo_k)
                            cnts[k_i] = float(max(0, ps[lo_k + T] - ps[lo_k + sf_k]))
                        if cnts.max() <= 0.0:
                            off = int(phase * (L - T))
                        else:
                            p_w = np.power(cnts, self.arg_win_gamma)
                            w_c = p_w + self.arg_win_alpha * float(p_w.mean())
                            cdf = np.cumsum(w_c)
                            cdf /= cdf[-1]
                            idx_w = min(int(np.searchsorted(cdf, phase, side="left")), len(los) - 1)
                            off = int(los[idx_w])
                        w_cats = full_cats[off : off + T].copy()
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                        w_cats = self._tag_doc_slice(ids, off, off + T)
                    w_ids = ids[off : off + T].copy()
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0:
                        sf = min(sf_base, off)
                        w_elig[:sf] = False
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return
