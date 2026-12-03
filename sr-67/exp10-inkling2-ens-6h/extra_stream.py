"""Zero-stall per-rank streaming pipeline for `/data/train/extra/` (`a`, `b1..b5`).

Design invariants:
- Per-rank independent `zcat` + `CopyTikTok` + `ToolArgsTokenTagger` daemon threads
  (zero cross-rank IPC/collectives, zero `fork()`-after-CUDA hazards, zero `/tmp` disk bloat).
- Bit-exact `BOS + text + EOS` + lossless `compress_system_body` parity with `/data/train`.
- Safe `resolved` handling (`None` / `-1` / `0` / `1` all handled cleanly).
- Non-blocking `try_assemble_bin(...)`: never stalls GPU training or deadlocks if `/data/train/extra`
  is absent or warming up; seamlessly falls back to `/data/train`.
- Exact-partition `T - warm` tiling (`warm = T // 8`) + shuffle pool so every packed bin matches
  `data_utils.assemble_and_tag_bin_fast` bit-for-bit across dynamic stage lengths (`8K -> 16K -> 32K`).
"""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import zlib

import numpy as np

try:
    import pyarrow as _pa
except Exception:
    _pa = None

import data_utils as DU


_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_USR_MARK = "<|start_header_id|>user<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_RE_REPO_B = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_RE_RES_B = re.compile(rb'"resolved"\s*:\s*(-?\d+|null|true|false)')
_RE_LANG_B = re.compile(rb'"language"\s*:\s*"([^"]*)"')
_RE_VER_SUFFIX_B = re.compile(rb'__\d+(?:\.\d+)*$')
_TC_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_ANY_EMPTY_ARGS_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_EMPTY_TAIL_CALL_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_TOOL_CALL_BLK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_TRUNC_MARKER_RE = re.compile(r"\[\.\.\.[^\]]{5,80}\.\.\.\]")

_USER_HDR_BYTES = b"<|start_header_id|>user<|end_header_id|>"
_EOT_BYTES = b"<|eot_id|>"
_EOT_STR = "<|eot_id|>"
_JSON_ESC_MAP = {
    b"n": b" ", b"r": b" ", b"t": b" ",
    b'"': b'"', b"/": b"/", b"\\": b"\\", b"b": b"\x08", b"f": b" ",
}
_JSON_ESC_RE = re.compile(rb'\\(["\\/bfnrt])')


def extract_raw_user_crc(raw: bytes) -> int:
    """Fast pre-`json.loads` CRC32 of the first 320 whitespace-normalized user-prompt bytes.
    Byte-identical to `data_utils.compute_train_user_crcs`. Returns 0 if header absent or `\\u` escape present."""
    idx = raw.find(_USER_HDR_BYTES)
    if idx < 0:
        return 0
    s = raw[idx + len(_USER_HDR_BYTES) : idx + len(_USER_HDR_BYTES) + 2048]
    eot = s.find(_EOT_BYTES)
    if eot >= 0:
        s = s[:eot]
    if b"\\u" in s[:900]:
        return 0
    s = _JSON_ESC_RE.sub(lambda m: _JSON_ESC_MAP[m.group(1)], s)
    norm = b" ".join(s.split())[:320]
    return (zlib.crc32(norm) & 0xFFFFFFFF) if len(norm) >= 16 else 0


def extract_text_user_crc(text: str) -> int:
    """Exact CRC32 of the first 320 whitespace-normalized user-prompt bytes from decoded text."""
    idx = text.find(_USR_MARK)
    if idx < 0:
        return 0
    s = text[idx + len(_USR_MARK) : idx + len(_USR_MARK) + 2048]
    eot = s.find(_EOT_STR)
    if eot >= 0:
        s = s[:eot]
    norm = b" ".join(s.encode("utf-8", "replace").split())[:320]
    return (zlib.crc32(norm) & 0xFFFFFFFF) if len(norm) >= 16 else 0


def _truncate_stuck_loop(text: str) -> str:
    """Truncate trajectory before the first strict `AAA` (3x identical) or `ABABAB` (3x alternating)
    consecutive `<tool_call>` stuck-loop tail, keeping a clean `<|eot_id|>` boundary."""
    if "<tool_call>" not in text:
        return text
    matches = list(_TOOL_CALL_BLK_RE.finditer(text))
    n = len(matches)
    if n < 3:
        return text
    sigs = [b" ".join(m.group(1).encode("utf-8", "ignore").split()) for m in matches]
    cut_tc_idx = -1
    for i in range(2, n):
        if sigs[i] == sigs[i - 1] == sigs[i - 2]:
            cut_tc_idx = i - 1  # keep 1st call, cut before 2nd repeat
            break
        if i >= 5 and sigs[i] == sigs[i - 2] == sigs[i - 4] and sigs[i - 1] == sigs[i - 3] == sigs[i - 5]:
            cut_tc_idx = i - 3  # keep 1st A-B cycle, cut before 2nd repeat
            break
    if cut_tc_idx < 0:
        return text
    tc_start = matches[cut_tc_idx].start()
    asst_start = text.rfind(_ASST_HDR, 0, tc_start)
    if asst_start <= 0:
        return text
    return text[:asst_start] + _EOS_STR


def _canon_repo_bytes(b: bytes) -> bytes:
    """Canonicalize repo identifiers across `org/repo`, `org__repo__1.0`, and `org_repo`."""
    s = _RE_VER_SUFFIX_B.sub(b"", b.strip().lower())
    return s.replace(b"/", b"_").replace(b"__", b"_")


def _to_bytes_frozenset(items) -> frozenset:
    if not items:
        return frozenset()
    out = []
    for x in items:
        if not x:
            continue
        raw_b = x if isinstance(x, bytes) else str(x).encode("utf-8")
        cb = _canon_repo_bytes(raw_b)
        if cb:
            out.append(cb)
    return frozenset(out)


def _parse_res_bytes(tok: bytes) -> int:
    if tok in (b"1", b"true"):
        return 1
    if tok in (b"0", b"false"):
        return 0
    return -1


def _extract_sys_prefix(ctok) -> str:
    """Derive exact `/data/train` OpenHands system prompt prefix at runtime from fitted `CopyTikTok`."""
    sb = getattr(ctok, "system_bodies", None)
    if isinstance(sb, dict) and sb:
        body = next(iter(sb.keys()))
        if isinstance(body, str) and body:
            return _BOS_STR + "<|start_header_id|>system<|end_header_id|>" + body + "<|eot_id|>"
    return ""


def _strip_empty_tail_finish(text: str) -> str:
    """Strip only a terminal empty-dict tool call (`{}`) in the final assistant turn.

    Uses tail-only search (last 600 chars) rather than forward-scan truncation so real
    post-first-submit verification/fix bash & editor turns in multi-pass sessions are
    preserved (`sr-37` #cc2e9cd 3/3 seeds `-0.01630` BPB; `sr-63` #8239966).
    """
    tail_lo = max(0, len(text) - 600)
    tail = text[tail_lo:]
    if '"arguments": {}' not in tail and '"arguments":{}' not in tail:
        return text
    m = _EMPTY_TAIL_CALL_RE.search(text, tail_lo)
    if m is None:
        return text
    asst_pos = text.rfind(_ASST_HDR, 0, m.start())
    if asst_pos > 0:
        return text[:asst_pos]
    return text[: m.start()].rstrip() + "<|eot_id|>"


def _unwrap_json_tool_response(match: re.Match, trunc_marker: str = "") -> str:
    body = match.group(1)
    s = body.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                if isinstance(obj.get("output"), str):
                    return f"<tool_response>{obj['output']}</tool_response>"
                if isinstance(obj.get("output_head"), str) or isinstance(obj.get("output_tail"), str):
                    head = str(obj.get("output_head") or "")
                    tail = str(obj.get("output_tail") or "")
                    if trunc_marker:
                        sep = f"\n{trunc_marker}\n"
                    else:
                        elided = obj.get("elided_chars")
                        sep = f"\n... ({elided} chars omitted) ...\n" if elided else "\n...\n"
                    merged = f"{head}{sep}{tail}" if (head and tail) else (head or tail)
                    return f"<tool_response>{merged}</tool_response>"
        except Exception:
            pass
    return match.group(0)


def _default_profile() -> dict:
    return {
        "require_res1": True,
        "require_think": True,
        "modal_lang": "",
        "prim_tools": [],
        "rewrite_bash_to_exec": False,
        "strip_obs_tr": False,
        "rewrite_ws": False,
        "unwrap_json_tr": False,
        "strip_empty_stubs": True,
        "trunc_marker": "",
    }


def _sample_gz_objs(path: str, max_lines: int = 32) -> list:
    out = []
    proc, fh = None, None
    try:
        proc, fh = _open_gz_line_stream(path)
        for _ in range(max_lines):
            ln = fh.readline()
            if not ln:
                break
            try:
                out.append(json.loads(ln))
            except Exception:
                continue
    except Exception:
        pass
    finally:
        _close_stream(proc, fh)
    return out


def discover_extra_subsets(
    primary_dir: str,
    extra_dir: str,
    primary_lines: int = 48,
    subset_lines: int = 32,
    prim_sample_texts: list = None,
    prim_has_res1: bool = None,
    prim_modal_lang: str = "",
) -> dict:
    """Dataset-agnostic runtime statistical profiling of `<primary_dir>` and `<extra_dir>/*` (`README.md §1.2`)."""
    prof = _default_profile()
    info = {
        "profile": prof,
        "a_subsets": [],
        "b_subsets": [],
        "repo_cap_subsets": [],
        "norm_subsets": [],
    }
    if not extra_dir or not os.path.isdir(extra_dir):
        return info

    prim_tools = Counter()
    prim_think_rate = 1.0
    txts_p = list(prim_sample_texts) if prim_sample_texts else []

    if prim_has_res1 is not None:
        prof["require_res1"] = bool(prim_has_res1)
    if prim_modal_lang:
        prof["modal_lang"] = str(prim_modal_lang).strip().lower()

    if not txts_p:
        prim_gz = None
        if primary_dir and os.path.isdir(primary_dir):
            for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                cand = os.path.join(primary_dir, fn)
                if os.path.isfile(cand):
                    prim_gz = cand
                    break
        if prim_gz is not None:
            p_objs = _sample_gz_objs(prim_gz, primary_lines)
            if p_objs:
                has_res1 = any(o.get("resolved") in (1, True) for o in p_objs)
                if prim_has_res1 is None:
                    prof["require_res1"] = bool(has_res1)
                elig_p = [o for o in p_objs if (not prof["require_res1"]) or (o.get("resolved") in (1, True))]
                if not prof["modal_lang"]:
                    langs_p = Counter(str(o.get("language") or "").strip().lower() for o in elig_p if o.get("language"))
                    if langs_p:
                        prof["modal_lang"] = langs_p.most_common(1)[0][0]
                txts_p = [str(o.get("text") or "") for o in elig_p if isinstance(o.get("text"), str) and o.get("text")]

    if txts_p:
        prim_think_rate = sum(1 for t in txts_p if "<think>" in t) / float(len(txts_p))
        prof["require_think"] = bool(prim_think_rate >= 0.50)
        n_tc_docs = 0
        n_emp_docs = 0
        for t in txts_p:
            if "<tool_call>" in t:
                n_tc_docs += 1
                if _ANY_EMPTY_ARGS_RE.search(t):
                    n_emp_docs += 1
                prim_tools.update(_TC_NAME_RE.findall(t))
        prof["prim_tools"] = sorted(prim_tools.keys())
        prof["rewrite_bash_to_exec"] = ("execute_bash" in prim_tools) and ("bash" not in prim_tools)
        prof["strip_obs_tr"] = not any("<tool_response>OBSERVATION:\n" in t for t in txts_p)
        prof["rewrite_ws"] = any("/workspace/" in t for t in txts_p) and not any("/testbed" in t for t in txts_p)
        prof["unwrap_json_tr"] = not any(
            ('<tool_response>{"output"' in t or '<tool_response>\n{"output"' in t) for t in txts_p
        )
        prof["strip_empty_stubs"] = (n_emp_docs / float(max(1, n_tc_docs))) < 0.15
        trunc_c = Counter()
        for t in txts_p:
            if "[..." in t:
                trunc_c.update(_TRUNC_MARKER_RE.findall(t))
        if trunc_c:
            top_m, top_n = trunc_c.most_common(1)[0]
            if top_n >= 2:
                prof["trunc_marker"] = top_m

    alias_map = {}
    if prof["rewrite_bash_to_exec"]:
        alias_map["bash"] = "execute_bash"
    if "finish" in prim_tools and "submit" not in prim_tools:
        alias_map["submit"] = "finish"

    modal_lang = prof["modal_lang"]
    native_sorted = []
    native_shuffled = []
    norm_compat = []

    cand_subs = [
        (sub, os.path.join(extra_dir, sub, "sessions.jsonl.gz"))
        for sub in sorted(os.listdir(extra_dir))
        if os.path.isfile(os.path.join(extra_dir, sub, "sessions.jsonl.gz"))
    ]
    if not cand_subs:
        return info

    with ThreadPoolExecutor(max_workers=min(8, len(cand_subs))) as ex:
        sampled_list = list(ex.map(lambda sp: (sp[0], _sample_gz_objs(sp[1], subset_lines)), cand_subs))

    for sub, objs in sampled_list:
        if not objs:
            continue
        elig = [o for o in objs if (not prof["require_res1"]) or (o.get("resolved") in (1, True))]
        if not elig:
            continue
        elig_frac = len(elig) / float(len(objs))
        langs = [str(o.get("language") or "").strip().lower() for o in objs if o.get("language")]
        non_mod = (sum(1 for l in langs if l != modal_lang) / float(len(langs))) if (langs and modal_lang) else 0.0
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / float(max(1, len(langs) - 1))
            if len(langs) >= 4
            else 0.0
        )
        n_think = 0
        t_cnt = Counter()
        dup_tc_pairs = 0
        tot_tc_pairs = 0
        for o in elig:
            txt = o.get("text") or ""
            if not isinstance(txt, str):
                continue
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                t_cnt.update(_TC_NAME_RE.findall(txt))
                tc_blks = _TOOL_CALL_BLK_RE.findall(txt)
                if len(tc_blks) >= 2:
                    prev_b = tc_blks[0].strip()
                    for cur_b in tc_blks[1:]:
                        cb = cur_b.strip()
                        tot_tc_pairs += 1
                        if cb == prev_b:
                            dup_tc_pairs += 1
                        prev_b = cb
        dup_tc_rate = dup_tc_pairs / float(max(1, tot_tc_pairs))
        if dup_tc_rate > 0.10:
            continue
        think_r = n_think / float(len(elig))
        if prof["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        tot_tc = sum(t_cnt.values())
        if tot_tc == 0:
            continue
        if prim_tools:
            nat_r = sum(v for k, v in t_cnt.items() if k in prim_tools) / float(tot_tc)
            map_r = sum(v for k, v in t_cnt.items() if alias_map.get(k, k) in prim_tools) / float(tot_tc)
        else:
            nat_r, map_r = 1.0, 1.0
        if map_r < 0.88:
            continue
        if nat_r >= 0.95:
            if elig_frac >= 0.95:
                info["repo_cap_subsets"].append(sub)
            if adj_same >= 0.65:
                info.setdefault("lang_sorted", []).append(sub)
                native_sorted.append((elig_frac, sub))
            else:
                native_shuffled.append((non_mod, elig_frac, sub))
        elif nat_r >= 0.15:
            info["norm_subsets"].append(sub)
            if adj_same >= 0.65:
                info.setdefault("lang_sorted", []).append(sub)
            norm_compat.append((non_mod, nat_r, elig_frac, sub))

    native_sorted.sort(key=lambda x: (-x[0], x[1]))
    native_shuffled.sort(key=lambda x: (-x[0], -x[1], x[2]))
    norm_compat.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))

    a_list = [s for _, s in native_sorted][:4]
    b_list = ([s for _, _, s in native_shuffled] + [s for _, _, _, s in norm_compat])[:4]
    if not a_list and len(b_list) >= 2:
        a_list = b_list[:1]
        b_list = b_list[1:]
    info["a_subsets"] = a_list
    info["b_subsets"] = b_list
    return info


def normalize_extra_doc(text: str, repo_key: str, sys_prefix: str, profile: dict) -> tuple:
    """Content-driven lossless schema normalization conditioned strictly on runtime `profile`."""
    changed_oh = False
    changed_ws = False
    if sys_prefix:
        idx = text.find(_USR_MARK)
        if idx > 0:
            text = sys_prefix + text[idx:]
    if profile.get("rewrite_bash_to_exec", False) and '<tool_call>\n{"name": "bash", ' in text:
        text = text.replace('<tool_call>\n{"name": "bash", ', '<tool_call>\n{"name": "execute_bash", ')
        changed_oh = True
    if profile.get("strip_obs_tr", False) and "<tool_response>OBSERVATION:\n" in text:
        text = text.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
        changed_oh = True
    if profile.get("rewrite_ws", False):
        if "/testbed" in text:
            ws = (repo_key.replace("_", "__", 1) + "__1.0") if repo_key else "repo__1.0"
            text = re.sub(r"/testbed(?![A-Za-z0-9_-])", "/workspace/" + ws, text)
            changed_oh = True
        elif repo_key and "_" in repo_key:
            org, short = repo_key.split("_", 1)
            if org and short:
                src_ws = "/workspace/" + short
                if src_ws in text:
                    dst_ws = f"/workspace/{org}__{short}__1.0"
                    text = re.sub(re.escape(src_ws) + r"(?![A-Za-z0-9_-])", dst_ws, text)
                    changed_ws = True
    if profile.get("unwrap_json_tr", False) and ('<tool_response>{' in text or '<tool_response>\n{' in text):
        tm = str(profile.get("trunc_marker") or "")
        text = _TOOL_RESP_RE.sub(lambda m: _unwrap_json_tool_response(m, tm), text)
        changed_ws = True
    if profile.get("strip_empty_stubs", True):
        text = _strip_empty_tail_finish(text)
    text = _truncate_stuck_loop(text)
    return text, changed_oh, changed_ws


def encode_extra_text(text: str, ctok) -> np.ndarray:
    """Encode raw JSONL `text` into CopyTikTok uint16 ids with exact single-BOS / single-EOS + sys macro."""
    prefix, rest = ctok._split_system(text)
    has_bos = text.startswith(_BOS_STR)
    has_eos = text.endswith(_EOS_STR)
    tail = ctok._enc.encode_to_numpy(rest, allowed_special="all") if rest else np.empty(0, dtype=np.int64)
    start = 0 if has_bos else 1
    end = 0 if has_eos else 1
    mid = start + len(prefix)
    stop = mid + len(tail)
    ids = np.empty(stop + end, dtype=np.uint16)
    if start:
        ids[0] = ctok.bos_id
    if len(prefix):
        ids[start:mid] = prefix
    if len(tail):
        ids[mid:stop] = tail
    if end:
        ids[stop] = ctok.eos_id
    return ids


def parse_resolved(raw_val) -> int:
    """Normalize JSON `resolved` field (`1`, `0`, `-1`, or `None`) to `int`."""
    if raw_val is None:
        return -1
    try:
        return int(raw_val)
    except (TypeError, ValueError):
        return -1


def _open_gz_line_stream(path: str):
    """Open gzipped JSONL via `pyarrow.input_stream` (~180 MB/s C++ GIL-free), `zcat`, or `gzip`."""
    if _pa is not None:
        try:
            raw = _pa.input_stream(path, compression="gzip", buffer_size=512 * 1024)
            buf = io.BufferedReader(raw, buffer_size=512 * 1024)
            return raw, buf
        except Exception:
            pass
    zcat_bin = shutil.which("zcat")
    if zcat_bin:
        proc = subprocess.Popen(
            [zcat_bin, path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 20,
        )
        return proc, proc.stdout
    return None, gzip.open(path, "rb")


def _close_stream(proc, fh):
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass
    if proc is not None:
        if hasattr(proc, "terminate"):
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
        elif hasattr(proc, "close"):
            try:
                proc.close()
            except Exception:
                pass


class _TierProducer:
    """Background daemon streaming one or more `sessions.jsonl.gz` subsets round-robin for one rank."""

    def __init__(
        self,
        name: str,
        paths: list,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        res0_prob: float = 0.0,
        unk_prob: float = 0.5,
        r2_prob: float = 1.0,
        hold_repos=None,
        train_res1_repos=None,
        train_all_repos=None,
        max_queue: int = 192,
        min_tokens: int = 64,
        profile: dict = None,
        repo_cap_subsets=None,
        lang_sorted_subsets=None,
        use_modal_pace: bool = True,
        skip_user_crcs=None,
        dedup_prompts: bool = True,
    ):
        self.name = name
        self.paths = [p for p in paths if os.path.isfile(p)]
        self.profile = dict(profile) if isinstance(profile, dict) else _default_profile()
        cap_set = set(repo_cap_subsets or ())
        ls_set = set(lang_sorted_subsets or ()) if use_modal_pace else set()
        self.repo_cap_flags = [os.path.basename(os.path.dirname(p)) in cap_set for p in self.paths]
        # Calibrate modal-language header keep probability on language-sorted shards so readers reach EOF
        # and harvest tail non-modal (`go/ts/js/rust/java/php/cpp`) repositories within the training window.
        self.modal_pace_probs = []
        for p in self.paths:
            sub = os.path.basename(os.path.dirname(p))
            if sub in ls_set:
                fbytes = max(1, os.path.getsize(p))
                self.modal_pace_probs.append(min(1.0, max(0.12, 600_000_000.0 / float(fbytes))))
            else:
                self.modal_pace_probs.append(1.0)
        modal_s = str(self.profile.get("modal_lang") or "").strip().lower()
        self.modal_lang_s = modal_s
        self.modal_lang_b = modal_s.encode("utf-8") if modal_s else b""
        self.prim_tools = frozenset(self.profile.get("prim_tools") or ())
        self.sys_prefix = _extract_sys_prefix(ctok)
        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.res0_prob = float(res0_prob)
        self.unk_prob = float(unk_prob)
        self.r2_prob = float(r2_prob)
        self.hold_repos = _to_bytes_frozenset(hold_repos)
        self.train_res1_repos = _to_bytes_frozenset(train_res1_repos)
        self.train_all_repos = _to_bytes_frozenset(train_all_repos)
        self.min_tokens = int(min_tokens)
        self.a_max_per_repo = 4
        self.q = queue.Queue(maxsize=max(8, int(max_queue)))
        self._stop_evt = threading.Event()
        self._thr = None
        self.docs_produced = 0
        self.toks_produced = 0
        self.loops = 0
        self.errors = 0
        self.hold_rejected = 0
        self.r0_kept = 0
        self.r1_kept = 0
        self.r2_kept = 0
        self.r2_dropped = 0
        self.oh_norm_docs = 0
        self.a_norm_docs = 0
        self.a_repo_cap_dropped = 0
        self.nonpy_kept = 0
        self.dup_skipped = 0
        self.dedup_prompts = bool(dedup_prompts)
        self._skip_user_crcs = (
            {int(c) for c in skip_user_crcs if int(c) != 0}
            if (self.dedup_prompts and skip_user_crcs is not None)
            else set()
        )

    @property
    def active(self) -> bool:
        return len(self.paths) > 0

    def start(self):
        if not self.paths or self._thr is not None:
            return
        self._thr = threading.Thread(target=self._run, name=f"extra_{self.name}_r{self.rank}", daemon=True)
        self._thr.start()

    def request_stop(self):
        """Non-blocking stop signal (safe to call from training main thread without blocking)."""
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def stop(self):
        self.request_stop()
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None

    def _run(self):
        rng = np.random.default_rng((self.seed, self.rank, 7717 if self.name == "a" else 8821))
        n_src = len(self.paths)
        streams = []
        line_counts = [0] * n_src
        a_repo_counts = [{} for _ in range(n_src)]
        # Stagger starting rank offset per subset so all subsets balance evenly across ranks
        rank_offsets = [(self.rank + i * 3) % self.world for i in range(n_src)]

        def open_one(idx: int):
            return _open_gz_line_stream(self.paths[idx])

        try:
            for i in range(n_src):
                streams.append(list(open_one(i)))

            rr = self.rank % n_src
            while not self._stop_evt.is_set():
                proc, fh = streams[rr]
                raw = fh.readline() if fh is not None else b""
                if not raw:
                    _close_stream(proc, fh)
                    if self._stop_evt.is_set():
                        break
                    self.loops += 1
                    line_counts[rr] = 0
                    a_repo_counts[rr].clear()
                    streams[rr] = list(open_one(rr))
                    rr = (rr + 1) % n_src
                    continue

                src_idx = rr
                lc = line_counts[src_idx]
                line_counts[src_idx] = lc + 1
                keep_rank = (lc % self.world) == rank_offsets[src_idx]
                rr = (rr + 1) % n_src
                if not keep_rank:
                    continue
                use_repo_cap = self.repo_cap_flags[src_idx]

                # Zero-cost pre-json.loads byte-header filter (key-order invariant head+tail slice)
                head = (raw[:640] + b"\n" + raw[-640:]) if len(raw) > 1280 else raw
                m_res = _RE_RES_B.search(head)
                res_checked = False
                if m_res is not None:
                    res_val = _parse_res_bytes(m_res.group(1))
                    res_checked = True
                    if self.profile.get("require_res1", True):
                        if res_val == 0:
                            if self.res0_prob <= 0.0 or (self.res0_prob < 1.0 and rng.random() >= self.res0_prob):
                                continue
                        elif res_val < 0:
                            if self.unk_prob <= 0.0 or (self.unk_prob < 1.0 and rng.random() >= self.unk_prob):
                                continue

                m_lang = _RE_LANG_B.search(head)
                is_nonmodal = (
                    (m_lang is not None)
                    and bool(self.modal_lang_b)
                    and (m_lang.group(1).lower() not in (b"", self.modal_lang_b))
                )
                mp_prob = self.modal_pace_probs[src_idx]
                if (not is_nonmodal) and (m_lang is not None) and mp_prob < 1.0 and rng.random() >= mp_prob:
                    continue

                m_repo = _RE_REPO_B.search(head)
                repo_checked = False
                rk = b""
                tier_tag = 0
                if m_repo is not None:
                    rk = _canon_repo_bytes(m_repo.group(1))
                    repo_checked = True
                    if self.hold_repos and rk in self.hold_repos:
                        self.hold_rejected += 1
                        continue
                    if use_repo_cap and rk and a_repo_counts[src_idx].get(rk, 0) >= self.a_max_per_repo:
                        self.a_repo_cap_dropped += 1
                        continue
                    if self.train_res1_repos and rk in self.train_res1_repos:
                        if (not is_nonmodal) and (self.r2_prob <= 0.0 or (self.r2_prob < 1.0 and rng.random() >= self.r2_prob)):
                            self.r2_dropped += 1
                            continue
                        tier_tag = 2
                    elif self.train_all_repos and rk in self.train_all_repos:
                        tier_tag = 1
                    else:
                        tier_tag = 0

                ucrc = extract_raw_user_crc(raw) if self.dedup_prompts else 0
                if ucrc != 0 and ucrc in self._skip_user_crcs:
                    self.dup_skipped += 1
                    continue

                try:
                    obj = json.loads(raw)
                except Exception:
                    self.errors += 1
                    continue

                if not res_checked and self.profile.get("require_res1", True):
                    res_val = parse_resolved(obj.get("resolved", -1))
                    if res_val == 0:
                        if self.res0_prob <= 0.0 or (self.res0_prob < 1.0 and rng.random() >= self.res0_prob):
                            continue
                    elif res_val < 0:
                        if self.unk_prob <= 0.0 or (self.unk_prob < 1.0 and rng.random() >= self.unk_prob):
                            continue

                if m_lang is None:
                    lang_s = str(obj.get("language") or "").strip().lower()
                    is_nonmodal = bool(lang_s) and bool(self.modal_lang_s) and (lang_s != self.modal_lang_s)

                rk_s = str(obj.get("repo_key") or obj.get("repo") or "")
                if not repo_checked:
                    rk = _canon_repo_bytes(rk_s.encode("utf-8")) if rk_s else b""
                    if rk and self.hold_repos and rk in self.hold_repos:
                        self.hold_rejected += 1
                        continue
                    if use_repo_cap and rk and a_repo_counts[src_idx].get(rk, 0) >= self.a_max_per_repo:
                        self.a_repo_cap_dropped += 1
                        continue
                    if rk and self.train_res1_repos and rk in self.train_res1_repos:
                        if (not is_nonmodal) and (self.r2_prob <= 0.0 or (self.r2_prob < 1.0 and rng.random() >= self.r2_prob)):
                            self.r2_dropped += 1
                            continue
                        tier_tag = 2
                    elif rk and self.train_all_repos and rk in self.train_all_repos:
                        tier_tag = 1
                    else:
                        tier_tag = 0

                text = obj.get("text")
                if not isinstance(text, str) or len(text) < 32:
                    continue
                if self.dedup_prompts:
                    if ucrc == 0:
                        ucrc = extract_text_user_crc(text)
                    if ucrc != 0 and ucrc in self._skip_user_crcs:
                        self.dup_skipped += 1
                        continue
                text, changed_oh, changed_ws = normalize_extra_doc(text, rk_s, self.sys_prefix, self.profile)
                if self.dedup_prompts and ucrc != 0:
                    self._skip_user_crcs.add(ucrc)

                try:
                    ids_u16 = encode_extra_text(text, self.ctok)
                    if len(ids_u16) < self.min_tokens:
                        continue
                    cats_u8 = self.tagger.tag_session_slice(ids_u16.astype(np.int64), 0, len(ids_u16))
                    if self.prim_tools and "<tool_call>" in text:
                        for m_tc in _TC_NAME_RE.finditer(text):
                            t_nm = m_tc.group(1)
                            if t_nm not in self.prim_tools:
                                tc_end = text.find("</tool_call>", m_tc.end())
                                if tc_end > m_tc.start():
                                    k_tail = len(self.ctok._enc.encode_to_numpy(text[m_tc.start() :], allowed_special="all"))
                                    k_after = len(self.ctok._enc.encode_to_numpy(text[tc_end:], allowed_special="all"))
                                    lo_m = max(0, len(cats_u8) - k_tail - 4)
                                    hi_m = min(len(cats_u8), max(lo_m + 1, len(cats_u8) - k_after + 2))
                                    sl_c = cats_u8[lo_m:hi_m]
                                    m67 = (sl_c == 6) | (sl_c == 7)
                                    if m67.any():
                                        sl_c[m67] = 5
                except Exception:
                    self.errors += 1
                    continue

                item = (ids_u16, cats_u8)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        self.docs_produced += 1
                        self.toks_produced += int(len(ids_u16))
                        if use_repo_cap and rk:
                            a_repo_counts[src_idx][rk] = a_repo_counts[src_idx].get(rk, 0) + 1
                        if changed_ws:
                            self.a_norm_docs += 1
                        if changed_oh:
                            self.oh_norm_docs += 1
                        if is_nonmodal:
                            self.nonpy_kept += 1
                        if tier_tag == 0:
                            self.r0_kept += 1
                        elif tier_tag == 1:
                            self.r1_kept += 1
                        else:
                            self.r2_kept += 1
                        break
                    except queue.Full:
                        continue
        finally:
            for proc, fh in streams:
                _close_stream(proc, fh)


class _TierPacker:
    """Packs variable-length `(ids_u16, cats_u8)` sessions into exact-partition `T`-token bins."""

    def __init__(
        self,
        producer: _TierProducer,
        ctx_warmup: int,
        seed: int,
        pool_cap: int = 32,
        cat_offset: int = 0,
        argdense_gamma: float = 0.0,
        argdense_alpha: float = 0.03,
    ):
        self.producer = producer
        self.ctx_warmup = int(ctx_warmup)
        self.rng = np.random.default_rng((seed, 55001))
        self.pool_cap = max(8, int(pool_cap))
        self.cat_offset = int(cat_offset)
        self.argdense_gamma = float(argdense_gamma)
        self.argdense_alpha = max(1e-4, float(argdense_alpha))
        self._cur_T = -1
        # Pools store `(ids_u16, cats_u8, lo, hi, sf)` segments
        self._full_segs = []   # segments with L == T (from long sessions)
        self._short_segs = []  # segments with L < T (greedily packed into T-token bins)

    def _reset_for_T(self, T: int):
        if self._cur_T != T:
            self._full_segs.clear()
            self._short_segs.clear()
            self._cur_T = int(T)

    def _enqueue_session(self, ids_u16: np.ndarray, cats_u8: np.ndarray, T: int):
        L = int(len(ids_u16))
        if L <= 1:
            return
        if L <= T:
            self._short_segs.append((ids_u16, cats_u8, 0, L, 0))
            return
        warm = (T // 8) if self.ctx_warmup < 0 else min(max(0, self.ctx_warmup), T - 1)
        stride = max(1, T - warm)
        if self.argdense_gamma > 0.0:
            # Wave 9c prop_argdense selection for long extra sessions: keep top-weighted 1/3 windows
            # without replacement so bloated zero-arg regions never flood the pool or starve CPU fill.
            max_lo = L - T
            los = list(range(0, max_lo, stride))
            if not los or los[-1] != max_lo:
                los.append(max_lo)
            base_c = cats_u8 & 0x0F
            is_arg = ((base_c == 6) | (base_c == 7)).astype(np.int32)
            psum = np.empty(L + 1, dtype=np.int32)
            psum[0] = 0
            np.cumsum(is_arg, out=psum[1:])
            ws = np.empty(len(los), dtype=np.float64)
            for i, cand_lo in enumerate(los):
                sf_c = 0 if cand_lo == 0 else warm
                ac = int(psum[cand_lo + T] - psum[cand_lo + sf_c])
                af = ac / float(max(1, T - sf_c))
                ws[i] = (af + self.argdense_alpha) ** self.argdense_gamma
            w_sum = float(ws.sum())
            probs = (ws / w_sum) if w_sum > 0.0 else None
            k_keep = min(len(los), max(1, (len(los) + 2) // 3))
            chosen = self.rng.choice(len(los), size=k_keep, replace=False, p=probs)
            for ci in chosen:
                lo_c = int(los[int(ci)])
                sf_c = 0 if lo_c == 0 else warm
                self._full_segs.append((ids_u16, cats_u8, lo_c, lo_c + T, sf_c))
            return
        # Exact-partition `T - warm` tiling matching `data_utils.build_eval_aligned_bins`
        pos = 0
        cov_end = 0
        while True:
            end = min(L, pos + T)
            if end == L and end - pos < T:
                pos = max(0, L - T)
                end = L
            sf = max(0, cov_end - pos)
            if end - pos == T:
                self._full_segs.append((ids_u16, cats_u8, pos, end, sf))
            else:
                self._short_segs.append((ids_u16, cats_u8, pos, end, sf))
            cov_end = end
            if end >= L:
                break
            pos += stride

    def _refill(self, T: int):
        self._reset_for_T(T)
        # Non-blocking refill up to `pool_cap`
        while (len(self._full_segs) + len(self._short_segs)) < self.pool_cap:
            try:
                ids_u16, cats_u8 = self.producer.q.get_nowait()
            except queue.Empty:
                break
            self._enqueue_session(ids_u16, cats_u8, T)

    def try_assemble_bin(self, T: int, bos_id: int, eos_id: int):
        """Non-blocking assembly of one `T`-token bin matching `assemble_and_tag_bin_fast`, or `None`."""
        self._refill(T)
        n_full = len(self._full_segs)
        n_short = len(self._short_segs)
        if n_full == 0 and n_short == 0:
            return None

        segs = []
        # Choose full vs short proportionally to pool count (preserves natural length mix)
        if n_full > 0 and (n_short == 0 or self.rng.random() < (n_full / float(n_full + max(1, n_short // 2)))):
            idx = int(self.rng.integers(0, n_full))
            segs.append(self._full_segs.pop(idx))
        else:
            rem = T
            # Greedily pack short segments to fill `T`
            while rem > 0 and self._short_segs:
                # Pick first fitting segment from a small random probe to keep diversity high
                best_i = -1
                n_s = len(self._short_segs)
                start_i = int(self.rng.integers(0, n_s))
                for k in range(min(n_s, 12)):
                    cand = (start_i + k) % n_s
                    _, _, lo, hi, _ = self._short_segs[cand]
                    if (hi - lo) <= rem:
                        best_i = cand
                        break
                if best_i < 0:
                    break
                seg = self._short_segs.pop(best_i)
                segs.append(seg)
                rem -= (seg[3] - seg[2])
            if not segs:
                if self._full_segs:
                    segs.append(self._full_segs.pop(int(self.rng.integers(0, len(self._full_segs)))))
                else:
                    return None

        co = self.cat_offset
        canon_lut = getattr(self.producer.tagger, "canon_lut", None)
        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.full(T, co, dtype=np.uint8)
        cats_in = np.full(T, 1, dtype=np.uint8)
        abs_blk = np.full(T, -1, dtype=np.int32)
        elig_tgt = np.zeros(T, dtype=bool)
        pos = 0
        for doc_ids, doc_cats, lo, hi, sf in segs:
            L = hi - lo
            seg_ids = doc_ids[lo:hi]
            seg_cats = doc_cats[lo:hi]
            if sf > 0 and canon_lut is not None:
                seg_cats = DU.retag_window_copy_consistent(seg_ids, seg_cats, canon_lut, sf)
            ids[pos : pos + L] = seg_ids
            cats_in[pos : pos + L] = seg_cats
            if sf < L:
                elig_tgt[pos + sf : pos + L] = True
                cats[pos + sf : pos + L] = seg_cats[sf:L] + co if co else seg_cats[sf:L]
            pos += L
        DU._pad_tail_2048(ids, pos, T, eos_id)
        return ids, cats, elig_tgt, cats_in, abs_blk


class ExtraCurriculumManager:
    """Two-tier `/data/train/extra/` curriculum controller (`Tier 0B: a` + `Tier 1A: b1,b3,b4`).

    Curriculum schedule by clock fraction `t_frac in [0, 1]`:
    - Plateau `[0, mid_start)`: `(p_a, p_b)` (default `(0.35, 0.40)` -> `25% train / 35% a / 40% b`)
    - Midtrain `[mid_start, cool_start)`: linear ramp to `(mid_end_a, 0.0)`
    - Cooldown `[cool_start, 1.0]`: `(cool_p_a, 0.0)` (default `(0.0, 0.0)` -> `100% /data/train` exact target!)
    """

    def __init__(
        self,
        extra_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        ctx_warmup: int = -1,
        a_subsets: str = "auto",
        b_subsets: str = "auto",
        p_a_plateau: float = 0.30,
        p_b_plateau: float = 0.22,
        mid_start: float = 0.62,
        cool_start: float = 0.80,
        cool_p_a: float = 0.0,
        b_res0_prob: float = 0.0,
        b_unk_prob: float = 0.5,
        a_r2_prob: float = 0.25,
        b_r2_prob: float = 0.05,
        hold_repos=None,
        train_res1_repos=None,
        train_all_repos=None,
        extra_role_gate: bool = True,
        disc_info: dict = None,
        use_modal_pace: bool = True,
        skip_user_crcs=None,
        dedup_prompts: bool = True,
        argdense_gamma: float = 0.0,
        argdense_alpha: float = 0.03,
    ):
        self.extra_dir = extra_dir
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.p_a_plateau = float(p_a_plateau)
        self.p_b_plateau = float(p_b_plateau)
        self.mid_start = float(mid_start)
        self.cool_start = float(cool_start)
        self.cool_p_a = float(cool_p_a)
        self.extra_role_gate = bool(extra_role_gate)
        self.t_frac = 0.0
        d_info = disc_info if isinstance(disc_info, dict) else {}
        prof = d_info.get("profile") or _default_profile()
        cap_subs = d_info.get("repo_cap_subsets") or []
        ls_subs = d_info.get("lang_sorted") or []

        a_csv = ",".join(d_info.get("a_subsets") or []) if str(a_subsets).strip().lower() == "auto" else str(a_subsets)
        b_csv = ",".join(d_info.get("b_subsets") or []) if str(b_subsets).strip().lower() == "auto" else str(b_subsets)
        self.a_subsets_resolved = a_csv
        self.b_subsets_resolved = b_csv

        def resolve_paths(csv_str: str):
            out = []
            if not extra_dir or not os.path.isdir(extra_dir):
                return out
            for s in csv_str.split(","):
                s = s.strip()
                if not s:
                    continue
                p = os.path.join(extra_dir, s, "sessions.jsonl.gz")
                if os.path.isfile(p):
                    out.append(p)
            return out

        a_paths = resolve_paths(a_csv)
        b_paths = resolve_paths(b_csv)
        hold_b = _to_bytes_frozenset(hold_repos)
        res1_b = _to_bytes_frozenset(train_res1_repos)
        all_b = _to_bytes_frozenset(train_all_repos)
        cat_off = 10 if self.extra_role_gate else 0

        q_cap = 64 if use_modal_pace else 12
        self.prod_a = _TierProducer(
            "a", a_paths, ctok, tagger, rank, world, seed + 101,
            res0_prob=0.0, unk_prob=0.0, r2_prob=a_r2_prob,
            hold_repos=hold_b, train_res1_repos=res1_b, train_all_repos=all_b,
            max_queue=q_cap, profile=prof, repo_cap_subsets=cap_subs,
            lang_sorted_subsets=ls_subs, use_modal_pace=use_modal_pace,
            skip_user_crcs=skip_user_crcs, dedup_prompts=dedup_prompts,
        )
        self.prod_b = _TierProducer(
            "b", b_paths, ctok, tagger, rank, world, seed + 202,
            res0_prob=b_res0_prob, unk_prob=b_unk_prob, r2_prob=b_r2_prob,
            hold_repos=hold_b, train_res1_repos=res1_b, train_all_repos=all_b,
            max_queue=q_cap, profile=prof, repo_cap_subsets=cap_subs,
            lang_sorted_subsets=ls_subs, use_modal_pace=use_modal_pace,
            skip_user_crcs=skip_user_crcs, dedup_prompts=dedup_prompts,
        )
        self.pack_a = _TierPacker(
            self.prod_a, ctx_warmup=ctx_warmup, seed=seed + 303, pool_cap=16, cat_offset=cat_off,
            argdense_gamma=argdense_gamma, argdense_alpha=argdense_alpha,
        )
        self.pack_b = _TierPacker(
            self.prod_b, ctx_warmup=ctx_warmup, seed=seed + 404, pool_cap=16, cat_offset=cat_off,
            argdense_gamma=argdense_gamma, argdense_alpha=argdense_alpha,
        )
        self._mix_rng = np.random.default_rng((seed, rank, 61613))
        self._b_stopped = False
        self._a_stopped = False

        # Bin & token accounting (rank-local)
        self.bins_train = 0
        self.bins_a = 0
        self.bins_b = 0
        self.toks_train = 0
        self.toks_a = 0
        self.toks_b = 0

    @property
    def enabled(self) -> bool:
        return self.prod_a.active or self.prod_b.active

    def start(self):
        if self.prod_a.active and (self.p_a_plateau > 0.0 or self.cool_p_a > 0.0):
            self.prod_a.start()
        if self.prod_b.active and self.p_b_plateau > 0.0:
            self.prod_b.start()

    def set_t_frac(self, tf: float):
        self.t_frac = float(tf)
        # Non-blocking background stop once Tier B (or Tier A) is annealed to 0 (joined at train end)
        if (not self._b_stopped) and self.t_frac >= self.cool_start:
            self._b_stopped = True
            self.prod_b.request_stop()
        if (not self._a_stopped) and self.cool_p_a <= 0.0 and self.t_frac >= self.cool_start:
            self._a_stopped = True
            self.prod_a.request_stop()

    def mix_probs(self, tf: float = None):
        t = self.t_frac if tf is None else float(tf)
        if t < self.mid_start:
            pa, pb = self.p_a_plateau, self.p_b_plateau
        elif t < self.cool_start:
            alpha = (t - self.mid_start) / max(1e-6, self.cool_start - self.mid_start)
            pa = self.p_a_plateau * (1.0 - alpha) + max(self.cool_p_a, 0.20 * self.p_a_plateau) * alpha
            pb = self.p_b_plateau * (1.0 - alpha)
        else:
            pa, pb = self.cool_p_a, 0.0
        if not self.prod_a.active or self._a_stopped:
            pa = 0.0
        if not self.prod_b.active or self._b_stopped:
            pb = 0.0
        return pa, pb

    def try_sample_bin(self, T: int, bos_id: int, eos_id: int):
        """Return `(tier_tag, (ids, cats, elig, cats_in, abs_blk))` or `('train', None)` to use `/data/train`."""
        pa, pb = self.mix_probs()
        if pa <= 0.0 and pb <= 0.0:
            self.bins_train += 1
            self.toks_train += T
            return "train", None

        u = float(self._mix_rng.random())
        if u < pa:
            out = self.pack_a.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_a += 1
                self.toks_a += T
                return "a", out
        elif u < pa + pb:
            out = self.pack_b.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_b += 1
                self.toks_b += T
                return "b", out

        self.bins_train += 1
        self.toks_train += T
        return "train", None

    def stop(self):
        self._b_stopped = True
        self._a_stopped = True
        self.prod_a.stop()
        self.prod_b.stop()

    def stats(self) -> dict:
        tot_b = max(1, self.bins_train + self.bins_a + self.bins_b)
        return {
            "bins_train": int(self.bins_train),
            "bins_a": int(self.bins_a),
            "bins_b": int(self.bins_b),
            "share_train": round(self.bins_train / float(tot_b), 4),
            "share_a": round(self.bins_a / float(tot_b), 4),
            "share_b": round(self.bins_b / float(tot_b), 4),
            "toks_train_rank": int(self.toks_train),
            "toks_a_rank": int(self.toks_a),
            "toks_b_rank": int(self.toks_b),
            "prod_a_docs": int(self.prod_a.docs_produced),
            "prod_b_docs": int(self.prod_b.docs_produced),
            "prod_a_err": int(self.prod_a.errors),
            "prod_b_err": int(self.prod_b.errors),
            "hold_rej": int(self.prod_a.hold_rejected + self.prod_b.hold_rejected),
            "dup_skip": int(self.prod_a.dup_skipped + self.prod_b.dup_skipped),
            "oh_norm_docs": int(self.prod_a.oh_norm_docs + self.prod_b.oh_norm_docs),
            "a_norm_docs": int(self.prod_a.a_norm_docs + self.prod_b.a_norm_docs),
            "a_repo_cap_drop": int(self.prod_a.a_repo_cap_dropped + self.prod_b.a_repo_cap_dropped),
            "nonpy_kept": int(self.prod_a.nonpy_kept + self.prod_b.nonpy_kept),
            "a_r0_r1_r2_drop": (
                int(self.prod_a.r0_kept),
                int(self.prod_a.r1_kept),
                int(self.prod_a.r2_kept),
                int(self.prod_a.r2_dropped),
            ),
            "b_r0_r1_r2_drop": (
                int(self.prod_b.r0_kept),
                int(self.prod_b.r1_kept),
                int(self.prod_b.r2_kept),
                int(self.prod_b.r2_dropped),
            ),
            "q_a": int(self.prod_a.q.qsize()),
            "q_b": int(self.prod_b.q.qsize()),
        }
