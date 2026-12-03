"""Dataset-agnostic, zero-stall, pyarrow-accelerated `/data/train/extra/` curriculum streamer.

Design invariants:
- 100% dataset-agnostic: auto-discovers `<data_dir>/train/extra/*/sessions.jsonl.gz` at runtime and
  profiles `<data_dir>/train/sessions.jsonl.gz` (`<think>` rate, dominant system prompt, shell/edit/finish
  tool schemas, `/workspace/org__repo__1.0` path convention, `<tool_response>` format, and non-empty
  `finish` argument convention). Zero hardcoded subset names, repo lists, or prompts.
- Deterministic schema alignment across compatible subsets:
  * Tier-0 (`native` mirror twins: exact system prompt & tool schema, e.g. `b4, b1, b3`)
  * Tier-1 (`aligned` native & OpenHands/Bash twins: runtime system-prompt alignment for lossless 1-token
    `system_bodies` compression, `/workspace/<short_repo>` or `/testbed` -> `/workspace/<org>__<repo>__1.0`,
    tool-name alignment, JSON/OBSERVATION `<tool_response>` unwrapping, and empty `{}` `<tool_args>` masking).
- Graceful no-op when `extra/` is absent (hidden final eval transfer safe).
- In-process C++ zlib streaming via `pyarrow.input_stream` (~160 MB/s, zero subprocesses, zero
  `fork()`-after-CUDA hazards) with `gzip.open` fallback.
- Per-rank independent streaming (`line_idx % world == rank_offset`): zero cross-rank collectives,
  zero NCCL deadlock risk, zero GPU startup stall (discovery & queue prefill overlap `torch.compile`).
- Canonicalized leak-free internal holdout exclusion (`canon_repo_key` unifying `org/repo`,
  `path:org__repo__1.0`, and `org_repo` formats).
- Bit-exact `CopyTikTok` framing (`BOS + text + EOS`, lossless `system_bodies`) + `ToolArgsTokenTagger`
  + Exact-Partition `T - warm` tiling + `cat==7 -> 9` warmup dampening + 20-cat `ExtraRoleGate`.
"""

import gzip
import hashlib
import json
import math
import os
import queue
import re
import threading
import zlib

import numpy as np

try:
    import pyarrow as _PA
except Exception:
    _PA = None


_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_USER_HDR = "<|start_header_id|>user<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_EOT_STR = "<|eot_id|>"
_SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_EMPTY_TC_TAIL_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]{1,48}"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)


def extract_user_prompt_crc32(text: str) -> int:
    """Fast O(1) CRC32 of the first normalized user prompt body (0 if absent/short)."""
    if not text:
        return 0
    u = text.find(_USER_HDR)
    if u < 0:
        return 0
    bs = u + len(_USER_HDR)
    be = text.find(_EOT_STR, bs, bs + 32768)
    if be <= bs:
        be = min(len(text), bs + 4096)
    body = " ".join(text[bs:be].split())
    if len(body) < 32:
        return 0
    return int(zlib.crc32(body[:1024].encode("utf-8", errors="ignore")) & 0xFFFFFFFF)


def _strip_tail_empty_tool_call(text: str):
    """Strip ONLY a trailing dead empty-`{}` `<tool_call>` within the final 512 chars with no later `<tool_call>`."""
    tail_lo = max(0, len(text) - 512)
    tail = text[tail_lo:]
    m_last = None
    for m in _EMPTY_TC_TAIL_RE.finditer(tail):
        m_last = m
    if m_last is None:
        return text, False
    abs_start = tail_lo + m_last.start()
    abs_end = tail_lo + m_last.end()
    if "<tool_call>" in text[abs_end:]:
        return text, False
    return text[:abs_start] + text[abs_end:], True

_REPO_VER_RE = re.compile(r"__[\d.]+$")
_WS_VER_RE = re.compile(r"/workspace/[A-Za-z0-9_.\-]+__[A-Za-z0-9_.\-]+__[\d.]+")
_WS_ROOT_RE = re.compile(r"/workspace/([A-Za-z0-9_.\-]+?)(?=[/\s\"'.)\\]|$)")
_TC_HEAD_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]{1,48})"\s*,\s*"arguments"\s*:\s*\{([^\n]{0,180})'
)
_TOOL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]{1,48})"')
_TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_TR_HEAD_RE = re.compile(r"<tool_response>([^\n]{0,96})\n?([^\n]{0,96})")


def canon_repo_key(raw) -> str:
    """Canonicalize `org/repo`, `path:org__repo__1.0`, and `org_repo` -> `org_repo`."""
    if not raw:
        return ""
    s = str(raw).strip().lower()
    if s.startswith("path:"):
        s = s[5:]
    s = _REPO_VER_RE.sub("", s)
    return s.replace("/", "_").replace("__", "_").strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


def parse_resolved(raw_val) -> int:
    if raw_val is None:
        return -1
    if isinstance(raw_val, bool):
        return 1 if raw_val else 0
    try:
        return int(raw_val)
    except (TypeError, ValueError):
        return -1


def encode_extra_text(text: str, ctok) -> np.ndarray:
    """Bit-exact `CopyTikTok` encoding matching `_fused_worker_pass1`."""
    has_bos = text.startswith(_BOS_STR)
    has_eos = text.endswith(_EOS_STR)
    if hasattr(ctok, "encode_np"):
        ids_body = ctok.encode_np(text)
    else:
        ids_body = np.asarray(ctok.encode(text), dtype=np.uint16)
    n_body = int(len(ids_body))
    hb = 0 if has_bos else 1
    he = 0 if has_eos else 1
    n_tot = n_body + hb + he
    arr = np.empty(n_tot, dtype=np.uint16)
    p = 0
    if hb:
        arr[0] = int(ctok.bos_id)
        p = 1
    if n_body:
        arr[p:p + n_body] = ids_body
        p += n_body
    if he:
        arr[p] = int(ctok.eos_id)
    return arr


class _GzLineReader:
    """Fast in-process gzip line reader (`pyarrow.input_stream` ~160 MB/s with `gzip.open` fallback)."""

    def __init__(self, path: str, chunk_bytes: int = 4 << 20):
        self.path = path
        self.chunk_bytes = int(chunk_bytes)
        self._buf = b""
        self._eof = False
        self._pa_stream = None
        self._gz_fh = None
        if _PA is not None:
            try:
                self._pa_stream = _PA.input_stream(path, compression="gzip", buffer_size=8 << 20)
            except Exception:
                self._pa_stream = None
        if self._pa_stream is None:
            self._gz_fh = gzip.open(path, "rb")

    def readline(self) -> bytes:
        if self._pa_stream is None:
            return self._gz_fh.readline() if self._gz_fh is not None else b""
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line = self._buf[:nl + 1]
                self._buf = self._buf[nl + 1:]
                return line
            if self._eof:
                if self._buf:
                    line = self._buf
                    self._buf = b""
                    return line
                return b""
            chunk = self._pa_stream.read(self.chunk_bytes)
            if not chunk:
                self._eof = True
            else:
                self._buf += chunk

    def close(self):
        if self._pa_stream is not None:
            try:
                self._pa_stream.close()
            except Exception:
                pass
            self._pa_stream = None
        if self._gz_fh is not None:
            try:
                self._gz_fh.close()
            except Exception:
                pass
            self._gz_fh = None


def _unwrap_json_tool_response(match: re.Match) -> str:
    body = match.group(1)
    s = body.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                out = obj.get("output")
                if isinstance(out, str):
                    return f"<tool_response>{out}</tool_response>"
                oh = obj.get("output_head")
                ot = obj.get("output_tail")
                if isinstance(oh, str) or isinstance(ot, str):
                    parts = [x for x in (oh, ot) if isinstance(x, str) and x]
                    return f"<tool_response>{'\\n...\\n'.join(parts)}</tool_response>"
        except Exception:
            pass
    return match.group(0)


def _strip_obs_tool_response(match: re.Match) -> str:
    body = match.group(1)
    if body.startswith("OBSERVATION:\n"):
        return f"<tool_response>{body[13:]}</tool_response>"
    if body.startswith("\nOBSERVATION:\n"):
        return f"<tool_response>{body[14:]}</tool_response>"
    return match.group(0)


def _strip_terminal_submit_turn(text: str) -> str:
    first_asst = text.find(_ASST_HDR)
    if first_asst < 0:
        return text
    idx = text.rfind(_SUBMIT_SENTINEL)
    if idx < first_asst:
        return text
    asst_start = text.rfind(_ASST_HDR, first_asst, idx)
    if asst_start < first_asst:
        return text
    return text[:asst_start]


def _workspace_slug_from_meta(repo: str, repo_key: str, text_head: str = "") -> tuple:
    """Infer `(short_repo, 'org__repo__1.0')` dynamically from metadata + workspace root tokens."""
    if repo and "/" in repo:
        org, short_r = repo.strip().split("/", 1)
        if org and short_r:
            return short_r, f"{org}__{short_r}__1.0"
    rk = str(repo_key or "").strip()
    if not rk:
        return "", ""
    if "__" in rk:
        base = _REPO_VER_RE.sub("", rk)
        parts = base.split("__", 1)
        if len(parts) == 2 and parts[0] and parts[1]:
            return parts[1], f"{parts[0]}__{parts[1]}__1.0"
    if text_head:
        for m in _WS_ROOT_RE.finditer(text_head):
            w = m.group(1)
            if rk.endswith("_" + w) and len(rk) > len(w) + 1:
                org = rk[:-(len(w) + 1)]
                return w, f"{org}__{w}__1.0"
    if "_" in rk:
        org, short_r = rk.split("_", 1)
        if org and short_r:
            return short_r, f"{org}__{short_r}__1.0"
    return rk, f"{rk}__1.0"


def normalize_extra_session(text: str, repo: str, repo_key: str, norm_cfg: dict, target_prof: dict) -> str:
    """Deterministic dataset-agnostic schema alignment so `system_bodies` & tool schemas match `/data/train`."""
    if not text or not norm_cfg:
        return text

    target_sys = target_prof.get("sys_body", "")
    uses_ws_ver = bool(target_prof.get("uses_ws_ver", False))
    sys_swapped = False

    # 1. Align system prompt body -> hits 1-token lossless `system_bodies` macro!
    if target_sys and norm_cfg.get("swap_sys", False):
        s = text.find(_SYS_HDR)
        if 0 <= s < 256:
            bs = s + len(_SYS_HDR)
            be = text.find(_EOT_STR, bs, bs + 49152)
            if be > bs and text[bs:be] != target_sys:
                text = text[:bs] + target_sys + text[be:]
                sys_swapped = True

    # 2. Align tool names (`"bash"` -> `"execute_bash"`, `"submit"` -> `"finish"`)
    src_cmd = norm_cfg.get("src_cmd", "")
    tgt_cmd = target_prof.get("cmd_tool", "")
    if src_cmd and tgt_cmd and src_cmd != tgt_cmd:
        text = text.replace(f'{{"name": "{src_cmd}", ', f'{{"name": "{tgt_cmd}", ')
        text = text.replace(f'{{"name":"{src_cmd}",', f'{{"name":"{tgt_cmd}",')
    src_fin = norm_cfg.get("src_fin", "")
    tgt_fin = target_prof.get("fin_tool", "")
    if src_fin and tgt_fin and src_fin != tgt_fin and src_fin != src_cmd:
        text = text.replace(f'{{"name": "{src_fin}", ', f'{{"name": "{tgt_fin}", ')
        text = text.replace(f'{{"name":"{src_fin}",', f'{{"name":"{tgt_fin}",')

    # 3. Align `/testbed` or `/workspace/<short_repo>` -> `/workspace/<org>__<repo>__1.0`
    if uses_ws_ver:
        if norm_cfg.get("has_testbed", False) and "/testbed" in text:
            _, slug = _workspace_slug_from_meta(repo, repo_key, "")
            if slug:
                text = text.replace("/testbed", f"/workspace/{slug}")
        elif (sys_swapped or norm_cfg.get("rewrite_ws_short", False)) and "/workspace/" in text:
            short_r, slug = _workspace_slug_from_meta(repo, repo_key, text[:32768])
            if short_r and slug and short_r != slug:
                old_ws = f"/workspace/{short_r}"
                new_ws = f"/workspace/{slug}"
                if old_ws in text and new_ws not in text:
                    for suf in ("/", '"', "'", " ", "\n", "\\", ")", ".", ":", ";", ","):
                        text = text.replace(old_ws + suf, new_ws + suf)

    # 4. Unwrap JSON `{"returncode", "output"}` or `OBSERVATION:\n` in `<tool_response>`
    if norm_cfg.get("unwrap_json_resp", False) and not target_prof.get("resp_is_json", False):
        text = _TOOL_RESP_RE.sub(_unwrap_json_tool_response, text)
    elif norm_cfg.get("strip_obs_resp", False) and not target_prof.get("resp_has_obs", False):
        text = _TOOL_RESP_RE.sub(_strip_obs_tool_response, text)

    # 5. Strip synthetic terminal `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` turn
    if _SUBMIT_SENTINEL in text:
        text = _strip_terminal_submit_turn(text)

    return text


def mask_empty_tool_args_inplace(ids_u16: np.ndarray, cats_u8: np.ndarray, ctok):
    """Demote empty `{}` `<tool_args>` spans (`cat in {6, 7}`, `<= 4` tokens) to `cat=5` (`tc_shell`)."""
    arg_mask = (cats_u8 == 6) | (cats_u8 == 7)
    if not np.any(arg_mask):
        return
    padded = np.empty(len(arg_mask) + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = arg_mask
    padded[-1] = False
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    pb = getattr(ctok, "pb", None)
    for s_i, e_i in zip(starts, ends):
        if 0 < (e_i - s_i) <= 4:
            if pb is not None:
                raw_b = b"".join(pb[int(t)] for t in ids_u16[s_i:e_i] if int(t) < len(pb))
                dec = raw_b.decode("utf-8", errors="ignore").strip()
            else:
                dec = ctok.decode(ids_u16[s_i:e_i].tolist()).strip()
            if dec in ("{}", "{ }", ""):
                cats_u8[s_i:e_i] = 5


def _profile_jsonl_gz(gz_path: str, n_max: int = 40) -> dict:
    rdr = _GzLineReader(gz_path, chunk_bytes=1 << 20)
    n = 0
    n_think = 0
    n_res1 = 0
    n_ws_ver = 0
    n_testbed = 0
    n_resp = 0
    n_resp_json = 0
    n_resp_obs = 0
    n_fin_nonempty = 0
    n_fin_empty = 0
    sys_bodies = {}
    tool_counts = {}
    cmd_tools = {}
    edit_tools = {}
    fin_tools = {}
    try:
        while n < n_max:
            raw = rdr.readline()
            if not raw:
                break
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            txt = obj.get("text", "")
            if not isinstance(txt, str) or len(txt) < 32:
                continue
            n += 1
            if "<think>" in txt:
                n_think += 1
            if parse_resolved(obj.get("resolved", -1)) == 1:
                n_res1 += 1
            head_32k = txt[:32768]
            if _WS_VER_RE.search(head_32k):
                n_ws_ver += 1
            if "/testbed" in head_32k:
                n_testbed += 1
            s = txt.find(_SYS_HDR)
            if 0 <= s < 256:
                bs = s + len(_SYS_HDR)
                be = txt.find(_EOT_STR, bs, bs + 49152)
                if be > bs:
                    sb = txt[bs:be]
                    sys_bodies[sb] = sys_bodies.get(sb, 0) + 1
            for tn in _TOOL_NAME_RE.findall(head_32k):
                tool_counts[tn] = tool_counts.get(tn, 0) + 1
            scan_tc = head_32k if len(txt) <= 49152 else (head_32k + "\n" + txt[-16384:])
            for m in _TC_HEAD_RE.finditer(scan_tc):
                tn, ah = m.group(1), m.group(2)
                if '"command"' in ah and '"path"' not in ah:
                    cmd_tools[tn] = cmd_tools.get(tn, 0) + 1
                elif '"path"' in ah:
                    edit_tools[tn] = edit_tools.get(tn, 0) + 1
                elif ah.lstrip().startswith("}") or '"message"' in ah:
                    fin_tools[tn] = fin_tools.get(tn, 0) + 1
                    if ah.lstrip().startswith("}"):
                        n_fin_empty += 1
                    else:
                        n_fin_nonempty += 1
            for m in _TR_HEAD_RE.finditer(head_32k):
                n_resp += 1
                h1 = (m.group(1) + "\n" + m.group(2)).lstrip()
                if h1.startswith("{"):
                    n_resp_json += 1
                elif h1.startswith("OBSERVATION:"):
                    n_resp_obs += 1
    finally:
        rdr.close()
    top_sys_body = max(sys_bodies.items(), key=lambda kv: kv[1])[0] if sys_bodies else ""
    top_sys_hash = hashlib.sha256(top_sys_body.strip().encode("utf-8")).hexdigest()[:8] if top_sys_body else ""
    top_cmd = max(cmd_tools.items(), key=lambda kv: kv[1])[0] if cmd_tools else ""
    top_edit = max(edit_tools.items(), key=lambda kv: kv[1])[0] if edit_tools else ""
    top_fin = max(fin_tools.items(), key=lambda kv: kv[1])[0] if fin_tools else ""
    return {
        "n": n,
        "think_rate": n_think / max(1, n),
        "res1_rate": n_res1 / max(1, n),
        "ws_ver_rate": n_ws_ver / max(1, n),
        "testbed_rate": n_testbed / max(1, n),
        "resp_json_rate": n_resp_json / max(1, n_resp),
        "resp_obs_rate": n_resp_obs / max(1, n_resp),
        "fin_has_args": (n_fin_nonempty >= n_fin_empty) and (n_fin_nonempty > 0),
        "top_sys": top_sys_hash,
        "sys_body": top_sys_body,
        "tools": tool_counts,
        "cmd_tool": top_cmd,
        "edit_tool": top_edit,
        "fin_tool": top_fin,
    }


def _js_divergence(c1: dict, c2: dict) -> float:
    t1 = sum(c1.values())
    t2 = sum(c2.values())
    if t1 == 0 or t2 == 0:
        return 1.0
    js = 0.0
    for k in set(c1.keys()) | set(c2.keys()):
        p = c1.get(k, 0) / float(t1)
        q = c2.get(k, 0) / float(t2)
        m = 0.5 * (p + q)
        if p > 0.0:
            js += 0.5 * p * math.log(p / m)
        if q > 0.0:
            js += 0.5 * q * math.log(q / m)
    return float(js)


def discover_extra_candidates(split_dir: str) -> list:
    extra_dir = os.path.join(split_dir, "extra")
    if not os.path.isdir(extra_dir):
        return []
    out = []
    for sub in sorted(os.listdir(extra_dir)):
        p = os.path.join(extra_dir, sub, "sessions.jsonl.gz")
        if os.path.isfile(p):
            out.append((sub, p))
    return out


def auto_curate_extra_tiers(split_dir: str, candidates: list, include_norm_twins: bool = True):
    """Automatically rank, normalize, and tier discovered `extra/*` subsets against `<split_dir>/sessions.jsonl.gz`."""
    train_gz = os.path.join(split_dir, "sessions.jsonl.gz")
    empty_prof = {
        "sys_body": "", "uses_ws_ver": False, "resp_is_json": False, "resp_has_obs": False,
        "cmd_tool": "", "edit_tool": "", "fin_tool": "", "mask_empty_args": False,
    }
    if not candidates or not os.path.isfile(train_gz):
        return [], [], {"n_cand": len(candidates), "t0": [], "t1": [], "dropped": len(candidates)}, empty_prof

    tr = _profile_jsonl_gz(train_gz, n_max=56)
    if tr["n"] < 4:
        return [], [], {"n_cand": len(candidates), "t0": [], "t1": [], "dropped": len(candidates)}, empty_prof

    target_prof = {
        "sys_body": tr["sys_body"],
        "uses_ws_ver": tr["ws_ver_rate"] >= 0.40,
        "resp_is_json": tr["resp_json_rate"] >= 0.50,
        "resp_has_obs": tr["resp_obs_rate"] >= 0.30,
        "cmd_tool": tr["cmd_tool"],
        "edit_tool": tr["edit_tool"],
        "fin_tool": tr["fin_tool"],
        "mask_empty_args": bool(tr["fin_has_args"]),
    }

    t0_items = []  # (js_t, weight, name, path, norm_cfg)
    t1_items = []
    dropped = []
    for sub, p in candidates:
        try:
            pr = _profile_jsonl_gz(p, n_max=36)
        except Exception:
            dropped.append(sub)
            continue
        if pr["n"] < 4 or pr["res1_rate"] <= 0.02:
            dropped.append(sub)
            continue
        if abs(pr["think_rate"] - tr["think_rate"]) > 0.30:
            dropped.append(sub)
            continue

        # Compute tool-distribution JS after mapping inferred command/finish tool names
        mapped_tools = {}
        for k_t, v_c in pr["tools"].items():
            mk = k_t
            if pr["cmd_tool"] and tr["cmd_tool"] and k_t == pr["cmd_tool"]:
                mk = tr["cmd_tool"]
            elif pr["fin_tool"] and tr["fin_tool"] and k_t == pr["fin_tool"]:
                mk = tr["fin_tool"]
            mapped_tools[mk] = mapped_tools.get(mk, 0) + v_c

        raw_js = _js_divergence(tr["tools"], pr["tools"])
        mapped_js = _js_divergence(tr["tools"], mapped_tools)
        sys_m = bool(pr["top_sys"]) and (pr["top_sys"] == tr["top_sys"])

        if sys_m and raw_js <= 0.35 and pr["resp_json_rate"] < 0.30 and pr["resp_obs_rate"] < 0.30:
            w = 2 if raw_js <= 0.12 else 1
            norm_cfg = {
                "swap_sys": False,
                "rewrite_ws_short": (pr["ws_ver_rate"] < 0.25),
                "has_testbed": (pr["testbed_rate"] >= 0.20),
                "src_cmd": "",
                "src_fin": "",
                "unwrap_json_resp": False,
                "strip_obs_resp": False,
            }
            t0_items.append((raw_js, w, sub, p, norm_cfg))
        elif raw_js <= 0.38 and pr["resp_json_rate"] < 0.30 and pr["resp_obs_rate"] < 0.30:
            # Native tool schema with non-identical system prompt / workspace slug (e.g. `extra/a`)
            norm_cfg = {
                "swap_sys": True,
                "rewrite_ws_short": (pr["ws_ver_rate"] < 0.25),
                "has_testbed": (pr["testbed_rate"] >= 0.20),
                "src_cmd": "",
                "src_fin": "",
                "unwrap_json_resp": False,
                "strip_obs_resp": False,
            }
            t1_items.append((raw_js, 2, sub, p, norm_cfg))
        elif include_norm_twins and mapped_js <= 0.36:
            # Gold-7 schema-aligned OpenHands twins (`same_edit`, e.g. `c8, c11, c12`; excludes single-tool bash JSON wrappers)
            same_edit = bool(tr["edit_tool"]) and (pr["edit_tool"] == tr["edit_tool"])
            if same_edit:
                norm_cfg = {
                    "swap_sys": True,
                    "rewrite_ws_short": False,
                    "has_testbed": (pr["testbed_rate"] >= 0.20),
                    "src_cmd": pr["cmd_tool"],
                    "src_fin": pr["fin_tool"],
                    "unwrap_json_resp": (pr["resp_json_rate"] >= 0.50),
                    "strip_obs_resp": (pr["resp_obs_rate"] >= 0.30),
                }
                w = 1
                t1_items.append((mapped_js, w, sub, p, norm_cfg))
            else:
                dropped.append(sub)
        else:
            dropped.append(sub)

    t0_items.sort(key=lambda x: x[0])
    t1_items.sort(key=lambda x: (-x[1], x[0]))
    info = {
        "n_cand": len(candidates),
        "train_think": round(tr["think_rate"], 3),
        "train_sys": tr["top_sys"],
        "mask_empty_args": bool(target_prof["mask_empty_args"]),
        "t0": [f"{sub}(w={w},js={js:.3f})" for js, w, sub, _, _ in t0_items],
        "t1": [f"{sub}(w={w},js={js:.3f})" for js, w, sub, _, _ in t1_items],
        "dropped": len(dropped),
    }
    t0_specs = [(p, w, sub, ncfg) for _, w, sub, p, ncfg in t0_items]
    t1_specs = [(p, w, sub, ncfg) for _, w, sub, p, ncfg in t1_items]
    return t0_specs, t1_specs, info, target_prof


class _TierProducer:
    """Background daemon streaming weighted `sessions.jsonl.gz` sources round-robin for one rank."""

    def __init__(
        self,
        name: str,
        specs: list,
        target_prof: dict,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        exclude_repos: set,
        train_res1_repos: set = None,
        train_user_crcs: set = None,
        task_dedup_cap: int = 2,
        member_idx: int = 0,
        n_members: int = 1,
        r2_keep_prob: float = 1.0,
        res0_prob: float = 0.0,
        unk_prob: float = 0.25,
        max_queue: int = 160,
        min_tokens: int = 64,
    ):
        self.name = name
        self.specs = list(specs)  # list of (path, weight, sub_name, norm_cfg)
        self.target_prof = dict(target_prof or {})
        self.mask_empty_args = bool(self.target_prof.get("mask_empty_args", False))
        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.exclude_repos = {canon_repo_key(r) for r in (exclude_repos or ()) if canon_repo_key(r)}
        self.train_res1_repos = {canon_repo_key(r) for r in (train_res1_repos or ()) if canon_repo_key(r)}
        self.train_user_crcs = set(train_user_crcs) if train_user_crcs else set()
        self.task_dedup_cap = max(0, int(task_dedup_cap))
        self.member_idx = max(0, int(member_idx))
        self.n_members = max(1, int(n_members))
        self.r2_keep_prob = float(r2_keep_prob)
        self.res0_prob = float(res0_prob)
        self.unk_prob = float(unk_prob)
        self.min_tokens = int(min_tokens)
        self.q = queue.Queue(maxsize=max(8, int(max_queue)))
        self._stop_evt = threading.Event()
        self._thr = None
        self.docs_produced = 0
        self.r01_produced = 0
        self.r2_produced = 0
        self.val_dropped = 0
        self.prompt_dedup_dropped = 0
        self.tail_empty_stripped = 0
        self.toks_produced = 0
        self.loops = 0
        self.errors = 0

    @property
    def active(self) -> bool:
        return len(self.specs) > 0

    def start(self):
        if not self.specs or self._thr is not None:
            return
        self._thr = threading.Thread(target=self._run, name=f"extra_{self.name}_r{self.rank}", daemon=True)
        self._thr.start()

    def request_stop(self):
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
        rng = np.random.default_rng((self.seed, self.rank, 7717 if self.name == "t0" else 8821))
        n_src = len(self.specs)
        sched = []
        for idx, spec in enumerate(self.specs):
            w = spec[1]
            sched.extend([idx] * max(1, int(w)))
        sched_len = len(sched)

        readers = [None] * n_src
        line_counts = [0] * n_src
        src_loops = [0] * n_src
        rank_offsets = [(self.rank + i * 3) % self.world for i in range(n_src)]
        skip_res0_fast = (self.res0_prob <= 0.0)
        re_rk_fast = re.compile(rb'"repo_key"\s*:\s*"([^"\\]+)"')
        re_r_fast = re.compile(rb'"repo"\s*:\s*"([^"\\]+)"')
        seen_crc_counts = {}

        try:
            for i in range(n_src):
                readers[i] = _GzLineReader(self.specs[i][0])

            sp = self.rank % sched_len
            while not self._stop_evt.is_set():
                src_i = sched[sp]
                sp = (sp + 1) % sched_len
                rdr = readers[src_i]
                norm_cfg = self.specs[src_i][3] if len(self.specs[src_i]) > 3 else None
                raw = rdr.readline() if rdr is not None else b""
                if not raw:
                    if rdr is not None:
                        rdr.close()
                    if self._stop_evt.is_set():
                        break
                    self.loops += 1
                    src_loops[src_i] += 1
                    line_counts[src_i] = 0
                    readers[src_i] = _GzLineReader(self.specs[src_i][0])
                    continue

                lc = line_counts[src_i]
                line_counts[src_i] = lc + 1
                if (lc % self.world) != rank_offsets[src_i]:
                    continue
                if self.n_members > 1 and src_loops[src_i] == 0:
                    if ((lc // self.world) % self.n_members) != self.member_idx:
                        continue

                # Fast raw-byte pre-filters on head+tail (JSON key-order invariant for §1.2 hidden eval)
                meta_b = raw if len(raw) <= 2048 else (raw[:1024] + b"\n" + raw[-1024:])
                if skip_res0_fast and (
                    b'"resolved": 0' in meta_b or b'"resolved":0' in meta_b
                    or b'"resolved": "0"' in meta_b or b'"resolved":"0"' in meta_b
                    or b'"resolved": false' in meta_b or b'"resolved":false' in meta_b
                ):
                    continue
                r2_decided = False
                is_r2 = False
                m_rk = re_rk_fast.search(meta_b) or re_r_fast.search(meta_b)
                if m_rk is not None:
                    rk_fast = canon_repo_key(m_rk.group(1).decode("utf-8", errors="ignore"))
                    if rk_fast and self.exclude_repos and rk_fast in self.exclude_repos:
                        self.val_dropped += 1
                        continue
                    if rk_fast and self.train_res1_repos and rk_fast in self.train_res1_repos:
                        is_r2 = True
                        r2_decided = True
                        if self.r2_keep_prob < 1.0:
                            if self.r2_keep_prob <= 0.0 or rng.random() >= self.r2_keep_prob:
                                continue
                    elif rk_fast:
                        r2_decided = True

                try:
                    obj = json.loads(raw)
                except Exception:
                    self.errors += 1
                    continue

                repo_raw = str(obj.get("repo") or "")
                rkey_raw = str(obj.get("repo_key") or "")
                rk = canon_repo_key(rkey_raw or repo_raw)
                if rk and self.exclude_repos and rk in self.exclude_repos:
                    self.val_dropped += 1
                    continue

                if not r2_decided:
                    is_r2 = bool(rk and self.train_res1_repos and rk in self.train_res1_repos)
                    if is_r2 and self.r2_keep_prob < 1.0:
                        if self.r2_keep_prob <= 0.0 or rng.random() >= self.r2_keep_prob:
                            continue

                res_val = parse_resolved(obj.get("resolved", -1))
                if res_val == 0:
                    if self.res0_prob <= 0.0 or (self.res0_prob < 1.0 and rng.random() >= self.res0_prob):
                        continue
                elif res_val < 0:
                    if self.unk_prob <= 0.0 or (self.unk_prob < 1.0 and rng.random() >= self.unk_prob):
                        continue

                text = obj.get("text")
                if not isinstance(text, str) or len(text) < 32:
                    continue

                # O(1) user-prompt CRC32 task dedup vs primary `/data/train` + online extra cap
                if self.train_user_crcs or self.task_dedup_cap > 0:
                    ucrc = extract_user_prompt_crc32(text)
                    if ucrc != 0:
                        if ucrc in self.train_user_crcs:
                            self.prompt_dedup_dropped += 1
                            continue
                        if self.task_dedup_cap > 0 and src_loops[src_i] == 0:
                            cnt = seen_crc_counts.get(ucrc, 0)
                            if cnt >= self.task_dedup_cap:
                                self.prompt_dedup_dropped += 1
                                continue
                            seen_crc_counts[ucrc] = cnt + 1

                try:
                    if norm_cfg:
                        text = normalize_extra_session(text, repo_raw, rkey_raw, norm_cfg, self.target_prof)
                        if len(text) < 32:
                            continue
                    if self.mask_empty_args:
                        text, did_strip = _strip_tail_empty_tool_call(text)
                        if did_strip:
                            self.tail_empty_stripped += 1
                    ids_u16 = encode_extra_text(text, self.ctok)
                    n_i = len(ids_u16)
                    if n_i < self.min_tokens:
                        continue
                    he = 1 if int(ids_u16[-1]) == int(self.ctok.eos_id) else 0
                    ids_no_eos = np.asarray(ids_u16[:n_i - he], dtype=np.int64)
                    cats_u8 = self.tagger.tag_session_slice(ids_no_eos, 0, n_i)
                    if self.mask_empty_args:
                        mask_empty_tool_args_inplace(ids_u16, cats_u8, self.ctok)
                except Exception:
                    self.errors += 1
                    continue

                item = (ids_u16, cats_u8)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        self.docs_produced += 1
                        if is_r2:
                            self.r2_produced += 1
                        else:
                            self.r01_produced += 1
                        self.toks_produced += int(n_i)
                        break
                    except queue.Full:
                        continue
        finally:
            for rdr in readers:
                if rdr is not None:
                    rdr.close()


class _TierPacker:
    """Packs variable-length `(ids_u16, cats_u8)` sessions into exact-partition `T`-token bins."""

    def __init__(
        self,
        producer: _TierProducer,
        seed: int,
        pool_cap: int = 24,
        prop_alpha: float = -1.0,
        prop_gamma: float = 2.0,
    ):
        self.producer = producer
        self.rng = np.random.default_rng((seed, 55001))
        self.pool_cap = max(8, int(pool_cap))
        self.prop_alpha = float(prop_alpha)
        self.prop_gamma = max(0.0, float(prop_gamma))
        self._cur_T = -1
        self._full_segs = []
        self._short_segs = []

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
            if L == T:
                self._full_segs.append((ids_u16, cats_u8, 0, L, 0))
            else:
                self._short_segs.append((ids_u16, cats_u8, 0, L, 0))
            return
        if self.prop_alpha >= 0.0:
            # Exact micro-averaged proportional arg-dense window sampling (`p(w) ~ n_args(w) + prop_alpha * mean(n_args)`):
            # matches eval stride S=T//2 and eliminates boilerplate prefix waste without best-of-K mode collapse.
            S = max(1, T // 2)
            warm = min(8192, S)
            n_win = (L - T + S - 1) // S + 1
            if n_win <= 1:
                self._full_segs.append((ids_u16, cats_u8, 0, T, 0))
                return
            arg_mask = ((cats_u8 == 6) | (cats_u8 == 7)).astype(np.int32, copy=False)
            arg_cs = np.empty(L + 1, dtype=np.int64)
            arg_cs[0] = 0
            np.cumsum(arg_mask, dtype=np.int64, out=arg_cs[1:])
            cands = []
            scs = []
            for wc in range(n_win):
                if wc == 0:
                    c_lo, c_hi, c_sf = 0, T, 0
                elif wc == n_win - 1:
                    c_lo, c_hi, c_sf = L - T, L, warm
                else:
                    c_lo, c_hi, c_sf = wc * S, wc * S + T, warm
                cands.append((c_lo, c_hi, c_sf))
                scs.append(max(0, int(arg_cs[c_hi] - arg_cs[c_lo + c_sf])))
            g = self.prop_gamma
            if g == 1.0:
                ws = [float(sc) for sc in scs]
            elif g == 2.0:
                ws = [float(sc) * float(sc) for sc in scs]
            else:
                ws = [(float(sc) ** g) if sc > 0 else 0.0 for sc in scs]
            tot = sum(ws)
            u01 = float(self.rng.random())
            if tot <= 0.0:
                w = min(n_win - 1, int(u01 * n_win))
            else:
                floor = self.prop_alpha * (tot / float(n_win))
                target = u01 * (tot + floor * n_win)
                acc = 0.0
                w = n_win - 1
                for wc, wv in enumerate(ws):
                    acc += wv + floor
                    if target < acc:
                        w = wc
                        break
            c_lo, c_hi, c_sf = cands[w]
            self._full_segs.append((ids_u16, cats_u8, c_lo, c_hi, c_sf))
            return
        warm = min(4096, T // 8)
        stride = max(1, T - warm)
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
        while (len(self._full_segs) + len(self._short_segs)) < self.pool_cap:
            try:
                ids_u16, cats_u8 = self.producer.q.get_nowait()
            except queue.Empty:
                break
            self._enqueue_session(ids_u16, cats_u8, T)

    def try_assemble_bin(self, T: int, bos_id: int, eos_id: int):
        self._refill(T)
        n_full = len(self._full_segs)
        n_short = len(self._short_segs)
        if n_full == 0 and n_short == 0:
            return None

        segs = []
        if n_full > 0 and (n_short == 0 or self.rng.random() < (n_full / float(n_full + max(1, n_short // 2)))):
            segs.append(self._full_segs.pop(int(self.rng.integers(0, n_full))))
        else:
            rem = T
            while rem > 0 and self._short_segs:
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

        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig_tgt = np.zeros(T, dtype=bool)
        pos = 0
        for doc_ids, doc_cats, lo, hi, sf in segs:
            L = hi - lo
            ids[pos:pos + L] = doc_ids[lo:hi]
            if sf < L:
                elig_tgt[pos + sf:pos + L] = True
                cats[pos + sf:pos + L] = doc_cats[lo + sf:hi]
                if sf > 0:
                    damp_hi = min(L, 8192)
                    if damp_hi > sf:
                        sub = cats[pos + sf:pos + damp_hi]
                        sub[sub == 7] = 9
            pos += L
        _pad_tail_2048(ids, pos, T, eos_id)
        # Shift extra/ token categories 0..9 -> 10..19 for zero-overhead ExtraRoleGate
        cats = np.minimum(cats, np.uint8(9)) + np.uint8(10)
        return ids, cats, elig_tgt


class ExtraCurriculumManager:
    """Auto-curated two-tier `/data/train/extra/` curriculum with pure in-domain WSD cooldown annealing.

    Schedule over clock fraction `frac in [0, 1]`:
    - Plateau `[0.00, mid_start)`: `(p_t0, p_t1)` from Tier-0 (`b4,b1,b3` twins) & Tier-1 (`a + OpenHandsNorm/BashNorm`)
    - Midtrain `[mid_start, cool_start)`: linear anneal of `(p_t0, p_t1) -> (0.0, 0.0)`
    - Pure In-Domain Cooldown `[cool_start, 1.00]`: `(0.0, 0.0)` -> 100% pure `/data/train` + non-blocking stop
    """

    def __init__(
        self,
        split_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        exclude_repos: set = None,
        train_res1_repos: set = None,
        train_user_crcs: set = None,
        task_dedup_cap: int = 2,
        member_idx: int = 0,
        n_members: int = 1,
        p_t0_plateau: float = 0.40,
        p_t1_plateau: float = 0.20,
        mid_start: float = 0.68,
        cool_start: float = 0.80,
        t0_r2_keep: float = 0.25,
        t1_r2_keep: float = 0.20,
        t0_res0_prob: float = 0.0,
        t0_unk_prob: float = 0.25,
        include_norm_twins: bool = True,
        pre_curated=None,
        prop_alpha: float = 0.02,
        prop_gamma: float = 2.0,
    ):
        self.split_dir = split_dir
        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.exclude_repos = {canon_repo_key(r) for r in (exclude_repos or ()) if canon_repo_key(r)}
        self.train_res1_repos = {canon_repo_key(r) for r in (train_res1_repos or ()) if canon_repo_key(r)}
        self.train_user_crcs = set(train_user_crcs) if train_user_crcs else set()
        self.task_dedup_cap = max(0, int(task_dedup_cap))
        self.member_idx = max(0, int(member_idx))
        self.n_members = max(1, int(n_members))
        self.p_t0_plateau = float(p_t0_plateau)
        self.p_t1_plateau = float(p_t1_plateau)
        self.mid_start = float(mid_start)
        self.cool_start = float(cool_start)
        self.t0_r2_keep = float(t0_r2_keep)
        self.t1_r2_keep = float(t1_r2_keep)
        self.t0_res0_prob = float(t0_res0_prob)
        self.t0_unk_prob = float(t0_unk_prob)
        self.include_norm_twins = bool(include_norm_twins)
        self.prop_alpha = float(prop_alpha)
        self.prop_gamma = max(0.0, float(prop_gamma))
        self.t_frac = 0.0
        self.epoch_gate = 1.0
        self.last_e_proj = 0.0

        self._candidates = discover_extra_candidates(split_dir)
        self._pre_curated = pre_curated
        self._curated_pkg = pre_curated
        self._discovery_done = threading.Event()
        self._discovery_thr = None
        self._stopped = False
        if pre_curated is not None:
            self.curation_info = dict(pre_curated[2])
        else:
            self.curation_info = {"n_cand": len(self._candidates), "t0": [], "t1": [], "dropped": len(self._candidates)}
        self.prod_t0 = None
        self.prod_t1 = None
        self.pack_t0 = None
        self.pack_t1 = None
        self._mix_rng = np.random.default_rng((self.seed, self.rank, 61613))
        self._producers_stopped = False

        self.bins_train = 0
        self.bins_t0 = 0
        self.bins_t1 = 0

    @property
    def has_candidates(self) -> bool:
        return len(self._candidates) > 0 and (self.p_t0_plateau > 0.0 or self.p_t1_plateau > 0.0)

    @property
    def enabled(self) -> bool:
        return (self.prod_t0 is not None and self.prod_t0.active) or (self.prod_t1 is not None and self.prod_t1.active)

    def start(self):
        if not self.has_candidates or self._discovery_thr is not None:
            self._discovery_done.set()
            return
        if self._pre_curated is not None:
            self._discover_and_start()
            return
        self._discovery_thr = threading.Thread(
            target=self._discover_and_start, name=f"extra_disc_r{self.rank}", daemon=True
        )
        self._discovery_thr.start()

    def _discover_and_start(self):
        try:
            if self._pre_curated is not None:
                t0_specs, t1_specs, info, target_prof = self._pre_curated
                info = dict(info)
            else:
                t0_specs, t1_specs, info, target_prof = auto_curate_extra_tiers(
                    self.split_dir, self._candidates, include_norm_twins=self.include_norm_twins
                )
                self._curated_pkg = (t0_specs, t1_specs, dict(info), dict(target_prof))
            self.curation_info = info
            if self._stopped:
                return
            if t0_specs and self.p_t0_plateau > 0.0:
                p0 = _TierProducer(
                    "t0", t0_specs, target_prof, self.ctok, self.tagger, self.rank, self.world, self.seed + 101,
                    exclude_repos=self.exclude_repos, train_res1_repos=self.train_res1_repos,
                    train_user_crcs=self.train_user_crcs, task_dedup_cap=self.task_dedup_cap,
                    member_idx=self.member_idx, n_members=self.n_members,
                    r2_keep_prob=self.t0_r2_keep,
                    res0_prob=self.t0_res0_prob, unk_prob=self.t0_unk_prob,
                    max_queue=160,
                )
                self.pack_t0 = _TierPacker(
                    p0, seed=self.seed + 303, pool_cap=24, prop_alpha=self.prop_alpha, prop_gamma=self.prop_gamma,
                )
                self.prod_t0 = p0
                p0.start()
            if t1_specs and self.p_t1_plateau > 0.0:
                p1 = _TierProducer(
                    "t1", t1_specs, target_prof, self.ctok, self.tagger, self.rank, self.world, self.seed + 202,
                    exclude_repos=self.exclude_repos, train_res1_repos=self.train_res1_repos,
                    train_user_crcs=self.train_user_crcs, task_dedup_cap=self.task_dedup_cap,
                    member_idx=self.member_idx, n_members=self.n_members,
                    r2_keep_prob=self.t1_r2_keep,
                    res0_prob=0.0, unk_prob=0.25,
                    max_queue=128,
                )
                self.pack_t1 = _TierPacker(
                    p1, seed=self.seed + 404, pool_cap=20, prop_alpha=self.prop_alpha, prop_gamma=self.prop_gamma,
                )
                self.prod_t1 = p1
                p1.start()
        except Exception as exc:
            self.curation_info["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            self._discovery_done.set()

    def wait_discovery(self, timeout: float = 8.0):
        self._discovery_done.wait(timeout=timeout)
        return self.enabled

    def update_repos(self, exclude_repos=None, train_res1_repos=None):
        if exclude_repos is not None:
            ex = {canon_repo_key(r) for r in exclude_repos if canon_repo_key(r)}
            self.exclude_repos = ex
            if self.prod_t0 is not None:
                self.prod_t0.exclude_repos = ex
            if self.prod_t1 is not None:
                self.prod_t1.exclude_repos = ex
        if train_res1_repos is not None:
            tr = {canon_repo_key(r) for r in train_res1_repos if canon_repo_key(r)}
            self.train_res1_repos = tr
            if self.prod_t0 is not None:
                self.prod_t0.train_res1_repos = tr
            if self.prod_t1 is not None:
                self.prod_t1.train_res1_repos = tr

    def set_epoch_gate(self, g: float, e_proj: float = 0.0):
        self.epoch_gate = max(0.0, min(1.0, float(g)))
        self.last_e_proj = float(e_proj)

    def set_t_frac(self, tf: float):
        self.t_frac = float(tf)
        if (not self._producers_stopped) and self.t_frac >= self.cool_start:
            self._producers_stopped = True
            if self.prod_t0 is not None:
                self.prod_t0.request_stop()
            if self.prod_t1 is not None:
                self.prod_t1.request_stop()

    def mix_probs(self, tf: float = None):
        if self._producers_stopped or not self._discovery_done.is_set():
            return 0.0, 0.0
        eg = self.epoch_gate
        if eg <= 0.0:
            return 0.0, 0.0
        t = self.t_frac if tf is None else float(tf)
        if t < self.mid_start:
            p0, p1 = self.p_t0_plateau * eg, self.p_t1_plateau * eg
        elif t < self.cool_start:
            alpha = (t - self.mid_start) / max(1e-6, self.cool_start - self.mid_start)
            p0 = self.p_t0_plateau * eg * (1.0 - alpha)
            p1 = self.p_t1_plateau * eg * (1.0 - alpha)
        else:
            p0, p1 = 0.0, 0.0
        has_t0 = self.prod_t0 is not None and self.prod_t0.active
        has_t1 = self.prod_t1 is not None and self.prod_t1.active
        if not has_t0:
            p0 = 0.0
        if not has_t1:
            p1 = 0.0
        return p0, p1

    def try_sample_bin(self, T: int, bos_id: int, eos_id: int):
        """Return `(ids, cats, elig_tgt)` from extra tiers or `None` to draw from `/data/train`."""
        p0, p1 = self.mix_probs()
        if p0 <= 0.0 and p1 <= 0.0:
            self.bins_train += 1
            return None
        u = float(self._mix_rng.random())
        if u < p0 and self.pack_t0 is not None:
            out = self.pack_t0.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_t0 += 1
                return out
        elif u < p0 + p1 and self.pack_t1 is not None:
            out = self.pack_t1.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_t1 += 1
                return out
        self.bins_train += 1
        return None

    def stop(self):
        self._stopped = True
        self._producers_stopped = True
        if self._discovery_thr is not None:
            self._discovery_thr.join(timeout=3.0)
            self._discovery_thr = None
        if self.prod_t0 is not None:
            self.prod_t0.stop()
        if self.prod_t1 is not None:
            self.prod_t1.stop()

    def stats(self) -> dict:
        tot = max(1, self.bins_train + self.bins_t0 + self.bins_t1)
        return {
            "bins_train": int(self.bins_train),
            "bins_t0": int(self.bins_t0),
            "bins_t1": int(self.bins_t1),
            "share_train": round(self.bins_train / float(tot), 4),
            "share_t0": round(self.bins_t0 / float(tot), 4),
            "share_t1": round(self.bins_t1 / float(tot), 4),
            "t0_docs": int(self.prod_t0.docs_produced) if self.prod_t0 is not None else 0,
            "t0_r01": int(self.prod_t0.r01_produced) if self.prod_t0 is not None else 0,
            "t0_r2": int(self.prod_t0.r2_produced) if self.prod_t0 is not None else 0,
            "t0_val_drop": int(self.prod_t0.val_dropped) if self.prod_t0 is not None else 0,
            "t0_pdedup": int(self.prod_t0.prompt_dedup_dropped) if self.prod_t0 is not None else 0,
            "t0_tail_strip": int(self.prod_t0.tail_empty_stripped) if self.prod_t0 is not None else 0,
            "t1_docs": int(self.prod_t1.docs_produced) if self.prod_t1 is not None else 0,
            "t1_r01": int(self.prod_t1.r01_produced) if self.prod_t1 is not None else 0,
            "t1_r2": int(self.prod_t1.r2_produced) if self.prod_t1 is not None else 0,
            "t1_val_drop": int(self.prod_t1.val_dropped) if self.prod_t1 is not None else 0,
            "t1_pdedup": int(self.prod_t1.prompt_dedup_dropped) if self.prod_t1 is not None else 0,
            "t1_tail_strip": int(self.prod_t1.tail_empty_stripped) if self.prod_t1 is not None else 0,
            "t0_err": int(self.prod_t0.errors) if self.prod_t0 is not None else 0,
            "t1_err": int(self.prod_t1.errors) if self.prod_t1 is not None else 0,
            "t0_q": int(self.prod_t0.q.qsize()) if self.prod_t0 is not None else 0,
            "t1_q": int(self.prod_t1.q.qsize()) if self.prod_t1 is not None else 0,
            "epoch_gate": round(float(self.epoch_gate), 4),
            "e_proj": round(float(self.last_e_proj), 3),
        }
