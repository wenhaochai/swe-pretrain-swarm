"""Zero-GPU-idle parallel `/data/train/extra/` Universal Schema Transducer (UST) + DSIR + Retokenizer Pool.

Strictly split-agnostic (`README.md §1.2`):
  - Zero hardcoded subset directory names, repository names, file counts, byte offsets, or tool schemas.
  - Learns `/data/train`'s runtime canonical system prompt, `<tool_call>` syntax (`json` vs `xml`),
    frequent tool schema (`cnt >= max(2, int(0.005 * tot_prim_calls))`), structural action lowering targets
    (`EXEC`, `EDIT`, `VIEW`, `CREATE`, `SEARCH_GREP`, `SEARCH_GLOB`), and 4,096-bucket `<tool_args>`
    hashed byte-4gram target distribution directly from `/data/train` at runtime (`< 0.4 s` on rank 0).
  - Probes each subdirectory under `extra_root` dynamically from the first assistant turn (`allow_think_wrap=False`):
    admits only genuine non-empty `<think>...</think>` trajectories (`>= 50%`) whose post-UST tool calls
    achieve `>= 60%` compatibility with `/data/train`'s runtime schema, rescuing compatible coding-agent pools
    while rejecting synthetic/empty-`<think>` pools and incompatible foreign API harnesses.
  - Full-turn `str.split("<|start_header_id|>")` surgery:
      * folds `THINK_TURN` pseudo-tool calls into the next assistant `<think>` block and drops paired tool acks;
      * drops `DROP_STUB_TURN` empty-argument stubs (`finish({})`, `submit({})`, `task_tracker`, etc.) together
        with all immediately following `tool` response turns (zero orphan `<tool_response>` turns);
      * truncates degenerate verbatim `<tool_call>` repetition loops cleanly before the `k=3`rd identical call;
      * canonicalizes `/testbed` -> `/workspace` across post-system turns.
  - Dual holdout firewall (`holdout_repos` canonical repo keys + `holdout_prompt_crcs` normalized first-user
    prompt CRC32s) + `0.25x` duplicate-prompt rollout downweighting + post-UST `<tool_args>` byte-4gram DSIR
    (`dsir_tau = 0.30`) + exact `prop_exact(alpha=0.15)` `<tool_args>`-proportional window sampling.
  - Launches worker subprocesses under `python3 -I` in an empty temporary directory (`cwd=out_dir`).
"""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import glob
import gzip
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


_REPO_RE_LIST = (
    re.compile(r"\[start of /(?:workspace|testbed)/([^/\n\r\t \]]+)"),
    re.compile(r"/(?:workspace|testbed)/([A-Za-z0-9_.\-]+__[A-Za-z0-9_.\-]+)"),
    re.compile(r"cd /(?:workspace|testbed)/([A-Za-z0-9_.\-]+)"),
    re.compile(r"git clone [^\s]+/([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)"),
)
_THINK_NONEMPTY_RE = re.compile(r"<think>\s*\S", re.DOTALL)
_THINK_SPAN_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TESTBED_RE = re.compile(r"/testbed(?=/|[\s\"'`.,;:)\]}]|$)")
_WS_NORM_RE = re.compile(r"\s+")

_BOS_TOK = "<|begin_of_text|>"
_TURN_HDR = "<|start_header_id|>"
_END_HDR = "<|end_header_id|>"
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_USER_HDR = "<|start_header_id|>user<|end_header_id|>"
_EOT_TOK = "<|eot_id|>"
_TC_OPEN = "<tool_call>"
_TC_CLOSE = "</tool_call>"

_DSIR_BUCKETS = 4096
_DSIR_MASK = np.uint32(_DSIR_BUCKETS - 1)
_UST_PROFILE_CACHE: Dict[str, dict] = {}
_DISCOVER_SPECS_CACHE: Dict[Tuple[str, str], list] = {}


def canon_repo_key(raw: str) -> str:
    """Canonicalize repo identifiers across `owner/repo`, `owner__repo`, `owner__repo__0.1`."""
    if not raw:
        return ""
    s = raw.strip().strip("/").lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = s.replace("/", "__")
    parts = [p for p in s.split("__") if p]
    if len(parts) >= 2:
        return f"{parts[0]}__{parts[1]}"
    return parts[0] if parts else ""


def extract_extra_repo_keys(rec: dict, text: str) -> Tuple[str, ...]:
    """Return all canonical repo keys detectable in an extra JSONL record."""
    cands: List[str] = []
    for k_field in ("repo_key", "repo"):
        rk = rec.get(k_field)
        if isinstance(rk, str) and rk:
            cands.append(rk)
    iid = rec.get("instance_id")
    if isinstance(iid, str) and "__" in iid:
        p = iid.split("__")
        if len(p) >= 2:
            k2 = re.sub(r"-\d+$", "", p[1])
            cands.append(f"{p[0]}__{k2}")
    head = text[:24576]
    for rx in _REPO_RE_LIST:
        m = rx.search(head)
        if m:
            cands.append(m.group(1))
    out: List[str] = []
    seen = set()
    for c in cands:
        ck = canon_repo_key(c)
        if ck and ck not in seen:
            seen.add(ck)
            out.append(ck)
            tail = ck.split("__")[-1]
            if tail and tail not in seen and len(tail) >= 4:
                seen.add(tail)
                out.append(tail)
    return tuple(out)


def extract_norm_prompt_crc32(text: str) -> int:
    """Compute normalized CRC32 of the first `user` turn body (`0` if missing)."""
    u0 = text.find(_USER_HDR)
    if u0 < 0:
        return 0
    st = u0 + len(_USER_HDR)
    ed = text.find(_EOT_TOK, st)
    if ed < 0:
        ed = min(len(text), st + 16384)
    body = text[st : min(ed, st + 16384)]
    body = _TESTBED_RE.sub("/workspace", body)
    norm = _WS_NORM_RE.sub(" ", body).strip().lower()
    if not norm:
        return 0
    return int(zlib.crc32(norm.encode("utf-8", errors="ignore")) & 0xFFFFFFFF)


def has_valid_think_and_tool(text: str) -> bool:
    """Check from the first `assistant` turn so long system/user prompts (>24KB) never cause false negatives."""
    if _TC_OPEN not in text:
        return False
    a0 = text.find(_ASST_HDR)
    win = text[a0 : a0 + 49152] if a0 >= 0 else text[:49152]
    return _THINK_NONEMPTY_RE.search(win) is not None


def _norm_testbed(s: str) -> str:
    return _TESTBED_RE.sub("/workspace", s) if "/testbed" in s else s


def _hash_byte_4grams(s: str, out_counts: Optional[np.ndarray] = None) -> np.ndarray:
    """Fast vectorized 4,096-bucket byte-4gram histogram (`sr-23` multiplicative XOR hash)."""
    if out_counts is None:
        out_counts = np.zeros(_DSIR_BUCKETS, dtype=np.int64)
    if not s:
        return out_counts
    b = np.frombuffer(s.encode("utf-8", errors="ignore"), dtype=np.uint8)
    if len(b) >= 4:
        u = b.astype(np.uint32)
        h = (
            u[:-3] * np.uint32(2654435761)
            ^ u[1:-2] * np.uint32(2246822519)
            ^ u[2:-1] * np.uint32(3266489917)
            ^ u[3:]
        ) & _DSIR_MASK
        out_counts += np.bincount(h, minlength=_DSIR_BUCKETS)
    return out_counts


def _parse_single_tool_call(inner: str) -> Optional[Tuple[str, dict, str]]:
    """Linear-time parser for either JSON `{"name": ..., "arguments": ...}` or XML `<function=NAME>...</function>`."""
    s = inner.strip()
    if not s:
        return None
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        if "function" in obj and isinstance(obj["function"], dict):
            fn_obj = obj["function"]
            nm = fn_obj.get("name", "")
            raw_args = fn_obj.get("arguments", {})
        else:
            nm = obj.get("name", "")
            raw_args = obj.get("arguments", {})
        if not isinstance(nm, str) or not nm:
            return None
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                return None
        if not isinstance(raw_args, dict):
            return None
        return nm, raw_args, "json"

    if s.startswith("<function="):
        gt = s.find(">")
        if gt <= 10:
            return None
        nm = s[10:gt].strip()
        if not nm:
            return None
        end_fn = s.rfind("</function>")
        body = s[gt + 1 : end_fn] if end_fn > gt else s[gt + 1 :]
        args_d: dict = {}
        pos = 0
        n_b = len(body)
        while pos < n_b:
            p_open = body.find("<parameter=", pos)
            if p_open < 0:
                break
            p_gt = body.find(">", p_open + 11)
            if p_gt < 0:
                break
            k_name = body[p_open + 11 : p_gt].strip()
            p_close = body.find("</parameter>", p_gt + 1)
            if p_close < 0:
                val_s = body[p_gt + 1 :]
                pos = n_b
            else:
                val_s = body[p_gt + 1 : p_close]
                pos = p_close + 12
            if val_s.startswith("\n"):
                val_s = val_s[1:]
            if val_s.endswith("\n"):
                val_s = val_s[:-1]
            if k_name:
                if k_name in ("view_range", "timeout", "is_input"):
                    try:
                        args_d[k_name] = json.loads(val_s)
                    except Exception:
                        args_d[k_name] = val_s
                else:
                    args_d[k_name] = val_s
        return nm, args_d, "xml"
    return None


def _serialize_tool_call(name: str, args_dict: dict, syntax: str = "json") -> Tuple[str, str]:
    """Serialize `(name, args_dict)` in primary `/data/train` `<tool_call>` syntax; return `(tc_block, args_json)`."""
    args_json = json.dumps(args_dict, ensure_ascii=False)
    if syntax == "xml":
        parts = [f"<tool_call>\n<function={name}>"]
        for k, v in args_dict.items():
            vs = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            parts.append(f"<parameter={k}>{vs}</parameter>")
        parts.append("</function>\n</tool_call>")
        return "\n".join(parts), args_json
    payload = json.dumps({"name": name, "arguments": args_dict}, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>", args_json


def _iter_gz_json_records_fast(gz_path: str, max_records: int = 16, chunk_bytes: int = 262144):
    """Fast streaming gzip JSONL reader via raw `zlib` chunks."""
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = b""
    yielded = 0
    with open(gz_path, "rb") as f:
        while yielded < max_records:
            raw = f.read(chunk_bytes)
            if not raw:
                break
            buf += dec.decompress(raw)
            while yielded < max_records:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line = buf[:nl]
                buf = buf[nl + 1 :]
                if not line:
                    continue
                try:
                    rec = json.loads(line.decode("utf-8", errors="replace"))
                except Exception:
                    continue
                if isinstance(rec, dict):
                    yielded += 1
                    yield rec


def learn_primary_ust_profile(extra_root: str, max_docs: int = 96) -> dict:
    """Learn `/data/train`'s runtime tool schema, system prompt, and `<tool_args>` byte-4gram target distribution."""
    cache_key = os.path.abspath(extra_root.rstrip("/")) if extra_root else ""
    if cache_key and cache_key in _UST_PROFILE_CACHE:
        return _UST_PROFILE_CACHE[cache_key]
    parent_dir = os.path.dirname(cache_key) if cache_key else ""
    train_gz = ""
    if parent_dir:
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            cand = os.path.join(parent_dir, fn)
            if os.path.isfile(cand):
                train_gz = cand
                break

    sys_counter: collections.Counter = collections.Counter()
    syntax_counter: collections.Counter = collections.Counter()
    tool_counts: collections.Counter = collections.Counter()
    tool_key_counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    tool_cmd_enums: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    prim_4grams = np.zeros(_DSIR_BUCKETS, dtype=np.int64)

    if train_gz:
        try:
            for rec in _iter_gz_json_records_fast(train_gz, max_records=max_docs):
                txt = rec.get("text")
                if not isinstance(txt, str) or not txt:
                    continue
                st0 = len(_BOS_TOK) if txt.startswith(_BOS_TOK) else 0
                if txt.startswith(_SYS_HDR, st0):
                    sb = st0 + len(_SYS_HDR)
                    end_i = txt.find(_EOT_TOK, sb, sb + 32780)
                    if end_i > sb and 64 <= (end_i - sb) <= 32768:
                        sys_counter[txt[sb:end_i]] += 1
                pos = 0
                while True:
                    p = txt.find(_TC_OPEN, pos)
                    if p < 0:
                        break
                    q = txt.find(_TC_CLOSE, p + len(_TC_OPEN))
                    if q < 0:
                        break
                    parsed = _parse_single_tool_call(txt[p + len(_TC_OPEN) : q])
                    if parsed is not None:
                        nm, ad, syn = parsed
                        syntax_counter[syn] += 1
                        tool_counts[nm] += 1
                        for k, v in ad.items():
                            tool_key_counts[nm][k] += 1
                            if k == "command" and isinstance(v, str) and len(v) <= 24 and " " not in v:
                                tool_cmd_enums[nm][v] += 1
                        _hash_byte_4grams(json.dumps(ad, ensure_ascii=False), prim_4grams)
                    pos = q + len(_TC_CLOSE)
        except Exception:
            pass

    tot_calls = int(sum(tool_counts.values()))
    if tot_calls == 0:
        unif_lp = float(-math.log(_DSIR_BUCKETS))
        return {
            "has_primary": False,
            "primary_syntax": "json",
            "primary_sys_prompt": "",
            "primary_tools": {},
            "exec_tool": "execute_bash",
            "exec_cmd_key": "command",
            "editor_tool": "str_replace_editor",
            "editor_has_cmd": True,
            "editor_cmds": {"edit": "str_replace", "view": "view", "create": "create"},
            "finish_tool": "finish",
            "finish_msg_key": "message",
            "log_p_target": [unif_lp] * _DSIR_BUCKETS,
        }

    min_prim_cnt = max(2, int(0.005 * tot_calls))
    primary_tools: Dict[str, List[str]] = {}
    for nm, cnt in tool_counts.items():
        if cnt >= min_prim_cnt:
            ordered_keys = [k for k, _ in tool_key_counts[nm].most_common()]
            primary_tools[nm] = ordered_keys

    primary_syntax = "xml" if syntax_counter["xml"] > syntax_counter["json"] else "json"
    primary_sys_prompt = sys_counter.most_common(1)[0][0] if sys_counter else ""

    # Infer structural roles purely from observed argument signatures on `/data/train`
    exec_tool = ""
    exec_cmd_key = "command"
    editor_tool = ""
    editor_has_cmd = True
    editor_cmds = {"edit": "str_replace", "view": "view", "create": "create"}
    finish_tool = ""
    finish_msg_key = "message"

    for nm, cnt in tool_counts.most_common():
        if nm not in primary_tools:
            continue
        kset = set(primary_tools[nm])
        if not exec_tool and ("command" in kset or "cmd" in kset) and not (kset & {"path", "file_path", "old_str", "old_string"}):
            exec_tool = nm
            exec_cmd_key = "command" if "command" in kset else "cmd"
        elif not editor_tool and (kset & {"path", "file_path", "filePath"}) and (kset & {"old_str", "old_string", "file_text", "view_range"}):
            editor_tool = nm
            editor_has_cmd = "command" in kset
            enums = tool_cmd_enums.get(nm, {})
            for cand_e in enums:
                cl = cand_e.lower()
                if "replace" in cl or cl == "edit":
                    editor_cmds["edit"] = cand_e
                elif "view" in cl or cl == "read":
                    editor_cmds["view"] = cand_e
                elif "create" in cl or cl == "write":
                    editor_cmds["create"] = cand_e
        elif not finish_tool and (kset & {"message", "result", "final_answer"}) and len(kset) <= 2:
            finish_tool = nm
            for mk in ("message", "result", "final_answer"):
                if mk in kset:
                    finish_msg_key = mk
                    break

    denom = float(prim_4grams.sum()) + float(_DSIR_BUCKETS)
    log_p_target = np.log((prim_4grams.astype(np.float64) + 1.0) / denom).astype(np.float32).tolist()

    out_prof = {
        "has_primary": True,
        "primary_syntax": primary_syntax,
        "primary_sys_prompt": primary_sys_prompt,
        "primary_tools": primary_tools,
        "exec_tool": exec_tool,
        "exec_cmd_key": exec_cmd_key,
        "editor_tool": editor_tool,
        "editor_has_cmd": bool(editor_has_cmd),
        "editor_cmds": editor_cmds,
        "finish_tool": finish_tool,
        "finish_msg_key": finish_msg_key,
        "log_p_target": log_p_target,
    }
    if cache_key:
        _UST_PROFILE_CACHE[cache_key] = out_prof
    return out_prof


def _lower_single_call(name: str, raw_args: dict, ust: dict) -> Tuple[str, Optional[str], str]:
    """Map `(name, raw_args)` -> `(action, payload_or_none, canon_args_json)`.

    Actions:
      - `"CALL"`: `payload` is canonical `<tool_call>...</tool_call>` string.
      - `"THINK_TURN"`: `payload` is extracted thought string to fold into `<think>`.
      - `"DROP_STUB_TURN"`: drop stub call (and paired tool ack if turn becomes empty).
      - `"REJECT"`: incompatible foreign tool call.
    """
    primary_tools: Dict[str, List[str]] = ust.get("primary_tools", {})
    syntax = ust.get("primary_syntax", "json")
    has_primary = bool(ust.get("has_primary", False))

    norm_args = {}
    for k, v in raw_args.items():
        norm_args[k] = _norm_testbed(v) if isinstance(v, str) else v

    lname = name.lower()
    kset = set(norm_args.keys())

    # 1. Empty-arg finish/submit/task_tracker stubs -> DROP_STUB_TURN (even if `finish` name exists in primary!)
    if lname in ("finish", "submit", "complete", "done", "attempt_completion", "task_tracker", "todo_write", "todowrite"):
        msg_val = norm_args.get("message") or norm_args.get("result") or norm_args.get("final_answer")
        if isinstance(msg_val, str) and msg_val.strip() and ust.get("finish_tool"):
            f_tool = ust["finish_tool"]
            f_key = ust.get("finish_msg_key", "message")
            tc_s, aj = _serialize_tool_call(f_tool, {f_key: msg_val}, syntax=syntax)
            return "CALL", tc_s, aj
        return "DROP_STUB_TURN", None, ""

    # 2. Think / reflection pseudo-tool -> THINK_TURN
    if lname == "think" or (kset and kset <= {"thought", "thinking", "reflection"}):
        th = norm_args.get("thought") or norm_args.get("thinking") or norm_args.get("reflection") or ""
        return "THINK_TURN", (th.strip() if isinstance(th, str) else ""), ""

    # 3. Permissive identity mode when no `/data/train` archive exists (unit tests)
    if not has_primary:
        tc_s, aj = _serialize_tool_call(name, norm_args, syntax=syntax)
        return "CALL", tc_s, aj

    # 4. Exact primary tool match -> canonicalize key order & strip foreign keys if primary keys known
    if name in primary_tools:
        allowed = primary_tools[name]
        allowed_set = set(allowed)
        out_d = {}
        for k in allowed:
            if k in norm_args:
                out_d[k] = norm_args[k]
        for k, v in norm_args.items():
            if k not in out_d and (not allowed_set or k in allowed_set):
                out_d[k] = v
        if not out_d:
            return "DROP_STUB_TURN", None, ""
        tc_s, aj = _serialize_tool_call(name, out_d, syntax=syntax)
        return "CALL", tc_s, aj

    exec_tool = ust.get("exec_tool", "")
    exec_key = ust.get("exec_cmd_key", "command")
    editor_tool = ust.get("editor_tool", "")
    editor_has_cmd = bool(ust.get("editor_has_cmd", True))
    editor_cmds = ust.get("editor_cmds", {"edit": "str_replace", "view": "view", "create": "create"})

    # 5. Structural `EXEC`: bash / shell / terminal command execution
    if exec_tool and (
        lname in ("bash", "execute_bash", "shell", "terminal", "run_command", "cmd")
        or (("command" in kset or "cmd" in kset) and not (kset & {"path", "file_path", "filePath", "old_str", "old_string", "oldString"}))
    ):
        cmd_s = norm_args.get("command") if "command" in norm_args else norm_args.get("cmd")
        if not isinstance(cmd_s, str) or not cmd_s.strip():
            return "DROP_STUB_TURN", None, ""
        wdir = norm_args.get("workdir") or norm_args.get("cwd")
        if isinstance(wdir, str) and wdir.strip() and wdir.strip() not in (".", "/workspace"):
            cmd_s = f"cd {shlex.quote(_norm_testbed(wdir.strip()))} && {cmd_s}"
        out_d = {exec_key: cmd_s}
        if "timeout" in norm_args and "timeout" in set(primary_tools.get(exec_tool, ())):
            out_d["timeout"] = norm_args["timeout"]
        if "is_input" in norm_args and "is_input" in set(primary_tools.get(exec_tool, ())):
            out_d["is_input"] = norm_args["is_input"]
        tc_s, aj = _serialize_tool_call(exec_tool, out_d, syntax=syntax)
        return "CALL", tc_s, aj

    # 6. Structural `EDIT` / `VIEW` / `CREATE` -> primary editor tool (`str_replace_editor`)
    path_val = norm_args.get("path") or norm_args.get("file_path") or norm_args.get("filePath")
    if editor_tool and isinstance(path_val, str) and path_val.strip():
        p_clean = _norm_testbed(path_val.strip())
        if not p_clean.startswith("/"):
            p_clean = "/workspace/" + p_clean.lstrip("./")
        has_old = any(k in norm_args for k in ("old_str", "old_string", "oldString"))
        has_new = any(k in norm_args for k in ("new_str", "new_string", "newString"))
        has_content = any(k in norm_args for k in ("file_text", "content"))
        sub_cmd = norm_args.get("command", "")

        if (has_old and has_new) or lname in ("edit", "str_replace"):
            if norm_args.get("replace_all") is True:
                return "REJECT", None, ""
            old_s = next((norm_args[k] for k in ("old_str", "old_string", "oldString") if k in norm_args), None)
            new_s = next((norm_args[k] for k in ("new_str", "new_string", "newString") if k in norm_args), None)
            if isinstance(old_s, str) and isinstance(new_s, str):
                out_d = {}
                if editor_has_cmd:
                    out_d["command"] = editor_cmds.get("edit", "str_replace")
                out_d["path"] = p_clean
                out_d["old_str"] = old_s
                out_d["new_str"] = new_s
                tc_s, aj = _serialize_tool_call(editor_tool, out_d, syntax=syntax)
                return "CALL", tc_s, aj

        if has_content or lname in ("write", "create", "create_file") or sub_cmd == "create":
            ft_s = next((norm_args[k] for k in ("file_text", "content") if k in norm_args), None)
            if isinstance(ft_s, str):
                out_d = {}
                if editor_has_cmd:
                    out_d["command"] = editor_cmds.get("create", "create")
                out_d["path"] = p_clean
                out_d["file_text"] = ft_s
                tc_s, aj = _serialize_tool_call(editor_tool, out_d, syntax=syntax)
                return "CALL", tc_s, aj

        if lname in ("read", "view", "read_file", "open") or sub_cmd == "view" or (not has_old and not has_content):
            out_d = {}
            if editor_has_cmd:
                out_d["command"] = editor_cmds.get("view", "view")
            out_d["path"] = p_clean
            vr = norm_args.get("view_range")
            if isinstance(vr, list) and len(vr) == 2:
                out_d["view_range"] = vr
            elif "offset" in norm_args or "limit" in norm_args:
                try:
                    off_l = max(1, int(norm_args.get("offset", 1) or 1))
                    lim_l = int(norm_args.get("limit", 0) or 0)
                    end_l = (off_l + lim_l - 1) if lim_l > 0 else -1
                    out_d["view_range"] = [off_l, end_l]
                except Exception:
                    pass
            tc_s, aj = _serialize_tool_call(editor_tool, out_d, syntax=syntax)
            return "CALL", tc_s, aj

    # 7. Structural `SEARCH_GREP` / `SEARCH_GLOB` -> lower cleanly to `EXEC` (`grep -rn` / `find`)
    if exec_tool and lname in ("grep", "ripgrep", "search_files", "rg") and isinstance(norm_args.get("pattern"), str):
        pat = norm_args["pattern"]
        s_path = _norm_testbed(str(norm_args.get("path") or "/workspace").strip()) or "/workspace"
        inc = norm_args.get("include") or norm_args.get("glob")
        inc_flag = f"--include={shlex.quote(str(inc))} " if isinstance(inc, str) and inc.strip() else ""
        cmd_s = f"grep -rn {inc_flag}-- {shlex.quote(pat)} {shlex.quote(s_path)}"
        tc_s, aj = _serialize_tool_call(exec_tool, {exec_key: cmd_s}, syntax=syntax)
        return "CALL", tc_s, aj

    if exec_tool and lname in ("glob", "find_files") and isinstance(norm_args.get("pattern"), str):
        pat = norm_args["pattern"].strip()
        s_path = _norm_testbed(str(norm_args.get("path") or "/workspace").strip()) or "/workspace"
        if "/" not in pat:
            cmd_s = f"find {shlex.quote(s_path)} -name {shlex.quote(pat)}"
        else:
            clean_pat = pat.lstrip("./")
            if clean_pat.startswith("**/"):
                cmd_s = f"find {shlex.quote(s_path)} -name {shlex.quote(clean_pat[3:])}"
            else:
                cmd_s = f"find {shlex.quote(s_path)} -path {shlex.quote(s_path.rstrip('/') + '/' + clean_pat)}"
        tc_s, aj = _serialize_tool_call(exec_tool, {exec_key: cmd_s}, syntax=syntax)
        return "CALL", tc_s, aj

    return "REJECT", None, ""


def transduce_extra_doc(
    text: str,
    ust_profile: dict,
    antiloop_k: int = 3,
) -> Optional[Tuple[str, str, int, int]]:
    """Full-turn UST + `THINK_TURN`/`DROP_STUB_TURN` surgery + `/testbed`->`/workspace` + `antiloop(k=3)`.

    Returns `(canon_text, canon_args_concat, n_kept_calls, n_rejected_calls)` or `None` if invalid.
    """
    if not text or _TC_OPEN not in text:
        return None
    has_bos = text.startswith(_BOS_TOK)
    parts = text.split(_TURN_HDR)
    if len(parts) < 3:
        return None

    prim_sys = ust_profile.get("primary_sys_prompt", "")
    out_turns: List[str] = []
    args_pieces: List[str] = []
    pending_thinks: List[str] = []
    drop_following_tools = False
    last_tc_sig = ""
    rep_run = 0
    n_kept_calls = 0
    n_rej_calls = 0

    for t_idx in range(1, len(parts)):
        seg = parts[t_idx]
        eh = seg.find(_END_HDR)
        if eh < 0:
            continue
        role = seg[:eh].strip()
        rest = seg[eh + len(_END_HDR) :]
        eot_pos = rest.find(_EOT_TOK)
        body = rest[:eot_pos] if eot_pos >= 0 else rest
        tail_after_eot = rest[eot_pos + len(_EOT_TOK) :] if eot_pos >= 0 else ""

        if role == "system" and t_idx == 1:
            sys_body = prim_sys if prim_sys else body
            out_turns.append(f"{_TURN_HDR}system{_END_HDR}{sys_body}{_EOT_TOK}{tail_after_eot}")
            continue

        if role in ("tool", "ipython"):
            if drop_following_tools:
                continue
            body_norm = _norm_testbed(body)
            out_turns.append(f"{_TURN_HDR}{role}{_END_HDR}{body_norm}{_EOT_TOK}{tail_after_eot}")
            continue

        drop_following_tools = False
        if role != "assistant":
            body_norm = _norm_testbed(body)
            out_turns.append(f"{_TURN_HDR}{role}{_END_HDR}{body_norm}{_EOT_TOK}{tail_after_eot}")
            continue

        # Assistant turn surgery
        body_norm = _norm_testbed(body)
        if _TC_OPEN not in body_norm:
            if pending_thinks:
                joined_th = "\n".join(x for x in pending_thinks if x)
                pending_thinks.clear()
                if joined_th:
                    tm = _THINK_SPAN_RE.search(body_norm)
                    if tm:
                        merged = joined_th + "\n" + tm.group(1).lstrip("\n")
                        body_norm = body_norm[: tm.start(1)] + "\n" + merged + body_norm[tm.end(1) :]
                    else:
                        body_norm = f"\n<think>\n{joined_th}\n</think>\n" + body_norm.lstrip("\n")
            out_turns.append(f"{_TURN_HDR}assistant{_END_HDR}{body_norm}{_EOT_TOK}{tail_after_eot}")
            continue

        # Parse all `<tool_call>...</tool_call>` blocks in this assistant turn
        first_tc = body_norm.find(_TC_OPEN)
        prefix_text = body_norm[:first_tc]
        pos = first_tc
        kept_tc_blocks: List[str] = []
        turn_thoughts: List[str] = []
        turn_rejected = False
        while pos < len(body_norm):
            p = body_norm.find(_TC_OPEN, pos)
            if p < 0:
                break
            q = body_norm.find(_TC_CLOSE, p + len(_TC_OPEN))
            if q < 0:
                turn_rejected = True
                break
            parsed = _parse_single_tool_call(body_norm[p + len(_TC_OPEN) : q])
            if parsed is None:
                turn_rejected = True
                n_rej_calls += 1
                break
            act, payload, aj = _lower_single_call(parsed[0], parsed[1], ust_profile)
            if act == "CALL" and payload is not None:
                kept_tc_blocks.append(payload)
                args_pieces.append(aj)
            elif act == "THINK_TURN":
                if payload:
                    turn_thoughts.append(payload)
            elif act == "DROP_STUB_TURN":
                pass
            else:
                turn_rejected = True
                n_rej_calls += 1
                break
            pos = q + len(_TC_CLOSE)

        if turn_rejected:
            # Keep valid multi-call prefix before foreign/malformed turn if >= 2 canonical calls already succeeded
            if n_kept_calls >= 2:
                break
            return None

        if not kept_tc_blocks:
            # Entire assistant turn consisted of THINK_TURN and/or DROP_STUB_TURN -> fold thoughts & drop paired tool acks!
            if turn_thoughts:
                tm = _THINK_SPAN_RE.search(prefix_text)
                if tm and tm.group(1).strip():
                    pending_thinks.append(tm.group(1).strip())
                pending_thinks.extend(turn_thoughts)
            drop_following_tools = True
            continue

        # Check verbatim `<tool_call>` anti-loop (`antiloop_k = 3`)
        tc_sig = "\n".join(kept_tc_blocks)
        if tc_sig == last_tc_sig:
            rep_run += 1
            if antiloop_k > 0 and rep_run >= antiloop_k:
                break
        else:
            last_tc_sig = tc_sig
            rep_run = 1

        if turn_thoughts:
            pending_thinks.extend(turn_thoughts)
        if pending_thinks:
            joined_th = "\n".join(x for x in pending_thinks if x)
            pending_thinks.clear()
            if joined_th:
                tm = _THINK_SPAN_RE.search(prefix_text)
                if tm:
                    merged = joined_th + "\n" + tm.group(1).lstrip("\n")
                    prefix_text = prefix_text[: tm.start(1)] + "\n" + merged + prefix_text[tm.end(1) :]
                else:
                    prefix_text = f"\n<think>\n{joined_th}\n</think>\n" + prefix_text.lstrip("\n")

        if not prefix_text.endswith("\n"):
            prefix_text = prefix_text + "\n"
        rebuilt_asst = prefix_text + "\n".join(kept_tc_blocks)
        out_turns.append(f"{_TURN_HDR}assistant{_END_HDR}{rebuilt_asst}{_EOT_TOK}{tail_after_eot}")
        n_kept_calls += len(kept_tc_blocks)

    if n_kept_calls < 1:
        return None
    canon_txt = (_BOS_TOK if has_bos else "") + "".join(out_turns)
    if not has_valid_think_and_tool(canon_txt):
        return None
    return canon_txt, "\n".join(args_pieces), n_kept_calls, n_rej_calls


def discover_extra_specs(
    extra_root: str,
    mode: str = "auto",
    probe_docs_per_subdir: int = 8,
    return_filter_flag: bool = False,
    ust_profile: Optional[dict] = None,
):
    """Dynamically discover `/data/train`-compatible subdirectories in `extra_root` (`0` hardcoded names).

    Admits subdirectories matching `/data/train`'s runtime invariants:
      1. Genuine non-empty `<think>...</think>` (`>= 50%` of `<tool_call>` docs; `allow_think_wrap=False`).
      2. Non-zero resolved rate whenever `"resolved"` metadata is present (`filter_resolved=1` on mixed pools).
      3. `>= 60%` post-UST `<tool_call>` lowering compatibility with `/data/train`'s runtime schema.
      4. Routes native-schema high-purity pools to group `"a"` and UST-lowered / `filter_resolved=1` pools to `"b"`.
    """
    if not extra_root or mode == "off" or not os.path.isdir(extra_root):
        return []
    disc_key = (os.path.abspath(extra_root.rstrip("/")), str(mode))
    if disc_key in _DISCOVER_SPECS_CACHE:
        cached_5 = _DISCOVER_SPECS_CACHE[disc_key]
        return list(cached_5) if return_filter_flag else [(s, g, m, w) for (s, g, m, w, _) in cached_5]
    try:
        entries = sorted(os.listdir(extra_root))
    except OSError:
        return []

    if ust_profile is None:
        ust_profile = learn_primary_ust_profile(extra_root, max_docs=160)
    prim_tool_names = set(ust_profile.get("primary_tools", {}).keys())

    candidates: List[Tuple[str, List[str]]] = []
    for sub in entries:
        if sub.startswith(".") or sub.startswith("_"):
            continue
        sub_dir = os.path.join(extra_root, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_files = sorted(glob.glob(os.path.join(sub_dir, "*.jsonl.gz")))
        if gz_files:
            candidates.append((sub, gz_files))
    if not candidates:
        return []

    def _probe_one(item: Tuple[str, List[str]]):
        sub, gz_files = item
        n_probed = 0
        n_tc_docs = 0
        n_think_ok = 0
        n_has_res = 0
        n_res_one = 0
        n_ust_ok = 0
        tot_kept_calls = 0
        tot_rej_calls = 0
        n_native_calls = 0
        n_total_raw_calls = 0
        lengths: List[int] = []
        try:
            for rec in _iter_gz_json_records_fast(gz_files[0], max_records=probe_docs_per_subdir):
                txt = rec.get("text")
                if not isinstance(txt, str) or not txt:
                    continue
                n_probed += 1
                if "resolved" in rec and rec["resolved"] is not None:
                    n_has_res += 1
                    if rec["resolved"] in (1, True, "1"):
                        n_res_one += 1
                if _TC_OPEN not in txt:
                    continue
                n_tc_docs += 1
                if not has_valid_think_and_tool(txt):
                    continue
                n_think_ok += 1
                # Check raw native tool fraction vs UST-lowered compatibility
                a0 = txt.find(_ASST_HDR)
                win = txt[a0 : a0 + 65536] if a0 >= 0 else txt[:65536]
                pos = 0
                while True:
                    p = win.find(_TC_OPEN, pos)
                    if p < 0:
                        break
                    q = win.find(_TC_CLOSE, p + len(_TC_OPEN))
                    if q < 0:
                        break
                    pr = _parse_single_tool_call(win[p + len(_TC_OPEN) : q])
                    if pr is not None:
                        n_total_raw_calls += 1
                        if not prim_tool_names or pr[0] in prim_tool_names:
                            n_native_calls += 1
                    pos = q + len(_TC_CLOSE)

                tr = transduce_extra_doc(txt, ust_profile, antiloop_k=3)
                if tr is not None:
                    canon_txt, _, nk, nr = tr
                    n_ust_ok += 1
                    tot_kept_calls += nk
                    tot_rej_calls += nr
                    lengths.append(len(canon_txt))
        except Exception:
            return None

        if n_probed == 0 or n_tc_docs == 0:
            return None
        # Strict genuine-`<think>` gate (`allow_think_wrap=False`)
        if (n_think_ok / float(n_tc_docs)) < 0.50:
            return None
        # Reject pools where explicit `resolved` metadata exists and 0 trajectories succeeded
        if n_has_res >= max(2, n_probed // 2) and n_res_one == 0:
            return None
        # Post-UST compatibility gate (`>= 60%` of probed think docs & calls lower cleanly to primary schema)
        if (n_ust_ok / float(max(1, n_think_ok))) < 0.60:
            return None
        if (tot_kept_calls + tot_rej_calls) > 0:
            if (tot_kept_calls / float(tot_kept_calls + tot_rej_calls)) < 0.60:
                return None

        filter_resolved = 1 if (n_has_res > 0 and 0 < n_res_one < n_has_res) else 0
        total_gz_bytes = 0
        for p in gz_files:
            try:
                total_gz_bytes += os.path.getsize(p)
            except OSError:
                pass
        native_frac = n_native_calls / float(max(1, n_total_raw_calls))
        med_len = float(np.median(lengths)) if lengths else 0.0
        if native_frac >= 0.70 and filter_resolved == 0 and (n_has_res > 0 or med_len >= 42000.0):
            grp = "a"
        else:
            grp = "b"
        if mode == "long_only" and grp != "a":
            return None
        max_sh = 3 if grp == "a" else 2
        w_hint = max(0.05, float(total_gz_bytes) / (1024.0 ** 3))
        return (sub, grp, max_sh, round(w_hint, 4), int(filter_resolved))

    max_w = min(8, len(candidates))
    with ThreadPoolExecutor(max_workers=max_w) as ex:
        raw_res = list(ex.map(_probe_one, candidates))

    discovered_5 = [r for r in raw_res if r is not None]
    _DISCOVER_SPECS_CACHE[disc_key] = list(discovered_5)
    if return_filter_flag:
        return discovered_5
    return [(s, g, m, w) for (s, g, m, w, _) in discovered_5]


def active_extra_subdirs(extra_root: str, mode: str = "auto") -> Tuple[str, ...]:
    """Return tuple of compatible subdirectory names discovered dynamically under `extra_root`."""
    return tuple(sub for sub, _, _, _ in discover_extra_specs(extra_root, mode=mode))


def sample_extra_texts_for_tok_fit(
    extra_root: str,
    subdirs: Sequence[str] = (),
    max_docs_per_subdir: int = 16,
    slice_chars: int = 16384,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Fast streaming sample of UST-canonicalized `/data/train/extra/` slices for `CustomTikTok` fitting."""
    if not extra_root or not os.path.isdir(extra_root):
        return [], []
    ust_profile = learn_primary_ust_profile(extra_root, max_docs=120)
    use_subdirs = list(subdirs) if subdirs else [
        s for s, _, _, _ in discover_extra_specs(extra_root, mode="auto", ust_profile=ust_profile)
    ]
    rng = np.random.default_rng(int(seed) + 991)
    slices: List[str] = []
    sys_bodies: List[str] = []
    for sub in use_subdirs:
        sub_dir = os.path.join(extra_root, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_list = sorted(glob.glob(os.path.join(sub_dir, "*.jsonl.gz")))
        if not gz_list:
            continue
        cnt = 0
        try:
            for rec in _iter_gz_json_records_fast(gz_list[0], max_records=max_docs_per_subdir * 2):
                if cnt >= max_docs_per_subdir:
                    break
                if "resolved" in rec and rec["resolved"] in (0, False, "0", -1):
                    continue
                raw_txt = rec.get("text", "")
                if not raw_txt or not has_valid_think_and_tool(raw_txt):
                    continue
                tr = transduce_extra_doc(raw_txt, ust_profile, antiloop_k=3)
                if tr is None:
                    continue
                txt = tr[0]
                st0 = len(_BOS_TOK) if txt.startswith(_BOS_TOK) else 0
                if txt.startswith(_SYS_HDR, st0):
                    sb = st0 + len(_SYS_HDR)
                    end_i = txt.find(_EOT_TOK, sb, sb + 32780)
                    if end_i > sb and 128 <= (end_i - sb) <= 32768:
                        sys_bodies.append(txt[sb:end_i])
                if len(txt) <= slice_chars:
                    slices.append(txt)
                else:
                    off = 0 if (cnt % 3 == 0) else int(rng.integers(0, len(txt) - slice_chars + 1))
                    slices.append(txt[off : off + slice_chars])
                cnt += 1
        except Exception:
            continue
    return slices, sys_bodies


def _is_explicitly_unresolved_bytes(raw_line: bytes) -> bool:
    """False-negative-free fast byte skip for explicit `resolved` in `{0, -1, false}` before `json.loads`."""
    n = len(raw_line)
    if n <= 2048:
        hdr, tail = raw_line, b""
    else:
        p_txt = raw_line.find(b'"text"')
        hdr = raw_line[: min(p_txt, 1024)] if p_txt > 0 else raw_line[:1024]
        tail = raw_line[-1024:]
    for sl in (hdr, tail):
        if not sl:
            continue
        if (
            b'"resolved": 0' in sl
            or b'"resolved":0' in sl
            or b'"resolved": -1' in sl
            or b'"resolved":-1' in sl
            or b'"resolved": false' in sl
            or b'"resolved":false' in sl
        ):
            return True
    return False


def _iter_gz_raw_lines_fast(gz_path: str):
    """Stream raw JSONL lines via `pigz -dc` / `gzip -dc` (cleanly reaped on early exit), fallback `gzip.open`."""
    gz_bin = shutil.which("pigz") or shutil.which("gzip")
    if gz_bin:
        proc = subprocess.Popen(
            [gz_bin, "-dc", gz_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=4 * 1024 * 1024,
        )
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                yield raw_line
            return
        finally:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
    with gzip.open(gz_path, "rb") as gz:
        for raw_line in gz:
            yield raw_line


def _worker_convert_gz(
    gz_path: str,
    out_dir: str,
    tag: str,
    tok_json_path: str,
    holdout_json_path: str,
    ust_json_path: str,
    group: str,
    weight_hint: float,
    max_docs: int = 0,
    max_toks: int = 150_000_000,
    chunk_toks: int = 20_000_000,
    n_threads: int = 2,
    filter_resolved: int = 0,
    dsir_tau: float = 0.30,
    antiloop_k: int = 3,
    ntb_root: str = "",
) -> dict:
    """Isolated (`python3 -I`) worker: UST + Turn Surgery + Antiloop + Holdout/Dedup + `<tool_args>` DSIR -> micro-shards."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    if ntb_root and os.path.isdir(ntb_root) and ntb_root not in sys.path:
        sys.path.append(ntb_root)

    import base64
    import tiktoken
    from atomic_tagger import AtomicThinkMixin

    _SYS_HDR = "<|start_header_id|>system<|end_header_id|>"

    class _WorkerTikTok:
        def __init__(self, payload: dict):
            mr = {}
            for idx, b64 in enumerate(payload["tokens_b64"]):
                if b64 is not None:
                    mr[base64.b64decode(b64)] = idx
            self.mergeable_ranks = mr
            self.special_tokens = {str(k): int(v) for k, v in payload["special_tokens"].items()}
            self.system_bodies = {str(k): int(v) for k, v in (payload.get("system_bodies") or {}).items()}
            self.bos_id = int(payload["bos_id"])
            self.eos_id = int(payload["eos_id"])
            max_id = max(
                max(mr.values()) if mr else 0,
                max(self.special_tokens.values()) if self.special_tokens else 0,
                max(self.system_bodies.values()) if self.system_bodies else 0,
                self.bos_id,
                self.eos_id,
            )
            self.vocab_size = max(int(payload["vocab_size"]), max_id + 1)
            self._enc = tiktoken.Encoding(
                name="custom_tiktok",
                pat_str=payload["pat_str"],
                mergeable_ranks=mr,
                special_tokens=self.special_tokens,
            )
            pb = [b""] * self.vocab_size
            for b_seq, idx in mr.items():
                pb[idx] = b_seq
            for s, idx in self.special_tokens.items():
                pb[idx] = s.encode("utf-8")
            for body, idx in self.system_bodies.items():
                pb[idx] = body.encode("utf-8")
            self._header_ids = self._enc.encode(_SYS_HDR, allowed_special="all")
            self.pb = pb
            self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)

        def _split_system(self, text: str):
            bos = "<|begin_of_text|>"
            start = len(bos) if text.startswith(bos) else 0
            if self.system_bodies and text.startswith(_SYS_HDR, start):
                start_body = start + len(_SYS_HDR)
                end = text.find("<|eot_id|>", start_body, start_body + 32780)
                if end >= 0:
                    idx = self.system_bodies.get(text[start_body:end])
                    if idx is not None:
                        prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                        return prefix, text[end:]
            return [], text

        def encode(self, text: str) -> list:
            prefix, rest = self._split_system(text)
            return prefix + self._enc.encode(rest, allowed_special="all")

        def encode_batch(self, texts: list, num_threads: int = 4) -> list:
            if not texts:
                return []
            pref, rest = zip(*(self._split_system(text) for text in texts))
            tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
            return [p + t for p, t in zip(pref, tails)]

        def token_to_id(self, s: str):
            if s in self.special_tokens:
                return self.special_tokens[s]
            return self.mergeable_ranks.get(s.encode("utf-8"))

    class _WorkerTaggerBase:
        def __init__(self, tok: _WorkerTikTok, canon_lut: np.ndarray):
            self.pb = tok.pb
            self.pb_lens = tok.pb_lens
            self.sh_id = tok.token_to_id("<|start_header_id|>")
            self.eh_id = tok.token_to_id("<|end_header_id|>")
            self.eot_id = tok.token_to_id("<|eot_id|>")
            self.asst_ids = tok.encode("assistant")
            self.user_ids = tok.encode("user")
            self.sys_ids = tok.encode("system")
            self.canon_lut = canon_lut
            self.enabled = (
                self.sh_id is not None
                and self.eh_id is not None
                and self.eot_id is not None
                and len(self.asst_ids) >= 1
            )

        @staticmethod
        def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
            rl = len(role_ids)
            if rl == 0 or p + 1 + rl >= len(ids):
                return False
            if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
                return False
            for k in range(1, rl):
                if ids[p + 1 + k] != role_ids[k]:
                    return False
            return True

    class _WorkerToolArgsTagger(AtomicThinkMixin, _WorkerTaggerBase):
        def __init__(self, tok: _WorkerTikTok, canon_lut: np.ndarray):
            _WorkerTaggerBase.__init__(self, tok, canon_lut)
            self.think_open = tok.token_to_id("<think>")
            self.think_close = tok.token_to_id("</think>")
            self.lf = tok.token_to_id("\n")
            self.slow = np.array([not p or b"<" in p for p in tok.pb], dtype=bool)

    t0 = time.perf_counter()
    with open(tok_json_path, "r", encoding="utf-8") as ft:
        ctok = _WorkerTikTok(json.load(ft))
    canon_lut_p = os.path.join(os.path.dirname(tok_json_path), "_canon_lut.npy")
    if os.path.isfile(canon_lut_p):
        canon_lut_arr = np.load(canon_lut_p)
    else:
        canon_lut_arr = np.arange(ctok.vocab_size, dtype=np.int64)
    tagger = _WorkerToolArgsTagger(ctok, canon_lut_arr)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)

    with open(holdout_json_path, "r", encoding="utf-8") as f:
        hold_payload = json.load(f)
    if isinstance(hold_payload, dict):
        holdout_set: Set[str] = set(hold_payload.get("repos", ()))
        holdout_crc_set: Set[int] = set(int(x) for x in hold_payload.get("prompt_crcs", ()))
    else:
        holdout_set = set(hold_payload)
        holdout_crc_set = set()

    with open(ust_json_path, "r", encoding="utf-8") as f:
        ust_profile = json.load(f)
    log_p_target = np.asarray(ust_profile["log_p_target"], dtype=np.float64)
    has_dsir = bool(ust_profile.get("has_primary", False)) and float(dsir_tau) > 0.0
    bg_4grams = np.ones(_DSIR_BUCKETS, dtype=np.float64)  # Laplace-smoothed online background 4-gram accumulator
    bg_tot = float(_DSIR_BUCKETS)
    seen_prompt_crcs: Set[int] = set()

    chunk_idx = 0
    chunk_t0 = time.perf_counter()
    offs_list: List[Tuple[int, int]] = []
    weights_list: List[float] = []
    cur_off = 0
    tot_toks = 0
    tot_kept = 0
    n_seen = 0
    n_skip_think = 0
    n_skip_unres = 0
    n_skip_hold = 0
    n_skip_ust = 0
    n_dedup_down = 0

    def _open_chunk_files(ci: int):
        ctag = f"{tag}_c{ci:02d}"
        t_tmp = os.path.join(out_dir, f"{ctag}.toks.u16.tmp")
        c_tmp = os.path.join(out_dir, f"{ctag}.cats.u8.tmp")
        f_t = open(t_tmp, "wb", buffering=4 * 1024 * 1024)
        f_c = open(c_tmp, "wb", buffering=2 * 1024 * 1024)
        return ctag, t_tmp, c_tmp, f_t, f_c

    def _finalize_chunk(ctag: str, t_tmp: str, c_tmp: str, f_t, f_c):
        nonlocal offs_list, weights_list, cur_off, chunk_t0
        f_t.close()
        f_c.close()
        if not offs_list or cur_off <= 0:
            for p_rm in (t_tmp, c_tmp):
                try:
                    os.remove(p_rm)
                except OSError:
                    pass
            offs_list = []
            weights_list = []
            cur_off = 0
            chunk_t0 = time.perf_counter()
            return
        o_tmp = os.path.join(out_dir, f"{ctag}.offs.i64.tmp")
        w_tmp = os.path.join(out_dir, f"{ctag}.weights.f32.tmp")
        offs_arr = np.asarray(offs_list, dtype=np.int64).reshape(-1, 2)
        w_arr = np.asarray(weights_list, dtype=np.float32)
        with open(o_tmp, "wb") as f_off:
            f_off.write(offs_arr.tobytes())
        with open(w_tmp, "wb") as f_w:
            f_w.write(w_arr.tobytes())
        os.replace(t_tmp, os.path.join(out_dir, f"{ctag}.toks.u16"))
        os.replace(c_tmp, os.path.join(out_dir, f"{ctag}.cats.u8"))
        os.replace(o_tmp, os.path.join(out_dir, f"{ctag}.offs.i64"))
        os.replace(w_tmp, os.path.join(out_dir, f"{ctag}.weights.f32"))
        c_meta = {
            "tag": ctag,
            "group": group,
            "weight_hint": float(weight_hint),
            "gz_path": gz_path,
            "n_seen": int(n_seen),
            "n_docs": int(len(offs_list)),
            "n_toks": int(cur_off),
            "n_skip_nothink": int(n_skip_think),
            "n_skip_unres": int(n_skip_unres),
            "n_skip_hold": int(n_skip_hold),
            "n_skip_ust": int(n_skip_ust),
            "n_dedup_down": int(n_dedup_down),
            "mean_dsir_w": round(float(w_arr.mean()), 4),
            "wall_s": round(time.perf_counter() - chunk_t0, 2),
        }
        d_tmp = os.path.join(out_dir, f"{ctag}.done.json.tmp")
        d_fin = os.path.join(out_dir, f"{ctag}.done.json")
        with open(d_tmp, "w", encoding="utf-8") as f_m:
            json.dump(c_meta, f_m)
        os.replace(d_tmp, d_fin)
        offs_list = []
        weights_list = []
        cur_off = 0
        chunk_t0 = time.perf_counter()

    def _encode_batch(batch_items: List[Tuple[str, float]]):
        nonlocal cur_off, tot_toks, tot_kept
        if not batch_items:
            return b"", b""
        batch_texts = [x[0] for x in batch_items]
        enc_batch = ctok.encode_batch(batch_texts, num_threads=max(1, int(n_threads)))
        tok_chunks = []
        cat_chunks = []
        for (_, doc_w), body_ids in zip(batch_items, enc_batch):
            n_b = len(body_ids)
            if n_b < 32:
                continue
            need_bos = 0 if int(body_ids[0]) == bos_id else 1
            need_eos = 0 if int(body_ids[-1]) == eos_id else 1
            tot_len = n_b + need_bos + need_eos
            doc_arr = np.empty(tot_len, dtype=np.uint16)
            if need_bos:
                doc_arr[0] = bos_id
            doc_arr[need_bos : need_bos + n_b] = np.asarray(body_ids, dtype=np.uint16)
            if need_eos:
                doc_arr[tot_len - 1] = eos_id
            cats_u8 = tagger.tag_session_slice(doc_arr[:-1], 0, len(doc_arr))
            tok_chunks.append(doc_arr.tobytes())
            cat_chunks.append(cats_u8.tobytes())
            nxt_off = cur_off + len(doc_arr)
            offs_list.append((cur_off, nxt_off))
            weights_list.append(float(doc_w))
            cur_off = nxt_off
            tot_toks += len(doc_arr)
            tot_kept += 1
        return b"".join(tok_chunks), b"".join(cat_chunks)

    batch_buf: List[Tuple[str, float]] = []
    BATCH_SZ = 64
    eff_chunk_toks = max(1_000_000, int(chunk_toks)) if int(chunk_toks) > 0 else 0
    ctag, t_tmp, c_tmp, f_tok, f_cat = _open_chunk_files(chunk_idx)
    doc_4g = np.zeros(_DSIR_BUCKETS, dtype=np.int64)
    try:
        for raw_line in _iter_gz_raw_lines_fast(gz_path):
            if max_docs > 0 and tot_kept + len(batch_buf) >= max_docs:
                break
            if max_toks > 0 and tot_toks >= max_toks:
                break
            n_seen += 1
            if filter_resolved and _is_explicitly_unresolved_bytes(raw_line):
                n_skip_unres += 1
                continue
            if b"<tool_call>" not in raw_line:
                n_skip_think += 1
                continue
            try:
                rec = json.loads(raw_line)
            except Exception:
                continue
            if filter_resolved and ("resolved" in rec) and (rec["resolved"] not in (1, True, "1")):
                n_skip_unres += 1
                continue
            txt = rec.get("text")
            if not isinstance(txt, str) or len(txt) < 256:
                continue
            if not has_valid_think_and_tool(txt):
                n_skip_think += 1
                continue

            # Holdout firewall 1: canonical repo keys
            if holdout_set:
                rkeys = extract_extra_repo_keys(rec, txt)
                if any(rk in holdout_set for rk in rkeys):
                    n_skip_hold += 1
                    continue
            # Holdout firewall 2 + duplicate-prompt downweighting: normalized first-user prompt CRC32
            pcrc = extract_norm_prompt_crc32(txt)
            if pcrc and pcrc in holdout_crc_set:
                n_skip_hold += 1
                continue

            tr = transduce_extra_doc(txt, ust_profile, antiloop_k=antiloop_k)
            if tr is None:
                n_skip_ust += 1
                continue
            canon_txt, canon_args, _, _ = tr

            dedup_w = 1.0
            if pcrc:
                if pcrc in seen_prompt_crcs:
                    dedup_w = 0.25
                    n_dedup_down += 1
                else:
                    seen_prompt_crcs.add(pcrc)

            dsir_w = 1.0
            if has_dsir and canon_args:
                doc_4g.fill(0)
                _hash_byte_4grams(canon_args, doc_4g)
                n_4g = int(doc_4g.sum())
                if n_4g >= 8:
                    bg_4grams += doc_4g
                    bg_tot += float(n_4g)
                    nz = doc_4g > 0
                    log_p_bg_nz = np.log(bg_4grams[nz] / bg_tot)
                    llr_mean = float(np.dot(doc_4g[nz], log_p_target[nz] - log_p_bg_nz)) / float(n_4g)
                    dsir_w = math.exp(max(-2.0, min(2.0, llr_mean / max(1e-3, float(dsir_tau)))))

            batch_buf.append((canon_txt, dedup_w * dsir_w))
            if len(batch_buf) >= BATCH_SZ:
                tb, cb = _encode_batch(batch_buf)
                if tb:
                    f_tok.write(tb)
                    f_cat.write(cb)
                batch_buf.clear()
                if eff_chunk_toks > 0 and cur_off >= eff_chunk_toks and (max_toks <= 0 or tot_toks < max_toks):
                    _finalize_chunk(ctag, t_tmp, c_tmp, f_tok, f_cat)
                    n_skip_think = 0
                    n_skip_unres = 0
                    n_skip_hold = 0
                    n_skip_ust = 0
                    n_dedup_down = 0
                    chunk_idx += 1
                    ctag, t_tmp, c_tmp, f_tok, f_cat = _open_chunk_files(chunk_idx)
        if batch_buf:
            tb, cb = _encode_batch(batch_buf)
            if tb:
                f_tok.write(tb)
                f_cat.write(cb)
            batch_buf.clear()
        _finalize_chunk(ctag, t_tmp, c_tmp, f_tok, f_cat)
    except BaseException:
        try:
            f_tok.close()
            f_cat.close()
        except Exception:
            pass
        raise

    return {
        "tag": tag,
        "chunks": int(chunk_idx + 1),
        "n_docs": int(tot_kept),
        "n_toks": int(tot_toks),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    if pos >= T:
        return
    rem = T - pos
    step = 2048
    p = pos + step - 1
    while p < T - 1:
        ids[p] = eos_id
        p += step
    if rem > 0:
        ids[T - 1] = eos_id


def sample_prop_exact_offset(
    lo: int,
    dlen: int,
    rem: int,
    arg_cs: np.ndarray,
    arg_blk: int,
    rng: np.random.Generator,
    alpha: float = 0.15,
) -> int:
    """Exact `<tool_args>`-proportional window offset sampler (`p_w \\propto cnt_w + alpha * mean_cnt`)."""
    max_off = dlen - rem + 1
    if max_off <= 1:
        return 0
    S = max(1, rem // 2)
    n_win = (dlen - rem + S - 1) // S + 1
    if n_win <= 1:
        return int(rng.integers(0, max_off))
    cs_max = len(arg_cs) - 1
    offs_cand = np.empty(n_win, dtype=np.int64)
    cnts = np.empty(n_win, dtype=np.float64)
    for w_i in range(n_win):
        if w_i == 0:
            c_off = 0
            c_wf = 0
        elif w_i == n_win - 1:
            c_off = dlen - rem
            c_wf = min(128, rem)
        else:
            c_off = min(dlen - rem, w_i * S)
            c_wf = min(128, rem)
        offs_cand[w_i] = c_off
        b_lo = min(cs_max, (lo + c_off + c_wf) // arg_blk)
        b_hi = min(cs_max, (lo + c_off + rem + arg_blk - 1) // arg_blk)
        cnts[w_i] = float(max(0, int(arg_cs[max(b_lo, b_hi)] - arg_cs[b_lo])))
    tot_c = float(cnts.sum())
    if tot_c <= 0.0:
        return int(rng.integers(0, max_off))
    mean_c = tot_c / float(n_win)
    w_prob = cnts + max(0.0, float(alpha)) * mean_c
    w_prob /= w_prob.sum()
    chosen_w = int(rng.choice(n_win, p=w_prob))
    base_off = int(offs_cand[chosen_w])
    # Small jitter within `+/- S // 4` so multi-epoch extra hits diverse phase alignments
    j_span = max(1, S // 4)
    j_lo = max(0, base_off - j_span) if chosen_w > 0 else 0
    j_hi = min(dlen - rem, base_off + j_span)
    return int(rng.integers(j_lo, j_hi + 1)) if j_hi > j_lo else base_off


class ExtraCorpusPool:
    """Thread-safe async `/data/train/extra/` UST + DSIR memmap pool shared with `StageLoader`."""

    def __init__(
        self,
        extra_root: str,
        ctok,
        rank: int,
        world: int,
        use_ddp: bool,
        device,
        bos_id: int,
        eos_id: int,
        enabled: bool = True,
        mode: str = "auto",
        s1_probs: Tuple[float, float, float] = (0.68, 0.19, 0.13),
        s2_probs: Tuple[float, float, float] = (0.68, 0.19, 0.13),
        anneal_start: float = 0.62,
        anneal_end: float = 0.78,
        holdout_repos: Sequence[str] = (),
        holdout_prompt_crcs: Sequence[int] = (),
        max_docs_per_shard: int = 0,
        max_toks_per_shard: int = 150_000_000,
        chunk_toks: int = 20_000_000,
        max_workers: int = 6,
        threads_per_worker: int = 2,
        argdense_k: int = 3,
        prop_exact_alpha: float = 0.15,
        dsir_tau: float = 0.30,
        antiloop_k: int = 3,
        log_fn=print,
    ):
        self.extra_root = extra_root
        self.rank = int(rank)
        self.world = int(world)
        self.use_ddp = bool(use_ddp)
        self.device = device
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.mode = str(mode)
        self.s1_probs = tuple(float(x) for x in s1_probs)
        self.s2_probs = tuple(float(x) for x in s2_probs)
        self.anneal_start = float(anneal_start)
        self.anneal_end = float(anneal_end)
        self.argdense_k = max(1, int(argdense_k))
        self.prop_exact_alpha = float(prop_exact_alpha)
        self.dsir_tau = float(dsir_tau)
        self.antiloop_k = int(antiloop_k)
        self.log_fn = log_fn

        self._lock = threading.Lock()
        self._procs: List[subprocess.Popen] = []
        self._pending_cmds: List[List[str]] = []
        self._cap_workers: int = 1
        self._mounted: Dict[str, dict] = {}
        self._groups: Dict[str, List[dict]] = {"a": [], "b": []}
        self._group_weights: Dict[str, np.ndarray] = {}
        self._t_frac: float = 0.0
        self._epoch_gate: float = 1.0
        self._cached_probs: Tuple[float, float, float] = (1.0, 0.0, 0.0)
        self._bins_served = {"a": 0, "b": 0}
        self.out_dir: Optional[str] = None
        self.enabled = False

        if not enabled or mode == "off":
            return

        hset: Set[str] = set()
        for r in holdout_repos:
            ck = canon_repo_key(str(r))
            if ck:
                hset.add(ck)
                tail = ck.split("__")[-1]
                if tail and len(tail) >= 4:
                    hset.add(tail)
        self.holdout_repos = sorted(hset)
        self.holdout_prompt_crcs = sorted(set(int(x) for x in holdout_prompt_crcs if int(x) != 0))

        ntb_root = ""
        try:
            import nanotb as _ntb
            ntb_root = os.path.dirname(os.path.dirname(os.path.abspath(_ntb.__file__)))
        except Exception:
            ntb_root = ""

        jobs: List[Tuple[str, str, str, float, int]] = []
        out_dir = None
        init_err = None
        n_subdirs_admitted = 0
        if self.rank == 0:
            try:
                if extra_root and os.path.isdir(extra_root):
                    ust_profile = learn_primary_ust_profile(extra_root, max_docs=160)
                    specs = discover_extra_specs(
                        extra_root, mode=mode, return_filter_flag=True, ust_profile=ust_profile
                    )
                    n_subdirs_admitted = len(specs)
                    for sub, grp, max_sh, w_hint, filt_res in specs:
                        sub_dir = os.path.join(extra_root, sub)
                        gz_files = sorted(glob.glob(os.path.join(sub_dir, "*.jsonl.gz")))[:max_sh]
                        for gi, gzp in enumerate(gz_files):
                            safe_sub = re.sub(r"[^A-Za-z0-9_.\-]", "_", sub)
                            jobs.append((f"{safe_sub}_{gi:02d}", gzp, grp, w_hint, int(filt_res)))
                    if jobs:
                        base_tmp = tempfile.gettempdir()
                        out_dir = tempfile.mkdtemp(prefix="nanotb_extra_", dir=base_tmp)
                        tok_json = os.path.join(out_dir, "_ctok.json")
                        hold_json = os.path.join(out_dir, "_holdout.json")
                        ust_json = os.path.join(out_dir, "_ust_profile.json")
                        ctok.save(tok_json)
                        try:
                            import model as _M_lut
                            _, _, _clut, _ = _M_lut.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
                            np.save(os.path.join(out_dir, "_canon_lut.npy"), _clut)
                        except Exception:
                            np.save(os.path.join(out_dir, "_canon_lut.npy"), np.arange(ctok.vocab_size, dtype=np.int64))
                        with open(hold_json, "w", encoding="utf-8") as fh:
                            json.dump(
                                {"repos": self.holdout_repos, "prompt_crcs": self.holdout_prompt_crcs},
                                fh,
                            )
                        with open(ust_json, "w", encoding="utf-8") as fu:
                            json.dump(ust_profile, fu)
            except BaseException as exc:
                init_err = str(exc)
                jobs = []
                out_dir = None

        if self.use_ddp:
            import torch.distributed as dist
            pkg = [out_dir, len(jobs), init_err]
            dist.broadcast_object_list(pkg, src=0)
            out_dir, n_jobs, init_err = pkg[0], int(pkg[1]), pkg[2]
        else:
            n_jobs = len(jobs)

        if init_err is not None and self.rank == 0 and self.log_fn:
            self.log_fn(f"[extra] disabled cleanly after rank-0 probe error: {init_err}")
        if not out_dir or n_jobs == 0:
            return

        self.out_dir = out_dir
        self.enabled = True

        if self.rank == 0:
            tok_json = os.path.join(out_dir, "_ctok.json")
            hold_json = os.path.join(out_dir, "_holdout.json")
            ust_json = os.path.join(out_dir, "_ust_profile.json")
            n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 16)
            cap_workers = max(1, min(int(max_workers), len(jobs), max(1, (n_cpu - 16) // max(1, threads_per_worker))))
            self._cap_workers = cap_workers
            jobs_a = [j for j in jobs if j[2] == "a"]
            jobs_b = [j for j in jobs if j[2] != "a"]
            ordered_jobs: List[Tuple[str, str, str, float, int]] = []
            ia = ib = 0
            while ia < len(jobs_a) or ib < len(jobs_b):
                if ia < len(jobs_a):
                    ordered_jobs.append(jobs_a[ia])
                    ia += 1
                if ib < len(jobs_b):
                    ordered_jobs.append(jobs_b[ib])
                    ib += 1
            for tag, gzp, grp, w_hint, filt_res in ordered_jobs:
                cmd = [
                    sys.executable,
                    "-I",
                    os.path.abspath(__file__),
                    "--worker",
                    "--gz", gzp,
                    "--out-dir", out_dir,
                    "--tag", tag,
                    "--tok-json", tok_json,
                    "--holdout-json", hold_json,
                    "--ust-json", ust_json,
                    "--group", grp,
                    "--weight-hint", str(w_hint),
                    "--max-docs", str(int(max_docs_per_shard)),
                    "--max-toks", str(int(max_toks_per_shard)),
                    "--chunk-toks", str(int(chunk_toks)),
                    "--threads", str(int(threads_per_worker)),
                    "--filter-resolved", str(int(filt_res)),
                    "--dsir-tau", str(float(self.dsir_tau)),
                    "--antiloop-k", str(int(self.antiloop_k)),
                    "--ntb-root", ntb_root,
                ]
                if len(self._procs) < cap_workers:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=out_dir,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        close_fds=True,
                        start_new_session=True,
                    )
                    self._procs.append(proc)
                else:
                    self._pending_cmds.append(cmd)
            if self.log_fn:
                self.log_fn(
                    f"[extra] UST admitted {n_subdirs_admitted} subdirs -> spawned {len(self._procs)} active "
                    f"(+{len(self._pending_cmds)} queued) -I workers in {out_dir} "
                    f"(holdout_repos={len(self.holdout_repos)}, holdout_crcs={len(self.holdout_prompt_crcs)}, "
                    f"dsir_tau={self.dsir_tau:.2f}, antiloop_k={self.antiloop_k}, anneal={self.anneal_start:.2f}->{self.anneal_end:.2f})"
                )

    def set_frac(self, t_frac: float) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._t_frac = max(0.0, min(1.0, float(t_frac)))
            self._recompute_probs_locked()

    def set_epoch_gate(self, gate: float) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._epoch_gate = max(0.0, min(1.0, float(gate)))
            self._recompute_probs_locked()

    def _recompute_probs_locked(self) -> None:
        tf = self._t_frac
        if not self.enabled or tf >= self.anneal_end or self._epoch_gate <= 0.0:
            self._cached_probs = (1.0, 0.0, 0.0)
            return
        base = self.s1_probs if tf < 0.18 else self.s2_probs
        _, pa0, pb0 = base
        pa0 *= self._epoch_gate
        pb0 *= self._epoch_gate
        if tf > self.anneal_start:
            span = max(1e-6, self.anneal_end - self.anneal_start)
            u_ann = min(1.0, max(0.0, (tf - self.anneal_start) / span))
            dec = 0.5 * (1.0 + math.cos(math.pi * u_ann))
            pa0 *= dec
            pb0 *= dec
        has_a = len(self._groups["a"]) > 0
        has_b = len(self._groups["b"]) > 0
        if not has_a and not has_b:
            self._cached_probs = (1.0, 0.0, 0.0)
            return
        if has_a and not has_b:
            pa = min(0.32, pa0 + 0.5 * pb0)
            pb = 0.0
        elif has_b and not has_a:
            pa = 0.0
            pb = min(0.28, pb0 + 0.5 * pa0)
        else:
            pa, pb = pa0, pb0
        pt = max(0.35, 1.0 - pa - pb)
        s = pt + pa + pb
        self._cached_probs = (pt / s, pa / s, pb / s)

    def mix_probs(self) -> Tuple[float, float, float]:
        if not self.enabled:
            return (1.0, 0.0, 0.0)
        with self._lock:
            return self._cached_probs

    def poll_ready(self) -> Tuple[int, int]:
        """Synchronously across DDP ranks mount any newly completed `.done.json` micro-shards."""
        if not self.enabled or not self.out_dir:
            return (0, 0)
        new_tags: List[str] = []
        if self.rank == 0:
            if self._pending_cmds:
                alive = [p for p in self._procs if p.poll() is None]
                self._procs = alive
                while self._pending_cmds and len(self._procs) < self._cap_workers:
                    nxt_cmd = self._pending_cmds.pop(0)
                    try:
                        proc = subprocess.Popen(
                            nxt_cmd,
                            cwd=self.out_dir,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            close_fds=True,
                            start_new_session=True,
                        )
                        self._procs.append(proc)
                    except Exception:
                        break
            try:
                done_paths = sorted(glob.glob(os.path.join(self.out_dir, "*.done.json")))
                for dp in done_paths:
                    tag = os.path.basename(dp)[: -len(".done.json")]
                    if tag not in self._mounted:
                        new_tags.append(tag)
            except OSError:
                new_tags = []
        if self.use_ddp:
            import torch.distributed as dist
            pkg = [new_tags]
            dist.broadcast_object_list(pkg, src=0)
            new_tags = pkg[0]
        if not new_tags:
            return (len(self._groups["a"]), len(self._groups["b"]))

        newly = []
        for tag in new_tags:
            dp = os.path.join(self.out_dir, f"{tag}.done.json")
            toks_p = os.path.join(self.out_dir, f"{tag}.toks.u16")
            cats_p = os.path.join(self.out_dir, f"{tag}.cats.u8")
            offs_p = os.path.join(self.out_dir, f"{tag}.offs.i64")
            weights_p = os.path.join(self.out_dir, f"{tag}.weights.f32")
            try:
                with open(dp, "r", encoding="utf-8") as fm:
                    meta = json.load(fm)
                n_docs = int(meta.get("n_docs", 0))
                n_toks = int(meta.get("n_toks", 0))
                if n_docs <= 0 or n_toks <= 0:
                    self._mounted[tag] = meta
                    continue
                toks_mm = np.memmap(toks_p, dtype=np.uint16, mode="r", shape=(n_toks,))
                cats_mm = np.memmap(cats_p, dtype=np.uint8, mode="r", shape=(n_toks,))
                offs_mm = np.memmap(offs_p, dtype=np.int64, mode="r", shape=(n_docs, 2))
                doc_cdf = None
                mean_dsir_w = float(meta.get("mean_dsir_w", 1.0))
                if os.path.isfile(weights_p):
                    w_raw = np.fromfile(weights_p, dtype=np.float32, count=n_docs).astype(np.float64)
                    if len(w_raw) == n_docs and float(w_raw.sum()) > 0.0:
                        w_raw = np.maximum(w_raw, 1e-4)
                        doc_cdf = np.cumsum(w_raw / w_raw.sum())
                        doc_cdf[-1] = 1.0

                arg_blk = 256 if n_toks >= 131072 else 32
                n_blk = (n_toks + arg_blk - 1) // arg_blk
                arg_cs = np.zeros(n_blk + 1, dtype=np.int64)
                if n_toks > 0:
                    chunk_c = 262144 * arg_blk
                    p_cs = 0
                    b_i = 1
                    while p_cs < n_toks:
                        e_cs = min(n_toks, p_cs + chunk_c)
                        sub_c = cats_mm[p_cs:e_cs]
                        is_arg = (sub_c == 6) | (sub_c == 7)
                        m_c = len(is_arg)
                        fm_c = (m_c // arg_blk) * arg_blk
                        if fm_c > 0:
                            cnts = is_arg[:fm_c].reshape(-1, arg_blk).sum(axis=1, dtype=np.int64)
                            arg_cs[b_i : b_i + len(cnts)] = cnts
                            b_i += len(cnts)
                        if fm_c < m_c:
                            arg_cs[b_i] = int(is_arg[fm_c:].sum())
                            b_i += 1
                        p_cs = e_cs
                    np.cumsum(arg_cs, out=arg_cs)
                entry = {
                    "tag": tag,
                    "group": meta.get("group", "b"),
                    "weight_hint": float(meta.get("weight_hint", 1.0)),
                    "mean_dsir_w": mean_dsir_w,
                    "n_docs": n_docs,
                    "n_toks": n_toks,
                    "toks": toks_mm,
                    "cats": cats_mm,
                    "offs": offs_mm,
                    "doc_cdf": doc_cdf,
                    "arg_cs": arg_cs,
                    "arg_blk": arg_blk,
                    "wall_s": meta.get("wall_s", 0.0),
                    "n_skip_hold": meta.get("n_skip_hold", 0),
                    "n_skip_nothink": meta.get("n_skip_nothink", 0),
                    "n_skip_ust": meta.get("n_skip_ust", 0),
                    "n_dedup_down": meta.get("n_dedup_down", 0),
                }
                newly.append(entry)
            except Exception:
                continue

        if newly:
            with self._lock:
                for e in newly:
                    self._mounted[e["tag"]] = e
                    g = e["group"] if e["group"] in ("a", "b") else "b"
                    self._groups[g].append(e)
                for g in ("a", "b"):
                    if self._groups[g]:
                        w = np.asarray(
                            [max(1.0, float(x["n_toks"])) * max(0.1, float(x.get("mean_dsir_w", 1.0))) for x in self._groups[g]],
                            dtype=np.float64,
                        )
                        w /= max(1e-9, w.sum())
                        self._group_weights[g] = w
                self._recompute_probs_locked()
            if self.rank == 0 and self.log_fn:
                tot_a = sum(e["n_toks"] for e in self._groups["a"]) / 1e9
                tot_b = sum(e["n_toks"] for e in self._groups["b"]) / 1e9
                tot_sh = sum(e.get("n_skip_hold", 0) for e in self._mounted.values())
                tags_s = ", ".join(
                    f"{e['tag']}({e['n_docs']}d/{e['n_toks']/1e6:.1f}M/dsir={e['mean_dsir_w']:.2f}/{e['wall_s']:.0f}s)"
                    for e in newly
                )
                self.log_fn(
                    f"[extra] mounted {tags_s} | pool totals: A={tot_a:.2f}B B={tot_b:.2f}B "
                    f"skip_hold={tot_sh} probs={tuple(round(x, 3) for x in self._cached_probs)}"
                )

        return len(self._groups["a"]), len(self._groups["b"])

    def sample_bin(
        self,
        group: str,
        T: int,
        rng: np.random.Generator,
        orphan_damp: bool = True,
        orphan_prefix: int = 512,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Assemble a packed T-token bin `(ids_1d, cats_1d, elig_1d)` with DSIR doc weights & `prop_exact` windows."""
        with self._lock:
            shards = list(self._groups.get(group, ()))
            weights = self._group_weights.get(group, None)
        if not shards:
            return None

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        eff_orphan_pref = min(int(orphan_prefix), max(128, T // 16))
        pos = 0
        tries = 0
        while pos < T and tries < 24:
            tries += 1
            si = int(rng.choice(len(shards), p=weights)) if (weights is not None and len(shards) > 1) else 0
            sh = shards[si]
            cdf = sh.get("doc_cdf")
            if cdf is not None and len(cdf) == sh["n_docs"]:
                di = int(np.searchsorted(cdf, float(rng.random()), side="right"))
                if di >= sh["n_docs"]:
                    di = sh["n_docs"] - 1
            else:
                di = int(rng.integers(0, sh["n_docs"]))
            lo, hi = int(sh["offs"][di, 0]), int(sh["offs"][di, 1])
            dlen = hi - lo
            if dlen < 32:
                continue
            rem = T - pos
            if dlen <= rem:
                ids[pos : pos + dlen] = sh["toks"][lo:hi]
                cats[pos : pos + dlen] = sh["cats"][lo:hi]
                elig[pos : pos + dlen] = True
                pos += dlen
            else:
                if pos == 0 and rng.random() < 0.22:
                    off = 0
                elif "arg_cs" in sh:
                    off = sample_prop_exact_offset(
                        lo, dlen, rem, sh["arg_cs"], int(sh["arg_blk"]), rng, alpha=self.prop_exact_alpha
                    )
                else:
                    off = int(rng.integers(0, dlen - rem + 1))
                slo = lo + off
                shi = slo + rem
                ids[pos:T] = sh["toks"][slo:shi]
                wf = min(128, rem) if off > 0 else 0
                if wf < rem:
                    elig[pos + wf : T] = True
                    if orphan_damp and off > 0 and eff_orphan_pref > wf:
                        c_seg = np.array(sh["cats"][slo + wf : shi], dtype=np.uint8, copy=True)
                        damp_end = min(len(c_seg), eff_orphan_pref - wf)
                        if damp_end > 0:
                            pre = c_seg[:damp_end]
                            pre[pre == 7] = 9
                        cats[pos + wf : T] = c_seg
                    else:
                        cats[pos + wf : T] = sh["cats"][slo + wf : shi]
                pos = T
        if pos == 0:
            return None
        _pad_tail_2048(ids, pos, T, self.eos_id)
        self._bins_served[group] = self._bins_served.get(group, 0) + 1
        return ids, cats, elig

    def summary(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "mode": self.mode,
                "a_shards": len(self._groups["a"]),
                "b_shards": len(self._groups["b"]),
                "a_toks_B": round(sum(e["n_toks"] for e in self._groups["a"]) / 1e9, 3),
                "b_toks_B": round(sum(e["n_toks"] for e in self._groups["b"]) / 1e9, 3),
                "s1_probs": list(self.s1_probs),
                "s2_probs": list(self.s2_probs),
                "anneal_start": self.anneal_start,
                "anneal_end": self.anneal_end,
                "dsir_tau": self.dsir_tau,
                "antiloop_k": self.antiloop_k,
                "prop_exact_alpha": self.prop_exact_alpha,
                "holdout_repos_guarded": len(self.holdout_repos),
                "holdout_prompt_crcs_guarded": len(self.holdout_prompt_crcs),
                "skip_hold_total": int(sum(e.get("n_skip_hold", 0) for e in self._mounted.values())),
                "skip_nothink_total": int(sum(e.get("n_skip_nothink", 0) for e in self._mounted.values())),
                "skip_ust_total": int(sum(e.get("n_skip_ust", 0) for e in self._mounted.values())),
                "dedup_down_total": int(sum(e.get("n_dedup_down", 0) for e in self._mounted.values())),
                "bins_served_local": dict(self._bins_served),
            }

    def stop_and_cleanup(self):
        for p in self._procs:
            try:
                if p.poll() is None:
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                    except Exception:
                        p.terminate()
                    p.wait(timeout=3.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
                try:
                    p.wait(timeout=1.0)
                except Exception:
                    pass
        self._procs.clear()
        with self._lock:
            self._mounted.clear()
            self._groups = {"a": [], "b": []}
        if self.rank == 0 and self.out_dir and os.path.isdir(self.out_dir):
            try:
                shutil.rmtree(self.out_dir, ignore_errors=True)
            except Exception:
                pass
        self.out_dir = None


def _worker_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--gz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tok-json", required=True)
    ap.add_argument("--holdout-json", required=True)
    ap.add_argument("--ust-json", required=True)
    ap.add_argument("--group", default="b")
    ap.add_argument("--weight-hint", type=float, default=1.0)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--max-toks", type=int, default=150_000_000)
    ap.add_argument("--chunk-toks", type=int, default=20_000_000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--filter-resolved", type=int, default=0)
    ap.add_argument("--dsir-tau", type=float, default=0.30)
    ap.add_argument("--antiloop-k", type=int, default=3)
    ap.add_argument("--ntb-root", type=str, default="")
    args = ap.parse_args()
    _worker_convert_gz(
        gz_path=args.gz,
        out_dir=args.out_dir,
        tag=args.tag,
        tok_json_path=args.tok_json,
        holdout_json_path=args.holdout_json,
        ust_json_path=args.ust_json,
        group=args.group,
        weight_hint=args.weight_hint,
        max_docs=args.max_docs,
        max_toks=args.max_toks,
        chunk_toks=args.chunk_toks,
        n_threads=args.threads,
        filter_resolved=args.filter_resolved,
        dsir_tau=args.dsir_tau,
        antiloop_k=args.antiloop_k,
        ntb_root=args.ntb_root,
    )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_cli()
