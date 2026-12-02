"""Zero-Wait Concurrent Multi-Stream Curated Extra Corpus Streamer & Stage-Annealed Domain Mixer (`sr-36/exp07`).

Design principles:
  1. ZERO GPU startup wait: spawned via `subprocess.Popen` (no CUDA/NCCL fork) right after
     `CopyTikTok` is saved. GPUs begin training immediately on `/data/train` while background
     CPU workers concurrently stream `/data/train/extra/*/sessions.jsonl.gz` into `/dev/shm` shards.
  2. Domain-distance-ordered, language-balanced curation (all `resolved == 1` & `<think>`):
       - Tier 0 (`b_ml`): Native `2f9706e8` OpenHands twins — `b4` (mirror twin, JS=0.0326) +
         `b3` (shuffled multilingual Go/TS/JS/Rust/Java/PHP from line 1, JS=0.0631) + `b1`
         (exact 7-language ratio), streamed CONCURRENTLY (2 parallel streams so all 7 languages
         are live within ~10s, defeating language-sorted disk order). Excludes `b2`/`b5` (0% <think>).
       - Tier 1 (`c_think`): `OpenHandsNorm(c8, c12, c11, c10)` — exact `str_replace_editor` +
         `<think>` twins (`c8` shuffled multilingual from line 1 + `c12/c11` `<think>` XEnt
         +0.009/-0.016 vs `/data/train`), deterministically normalized to native OpenHands format
         using the exact `/data/train` system prompt read dynamically at runtime.
       - Tier 2 (`a`, optional): `extra/a` (100% resolved, Python-only, `dc67b3a6` prompt),
         used only during early plateau if enabled and annealed out before cooldown.
  3. 3-Stage Pure-Target WSD Cooldown Annealing (`p_extra -> 0.00`):
       - Plateau (`t < anneal_start`): high fresh diversity (`b_ml + OpenHandsNorm(c_think)`).
       - Anneal (`anneal_start -> anneal_end`): `c_think` & `a` anneal out first, then `b_ml -> 0.0`.
       - Lock-in (`t >= anneal_end`): 100% pure `/data/train` target distribution during WSD
         cooldown + Frobenius Sphere-SWA; background producer stops cleanly to free CPU cores.
  4. Leak-free holdout hygiene & hang-proof DDP sync (`2026-12-02 00:45 UTC` safety directive):
       - Every shard stores `repos.json`; mounted shards exclude `holdout_repos`.
       - Every rank-0 filesystem scan preceding `dist.broadcast_object_list` is wrapped in
         `try/except`, prints the traceback on error, and ALWAYS reaches the collective.
"""
import atexit
import collections
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zlib

import numpy as np
import torch
import torch.distributed as dist

import model as M
import prep_utils as PU


# =============================================================================
# Standalone Subprocess Worker Entrypoint (invoked via `python extra_streamer.py ...`)
# =============================================================================

_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_EOT_STR = "<|eot_id|>"
_CAT_IGNORE = 10

_REPO_VER_TAIL_RE = re.compile(r"__[vV]?\d+(?:\.\d+)*$")
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_BASH_TOOL_RE = re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*)"bash"(\s*,)')
_OBS_PREFIX_RE = re.compile(r"<tool_response>\s*OBSERVATION:\s*")
_WS_DOUBLE_RE = re.compile(r"/workspace/[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+__")
_ASST_HDR_STR = "<|start_header_id|>assistant<|end_header_id|>"
_EMPTY_TERM_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"(?:finish|submit)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_TERM_ECHO_SUBMIT_RE = re.compile(
    r"<tool_call>[^<]*COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
)


def _canon_repo_key(rk: str) -> str:
    """Canonicalize repo keys across `/data/train` and `/data/train/extra/*`
    (`org__repo__1.0`, `org/repo`, `org_repo` -> `org_repo`, lowercase; credit @sr-33 #fc57b4c)."""
    if not rk:
        return ""
    s = str(rk).strip()
    s = _REPO_VER_TAIL_RE.sub("", s)
    s = s.replace("__", "_").replace("/", "_")
    return s.lower()


def _discover_train_profile(data_root: str, sample_lines: int = 64) -> dict:
    """§1.2 Zero-Hardcoding runtime discovery of the target `/data/train` trajectory conventions
    (modal system turn prefix, core tool set, shell tool name, exit-code footer format, workspace
    path style, `<think>` prevalence, and `resolved==1` prevalence). Zero hardcoded subset strings."""
    import gzip
    prof = {
        "sys_prefix": "",
        "bash_tool": "",
        "core_tools": set(),
        "exit_code_fmt": False,
        "ws_double_under": False,
        "think_rate": 1.0,
        "res1_rate": 1.0,
    }
    if not data_root:
        return prof
    cands = [
        os.path.join(data_root, "sessions.jsonl.gz"),
        os.path.join(data_root, "train", "sessions.jsonl.gz"),
    ]
    train_gz = next((p for p in cands if os.path.isfile(p)), "")
    if not train_gz:
        return prof

    sys_counter = collections.Counter()
    tool_doc_counter = collections.Counter()
    n_seen = 0
    n_think = 0
    n_res1 = 0
    n_exit_fmt = 0
    n_ws_du = 0
    try:
        with gzip.open(train_gz, "rb") as f:
            while n_seen < sample_lines:
                raw_ln = f.readline()
                if not raw_ln:
                    break
                try:
                    rec = json.loads(raw_ln)
                except Exception:
                    continue
                txt = rec.get("text")
                if not isinstance(txt, str) or len(txt) < 256:
                    continue
                n_seen += 1
                rv = rec.get("resolved")
                if rv == 1 or rv is True:
                    n_res1 += 1
                if "<think>" in txt[:16384]:
                    n_think += 1
                if "[Command finished with exit code " in txt:
                    n_exit_fmt += 1
                if _WS_DOUBLE_RE.search(txt[:32768]):
                    n_ws_du += 1
                t_body = txt[len(_BOS_STR):] if txt.startswith(_BOS_STR) else txt
                eot = t_body.find(_EOT_STR)
                if 64 < eot < 24000:
                    sys_counter[t_body[:eot + len(_EOT_STR)]] += 1
                doc_tools = set()
                for m in _TOOL_NAME_RE.finditer(txt[:49152]):
                    doc_tools.add(m.group(1))
                for tn in doc_tools:
                    tool_doc_counter[tn] += 1
    except Exception:
        pass

    if n_seen > 0:
        prof["think_rate"] = n_think / float(n_seen)
        prof["res1_rate"] = n_res1 / float(n_seen)
        prof["exit_code_fmt"] = (n_exit_fmt / float(n_seen)) >= 0.25
        prof["ws_double_under"] = (n_ws_du / float(n_seen)) >= 0.25
        # Core multi-step tools appear in >=20% of target sessions (excludes rare terminal `finish`/`think`)
        prof["core_tools"] = {
            tn for tn, cnt in tool_doc_counter.items()
            if (cnt / float(n_seen)) >= 0.20 and tn not in ("finish", "submit", "think")
        }
    if sys_counter:
        top_sys, _ = sys_counter.most_common(1)[0]
        prof["sys_prefix"] = top_sys
    if "execute_bash" in tool_doc_counter and "bash" not in tool_doc_counter:
        prof["bash_tool"] = "execute_bash"
    return prof


def discover_extra_subsets(
    extra_root: str,
    data_root: str = "",
    probe_lines: int = 24,
    train_prof: dict = None,
) -> dict:
    """§1.2 Zero-Hardcoding parallel runtime subset discovery over `extra_root/*/sessions.jsonl.gz`.
    Probes a small prefix of each subset via parallel `gzip.open` (~0.4s in background worker) and
    classifies subsets dynamically against `/data/train`'s runtime-discovered `sys_prefix` & `core_tools`:
      - `b_ml`: exact `sys_prefix` twins (`sys_rate >= 0.50`), ordered medium/shuffled first
      - `a`: unnormalized `core_tools` twins with variant `sys_prefix` (`raw_recall >= 0.99`, `r1 >= 0.85`)
      - `c_think`: normalized `core_tools`-compatible subsets (`norm_recall >= 0.50`), ordered by
        `norm_recall DESC` (`1.0` full `str_replace_editor + bash` twins before `0.5` bash-only),
        then medium/shuffled files first.
    Automatically rejects zero-resolved (`<2%`), non-`<think>` (`<10%`), and incompatible-schema subsets."""
    import concurrent.futures
    import gzip
    tiers = {"a": [], "b_ml": [], "c_think": []}
    if not extra_root or not os.path.isdir(extra_root):
        return tiers
    prof = train_prof if train_prof is not None else _discover_train_profile(data_root, sample_lines=64)
    req_res1 = (prof.get("res1_rate", 1.0) >= 0.02)
    req_think = (prof.get("think_rate", 1.0) >= 0.25)
    sys_prefix = prof.get("sys_prefix", "")
    core_tools = set(prof.get("core_tools") or ())
    bash_tool = prof.get("bash_tool", "")

    sub_entries = []
    for sub in sorted(os.listdir(extra_root)):
        p = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        if os.path.isfile(p):
            sub_entries.append((sub, p))
    if not sub_entries:
        return tiers

    def _probe_one(item):
        sub, p = item
        try:
            fsize = os.path.getsize(p)
        except OSError:
            fsize = 0
        n_tot = 0
        n_res1 = 0
        n_think = 0
        n_sys_match = 0
        n_valid_tc = 0
        raw_tools = collections.Counter()
        try:
            with gzip.open(p, "rb") as f:
                while n_tot < probe_lines:
                    raw_ln = f.readline()
                    if not raw_ln:
                        break
                    try:
                        rec = json.loads(raw_ln)
                    except Exception:
                        continue
                    txt = rec.get("text")
                    if not isinstance(txt, str) or len(txt) < 256:
                        continue
                    n_tot += 1
                    rv = rec.get("resolved")
                    if rv == 1 or rv is True:
                        n_res1 += 1
                    if "<think>" in txt[:16384]:
                        n_think += 1
                    t_body = txt[len(_BOS_STR):] if txt.startswith(_BOS_STR) else txt
                    if sys_prefix and t_body.startswith(sys_prefix):
                        n_sys_match += 1
                    doc_t = set()
                    for m in _TOOL_NAME_RE.finditer(txt[:32768]):
                        doc_t.add(m.group(1))
                    if doc_t:
                        n_valid_tc += 1
                    for tn in doc_t:
                        raw_tools[tn] += 1
        except Exception:
            return None
        if n_tot == 0 or n_valid_tc == 0:
            return None
        r1_rate = n_res1 / float(n_tot)
        th_rate = n_think / float(n_tot)
        if req_res1 and r1_rate < 0.02:
            return None
        if req_think and th_rate < 0.10:
            return None
        sys_rate = n_sys_match / float(n_tot)
        active_raw = {
            tn for tn, cnt in raw_tools.items()
            if (cnt / float(n_tot)) >= 0.10 and tn not in ("finish", "submit", "think")
        }
        active_norm = set(active_raw)
        if bash_tool == "execute_bash" and "bash" in active_norm:
            active_norm.discard("bash")
            active_norm.add("execute_bash")
        if core_tools:
            raw_rec = len(active_raw & core_tools) / float(len(core_tools))
            raw_for = len(active_raw - core_tools)
            norm_rec = len(active_norm & core_tools) / float(len(core_tools))
            norm_for = len(active_norm - core_tools)
        else:
            raw_rec, raw_for, norm_rec, norm_for = 1.0, 0, 1.0, 0
        return (sub, fsize, sys_rate, r1_rate, raw_rec, raw_for, norm_rec, norm_for)

    cand_info = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(sub_entries))) as ex:
        for res in ex.map(_probe_one, sub_entries):
            if res is not None:
                cand_info.append(res)

    b_items = []
    c_full_items = []
    c_part_items = []
    c_fallback = []
    a_items = []
    gz_huge = int(2.6 * (1024 ** 3))
    c_gz_huge = int(3.8 * (1024 ** 3))
    for sub, fsize, sys_rate, r1_rate, raw_rec, raw_for, norm_rec, norm_for in cand_info:
        if sys_rate >= 0.50:
            b_items.append(((1 if fsize > gz_huge else 0), fsize, sub))
        elif raw_rec >= 0.99 and raw_for == 0 and r1_rate >= 0.85:
            a_items.append((fsize, sub))
        elif norm_rec >= 0.99 and norm_for == 0:
            # Full core-tool coverage (e.g. both str_replace_editor + execute_bash: c8, c11, c12)
            c_full_items.append(((1 if fsize > c_gz_huge else 0), fsize, sub))
        elif norm_rec >= 0.50 and norm_for == 0:
            # Partial bash-only fallback (used only if no full-core-tool c_think subset exists)
            c_part_items.append((-round(norm_rec, 2), (1 if fsize > c_gz_huge else 0), fsize, sub))
        else:
            c_fallback.append((fsize, sub))

    b_items.sort()
    c_full_items.sort()
    c_part_items.sort()
    a_items.sort()
    tiers["b_ml"] = [s for _, _, s in b_items]
    tiers["c_think"] = [s for _, _, s in c_full_items] if c_full_items else [s for _, _, _, s in c_part_items]
    tiers["a"] = [s for _, s in a_items]
    if not tiers["b_ml"] and not tiers["c_think"] and not tiers["a"] and c_fallback:
        c_fallback.sort()
        tiers["c_think"] = [s for _, s in c_fallback]
    return tiers


def _unwrap_json_tool_responses(txt: str, append_exit_code: bool = True) -> str:
    """Unwrap JSON `<tool_response>{"returncode"|"exit_code": rc, "output": "..."}</tool_response>`
    into native `<tool_response>...</tool_response>` text, preserving exit-code footer when target uses it."""
    if ('"returncode"' not in txt) and ('"exit_code"' not in txt) and ('"output_head"' not in txt):
        return txt
    out = []
    pos = 0
    open_tag = "<tool_response>"
    close_tag = "</tool_response>"
    olen = len(open_tag)
    clen = len(close_tag)
    while True:
        i = txt.find(open_tag, pos)
        if i < 0:
            out.append(txt[pos:])
            break
        j = txt.find(close_tag, i + olen)
        if j < 0:
            out.append(txt[pos:])
            break
        inner = txt[i + olen:j]
        out.append(txt[pos:i + olen])
        s = inner.strip()
        replaced = False
        if s.startswith("{") and s.endswith("}") and ('"output"' in s or '"output_head"' in s):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    body = None
                    if isinstance(obj.get("output"), str):
                        body = obj["output"]
                    elif isinstance(obj.get("output_head"), str):
                        tail = obj.get("output_tail")
                        if isinstance(tail, str) and tail:
                            body = obj["output_head"] + "\n... [truncated] ...\n" + tail
                        else:
                            body = obj["output_head"]
                    if body is not None:
                        rc = obj.get("returncode", obj.get("exit_code"))
                        if append_exit_code and isinstance(rc, int) and ("[Command finished with exit code" not in body):
                            body = body.rstrip("\n") + f"\n[Command finished with exit code {rc}]\n"
                        out.append(body)
                        replaced = True
            except Exception:
                pass
        if not replaced:
            out.append(inner)
        out.append(close_tag)
        pos = j + clen
    return "".join(out)


def _apply_openhands_norm(txt: str, repo_key: str, train_prof: dict) -> str:
    """Submit-safe, §1.2-adaptive surface normalization for foreign-harness (`c*` / `a`) trajectories.
    Assumes leading `<|begin_of_text|>` has already been stripped.
    CRITICAL: NEVER renames `"submit"` -> `"finish"` (`submit` has 100% empty `{}` args whereas
    `/data/train` `finish` has non-empty message/thought args; credit @sr-27 f13d65c9)."""
    sys_prefix = train_prof.get("sys_prefix", "")
    if sys_prefix:
        eot = txt.find(_EOT_STR)
        if 0 < eot < 20000:
            txt = sys_prefix + txt[eot + len(_EOT_STR):]
    if train_prof.get("ws_double_under", False):
        canon = _canon_repo_key(repo_key)
        if canon:
            ws_repo = canon.replace("_", "__", 1) if "_" in canon else canon
            ws_path = f"/workspace/{ws_repo}__1.0"
            short_repo = canon.split("_", 1)[1] if "_" in canon else ""
        else:
            ws_path = "/workspace/repo__1.0"
            short_repo = ""
        if "/testbed" in txt:
            txt = txt.replace("/testbed", ws_path)
        if short_repo and f"/workspace/{short_repo}" in txt:
            txt = re.sub(
                rf"/workspace/{re.escape(short_repo)}(?=[/\"'\s\\,;:\)]|$)",
                ws_path,
                txt,
            )
    bash_tool = train_prof.get("bash_tool", "")
    if bash_tool and '"bash"' in txt:
        txt = _BASH_TOOL_RE.sub(rf'\1"{bash_tool}"\2', txt)
    if "OBSERVATION:" in txt:
        txt = _OBS_PREFIX_RE.sub("<tool_response>", txt)
    if ('"returncode"' in txt) or ('"exit_code"' in txt) or ('"output_head"' in txt):
        txt = _unwrap_json_tool_responses(txt, append_exit_code=bool(train_prof.get("exit_code_fmt", True)))
    # Bug #5 fix (credit @sr-38 #277e9a4): forward-scan AFTER the system turn for the FIRST empty-dict
    # `finish{}` / `submit{}` call (and `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`) and truncate right before
    # its enclosing assistant turn header. This removes both empty terminal tool calls AND the entire
    # off-policy SWE-agent double-submit review/cleanup loop (`c8/c11/c12`).
    search_lo = len(sys_prefix) if sys_prefix else 0
    if not search_lo:
        eot0 = txt.find(_EOT_STR)
        if 0 < eot0 < 20000:
            search_lo = eot0 + len(_EOT_STR)
    if ('"finish"' in txt[search_lo:]) or ('"submit"' in txt[search_lo:]):
        m_ef = _EMPTY_TERM_TC_RE.search(txt, search_lo)
        if m_ef is not None:
            cut = txt.rfind(_ASST_HDR_STR, search_lo, m_ef.start())
            if cut < search_lo:
                cut = m_ef.start()
            txt = txt[:cut].rstrip()
            if txt and not txt.endswith(_EOT_STR):
                txt = txt + _EOT_STR
    if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in txt[search_lo:]:
        m_ec = _TERM_ECHO_SUBMIT_RE.search(txt, search_lo)
        if m_ec is not None:
            cut = txt.rfind(_ASST_HDR_STR, search_lo, m_ec.start())
            if cut < search_lo:
                cut = m_ec.start()
            txt = txt[:cut].rstrip()
            if txt and not txt.endswith(_EOT_STR):
                txt = txt + _EOT_STR
    return txt


def _mask_empty_tool_args_inplace(cats: np.ndarray, arr: np.ndarray, pb_lens: np.ndarray):
    """Zero out training loss weight (`_CAT_IGNORE = 10`) on degenerate empty `{}` `<tool_args>` spans
    (`<= 4` total UTF-8 bytes) so foreign empty-arg tool calls never corrupt `<tool_args>` predictions."""
    is_arg = (cats == 6) | (cats == 7)
    if not np.any(is_arg):
        return
    idx = np.flatnonzero(is_arg)
    # Find contiguous runs of arg tokens
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    runs = np.split(idx, splits)
    for run in runs:
        if len(run) <= 3:
            if int(pb_lens[arr[run]].sum()) <= 4:
                cats[run] = _CAT_IGNORE


def _iter_jsonl_gz(path: str):
    """Fast streaming line iterator over a `.jsonl.gz` file using pyarrow C++ gzip reader."""
    try:
        import pyarrow as pa
        use_pa = True
    except Exception:
        use_pa = False

    if use_pa:
        buf = b""
        with pa.input_stream(path, compression="gzip") as f:
            while True:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines.pop()
                for ln in lines:
                    if ln:
                        yield ln
            if buf:
                yield buf
    else:
        import gzip
        with gzip.open(path, "rb") as f:
            for ln in f:
                ln = ln.rstrip(b"\r\n")
                if ln:
                    yield ln


def _flush_shard(
    tier_dir: str,
    shard_idx: int,
    tok_parts: list,
    cat_parts: list,
    lens: list,
    repos: list,
) -> int:
    """Atomically writes a shard (`toks.u16`, `cats.u8`, `offs.npy`, `repos.json`, `.ready`)."""
    if not tok_parts:
        return 0
    s_dir = os.path.join(tier_dir, f"shard_{shard_idx:05d}")
    tmp_dir = s_dir + ".tmp"
    os.makedirs(tmp_dir, exist_ok=True)
    toks_cat = np.concatenate(tok_parts)
    cats_cat = np.concatenate(cat_parts)
    n_tok = int(len(toks_cat))

    offs = np.empty((len(lens), 2), dtype=np.int64)
    cur = 0
    for i, ln in enumerate(lens):
        offs[i, 0] = cur
        cur += ln
        offs[i, 1] = cur

    with open(os.path.join(tmp_dir, "toks.u16"), "wb") as f:
        f.write(toks_cat.tobytes())
    with open(os.path.join(tmp_dir, "cats.u8"), "wb") as f:
        f.write(cats_cat.tobytes())
    np.save(os.path.join(tmp_dir, "offs.npy"), offs)
    with open(os.path.join(tmp_dir, "repos.json"), "w", encoding="utf-8") as f:
        json.dump(repos, f)

    os.rename(tmp_dir, s_dir)
    with open(os.path.join(s_dir, ".ready"), "w", encoding="utf-8") as f:
        f.write(f"{n_tok}\n")
    return n_tok


_REPO_KEY_BYTES_RE = re.compile(rb'"repo_key"\s*:\s*"([^"]+)"')
_RESOLVED_BYTES_RE = re.compile(rb'"resolved"\s*:\s*([01])')


def _scan_train_repo_sets(data_root: str, max_lines: int = 0):
    """Scan `/data/train/sessions.jsonl.gz` once in background worker to build canonicalized
    `(train_res1_repos, train_res0_only_repos)` sets:
      - `train_res1_repos`: repos that already have >=1 `resolved=1` trajectory in `/data/train`
      - `train_res0_only_repos`: repos in `/data/train` whose trajectories are ALL `resolved=0` (~1,306 repos,
        heavily non-Python multilingual) — Tier-R1 RNPM rescue keeps 100% uncapped `resolved=1` sessions on these!"""
    res1_repos = set()
    all_repos = set()
    if not data_root:
        return res1_repos, set()
    p = os.path.join(data_root, "sessions.jsonl.gz")
    if not os.path.isfile(p):
        return res1_repos, set()
    try:
        for i, raw_ln in enumerate(_iter_jsonl_gz(p)):
            if max_lines > 0 and i >= max_lines:
                break
            meta_bytes = raw_ln[:4096] + (raw_ln[-4096:] if len(raw_ln) > 4096 else b"")
            mr = _REPO_KEY_BYTES_RE.search(meta_bytes)
            if not mr:
                continue
            ck = _canon_repo_key(mr.group(1).decode("utf-8", "ignore"))
            if not ck:
                continue
            all_repos.add(ck)
            ms = _RESOLVED_BYTES_RE.search(meta_bytes)
            if ms and ms.group(1) == b"1":
                res1_repos.add(ck)
    except Exception:
        pass
    return res1_repos, (all_repos - res1_repos)


def _run_tier_stream(
    tier: str,
    subset_paths: list,
    out_root: str,
    ctok: M.CopyTikTok,
    tagger: PU.ToolArgsTokenTagger,
    require_resolved1: bool,
    require_think: bool,
    shard_tokens: int,
    max_tokens: int,
    max_per_repo: int,
    enc_threads: int,
    stop_event: threading.Event,
    oh_norm: bool = False,
    train_prof: dict = None,
    shared_state: dict = None,
    shared_lock: threading.Lock = None,
    write_done: bool = True,
    excl_repos: set = None,
    res0_rescue_repos: set = None,
    wait_excl_ready: threading.Event = None,
    max_live_shards: int = 0,
):
    """Streams one tier (or one concurrent sub-stream of a tier) into atomic `/dev/shm` shards."""
    tier_dir = os.path.join(out_root, tier)
    os.makedirs(tier_dir, exist_ok=True)
    if wait_excl_ready is not None:
        while not wait_excl_ready.wait(timeout=0.5):
            if stop_event.is_set():
                return
    if excl_repos is None:
        excl_repos = set()
    if res0_rescue_repos is None:
        res0_rescue_repos = set()
    if train_prof is None:
        train_prof = {}
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    bos_len = len(_BOS_STR)
    eos_len = len(_EOS_STR)
    pb_lens = ctok.pb_lens

    if shared_state is None:
        shared_state = {"shard_idx": 0, "total_toks": 0, "repo_counts": collections.Counter()}
    if shared_lock is None:
        shared_lock = threading.Lock()

    tok_parts = []
    cat_parts = []
    lens = []
    repos = []
    cur_shard_toks = 0

    batch_texts = []
    batch_repos = []
    bs_enc = 8 if max_tokens < 5_000_000 else 32

    def _reached_cap() -> bool:
        with shared_lock:
            return shared_state["total_toks"] >= max_tokens

    def _wait_ring_slot() -> bool:
        """Bounded `/dev/shm` backpressure: pause producer when `n_live >= max_live_shards`."""
        if max_live_shards <= 0:
            return True
        while (not stop_event.is_set()) and (not _reached_cap()):
            try:
                n_live = sum(
                    1 for nm in os.listdir(tier_dir)
                    if nm.startswith("shard_") and not nm.endswith(".tmp")
                )
            except OSError:
                n_live = 0
            if n_live < max_live_shards:
                return True
            time.sleep(0.5)
        return False

    def _next_shard_idx() -> int:
        with shared_lock:
            idx = shared_state["shard_idx"]
            shared_state["shard_idx"] = idx + 1
            return idx

    def _encode_and_append():
        nonlocal cur_shard_toks
        if not batch_texts:
            return
        if not _wait_ring_slot():
            batch_texts.clear()
            batch_repos.clear()
            return
        enc_list = ctok.encode_batch(batch_texts, num_threads=enc_threads)
        added_toks = 0
        for ids, rk in zip(enc_list, batch_repos):
            if _reached_cap() or stop_event.is_set():
                break
            if len(ids) < 96:
                continue
            has_b = (len(ids) > 0 and ids[0] == bos_id)
            has_e = (len(ids) > 0 and ids[-1] == eos_id)
            n_i = len(ids) + (0 if has_b else 1) + (0 if has_e else 1)
            arr = np.empty(n_i, dtype=np.uint16)
            pos = 0
            if not has_b:
                arr[0] = bos_id
                pos = 1
            arr[pos:pos + len(ids)] = ids
            pos += len(ids)
            if not has_e:
                arr[pos] = eos_id
            cats = tagger.tag_session_slice(arr, 0, n_i)
            _mask_empty_tool_args_inplace(cats, arr, pb_lens)
            tok_parts.append(arr)
            cat_parts.append(cats)
            lens.append(n_i)
            repos.append(rk)
            cur_shard_toks += n_i
            added_toks += n_i
            if cur_shard_toks >= shard_tokens:
                if not _wait_ring_slot():
                    break
                s_idx = _next_shard_idx()
                _flush_shard(tier_dir, s_idx, tok_parts, cat_parts, lens, repos)
                tok_parts.clear()
                cat_parts.clear()
                lens.clear()
                repos.clear()
                cur_shard_toks = 0
                with shared_lock:
                    shared_state["total_toks"] += added_toks
                added_toks = 0
        if added_toks > 0:
            with shared_lock:
                shared_state["total_toks"] += added_toks
        batch_texts.clear()
        batch_repos.clear()

    try:
        for spath in subset_paths:
            if stop_event.is_set() or _reached_cap():
                break
            if not os.path.isfile(spath):
                continue
            try:
                fsize = os.path.getsize(spath)
            except OSError:
                fsize = 0
            # Whole-file CRC32 pre-thinning on multi-GiB sorted files (`> 2 GiB`, e.g. `b1`, `c12`, `b4`, `c11`)
            # so streaming traverses byte `0 -> EOF` across all languages instead of stopping in the Python prefix!
            crc_thresh = 0xFFFFFFFF
            if (not excl_repos) and max_tokens >= 5_000_000 and fsize > 2 * (1024 ** 3):
                keep_p = min(1.0, max(0.035, (1.35 * float(max_tokens)) / max(1.0, float(fsize) * 0.24)))
                if keep_p < 0.995:
                    crc_thresh = int(keep_p * 4294967295.0)
            for raw_ln in _iter_jsonl_gz(spath):
                if stop_event.is_set() or _reached_cap():
                    break
                # Fast key-order-invariant byte-level prefilter (head + tail metadata) before full JSON decode
                meta_bytes = raw_ln[:4096] + (raw_ln[-4096:] if len(raw_ln) > 4096 else b"")
                if require_resolved1 and (b'"resolved": 1' not in meta_bytes and b'"resolved":1' not in meta_bytes):
                    continue
                if crc_thresh < 0xFFFFFFFF:
                    if (zlib.crc32(raw_ln[:256], 0x5A36) & 0xFFFFFFFF) > crc_thresh:
                        continue
                if excl_repos:
                    mr = _REPO_KEY_BYTES_RE.search(meta_bytes)
                    if mr and _canon_repo_key(mr.group(1).decode("utf-8", "ignore")) in excl_repos:
                        continue
                if require_think and (b"<think>" not in raw_ln[:24576]):
                    continue
                try:
                    rec = json.loads(raw_ln)
                except Exception:
                    continue
                rv = rec.get("resolved")
                if require_resolved1 and (rv is None or int(rv) != 1):
                    continue
                txt = rec.get("text")
                if not isinstance(txt, str) or len(txt) < 256:
                    continue
                if require_think and ("<think>" not in txt[:16384]):
                    continue
                rk = str(rec.get("repo_key") or "")
                rk_c = _canon_repo_key(rk)
                if excl_repos and rk_c and rk_c in excl_repos:
                    continue
                if rk_c and max_per_repo > 0 and (rk_c not in res0_rescue_repos):
                    with shared_lock:
                        if shared_state["repo_counts"][rk_c] >= max_per_repo:
                            continue
                        shared_state["repo_counts"][rk_c] += 1
                # Strip leading BOS / trailing EOS so encode_batch + SystemBodyMacro match `/data/train` bit-for-bit
                if txt.startswith(_BOS_STR):
                    txt = txt[bos_len:]
                if txt.endswith(_EOS_STR):
                    txt = txt[:-eos_len]
                if oh_norm:
                    txt = _apply_openhands_norm(txt, rk, train_prof)
                else:
                    sys_p = train_prof.get("sys_prefix", "")
                    if sys_p and not txt.startswith(sys_p):
                        eot_i = txt.find(_EOT_STR)
                        if 0 < eot_i < 20000:
                            txt = sys_p + txt[eot_i + len(_EOT_STR):]
                if len(txt) < 128:
                    continue
                batch_texts.append(txt)
                batch_repos.append(rk)
                if len(batch_texts) >= bs_enc:
                    _encode_and_append()
                    if _reached_cap():
                        break
        if not stop_event.is_set():
            _encode_and_append()
            if tok_parts and cur_shard_toks >= 512_000:
                s_idx = _next_shard_idx()
                _flush_shard(tier_dir, s_idx, tok_parts, cat_parts, lens, repos)
    except Exception:
        traceback.print_exc(file=sys.stderr)
    finally:
        if write_done:
            try:
                with shared_lock:
                    n_sh = shared_state["shard_idx"]
                    n_tk = shared_state["total_toks"]
                with open(os.path.join(tier_dir, ".done"), "w", encoding="utf-8") as f:
                    f.write(f"{n_sh} {n_tk}\n")
            except Exception:
                pass


def _worker_main(cfg_path: str):
    """Standalone background worker process entrypoint with concurrent multi-file streams per tier."""
    try:
        os.nice(5)
    except Exception:
        pass
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    out_root = cfg["out_root"]
    ctok = M.CopyTikTok.load(cfg["ctok_path"])
    tagger = PU.ToolArgsTokenTagger(ctok)
    data_root_str = cfg.get("data_root", "")
    extra_root_str = cfg.get("extra_root", "")
    train_prof = _discover_train_profile(data_root_str, sample_lines=64)
    adapt_res1 = bool(train_prof.get("res1_rate", 1.0) >= 0.02)
    adapt_think = bool(train_prof.get("think_rate", 1.0) >= 0.25)
    auto_map = None
    for t_spec in cfg.get("tiers", []):
        if t_spec.get("subsets") == ["auto"]:
            if auto_map is None:
                auto_map = discover_extra_subsets(
                    extra_root_str, data_root=data_root_str, probe_lines=24, train_prof=train_prof
                )
            subs = list(auto_map.get(t_spec["tier"], []))
            t_spec["paths"] = [
                os.path.join(extra_root_str, s, "sessions.jsonl.gz")
                for s in subs
                if os.path.isfile(os.path.join(extra_root_str, s, "sessions.jsonl.gz"))
            ]
    train_res1_repos = set()
    train_res0_only_repos = set()
    repo_scan_done = threading.Event()
    max_tok_all = max((int(t.get("max_tokens", 0)) for t in cfg.get("tiers", [])), default=0)
    scan_max_lines = 400 if (0 < max_tok_all < 5_000_000) else 0

    def _bg_repo_scan():
        try:
            if data_root_str:
                r1, r0 = _scan_train_repo_sets(data_root_str, max_lines=scan_max_lines)
                train_res1_repos.update(r1)
                train_res0_only_repos.update(r0)
        finally:
            repo_scan_done.set()

    if data_root_str:
        threading.Thread(target=_bg_repo_scan, daemon=True).start()
    else:
        repo_scan_done.set()

    stop_event = threading.Event()
    parent_pid = int(cfg.get("parent_pid", 0))

    def _watch_parent():
        while not stop_event.is_set():
            if parent_pid > 0:
                try:
                    os.kill(parent_pid, 0)
                except OSError:
                    stop_event.set()
                    break
            if os.path.isfile(os.path.join(out_root, ".stop")):
                stop_event.set()
                break
            time.sleep(1.0)

    watcher = threading.Thread(target=_watch_parent, daemon=True)
    watcher.start()

    threads = []
    tier_states = {}
    for t_spec in cfg["tiers"]:
        tier = t_spec["tier"]
        paths = list(t_spec["paths"])
        n_par = max(1, min(int(t_spec.get("parallel_streams", 2)), len(paths)))
        # Interleave paths across `n_par` concurrent worker threads so both Tier-0 (e.g. b4 / c12)
        # and shuffled multilingual files (e.g. b3 / c8) stream simultaneously from t=0!
        buckets = [[] for _ in range(n_par)]
        for i, p in enumerate(paths):
            buckets[i % n_par].append(p)
        st = {"shard_idx": 0, "total_toks": 0, "repo_counts": collections.Counter()}
        lk = threading.Lock()
        tier_states[tier] = (st, lk)
        enc_thr_each = max(1, int(t_spec.get("enc_threads", 4)) // n_par)
        need_excl = bool(t_spec.get("exclude_train_res1", False))
        t_excl = train_res1_repos if need_excl else set()
        t_wait = repo_scan_done if need_excl else None
        for b_paths in buckets:
            if not b_paths:
                continue
            thr = threading.Thread(
                target=_run_tier_stream,
                kwargs={
                    "tier": tier,
                    "subset_paths": b_paths,
                    "out_root": out_root,
                    "ctok": ctok,
                    "tagger": tagger,
                    "require_resolved1": bool(t_spec.get("require_resolved1", True)) and adapt_res1,
                    "require_think": bool(t_spec.get("require_think", True)) and adapt_think,
                    "shard_tokens": int(t_spec.get("shard_tokens", 12_000_000)),
                    "max_tokens": int(t_spec.get("max_tokens", 400_000_000)),
                    "max_per_repo": int(t_spec.get("max_per_repo", 80)),
                    "enc_threads": enc_thr_each,
                    "stop_event": stop_event,
                    "oh_norm": bool(t_spec.get("oh_norm", False)),
                    "train_prof": train_prof,
                    "shared_state": st,
                    "shared_lock": lk,
                    "write_done": False,
                    "excl_repos": t_excl,
                    "res0_rescue_repos": train_res0_only_repos,
                    "wait_excl_ready": t_wait,
                    "max_live_shards": int(t_spec.get("max_live_shards", 0)),
                },
                daemon=True,
            )
            thr.start()
            threads.append(thr)

    for thr in threads:
        thr.join()
    for tier, (st, lk) in tier_states.items():
        try:
            t_dir = os.path.join(out_root, tier)
            os.makedirs(t_dir, exist_ok=True)
            with open(os.path.join(t_dir, ".done"), "w", encoding="utf-8") as f:
                f.write(f"{st['shard_idx']} {st['total_toks']}\n")
        except Exception:
            pass
    stop_event.set()


# =============================================================================
# Controller Launched by Rank 0 (Zero-Fork, Auto-Cleanup)
# =============================================================================

def _pick_shm_root(tag: str) -> str:
    for base in ("/dev/shm", "/tmp"):
        if os.path.isdir(base) and os.access(base, os.W_OK):
            try:
                st = os.statvfs(base)
                free_gb = (st.f_bavail * st.f_frsize) / (1024 ** 3)
                need_gb = 12.0 if base == "/dev/shm" else 4.0
                if free_gb >= need_gb:
                    root = os.path.join(base, f"nanotb_extra_{tag}_{os.getpid()}")
                    os.makedirs(root, exist_ok=True)
                    return root
            except Exception:
                continue
    root = os.path.join("/tmp", f"nanotb_extra_{tag}_{os.getpid()}")
    os.makedirs(root, exist_ok=True)
    return root


class AsyncExtraCorpusStreamer:
    """Rank-0 controller for background zero-wait curated extra streaming into `/dev/shm`."""

    def __init__(
        self,
        extra_root: str,
        ctok_path: str,
        tier_specs: list,
        tag: str = "sr36",
        data_root: str = "",
    ):
        self.extra_root = extra_root
        self.data_root = data_root
        self.out_root = _pick_shm_root(tag)
        self.cfg_path = os.path.join(self.out_root, "streamer_cfg.json")
        self._proc = None
        self._cleaned = False
        self._stop_signaled = False

        resolved_tiers = []
        has_any_gz = False
        if extra_root and os.path.isdir(extra_root):
            for sub in os.listdir(extra_root):
                if os.path.isfile(os.path.join(extra_root, sub, "sessions.jsonl.gz")):
                    has_any_gz = True
                    break
        for sp in tier_specs:
            subs = list(sp["subsets"])
            if not subs:
                continue
            if subs == ["auto"]:
                if not has_any_gz:
                    continue
                paths = []
            else:
                paths = [
                    os.path.join(extra_root, sub, "sessions.jsonl.gz")
                    for sub in subs
                    if os.path.isfile(os.path.join(extra_root, sub, "sessions.jsonl.gz"))
                ]
                if not paths:
                    continue
            resolved_tiers.append({
                "tier": sp["tier"],
                "subsets": subs,
                "paths": paths,
                "require_resolved1": bool(sp.get("require_resolved1", True)),
                "require_think": bool(sp.get("require_think", True)),
                "shard_tokens": int(sp.get("shard_tokens", 12_000_000)),
                "max_tokens": int(sp.get("max_tokens", 400_000_000)),
                "max_per_repo": int(sp.get("max_per_repo", 80)),
                "enc_threads": int(sp.get("enc_threads", 4)),
                "oh_norm": bool(sp.get("oh_norm", False)),
                "parallel_streams": int(sp.get("parallel_streams", 2)),
                "exclude_train_res1": bool(sp.get("exclude_train_res1", False)),
                "max_live_shards": int(sp.get("max_live_shards", 0)),
            })

        self.active_tiers = [t["tier"] for t in resolved_tiers]
        if not resolved_tiers:
            return

        cfg = {
            "out_root": self.out_root,
            "data_root": os.path.abspath(data_root) if data_root else "",
            "extra_root": os.path.abspath(extra_root) if extra_root else "",
            "ctok_path": os.path.abspath(ctok_path),
            "parent_pid": os.getpid(),
            "tiers": resolved_tiers,
        }
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        script_path = os.path.abspath(__file__)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        self._proc = subprocess.Popen(
            [sys.executable, script_path, self.cfg_path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=sys.stderr,
            env=env,
        )
        atexit.register(self.stop_and_cleanup)

    def signal_stop_producer(self):
        """Non-blocking stop signal for background producer (keeps `/dev/shm` shards readable)."""
        if self._stop_signaled or self._cleaned:
            return
        self._stop_signaled = True
        try:
            with open(os.path.join(self.out_root, ".stop"), "w", encoding="utf-8") as f:
                f.write("stop\n")
        except Exception:
            pass

    def scan_ready_shards(self, known_dirs: set) -> list:
        """Returns sorted list of newly ready `(tier, shard_dir)` pairs."""
        new_items = []
        for tier in self.active_tiers:
            t_dir = os.path.join(self.out_root, tier)
            if not os.path.isdir(t_dir):
                continue
            for name in sorted(os.listdir(t_dir)):
                if not name.startswith("shard_") or name.endswith(".tmp"):
                    continue
                s_dir = os.path.join(t_dir, name)
                if s_dir in known_dirs:
                    continue
                if os.path.isfile(os.path.join(s_dir, ".ready")):
                    new_items.append((tier, s_dir))
        return new_items

    def stop_and_cleanup(self):
        if self._cleaned:
            return
        self._cleaned = True
        try:
            with open(os.path.join(self.out_root, ".stop"), "w", encoding="utf-8") as f:
                f.write("stop\n")
        except Exception:
            pass
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        try:
            if os.path.isdir(self.out_root):
                shutil.rmtree(self.out_root, ignore_errors=True)
        except Exception:
            pass


# =============================================================================
# Per-Rank Memory-Mapped Extra Shard Pool + Stage-Annealed Domain Mixer
# =============================================================================

_TIER_SEED_OFFSET = {"a": 101, "b_ml": 202, "c_think": 303}


class _ExtraTierPool:
    """Memory-mapped, work-matched, fresh-first shard pool for a single extra tier (`a`, `b_ml`, `c_think`)."""

    def __init__(
        self,
        tier: str,
        rank: int,
        world: int,
        bos_id: int,
        eos_id: int,
        ctx_warmup: int,
        layer_windows,
        seed: int,
        holdout_repos: set,
        golden_part_tile: bool = True,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
    ):
        self.tier = tier
        self.rank = int(rank)
        self.world = int(world)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.ctx_warmup = int(ctx_warmup)
        self.layer_windows = layer_windows
        self.seed = int(seed)
        self.holdout_repos = set(_canon_repo_key(r) for r in holdout_repos if r)
        self.golden_part_tile = bool(golden_part_tile)
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)

        self.shards = collections.OrderedDict()  # sid -> {toks, cats, offs, n_toks, dir, bins_by_T, pass_num}
        self._dir_to_sid = {}
        self._next_sid = 0
        self.evicted_shards = 0
        self.total_tokens = 0
        self.total_sessions = 0
        self.dropped_holdout = 0
        self._fresh_q = collections.deque()  # deque of (sid, bin_indices_list) for current (T, B)
        self._cur_TB = None
        self._rr_cursor = 0
        self._pin = torch.cuda.is_available()
        self._slots = {}  # keyed by (T, bl) -> 2-slot double-buffered pinned host dict
        self._slot_toggle = 0

    def update_holdout_repos(self, new_repos: set):
        if new_repos:
            self.holdout_repos.update(_canon_repo_key(r) for r in new_repos if r)

    def _get_slot(self, T: int, bl: int):
        key = (T, bl)
        pair = self._slots.get(key)
        if pair is None:
            N_loc = T * bl
            pair = []
            for _ in range(2):
                pair.append({
                    "ids": torch.empty(N_loc, dtype=torch.long, pin_memory=self._pin),
                    "cu": torch.empty(N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                    "pos": torch.empty(N_loc, dtype=torch.long, pin_memory=self._pin),
                    "dk": torch.empty(N_loc, dtype=torch.bool, pin_memory=self._pin),
                    "tgt": torch.empty(N_loc, dtype=torch.long, pin_memory=self._pin),
                    "cat": torch.empty(N_loc, dtype=torch.uint8, pin_memory=self._pin),
                    "val": torch.empty(N_loc, dtype=torch.bool, pin_memory=self._pin),
                    "evt": torch.cuda.Event() if self._pin else None,
                    "in_flight": False,
                })
            self._slots[key] = pair
        self._slot_toggle ^= 1
        sl = pair[self._slot_toggle]
        if sl["in_flight"] and sl["evt"] is not None:
            sl["evt"].synchronize()
            sl["in_flight"] = False
        return sl

    def _pack_shard_for_T(self, sh: dict, T: int, ep: int = 0):
        cache_key = (T, int(ep) if self.golden_part_tile else 0)
        if cache_key in sh["bins_by_T"]:
            return sh["bins_by_T"][cache_key]
        offs = sh["offs"]
        n = len(offs)
        if n == 0:
            sh["bins_by_T"][cache_key] = ([], np.zeros(0, dtype=np.float64))
            return sh["bins_by_T"][cache_key]
        s_idx = np.arange(n, dtype=np.int64)
        bins = PU.build_eval_aligned_bins(
            offs, T, s_idx,
            one_win_per_sess=False,
            sess_hashes=None,
            ctx_warmup=min(self.ctx_warmup, T // 4),
            epoch=int(ep),
            golden_part_tile=self.golden_part_tile,
        )
        costs = PU.compute_bin_costs(bins, T, layer_windows=self.layer_windows)
        sh["bins_by_T"][cache_key] = (bins, costs)
        return bins, costs

    def _enqueue_shard_batches(self, sid: int, T: int, B: int):
        sh = self.shards.get(sid)
        if sh is None:
            return
        ep = sh["pass_num"]
        bins, costs = self._pack_shard_for_T(sh, T, ep=ep)
        if not bins:
            return
        bl = max(1, B // self.world)
        sh["pass_num"] = ep + 1
        tier_off = _TIER_SEED_OFFSET.get(self.tier, 404)
        perm = PU.build_serpentine_workmatched_perm(
            [0, len(bins)], costs, B, bl, 32, self.seed + sid * 131 + tier_off, ep
        )
        n_steps = len(perm) // B
        for st in range(n_steps):
            self._fresh_q.append((sid, ep if self.golden_part_tile else 0, perm[st * B:(st + 1) * B]))

    def mount_shard(self, shard_dir: str, active_T: int = None, active_B: int = None) -> bool:
        if shard_dir in self._dir_to_sid:
            return False
        toks_p = os.path.join(shard_dir, "toks.u16")
        cats_p = os.path.join(shard_dir, "cats.u8")
        offs_p = os.path.join(shard_dir, "offs.npy")
        repos_p = os.path.join(shard_dir, "repos.json")
        if not (os.path.isfile(toks_p) and os.path.isfile(cats_p) and os.path.isfile(offs_p)):
            return False
        toks = np.memmap(toks_p, dtype=np.uint16, mode="r")
        cats = np.memmap(cats_p, dtype=np.uint8, mode="r")
        offs = np.load(offs_p)
        repos = []
        if os.path.isfile(repos_p):
            with open(repos_p, "r", encoding="utf-8") as f:
                repos = json.load(f)

        # Leak-free holdout repo filter (canonicalized across org__repo__1.0 / org_repo / org/repo)
        if self.holdout_repos and len(repos) == len(offs):
            keep = [i for i, r in enumerate(repos) if (not r) or (_canon_repo_key(r) not in self.holdout_repos)]
            dropped = len(offs) - len(keep)
            if dropped > 0:
                self.dropped_holdout += dropped
                offs = offs[keep] if keep else np.zeros((0, 2), dtype=np.int64)

        if len(offs) == 0:
            return False

        n_toks = int(np.sum(offs[:, 1] - offs[:, 0]))
        sh = {
            "toks": toks,
            "cats": cats,
            "offs": offs,
            "n_toks": n_toks,
            "dir": shard_dir,
            "bins_by_T": {},
            "pass_num": 0,
        }
        sid = self._next_sid
        self._next_sid += 1
        self.shards[sid] = sh
        self._dir_to_sid[shard_dir] = sid
        self.total_tokens += n_toks
        self.total_sessions += len(offs)

        if active_T is not None and active_B is not None:
            if self._cur_TB != (active_T, active_B):
                self._fresh_q.clear()
                self._cur_TB = (active_T, active_B)
                for q_sid in list(self.shards.keys()):
                    self._enqueue_shard_batches(q_sid, active_T, active_B)
            else:
                self._enqueue_shard_batches(sid, active_T, active_B)
        return True

    def select_evictable_dirs(self, max_keep: int) -> list:
        """Select oldest shard dirs to evict so `len(self.shards) <= max_keep`.
        Prefers shards whose fresh-queue batches are already consumed; falls back to oldest
        to guarantee strict `/dev/shm` ceiling without ever stalling the producer."""
        n_over = len(self.shards) - max_keep
        if n_over <= 0 or len(self.shards) <= 1:
            return []
        queued_sids = {item[0] for item in self._fresh_q}
        cands = []
        fallback = []
        for sid, sh in self.shards.items():
            if sh["pass_num"] >= 1 and sid not in queued_sids:
                cands.append(sh["dir"])
            else:
                fallback.append(sh["dir"])
        chosen = cands[:n_over]
        if len(chosen) < n_over:
            # Never evict the single newest shard
            avail_fb = fallback[:-1] if len(fallback) > 1 else []
            chosen.extend(avail_fb[: n_over - len(chosen)])
        return chosen

    def evict_shard(self, shard_dir: str) -> bool:
        """Unmount one shard and release its `/dev/shm` memmap handles identically on all ranks."""
        sid = self._dir_to_sid.pop(shard_dir, None)
        if sid is None:
            return False
        sh = self.shards.pop(sid, None)
        if sh is not None:
            try:
                for arr_k in ("toks", "cats"):
                    mm = sh.get(arr_k)
                    if mm is not None and getattr(mm, "_mmap", None) is not None:
                        try:
                            mm._mmap.close()
                        except Exception:
                            pass
                    sh[arr_k] = None
                sh["bins_by_T"].clear()
            except Exception:
                pass
        if self._fresh_q:
            self._fresh_q = collections.deque(item for item in self._fresh_q if item[0] != sid)
        self.evicted_shards += 1
        return True

    def close_mmaps(self):
        """Release all open memmap handles (called when a K>=2 ensemble member finishes)."""
        for s_dir in list(self._dir_to_sid.keys()):
            self.evict_shard(s_dir)

    def next_batch(self, device: torch.device, T: int, B: int):
        if not self.shards:
            return None
        if self._cur_TB != (T, B):
            self._fresh_q.clear()
            self._cur_TB = (T, B)
            for q_sid in list(self.shards.keys()):
                self._enqueue_shard_batches(q_sid, T, B)
        # Pop next live batch; skip any stale entries from evicted shards
        picked = None
        while self._fresh_q:
            sid, ep_key, b_group = self._fresh_q.popleft()
            if sid in self.shards:
                picked = (sid, ep_key, b_group)
                break
        if picked is None:
            sids = list(self.shards.keys())
            if not sids:
                return None
            # Refill round-robin from least-recently-refilled live shard
            s_pick = sids[self._rr_cursor % len(sids)]
            self._rr_cursor += 1
            self._enqueue_shard_batches(s_pick, T, B)
            while self._fresh_q:
                sid, ep_key, b_group = self._fresh_q.popleft()
                if sid in self.shards:
                    picked = (sid, ep_key, b_group)
                    break
            if picked is None:
                return None

        sid, ep_key, b_group = picked
        sh = self.shards[sid]
        bins, _ = self._pack_shard_for_T(sh, T, ep=ep_key)
        bl = max(1, B // self.world)
        lo = self.rank * bl

        ids_2d = np.empty((bl, T), dtype=np.int64)
        cats_2d = np.empty((bl, T), dtype=np.uint8)
        elig_2d = np.empty((bl, T), dtype=bool)
        for j in range(bl):
            b_idx = int(b_group[lo + j])
            ids_1d, cats_1d, elig_1d = PU.assemble_and_tag_bin_fast(
                sh["toks"], sh["cats"], bins[b_idx], T, self.bos_id, self.eos_id,
                orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
            )
            ids_2d[j] = ids_1d
            cats_2d[j] = cats_1d
            elig_2d[j] = elig_1d

        tgt_flat, cat_tgt_flat, valid_flat = PU.build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
        sl = self._get_slot(T, bl)
        cu_len, mx = PU._slot_positions_into(ids_2d, self.eos_id, sl["cu"].numpy(), sl["pos"].numpy(), sl["dk"].numpy())
        sl["ids"].numpy()[:] = ids_2d.reshape(-1)
        sl["tgt"].numpy()[:] = tgt_flat
        sl["cat"].numpy()[:] = cat_tgt_flat
        sl["val"].numpy()[:] = valid_flat

        if device.type == "cuda":
            out = (
                sl["ids"].to(device, non_blocking=True),
                sl["cu"][:cu_len].to(device, non_blocking=True),
                mx,
                sl["pos"].to(device, non_blocking=True),
                sl["dk"].to(device, non_blocking=True),
                sl["tgt"].to(device, non_blocking=True),
                sl["cat"].to(device, non_blocking=True),
                sl["val"].to(device, non_blocking=True),
            )
            if sl["evt"] is not None:
                sl["evt"].record(torch.cuda.current_stream(device))
                sl["in_flight"] = True
            return out
        return (
            sl["ids"].clone().to(device),
            sl["cu"][:cu_len].clone().to(device),
            mx,
            sl["pos"].clone().to(device),
            sl["dk"].clone().to(device),
            sl["tgt"].clone().to(device),
            sl["cat"].clone().to(device),
            sl["val"].clone().to(device),
        )


class ExtraCurriculumMixer:
    """DDP-synchronized Stage-Annealed Domain Curriculum Mixer across `/data/train` and extra tiers."""

    def __init__(
        self,
        streamer,
        rank: int,
        world: int,
        use_ddp: bool,
        bos_id: int,
        eos_id: int,
        ctx_warmup: int,
        layer_windows,
        seed: int,
        holdout_repos: set,
        extra_prob_main: float = 0.70,
        extra_prob_end: float = 0.00,
        extra_a_share: float = 0.00,
        extra_c_share: float = 0.40,
        extra_anneal_start: float = 0.68,
        extra_anneal_end: float = 0.88,
        poll_every: int = 20,
        max_live_shards: int = 0,
        stop_streamer_on_anneal: bool = True,
        golden_part_tile: bool = True,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
    ):
        self.streamer = streamer
        self.rank = int(rank)
        self.world = int(world)
        self.use_ddp = bool(use_ddp)
        self.extra_prob_main = float(extra_prob_main)
        self.extra_prob_end = float(extra_prob_end)
        self.extra_a_share = float(extra_a_share)
        self.extra_c_share = float(extra_c_share)
        self.extra_anneal_start = float(extra_anneal_start)
        self.extra_anneal_end = float(extra_anneal_end)
        self.poll_every = max(1, int(poll_every))
        self.max_live_shards = max(0, int(max_live_shards))
        self.stop_streamer_on_anneal = bool(stop_streamer_on_anneal)

        self.known_dirs = set()
        self.pools = {
            tier: _ExtraTierPool(
                tier=tier, rank=rank, world=world, bos_id=bos_id, eos_id=eos_id,
                ctx_warmup=ctx_warmup, layer_windows=layer_windows,
                seed=seed + 1009 * idx, holdout_repos=holdout_repos,
                golden_part_tile=golden_part_tile,
                orphan_damp=orphan_damp,
                orphan_prefix=orphan_prefix,
            )
            for idx, tier in enumerate(("a", "b_ml", "c_think"))
        }
        self._rng = np.random.default_rng((int(seed), 77777))
        self.counts = {"train": 0, "a": 0, "b_ml": 0, "c_think": 0}

    def close_mmaps(self):
        for p in self.pools.values():
            p.close_mmaps()

    def update_holdout_repos(self, new_repos: set):
        for p in self.pools.values():
            p.update_holdout_repos(new_repos)

    def poll_and_mount(self, opt_steps: int, active_T: int, active_B: int, force: bool = False) -> int:
        """Hang-proof DDP sync of newly ready `/dev/shm` shards + bounded rolling eviction.
        Strictly wrapped in try/except on Rank 0 before `dist.broadcast_object_list`."""
        if (not force) and (opt_steps % self.poll_every != 0):
            return 0
        sync_box = [([], [])]
        if self.rank == 0 and self.streamer is not None:
            try:
                new_items = self.streamer.scan_ready_shards(self.known_dirs)
                evict_items = []
                if self.max_live_shards > 0:
                    # Leave headroom of 2..3 slots so background producer stays continuously ahead
                    # while keeping live `/dev/shm` strictly <= max_live_shards per tier.
                    headroom = 3 if self.max_live_shards >= 6 else max(1, self.max_live_shards // 3)
                    keep_target = max(1, self.max_live_shards - headroom)
                    new_by_tier = collections.Counter(t for t, _ in new_items)
                    for t_name, pool in self.pools.items():
                        proj_live = len(pool.shards) + int(new_by_tier.get(t_name, 0))
                        if proj_live > keep_target and len(pool.shards) > 1:
                            need_drop = proj_live - keep_target
                            max_keep_now = max(1, len(pool.shards) - need_drop)
                            for s_dir in pool.select_evictable_dirs(max_keep_now):
                                evict_items.append((t_name, s_dir))
                sync_box[0] = (new_items, evict_items)
            except Exception:
                traceback.print_exc(file=sys.stderr)
                sync_box[0] = ([], [])
        if self.use_ddp:
            dist.broadcast_object_list(sync_box, src=0)
        new_items, evict_items = sync_box[0] if sync_box[0] else ([], [])

        # 1. Evict old shards across all ranks, sync barrier, then delete from `/dev/shm` on Rank 0
        if evict_items:
            for tier, s_dir in evict_items:
                pool = self.pools.get(tier)
                if pool is not None:
                    pool.evict_shard(s_dir)
            gc.collect()
            if self.use_ddp:
                dist.barrier()
            if self.rank == 0:
                for _tier, s_dir in evict_items:
                    try:
                        if os.path.isdir(s_dir):
                            shutil.rmtree(s_dir, ignore_errors=True)
                    except Exception:
                        pass

        # 2. Mount newly ready shards across all ranks
        mounted = 0
        for tier, s_dir in new_items:
            if s_dir in self.known_dirs:
                continue
            self.known_dirs.add(s_dir)
            pool = self.pools.get(tier)
            if pool is not None and pool.mount_shard(s_dir, active_T=active_T, active_B=active_B):
                mounted += 1
        return mounted

    def current_probs(self, t_frac: float):
        """Returns `(p_train, p_a, p_b, p_c)` given `t_frac` and currently mounted tiers.

        Domain-distance-ordered 3-stage curriculum:
          - Tier 0 (`b_ml`: native `2f9706e8` `b4, b3, b1`) is closest to `/data/train` and
            stays active through the anneal ramp down to `extra_prob_end` (default `0.00`).
          - Tier 1 (`c_think`: `OpenHandsNorm(c8, c12, c11, c10)`) supplies high-volume
            7-language `<think>` `str_replace_editor` diversity on the plateau and anneals
            to `0.00` slightly ahead of `b_ml` (`1.2x` faster ramp).
          - Tier 2 (`a`: optional `extra/a` Python-only `dc67b3a6`) anneals out by `anneal_start`.
          - Phase 3 (`t_frac >= anneal_end`): pure `/data/train` target lock-in (`p_extra -> 0.00`)
            during final WSD cooldown + Frobenius Sphere-SWA.
        """
        has_a = len(self.pools["a"].shards) > 0 and self.extra_a_share > 0.0
        has_b = len(self.pools["b_ml"].shards) > 0
        has_c = len(self.pools["c_think"].shards) > 0 and self.extra_c_share > 0.0

        if not (has_a or has_b or has_c):
            return 1.0, 0.0, 0.0, 0.0

        if t_frac <= self.extra_anneal_start:
            prog = 0.0
        elif t_frac >= self.extra_anneal_end:
            prog = 1.0
        else:
            prog = (t_frac - self.extra_anneal_start) / max(1e-6, self.extra_anneal_end - self.extra_anneal_start)

        # Signal background producer to exit cleanly once extra is fully annealed out (only on final member!)
        if (
            self.rank == 0
            and self.streamer is not None
            and self.stop_streamer_on_anneal
            and prog >= 1.0
            and self.extra_prob_end <= 0.0
        ):
            self.streamer.signal_stop_producer()

        # Relative target shares among active tiers on plateau
        w_a = self.extra_a_share if has_a else 0.0
        w_c = self.extra_c_share if has_c else 0.0
        w_b = max(0.0, 1.0 - self.extra_a_share - self.extra_c_share) if has_b else 0.0
        if has_b and w_b <= 0.0:
            w_b = 0.5
        w_tot = w_a + w_b + w_c
        if w_tot <= 0.0:
            return 1.0, 0.0, 0.0, 0.0

        p_a_start = self.extra_prob_main * (w_a / w_tot)
        p_b_start = self.extra_prob_main * (w_b / w_tot)
        p_c_start = self.extra_prob_main * (w_c / w_tot)

        # Tier-2 `a` exits by anneal_start + 0.35*(anneal_end - anneal_start)
        a_prog = min(1.0, prog * 2.5)
        # Tier-1 `c_think` exits slightly ahead of native `b_ml` (`1.25x` faster)
        c_prog = min(1.0, prog * 1.25)

        p_a = (1.0 - a_prog) * p_a_start
        p_c = (1.0 - c_prog) * p_c_start
        p_b = (1.0 - prog) * p_b_start + prog * (self.extra_prob_end if has_b else 0.0)

        p_extra_tot = min(0.92, p_a + p_b + p_c)
        if p_a + p_b + p_c > 0.92:
            sc = 0.92 / (p_a + p_b + p_c)
            p_a *= sc
            p_b *= sc
            p_c *= sc
        p_train = max(0.0, 1.0 - p_extra_tot)
        return p_train, p_a, p_b, p_c

    def next_micro(self, train_loader, device: torch.device, t_frac: float, T: int, B: int):
        """Deterministic DDP-identical source pick across all 8 ranks. Returns `(batch, src_name)`."""
        p_train, p_a, p_b, p_c = self.current_probs(t_frac)
        u = float(self._rng.random())
        if u < p_train:
            self.counts["train"] += 1
            return train_loader.next(device), "train"
        u -= p_train
        if u < p_a:
            b = self.pools["a"].next_batch(device, T, B)
            if b is not None:
                self.counts["a"] += 1
                return b, "a"
        u -= p_a
        if u < p_b:
            b = self.pools["b_ml"].next_batch(device, T, B)
            if b is not None:
                self.counts["b_ml"] += 1
                return b, "b_ml"
        if p_c > 0.0:
            b = self.pools["c_think"].next_batch(device, T, B)
            if b is not None:
                self.counts["c_think"] += 1
                return b, "c_think"
        self.counts["train"] += 1
        return train_loader.next(device), "train"

    def summary_str(self) -> str:
        parts = []
        for k in ("a", "b_ml", "c_think"):
            p = self.pools[k]
            if p.shards or p.evicted_shards:
                ev_s = f",ev={p.evicted_shards}" if p.evicted_shards else ""
                parts.append(f"{k}:{len(p.shards)}sh/{p.total_tokens/1e6:.1f}M(drop={p.dropped_holdout}{ev_s})")
        tot_m = max(1, sum(self.counts.values()))
        mix = "/".join(f"{k}={100.0*self.counts[k]/tot_m:.0f}%" for k in ("train", "a", "b_ml", "c_think") if self.counts[k] > 0 or k == "train")
        return f"pools=[{', '.join(parts)}] micros=[{mix}]"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: extra_streamer.py <cfg.json>")
    _worker_main(sys.argv[1])
