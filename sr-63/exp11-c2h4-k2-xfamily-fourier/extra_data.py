"""Zero-GPU-idle parallel /data/train/extra/ streaming tokenizer & in-distribution annealing pool.

Runtime-discovered Tier-1 corpus (zero hardcoded subset names; content-sniffed at startup):
  - Dynamically enumerates subdirectories under `<data>/train/extra/` containing `sessions.jsonl.gz`,
    sniffs the first 24 records on rank 0 (<0.2s), keeps `<think>` + `<tool_call>` resolved subsets,
    and classifies each into native high-res (`a`), native mid-res (`b`), or OpenHands / OpenHands-Bash (`c`).
  - Deterministic content-driven normalization (`bash->execute_bash`, `OBSERVATION:\\n` strip,
    JSON `<tool_response>` unwrapping, tail-only empty `finish/submit` & terminal submit strip,
    `/testbed->/workspace/<org>__<repo>__1.0`, system-prompt swap into CopyTikTok's 1-token system macro).
  - Canonicalized `holdout_repos` leak guard across all discovered subsets + exact MHGAU 9-category ToolArgsTokenTagger
    (`cat=9` orphan damping, `_pad_tail_2048` FA3 tail pad).
  - Disk-tmp backed (`tempfile.gettempdir()`, NEVER `/dev/shm`) to prevent host-RAM / cgroup tmpfs OOM.
  - Smooth linear annealing to 100% pure `/data/train` before final WSD cooldown + Frobenius Sphere-SWA.
"""
import atexit
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist


_RE_VER_TAIL = re.compile(r"__[0-9][0-9a-z._-]*$")


def canon_repo_key(s: str) -> str:
    """Canonicalize repo identifiers across `/data/train` paths (`path:org__repo__1.0`), meta (`org/repo`), and extra (`org_repo`)."""
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_VER_TAIL.sub("", s)
    s = s.replace("/", "_").replace("__", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def _discover_extra_specs(extra_root: str, mode: str) -> List[tuple]:
    """Discover and classify `/data/train/extra/*` subsets purely from runtime file content (zero hardcoded names)."""
    if not extra_root or not os.path.isdir(extra_root):
        return []
    from concurrent.futures import ThreadPoolExecutor

    cand_dirs = sorted(
        d for d in os.listdir(extra_root)
        if os.path.isfile(os.path.join(extra_root, d, "sessions.jsonl.gz"))
    )

    def _probe(sub: str):
        gz_path = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        n = n_res = n_think = n_tc = n_eb = n_ed = n_bash = n_obs = n_tr_json = 0
        try:
            with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if n >= 12:
                        break
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    tx = obj.get("text") or ""
                    if not tx:
                        continue
                    n += 1
                    if obj.get("resolved") in (1, True):
                        n_res += 1
                    if "<think>" in tx:
                        n_think += 1
                    if "<tool_call>" in tx:
                        n_tc += 1
                    if '"execute_bash"' in tx:
                        n_eb += 1
                    if '"str_replace_editor"' in tx:
                        n_ed += 1
                    if '{"name": "bash"' in tx or '{"name":"bash"' in tx:
                        n_bash += 1
                    if "OBSERVATION:" in tx:
                        n_obs += 1
                    if "<tool_response>{" in tx or "<tool_response>\n{" in tx:
                        n_tr_json += 1
        except Exception:
            return None
        return (sub, gz_path, n, n_res, n_think, n_tc, n_eb, n_ed, n_bash, n_obs, n_tr_json)

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(cand_dirs)))) as tp:
        probed = list(tp.map(_probe, cand_dirs))

    wave1_a: List[tuple] = []
    wave1_b: List[tuple] = []
    wave2_c: List[tuple] = []
    wave2_b_tail: List[tuple] = []
    native_mid_entries = []

    for item in probed:
        if item is None:
            continue
        sub, gz_path, n, n_res, n_think, n_tc, n_eb, n_ed, n_bash, n_obs, n_tr_json = item
        if n < 4 or n_res == 0 or (n_think * 2) < n or (n_tc * 2) < n:
            continue

        is_native = (n_eb * 2 >= n) and (n_ed * 2 >= n)
        is_oh_bash = (not is_native) and (n_bash * 2 >= n) and (n_tr_json * 2 >= n)
        is_oh_std = (not is_native) and (n_ed * 2 >= n) and (n_bash * 2 >= n) and (n_obs * 2 >= n)

        if is_native and (n_res * 5 >= n * 4):
            n_sh = 8 if mode == "a_only" else 4
            for i in range(n_sh):
                wave1_a.append((f"{sub}_{i}", sub, "a", True, n_sh, i, 1.0, "native"))
        elif is_native and mode != "a_only":
            fsize = os.path.getsize(gz_path)
            res_rate = float(n_res) / float(n)
            native_mid_entries.append((fsize, res_rate, sub))
        elif mode == "nine_sub_anneal" and is_oh_bash:
            for i in range(2):
                wave2_c.append((f"{sub}_{i}", sub, "c", True, 4, i, 2.3, "oh_bash"))
        elif mode == "nine_sub_anneal" and is_oh_std:
            wave2_c.append((f"{sub}_0", sub, "c", True, 2, 0, 1.2, "oh"))

    # Rank native mid-res subsets by size (compact high-yield shards mount first in wave 1)
    native_mid_entries.sort(key=lambda x: x[0])
    for idx, (_sz, res_rate, sub) in enumerate(native_mid_entries):
        if idx < 2:
            wmult = round(1.8 + 0.6 * (1.0 - idx * 0.5), 2)
            for i in range(2):
                wave1_b.append((f"{sub}_{i}", sub, "b", True, 2, i, wmult, "sys"))
        else:
            if mode == "ab_anneal":
                for i in range(4):
                    wave2_b_tail.append((f"{sub}_{i}", sub, "b", True, 4, i, 0.8, "sys"))
            else:
                wave2_b_tail.append((f"{sub}_0", sub, "b", True, 4, 0, 0.8, "sys"))

    return wave1_a + wave1_b + wave2_c + wave2_b_tail


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        ids[pos] = eos_id
        for p in range(pos + 2048, T, 2048):
            ids[p] = eos_id


def _normalize_probs4(probs: Tuple[float, ...]) -> Tuple[float, float, float, float]:
    p = [float(x) for x in probs]
    if len(p) == 3:
        p.append(0.0)
    elif len(p) < 3:
        p = (p + [0.0, 0.0, 0.0, 0.0])[:4]
    else:
        p = p[:4]
    return (p[0], p[1], p[2], p[3])


_WORKER_SCRIPT = r"""
import gzip, io, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

code_dir = sys.argv[1]
extra_root = sys.argv[2]
out_dir = sys.argv[3]
ctok_json = sys.argv[4]
specs_json = sys.argv[5]
enc_threads = int(sys.argv[6])
max_docs = int(sys.argv[7])
max_toks_per_shard = int(sys.argv[8])
hold_repos_json = sys.argv[9] if len(sys.argv) > 9 else ""
sys_body_json = sys.argv[10] if len(sys.argv) > 10 else ""

sys.path.insert(0, code_dir)
try:
    os.nice(10)
except Exception:
    pass

import model as M
import train as TR

ctok = M.CopyTikTok.load(ctok_json)
tagger = TR.ToolArgsTokenTagger(ctok)
bos_id = int(ctok.bos_id)
eos_id = int(ctok.eos_id)
specs = json.loads(specs_json)

holdout_repos = set()
if hold_repos_json and os.path.isfile(hold_repos_json):
    try:
        with open(hold_repos_json, "r", encoding="utf-8") as fh:
            holdout_repos = set(json.load(fh))
    except Exception:
        holdout_repos = set()

primary_sys_body = None
if sys_body_json and os.path.isfile(sys_body_json):
    try:
        with open(sys_body_json, "r", encoding="utf-8") as fh:
            primary_sys_body = json.load(fh)
    except Exception:
        primary_sys_body = None
if not primary_sys_body and getattr(ctok, "system_bodies", None):
    primary_sys_body = next(iter(ctok.system_bodies.keys()), None)

_RE_VER_TAIL = re.compile(r"__[0-9][0-9a-z._-]*$")
_BOS = "<|begin_of_text|>"
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_EOT = "<|eot_id|>"
_TR_OPEN = "<tool_response>"
_TR_CLOSE = "</tool_response>"
_COMPLETE_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def _canon_repo(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_VER_TAIL.sub("", s)
    s = s.replace("/", "_").replace("__", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def _swap_sys_body(txt: str) -> str:
    if not primary_sys_body:
        return txt
    start = len(_BOS) if txt.startswith(_BOS) else 0
    if txt.startswith(_SYS_HDR, start):
        sb = start + len(_SYS_HDR)
        end = txt.find(_EOT, sb, sb + 32780)
        if end >= 0:
            return txt[:sb] + primary_sys_body + txt[end:]
    return txt


_RE_EMPTY_TERM = re.compile(
    r'\{\s*"name"\s*:\s*"(?:finish|submit)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}'
)
_RE_BASH_TOOL = re.compile(r'\{\s*"name"\s*:\s*"bash"\s*,')
_RE_OBS_PREFIX = re.compile(r"<tool_response>\s*OBSERVATION:\s*\n")


def _strip_terminal_empty_finish_or_submit(txt: str) -> str:
    # Tail-only strip (last 400 chars): preserve post-submit review/verification/fix
    # turns in c8/c11/c12 (which have 16.65% tool_args density; forward-scan truncation
    # hurt OOS by +0.0163 BPB on 3/3 seeds in Group B ablation).
    tail_start = max(0, len(txt) - 400)
    m = _RE_EMPTY_TERM.search(txt, tail_start)
    if m is not None:
        asst_pos = txt.rfind(_ASST_HDR, 0, m.start())
        if asst_pos > 0:
            return txt[:asst_pos]
    return txt


def _extra_a_norm_text(txt: str, repo_key: str) -> str:
    txt = _swap_sys_body(txt)
    txt = _strip_terminal_empty_finish_or_submit(txt)
    if not repo_key or "/workspace/" not in txt:
        return txt
    rk = repo_key[5:] if repo_key.startswith("path:") else repo_key
    rk = _RE_VER_TAIL.sub("", rk)
    org, short = "", ""
    if "/" in rk:
        org, short = rk.split("/", 1)
    elif "__" in rk:
        org, short = rk.split("__", 1)
    elif "_" in rk:
        for idx, ch in enumerate(rk):
            if ch == "_" and idx > 0 and idx + 1 < len(rk):
                cand_short = rk[idx + 1:]
                if f"/workspace/{cand_short}" in txt:
                    org, short = rk[:idx], cand_short
                    break
        if not short:
            org, short = rk.split("_", 1)
    if not org or not short:
        return txt
    full_ws = f"/workspace/{org}__{short}__1.0"
    old_ws = f"/workspace/{short}"
    if old_ws not in txt or full_ws in txt:
        return txt
    for delim in ("/", '"', "'", " ", "\n", "\r", "\t", "\\", ")", ".", ",", ":", ";", "`"):
        txt = txt.replace(old_ws + delim, full_ws + delim)
    if txt.endswith(old_ws):
        txt = txt[:-len(old_ws)] + full_ws
    return txt


def _openhands_norm_text(txt: str, repo_key: str) -> str:
    txt = _swap_sys_body(txt)
    txt = _strip_terminal_empty_finish_or_submit(txt)
    ws = f"/workspace/{repo_key.replace('_', '__', 1)}__1.0" if repo_key else "/workspace/repo__1.0"
    txt = _RE_BASH_TOOL.sub('{"name": "execute_bash",', txt)
    txt = _RE_OBS_PREFIX.sub("<tool_response>", txt)
    txt = txt.replace("/testbed", ws)
    return txt


def _unwrap_json_tool_responses(txt: str, ws: str) -> str:
    idx = txt.find(_TR_OPEN)
    if idx < 0:
        return txt
    out_parts = []
    pos = 0
    n = len(txt)
    olen = len(_TR_OPEN)
    clen = len(_TR_CLOSE)
    while idx >= 0:
        out_parts.append(txt[pos:idx])
        body_start = idx + olen
        end = txt.find(_TR_CLOSE, body_start)
        if end < 0:
            out_parts.append(txt[idx:])
            pos = n
            break
        raw_body = txt[body_start:end].strip()
        replaced = None
        if raw_body.startswith("{") and raw_body.endswith("}"):
            try:
                obj = json.loads(raw_body)
                if isinstance(obj, dict) and "output" in obj:
                    out_s = str(obj["output"])
                    if "/testbed" in out_s:
                        out_s = out_s.replace("/testbed", ws)
                    rc = obj.get("returncode", 0)
                    replaced = f"{_TR_OPEN}{out_s}\n[Command finished with exit code {rc}]{_TR_CLOSE}"
            except Exception:
                replaced = None
        if replaced is not None:
            out_parts.append(replaced)
        else:
            out_parts.append(txt[idx:end + clen])
        pos = end + clen
        idx = txt.find(_TR_OPEN, pos)
    if pos < n:
        out_parts.append(txt[pos:])
    return "".join(out_parts)


def _openhands_bash_norm_text(txt: str, repo_key: str) -> str:
    txt = _swap_sys_body(txt)
    ws = f"/workspace/{repo_key.replace('_', '__', 1)}__1.0" if repo_key else "/workspace/repo__1.0"
    cm = txt.rfind(_COMPLETE_MARKER)
    if cm >= 0:
        asst_pos = txt.rfind(_ASST_HDR, 0, cm)
        if asst_pos >= 0:
            txt = txt[:asst_pos]
        else:
            tc_pos = txt.rfind("<tool_call>", max(0, cm - 256), cm)
            if tc_pos >= 0:
                txt = txt[:tc_pos].rstrip() + _EOT
    txt = _unwrap_json_tool_responses(txt, ws)
    txt = txt.replace('{"name": "bash", ', '{"name": "execute_bash", ')
    txt = txt.replace('{"name":"bash",', '{"name": "execute_bash", ')
    txt = txt.replace("/testbed", ws)
    return txt


def _is_resolved_fast(line: bytes) -> bool:
    hdr = line[:420] + (line[-420:] if len(line) > 420 else b"")
    return (
        b'"resolved": 1' in hdr
        or b'"resolved":1' in hdr
        or b'"resolved": true' in hdr
        or b'"resolved":true' in hdr
    )


def _iter_lines(gz_path: str):
    gz_bin = shutil.which("pigz") or shutil.which("gzip")
    if gz_bin:
        p = subprocess.Popen(
            [gz_bin, "-dc", gz_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=4 * 1024 * 1024,
        )
        try:
            for line in p.stdout:
                yield line
            p.wait()
            return
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout is not None:
                p.stdout.close()
    try:
        import pyarrow as pa
        stream = pa.input_stream(gz_path, compression="gzip", buffer_size=8 << 20)
        try:
            reader = io.BufferedReader(stream, buffer_size=4 << 20)
            for line in reader:
                yield line
            return
        finally:
            stream.close()
    except Exception:
        pass
    with gzip.open(gz_path, "rb") as f:
        for line in f:
            yield line


def _encode_and_tag(tx: str):
    if tx.startswith("<|begin_of_text|>"):
        tx = tx[17:]
    if tx.endswith("<|end_of_text|>"):
        tx = tx[:-15]
    ids_list = ctok.encode(tx)
    if len(ids_list) < 64:
        return None
    n = len(ids_list) + 2
    ids_i32 = np.empty(n, dtype=np.int32)
    ids_i32[0] = bos_id
    ids_i32[1:-1] = ids_list
    ids_i32[-1] = eos_id
    cats_u8 = tagger.tag_session_slice(ids_i32, 0, n)
    return ids_i32.astype(np.uint16), cats_u8


def _run_spec(spec):
    if len(spec) >= 8:
        tag, sub, grp, res_only, lmod, lrem, wmult, norm_kind = spec[:8]
    elif len(spec) >= 7:
        tag, sub, grp, res_only, lmod, lrem, wmult = spec[:7]
        norm_kind = "sys"
    else:
        tag, sub, grp, res_only, lmod, lrem = spec[:6]
        wmult = 1.0
        norm_kind = "sys"
    gz_path = os.path.join(extra_root, sub, "sessions.jsonl.gz")
    if not os.path.isfile(gz_path):
        return
    t0 = time.perf_counter()
    toks_tmp = os.path.join(out_dir, f"{tag}.toks.u16.tmp")
    cats_tmp = os.path.join(out_dir, f"{tag}.cats.u8.tmp")
    offs_tmp = os.path.join(out_dir, f"{tag}.offs.i64.tmp")
    toks_fin = os.path.join(out_dir, f"{tag}.toks.u16")
    cats_fin = os.path.join(out_dir, f"{tag}.cats.u8")
    offs_fin = os.path.join(out_dir, f"{tag}.offs.i64")
    ready_tmp = os.path.join(out_dir, f"{tag}.ready.tmp")
    ready_fin = os.path.join(out_dir, f"{tag}.ready")

    need_a_norm = (norm_kind == "native")
    need_oh_norm = (norm_kind == "oh")
    need_oh_bash_norm = (norm_kind == "oh_bash")

    n_docs = 0
    n_toks = 0
    n_skip_hold = 0
    n_skip_nothink = 0
    offs = []
    batch_texts = []
    bs = max(8, enc_threads * 4)

    try:
        pool = ThreadPoolExecutor(max_workers=max(1, enc_threads))
        try:
            with open(toks_tmp, "wb") as ft, open(cats_tmp, "wb") as fc:
                def _flush(txs):
                    nonlocal n_docs, n_toks
                    if not txs:
                        return
                    for res in pool.map(_encode_and_tag, txs):
                        if res is None:
                            continue
                        ids_u16, cats_u8 = res
                        L = int(len(ids_u16))
                        if max_toks_per_shard > 0 and (n_toks + L) > max_toks_per_shard and n_docs > 0:
                            break
                        ft.write(ids_u16.tobytes())
                        fc.write(cats_u8.tobytes())
                        offs.append((n_toks, n_toks + L))
                        n_toks += L
                        n_docs += 1

                for lidx, line in enumerate(_iter_lines(gz_path)):
                    if lmod > 1 and (lidx % lmod) != lrem:
                        continue
                    if res_only and not _is_resolved_fast(line):
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if res_only and obj.get("resolved") not in (1, True):
                        continue
                    rk_raw = obj.get("repo_key") or obj.get("repo") or ""
                    if holdout_repos:
                        rk = _canon_repo(rk_raw)
                        if rk and rk in holdout_repos:
                            n_skip_hold += 1
                            continue
                    tx = obj.get("text")
                    if not tx or len(tx) < 256:
                        continue
                    if "<think>" not in tx:
                        n_skip_nothink += 1
                        continue
                    if need_oh_bash_norm:
                        tx = _openhands_bash_norm_text(tx, rk_raw)
                    elif need_oh_norm:
                        tx = _openhands_norm_text(tx, rk_raw)
                    elif need_a_norm:
                        tx = _extra_a_norm_text(tx, rk_raw)
                    else:
                        tx = _swap_sys_body(tx)
                    batch_texts.append(tx)
                    if len(batch_texts) >= bs:
                        _flush(batch_texts)
                        batch_texts.clear()
                        if max_docs > 0 and n_docs >= max_docs:
                            break
                        if max_toks_per_shard > 0 and n_toks >= max_toks_per_shard:
                            break
                if batch_texts and (max_docs <= 0 or n_docs < max_docs) and (max_toks_per_shard <= 0 or n_toks < max_toks_per_shard):
                    _flush(batch_texts)
                    batch_texts.clear()
        finally:
            pool.shutdown(wait=True)

        if n_docs > 0 and n_toks > 0:
            offs_arr = np.asarray(offs, dtype=np.int64)
            with open(offs_tmp, "wb") as fo:
                fo.write(offs_arr.tobytes())
            os.replace(toks_tmp, toks_fin)
            os.replace(cats_tmp, cats_fin)
            os.replace(offs_tmp, offs_fin)
            meta = {
                "tag": tag,
                "subset": sub,
                "group": grp,
                "weight_mult": float(wmult),
                "n_docs": int(n_docs),
                "n_toks": int(n_toks),
                "n_skip_hold": int(n_skip_hold),
                "n_skip_nothink": int(n_skip_nothink),
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            with open(ready_tmp, "w", encoding="utf-8") as fr:
                json.dump(meta, fr)
            os.replace(ready_tmp, ready_fin)
    except Exception as e:
        sys.stderr.write(f"[extra_worker:{tag}] error: {e}\n")
        sys.stderr.flush()
        for p in (toks_tmp, cats_tmp, offs_tmp, ready_tmp):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except Exception:
                pass


for _sp in specs:
    _run_spec(_sp)
"""


class ExtraCorpusPool:
    """Thread-safe, DDP-synchronized pool of asynchronously tokenized /data/train/extra/ shards."""

    def __init__(
        self,
        extra_root: str,
        ctok,
        rank: int,
        world: int,
        use_ddp: bool,
        device: torch.device,
        bos_id: int,
        eos_id: int,
        enabled: bool = True,
        mode: str = "nine_sub_anneal",
        s1_probs: Tuple[float, ...] = (0.38, 0.20, 0.20, 0.22),
        s2_probs: Tuple[float, ...] = (1.00, 0.00, 0.00, 0.00),
        anneal_start: float = 0.62,
        anneal_end: float = 0.82,
        holdout_repos: Optional[Iterable[str]] = None,
        enc_threads: int = 4,
        max_docs_per_shard: int = 0,
        max_toks_per_shard: int = 260_000_000,
        log_fn=None,
    ):
        self.extra_root = str(extra_root)
        self.rank = int(rank)
        self.world = int(world)
        self.use_ddp = bool(use_ddp)
        self.device = device
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.mode = str(mode)
        self.s1_probs = _normalize_probs4(s1_probs)
        self.s2_probs = _normalize_probs4(s2_probs)
        self.anneal_start = float(anneal_start)
        self.anneal_end = float(anneal_end)
        self.holdout_repos = sorted({canon_repo_key(r) for r in (holdout_repos or ()) if canon_repo_key(r)})
        self.log_fn = log_fn

        self._lock = threading.Lock()
        self._mounted: Dict[str, dict] = {}
        self._groups: Dict[str, List[dict]] = {"a": [], "b": [], "c": []}
        self._group_weights: Dict[str, np.ndarray] = {}
        self._cached_probs: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
        self._cur_frac: float = 0.0
        self._extra_scale: float = 1.0
        self._procs: List[subprocess.Popen] = []
        self.out_dir: Optional[str] = None
        self.specs = []
        self.enabled = False
        self._bins_served = {"a": 0, "b": 0, "c": 0}

        if not enabled or not os.path.isdir(self.extra_root):
            return

        # Runtime discovery on rank 0 wrapped in try/except, then broadcast to all ranks (00:45/01:20 UTC safety rule).
        disc_pkg = [[]]
        if self.rank == 0:
            try:
                disc_pkg[0] = _discover_extra_specs(self.extra_root, self.mode)
            except Exception:
                traceback.print_exc()
                disc_pkg[0] = []
        if self.use_ddp:
            dist.broadcast_object_list(disc_pkg, src=0)
        avail_specs = disc_pkg[0] or []
        if not avail_specs:
            return
        self.specs = avail_specs
        self.enabled = True

        # Shared directory strictly on disk (/tmp, NOT /dev/shm -> avoids host RAM / tmpfs OOM)
        base_root = tempfile.gettempdir()
        dir_pkg = [None]
        if self.rank == 0:
            try:
                d = tempfile.mkdtemp(prefix="nanotb_extra_", dir=base_root)
                ctok_path = os.path.join(d, "ctok.json")
                ctok.save(ctok_path)
                hold_path = os.path.join(d, "holdout_repos.json")
                with open(hold_path, "w", encoding="utf-8") as fh:
                    json.dump(self.holdout_repos, fh)
                primary_sb = next(iter(getattr(ctok, "system_bodies", {}).keys()), None)
                sb_path = os.path.join(d, "primary_sys_body.json")
                with open(sb_path, "w", encoding="utf-8") as fh:
                    json.dump(primary_sb, fh)
                dir_pkg[0] = d
            except Exception:
                traceback.print_exc()
                dir_pkg[0] = None
        if self.use_ddp:
            dist.broadcast_object_list(dir_pkg, src=0)
        self.out_dir = dir_pkg[0]
        if not self.out_dir:
            self.enabled = False
            return

        my_specs = [sp for idx, sp in enumerate(self.specs) if (idx % self.world) == self.rank]
        if my_specs:
            code_dir = os.path.dirname(os.path.abspath(__file__))
            ctok_path = os.path.join(self.out_dir, "ctok.json")
            hold_path = os.path.join(self.out_dir, "holdout_repos.json")
            sb_path = os.path.join(self.out_dir, "primary_sys_body.json")
            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
            proc = subprocess.Popen(
                [
                    sys.executable, "-u", "-c", _WORKER_SCRIPT,
                    code_dir,
                    self.extra_root,
                    self.out_dir,
                    ctok_path,
                    json.dumps(my_specs),
                    str(max(1, int(enc_threads))),
                    str(max(0, int(max_docs_per_shard))),
                    str(max(0, int(max_toks_per_shard))),
                    hold_path,
                    sb_path,
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=sys.stderr,
            )
            self._procs.append(proc)

        if self.rank == 0 and self.log_fn:
            self.log_fn(
                f"[extra] async workers launched mode={self.mode} ({len(self.specs)} shards across world={self.world}) "
                f"dir={self.out_dir} s1={self.s1_probs} s2={self.s2_probs} "
                f"anneal=[{self.anneal_start:.2f},{self.anneal_end:.2f}] cap_toks={max_toks_per_shard} "
                f"holdout_repos={len(self.holdout_repos)}"
            )
        atexit.register(self.stop_and_cleanup)

    def _recompute_probs_locked(self):
        has_a = len(self._groups["a"]) > 0
        has_b = len(self._groups["b"]) > 0
        has_c = len(self._groups["c"]) > 0
        if not has_a and not has_b and not has_c:
            self._cached_probs = (1.0, 0.0, 0.0, 0.0)
            return
        if self._cur_frac <= self.anneal_start:
            pt, pa, pb, pc = self.s1_probs
        elif self.anneal_end <= self.anneal_start or self._cur_frac >= self.anneal_end:
            pt, pa, pb, pc = self.s2_probs
        else:
            alpha = (self._cur_frac - self.anneal_start) / max(1e-6, self.anneal_end - self.anneal_start)
            pt = self.s1_probs[0] + alpha * (self.s2_probs[0] - self.s1_probs[0])
            pa = self.s1_probs[1] + alpha * (self.s2_probs[1] - self.s1_probs[1])
            pb = self.s1_probs[2] + alpha * (self.s2_probs[2] - self.s1_probs[2])
            pc = self.s1_probs[3] + alpha * (self.s2_probs[3] - self.s1_probs[3])
        if not has_a:
            pa = 0.0
        if not has_b:
            pb = 0.0
        if not has_c:
            pc = 0.0
        s = pt + pa + pb + pc
        if s > 0.0:
            pt, pa, pb, pc = pt / s, pa / s, pb / s, pc / s
            sc = self._extra_scale
            if sc < 0.999999:
                pa *= sc
                pb *= sc
                pc *= sc
                pt = max(0.0, 1.0 - (pa + pb + pc))
            self._cached_probs = (pt, pa, pb, pc)
        else:
            self._cached_probs = (1.0, 0.0, 0.0, 0.0)

    def set_frac(self, frac: float, extra_scale: Optional[float] = None):
        with self._lock:
            self._cur_frac = float(frac)
            if extra_scale is not None:
                self._extra_scale = max(0.0, min(1.0, float(extra_scale)))
            self._recompute_probs_locked()

    def mix_probs(self) -> Tuple[float, float, float, float]:
        if not self.enabled:
            return (1.0, 0.0, 0.0, 0.0)
        return self._cached_probs

    def poll_ready(self) -> Tuple[int, int, int]:
        """Synchronize ready shards across all ranks via MIN all_reduce; returns (n_a, n_b, n_c)."""
        if not self.enabled or not self.out_dir:
            return 0, 0, 0
        local_ready = [
            1 if os.path.isfile(os.path.join(self.out_dir, f"{sp[0]}.ready")) else 0
            for sp in self.specs
        ]
        if self.use_ddp:
            t = torch.tensor(local_ready, dtype=torch.int32, device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            global_ready = t.tolist()
        else:
            global_ready = local_ready

        newly = []
        for idx, is_r in enumerate(global_ready):
            if not is_r:
                continue
            tag = self.specs[idx][0]
            if tag in self._mounted:
                continue
            try:
                ready_p = os.path.join(self.out_dir, f"{tag}.ready")
                with open(ready_p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                n_docs = int(meta["n_docs"])
                n_toks = int(meta["n_toks"])
                if n_docs <= 0 or n_toks <= 0:
                    continue
                toks_mm = np.memmap(os.path.join(self.out_dir, f"{tag}.toks.u16"), dtype=np.uint16, mode="r", shape=(n_toks,))
                cats_mm = np.memmap(os.path.join(self.out_dir, f"{tag}.cats.u8"), dtype=np.uint8, mode="r", shape=(n_toks,))
                offs_mm = np.memmap(os.path.join(self.out_dir, f"{tag}.offs.i64"), dtype=np.int64, mode="r", shape=(n_docs, 2))
                newly.append({
                    "tag": tag,
                    "group": str(meta["group"]),
                    "weight_mult": float(meta.get("weight_mult", 1.0)),
                    "n_docs": n_docs,
                    "n_toks": n_toks,
                    "n_skip_hold": int(meta.get("n_skip_hold", 0)),
                    "n_skip_nothink": int(meta.get("n_skip_nothink", 0)),
                    "wall_s": float(meta.get("wall_s", 0.0)),
                    "toks": toks_mm,
                    "cats": cats_mm,
                    "offs": offs_mm,
                })
            except Exception as e:
                if self.rank == 0 and self.log_fn:
                    self.log_fn(f"[extra] mount failed for {tag}: {e}")

        if newly:
            with self._lock:
                for entry in newly:
                    self._mounted[entry["tag"]] = entry
                    self._groups[entry["group"]].append(entry)
                for g in ("a", "b", "c"):
                    if self._groups[g]:
                        w = np.asarray(
                            [float(e["n_toks"]) * max(0.01, float(e.get("weight_mult", 1.0))) for e in self._groups[g]],
                            dtype=np.float64,
                        )
                        w /= max(1.0, w.sum())
                        self._group_weights[g] = w
                self._recompute_probs_locked()
            if self.rank == 0 and self.log_fn:
                tot_a = sum(e["n_toks"] for e in self._groups["a"]) / 1e9
                tot_b = sum(e["n_toks"] for e in self._groups["b"]) / 1e9
                tot_c = sum(e["n_toks"] for e in self._groups["c"]) / 1e9
                tot_sh = sum(e.get("n_skip_hold", 0) for e in self._mounted.values())
                tags_s = ", ".join(f"{e['tag']}({e['n_docs']}d/{e['n_toks']/1e6:.1f}M/{e['wall_s']:.0f}s)" for e in newly)
                self.log_fn(
                    f"[extra] mounted {tags_s} | pool totals: A={tot_a:.2f}B B={tot_b:.2f}B C={tot_c:.2f}B "
                    f"skip_hold={tot_sh} probs={tuple(round(x, 3) for x in self._cached_probs)}"
                )

        return len(self._groups["a"]), len(self._groups["b"]), len(self._groups["c"])

    def sample_bin(
        self,
        group: str,
        T: int,
        rng: np.random.Generator,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Assemble a packed T-token bin `(ids_1d, cats_1d, elig_1d)` matching MHGAU `assemble_and_tag_bin_fast`."""
        with self._lock:
            shards = list(self._groups.get(group, ()))
            weights = self._group_weights.get(group, None)
        if not shards:
            return None

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        tries = 0
        while pos < T and tries < 24:
            tries += 1
            si = int(rng.choice(len(shards), p=weights)) if (weights is not None and len(shards) > 1) else 0
            sh = shards[si]
            di = int(rng.integers(0, sh["n_docs"]))
            lo, hi = int(sh["offs"][di, 0]), int(sh["offs"][di, 1])
            dlen = hi - lo
            if dlen < 32:
                continue
            rem = T - pos
            if dlen <= rem:
                ids[pos:pos + dlen] = sh["toks"][lo:hi]
                cats[pos:pos + dlen] = sh["cats"][lo:hi]
                elig[pos:pos + dlen] = True
                pos += dlen
            else:
                if pos == 0 and rng.random() < 0.30:
                    off = 0
                else:
                    off = int(rng.integers(0, dlen - rem + 1))
                slo = lo + off
                shi = slo + rem
                ids[pos:T] = sh["toks"][slo:shi]
                wf = min(max(128, rem // 4), rem) if off > 0 else 0
                if wf < rem:
                    elig[pos + wf:T] = True
                    if orphan_damp and off > 0 and orphan_prefix > wf:
                        c_seg = np.array(sh["cats"][slo + wf:shi], dtype=np.uint8, copy=True)
                        damp_end = min(len(c_seg), int(orphan_prefix) - wf)
                        if damp_end > 0:
                            pre = c_seg[:damp_end]
                            pre[pre == 7] = 9  # EXACT MHGAU orphan_copy category=9
                        cats[pos + wf:T] = c_seg
                    else:
                        cats[pos + wf:T] = sh["cats"][slo + wf:shi]
                pos = T
        if pos == 0:
            return None
        _pad_tail_2048(ids, pos, T, self.eos_id)
        self._bins_served[group] = self._bins_served.get(group, 0) + 1
        return ids, cats, elig

    def summary(self) -> dict:
        with self._lock:
            return {
                "enabled": bool(self.enabled),
                "mode": self.mode,
                "mounted_shards": sorted(self._mounted.keys()),
                "a_toks": int(sum(e["n_toks"] for e in self._groups["a"])),
                "b_toks": int(sum(e["n_toks"] for e in self._groups["b"])),
                "c_toks": int(sum(e["n_toks"] for e in self._groups["c"])),
                "skip_hold": int(sum(e.get("n_skip_hold", 0) for e in self._mounted.values())),
                "bins_served": dict(self._bins_served),
                "final_probs": tuple(round(x, 4) for x in self._cached_probs),
            }

    def stop_and_cleanup(self):
        for p in self._procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        for p in self._procs:
            try:
                p.wait(timeout=3.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        self._procs.clear()
        with self._lock:
            self._mounted.clear()
            for g in ("a", "b", "c"):
                self._groups[g].clear()
        if self.rank == 0 and self.out_dir and os.path.isdir(self.out_dir):
            try:
                shutil.rmtree(self.out_dir, ignore_errors=True)
            except Exception:
                pass
        self.out_dir = None
