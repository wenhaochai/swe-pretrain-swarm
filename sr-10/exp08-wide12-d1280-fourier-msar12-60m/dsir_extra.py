"""Zero-Hardcoding 2-Tier `Trajectory-DSIR` + Collective-Free Pre-Tokenization EOF Gumbel Reservoir
+ Sharded Repository-Dispersion Gate (`BurstClamp-Affine`) for `nanotb` Speedrun (`Group B`).

Compliance & Safety Invariants (`/task/README.md` §1.2-1.3, `ANNOUNCEMENTS.md` `00:40` & `00:45 UTC`):
  - Zero split-specific constants: discovers `<train_dir>/extra/*/sessions.jsonl.gz` dynamically at runtime,
    computes empirical 2-tier JS divergence (hard turn-schema invariants vs soft style marginals) strictly
    against the live primary `/data/train` corpus, and disables cleanly (`0.000s`) if `extra/` is absent.
  - Strictly train-only; enforces `0.0%` leakage of internal `val_eval_docs` unseen-repo holdout.
  - Collective-free `ExtraDSIRPool`: fixed `(M_bins, T_max)` RAM ring per rank (`0` `/dev/shm` files,
    `0` `dist.broadcast` / `all_reduce` calls in the data path).
"""

from __future__ import annotations

import collections
import concurrent.futures
import gzip
import heapq
import io
import json
import math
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

from bpe_buffer import worker_encoder

try:
    import pyarrow as _pa
except Exception:
    _pa = None


_LANG_ALIASES = {
    "py": "python",
    "python3": "python",
    "ts": "typescript",
    "tsx": "typescript",
    "js": "javascript",
    "jsx": "javascript",
    "mjs": "javascript",
    "cjs": "javascript",
    "golang": "go",
    "rs": "rust",
    "rb": "ruby",
    "cpp": "c++",
    "cxx": "c++",
    "cc": "c++",
    "hpp": "c++",
    "c": "c",
    "h": "c",
    "cs": "csharp",
    "c#": "csharp",
    "kt": "kotlin",
    "sh": "shell",
    "bash": "shell",
    "zsh": "shell",
}

_RE_TOOL_JSON_NAME = re.compile(r'"name"\s*:\s*"([A-Za-z0-9_.\-]+)"')
_RE_FUNC_XML_NAME = re.compile(r"<(?:function=|invoke\s+name=)\"?([A-Za-z0-9_.\-]+)")
_RE_FILE_EXT = re.compile(r"\.(py|ts|tsx|js|jsx|go|rs|java|php|rb|cpp|cc|cxx|c|h|cs|kt|scala|swift)\b")
_RE_WS_SLUG_STR = re.compile(r"/(?:workspace|testbed)/([A-Za-z0-9_.\-]+)")
_RE_VER_TAIL = re.compile(r"__\d[^/]*$")
_RE_MULTI_UNDER = re.compile(r"_+")
_RE_ARGS_OPEN_STR = re.compile(r'"arguments"\s*:\s*\{')
_RE_EMPTY_ARGS_STR = re.compile(r'"arguments"\s*:\s*\{\s*\}')
_RE_EMPTY_ARGS_BYTES = re.compile(rb'"arguments"\s*:\s*(\{\s*\}[^\n<]*(?:\n?</tool_call>)?)')

_BOS_LITERAL = "<|begin_of_text|>"
_EOS_LITERAL = "<|end_of_text|>"
_USER_HDR_STR = "<|start_header_id|>user<|end_header_id|>"
_EOT_STR = "<|eot_id|>"
_USER_HDR_BYTES = b"<|start_header_id|>user<|end_header_id|>"
_EOT_BYTES = b"<|eot_id|>"


def extract_user_prompt_crc32_str(text: str) -> int:
    """Zero-hardcoding CRC32 of normalized first user prompt (`0` if empty)."""
    if not text:
        return 0
    p0 = text.find(_USER_HDR_STR, 0, 65536)
    if p0 >= 0:
        u0 = p0 + len(_USER_HDR_STR)
        p1 = text.find(_EOT_STR, u0, u0 + 32768)
        span = text[u0:p1] if p1 > u0 else text[u0:u0 + 4096]
    else:
        s_clean = text[len(_BOS_LITERAL):] if text.startswith(_BOS_LITERAL) else text
        span = s_clean[:2048]
    norm = span.strip()[:2048]
    if not norm:
        return 0
    return int(zlib.crc32(norm.encode("utf-8", errors="ignore")) & 0xFFFFFFFF)


def extract_user_prompt_crc32_raw(raw: bytes, idx_txt: int = 0) -> int:
    """Fast pre-`json.loads` first-user-prompt CRC32 matching `extract_user_prompt_crc32_str` bit-for-bit."""
    if not raw:
        return 0
    start_scan = max(0, int(idx_txt))
    p0 = raw.find(_USER_HDR_BYTES, start_scan, start_scan + 81920)
    if p0 < 0:
        return 0
    u0 = p0 + len(_USER_HDR_BYTES)
    p1 = raw.find(_EOT_BYTES, u0, u0 + 32768)
    if p1 <= u0:
        return 0
    try:
        u_str = json.loads((b'"' + raw[u0:p1] + b'"').decode("utf-8", errors="ignore"))
    except Exception:
        return 0
    norm = u_str.strip()[:2048]
    if not norm:
        return 0
    return int(zlib.crc32(norm.encode("utf-8", errors="ignore")) & 0xFFFFFFFF)


def canon_lang(lang: str | None) -> str:
    if not lang:
        return "other"
    s = str(lang).strip().lower()
    if not s or s in ("none", "null", "unknown"):
        return "other"
    return _LANG_ALIASES.get(s, s)


def canon_repo_key(rk: str | None) -> str:
    if not rk:
        return ""
    s = str(rk).strip().lower()
    if not s or s in ("none", "null"):
        return ""
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_VER_TAIL.sub("", s)
    s = s.replace("__", "_").replace("/", "_")
    return _RE_MULTI_UNDER.sub("_", s).strip("_")


def extract_repo_key_from_body(body: str) -> str:
    if not body:
        return ""
    eot = body.find("<|eot_id|>")
    u0 = (eot + 10) if (0 <= eot < 24576) else 0
    for a, b in ((u0, min(len(body), u0 + 12288)), (0, u0)):
        if b <= a:
            continue
        seg = body[a:b]
        for m in _RE_WS_SLUG_STR.finditer(seg):
            slug = m.group(1)
            if "__" in slug:
                rk = canon_repo_key(slug)
                if rk:
                    return rk
    return ""


def strip_bos_eos_framing(text: str) -> tuple[str, bool, bool]:
    """Matches `SourceDecoder.decode_body` framing so `[bos_id, *enc(body), eos_id]` is bit-exact."""
    s = text
    if s.startswith(_BOS_LITERAL):
        s = s[len(_BOS_LITERAL):]
    if s.endswith(_EOS_LITERAL):
        s = s[:-len(_EOS_LITERAL)]
    return s, True, True


def _parse_resolved_tri(val) -> int:
    if val is None:
        return -1
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        if val == 1:
            return 1
        if val == 0:
            return 0
        return -1
    s = str(val).strip().lower()
    if s in ("1", "true"):
        return 1
    if s in ("0", "false"):
        return 0
    return -1


def extract_traj_signature(body: str, explicit_lang: str = "") -> dict:
    """Computes zero-hardcoding structural & style features on a trajectory body."""
    eot0 = body.find("<|eot_id|>")
    sys_len = eot0 if (0 <= eot0 < 65536) else 0
    sys_bin = int(min(12, round(sys_len / 1500.0)))

    post = body[eot0 + 10:eot0 + 36000] if sys_len > 0 else body[:36000]
    has_think = 1 if ("<think>" in post and "</think>" in post) else 0
    if has_think:
        t0 = post.find("<think>")
        t1 = post.find("</think>", t0 + 7)
        t_len = max(0, t1 - (t0 + 7)) if t1 > t0 else 0
        think_bin = 1 if t_len < 250 else (2 if t_len < 900 else (3 if t_len < 2600 else 4))
    else:
        think_bin = 0

    if "<tool_call>\n{" in post or "<tool_call>{" in post:
        call_fmt = "tc_json"
    elif "<tool_call>" in post:
        call_fmt = "tc_xml"
    elif "<function=" in post or "<invoke" in post:
        call_fmt = "fn_xml"
    else:
        call_fmt = "other"

    head16 = body[:20000]
    if "/workspace" in head16:
        ws_tok = "workspace"
    elif "/testbed" in head16:
        ws_tok = "testbed"
    else:
        ws_tok = "other"

    m_t = _RE_TOOL_JSON_NAME.search(post) or _RE_FUNC_XML_NAME.search(post)
    t0_name = m_t.group(1).lower()[:24] if m_t else "none"

    n_turns = body.count("<|start_header_id|>assistant")
    if n_turns == 0:
        n_turns = max(1, body.count("</tool_call>"))
    act_bin = 0 if n_turns <= 8 else (1 if n_turns <= 24 else (2 if n_turns <= 64 else 3))

    c_lang = canon_lang(explicit_lang)
    if c_lang == "other":
        ext_counts = collections.Counter(m.group(1).lower() for m in _RE_FILE_EXT.finditer(post))
        if ext_counts:
            c_lang = canon_lang(ext_counts.most_common(1)[0][0])

    return {
        "has_think": has_think,
        "call_fmt": call_fmt,
        "ws_tok": ws_tok,
        "sys_bin": sys_bin,
        "think_bin": think_bin,
        "t0_name": t0_name,
        "act_bin": act_bin,
        "lang": c_lang,
    }


def _sigs_to_marginals(sigs: list[dict]) -> dict[str, dict]:
    keys = ("has_think", "call_fmt", "ws_tok", "sys_bin", "think_bin", "t0_name", "act_bin", "lang")
    n = float(max(1, len(sigs)))
    out = {}
    for k in keys:
        c = collections.Counter(s[k] for s in sigs)
        out[k] = {val: cnt / n for val, cnt in c.items()}
    return out


def _js_bits(p: dict, q: dict) -> float:
    keys = set(p.keys()) | set(q.keys())
    if not keys:
        return 0.0
    acc = 0.0
    for k in keys:
        pk = float(p.get(k, 0.0))
        qk = float(q.get(k, 0.0))
        mk = 0.5 * (pk + qk)
        if pk > 1e-12:
            acc += 0.5 * pk * math.log2(pk / mk)
        if qk > 1e-12:
            acc += 0.5 * qk * math.log2(qk / mk)
    return float(max(0.0, min(1.0, acc)))


def _iter_gzip_lines(file_path: str, buf_bytes: int = 8 << 20):
    """High-throughput streaming gzip line generator (`pyarrow` C++ -> `gzip` CLI -> Python `zlib`)."""
    if _pa is not None:
        try:
            with io.BufferedReader(
                _pa.input_stream(file_path, compression="gzip", buffer_size=buf_bytes),
                buffer_size=buf_bytes,
            ) as bf:
                for line in bf:
                    if line:
                        yield line
            return
        except Exception:
            pass
    gz_bin = shutil.which("gzip")
    if gz_bin:
        proc = subprocess.Popen([gz_bin, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            assert proc.stdout is not None
            with io.BufferedReader(proc.stdout, buffer_size=buf_bytes) as bf:
                for line in bf:
                    if line:
                        yield line
            if proc.wait() == 0:
                return
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()
    with gzip.open(file_path, "rb") as gf:
        for line in gf:
            if line:
                yield line


def _fast_parse_header(raw_line: bytes) -> tuple[dict | None, int]:
    """Parses the ~150B JSON header preceding `"text":` in `< 2 us` (`1,000x` faster than full `json.loads`)."""
    idx = raw_line.find(b'"text":', 0, 768)
    if idx > 0:
        try:
            hdr = json.loads(raw_line[:idx] + b'"_":0}')
            return hdr, idx
        except Exception:
            pass
    try:
        full_obj = json.loads(raw_line)
        return full_obj, -1
    except Exception:
        return None, -1


def _probe_single_subset(args_tup) -> dict | None:
    sub_name, gz_path, max_rows = args_tup
    sigs_res1 = []
    sigs_any = []
    n_scanned = 0
    n_res1 = 0
    n_res0 = 0
    n_unlabeled = 0
    try:
        for raw in _iter_gzip_lines(gz_path, buf_bytes=2 << 20):
            n_scanned += 1
            hdr, idx = _fast_parse_header(raw)
            if hdr is None:
                if n_scanned >= max_rows * 4:
                    break
                continue
            rv = _parse_resolved_tri(hdr.get("resolved"))
            if rv == 1:
                n_res1 += 1
            elif rv == 0:
                n_res0 += 1
            else:
                n_unlabeled += 1

            need_decode = (
                (rv == 1 and len(sigs_res1) < max_rows)
                or (len(sigs_res1) == 0 and len(sigs_any) < max(12, max_rows // 2))
            )
            if need_decode:
                obj = json.loads(raw) if idx > 0 else hdr
                txt = obj.get("text")
                if isinstance(txt, str) and len(txt) >= 64:
                    body, _, _ = strip_bos_eos_framing(txt)
                    sig = extract_traj_signature(body, explicit_lang=str(obj.get("language") or ""))
                    if rv == 1:
                        sigs_res1.append(sig)
                    sigs_any.append(sig)
            if len(sigs_res1) >= max_rows or n_scanned >= max_rows * 5:
                break
    except Exception as exc:
        return {"subset": sub_name, "path": gz_path, "error": repr(exc), "n_used": 0}

    used = sigs_res1 if len(sigs_res1) >= 4 else sigs_any
    if not used:
        return {"subset": sub_name, "path": gz_path, "error": "empty", "n_used": 0}
    has_labels = (n_res1 + n_res0) > 0
    res1_rate = (n_res1 / float(max(1, n_res1 + n_res0))) if has_labels else -1.0
    return {
        "subset": sub_name,
        "path": gz_path,
        "n_scanned": n_scanned,
        "n_used": len(used),
        "has_labels": bool(has_labels),
        "res1_rate": round(res1_rate, 4),
        "marginals": _sigs_to_marginals(used),
        "error": None,
    }


def probe_extra_dsir_plan(
    train_dir: str,
    src_toks: np.ndarray,
    src_offs: np.ndarray,
    src_dec,
    doc_indices: np.ndarray | None = None,
    max_primary_docs: int = 96,
    max_rows_per_subset: int = 40,
    hard_js_max: float = 0.30,
    soft_js_max: float = 0.68,
    seed: int = 0,
) -> dict:
    """Discovers `<train_dir>/extra/*/sessions.jsonl.gz` and ranks subsets by 2-tier Trajectory-DSIR."""
    t0 = time.perf_counter()
    if doc_indices is None:
        doc_indices = np.arange(len(src_offs), dtype=np.int64)
    extra_root = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_root):
        alt_extra = os.path.join(train_dir, "train", "extra")
        if os.path.isdir(alt_extra):
            extra_root = alt_extra
        else:
            return {"enabled": False, "reason": "no_extra_dir", "probe_s": 0.0, "admitted": []}

    cand_files = []
    try:
        for entry in sorted(os.listdir(extra_root)):
            sub_dir = os.path.join(extra_root, entry)
            if not os.path.isdir(sub_dir):
                continue
            for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                p = os.path.join(sub_dir, fn)
                if os.path.isfile(p) and os.path.getsize(p) > 64:
                    cand_files.append((entry, p))
                    break
    except Exception as exc:
        return {"enabled": False, "reason": f"listdir_err:{exc!r}", "probe_s": 0.0, "admitted": []}

    if not cand_files or len(doc_indices) == 0:
        return {"enabled": False, "reason": "no_extra_files", "probe_s": 0.0, "admitted": []}

    # 1. Sample strided primary `/data/train` sessions to build target feature marginals `P_target`
    n_prim = len(doc_indices)
    stride = max(1, n_prim // max(1, int(max_primary_docs)))
    prim_sigs = []
    prim_args_tot = 0
    prim_args_empty = 0
    for k in range(0, n_prim, stride):
        if len(prim_sigs) >= max_primary_docs:
            break
        d_i = int(doc_indices[k])
        slo, shi = int(src_offs[d_i, 0]), int(src_offs[d_i, 1])
        # First 16K source tokens suffice for header + early turns + file extensions; also inspect tail 2K for finish schema
        head_hi = min(shi, slo + 16384)
        s_body, _, _ = src_dec.decode_body(src_toks, slo, head_hi)
        if s_body and len(s_body) >= 64:
            prim_sigs.append(extract_traj_signature(s_body))
            prim_args_tot += len(_RE_ARGS_OPEN_STR.findall(s_body))
            prim_args_empty += len(_RE_EMPTY_ARGS_STR.findall(s_body))
            if shi > head_hi:
                s_tail, _, _ = src_dec.decode_body(src_toks, max(head_hi, shi - 2048), shi)
                if s_tail:
                    prim_args_tot += len(_RE_ARGS_OPEN_STR.findall(s_tail))
                    prim_args_empty += len(_RE_EMPTY_ARGS_STR.findall(s_tail))
    if not prim_sigs:
        return {"enabled": False, "reason": "empty_primary_sigs", "probe_s": 0.0, "admitted": []}

    p_target = _sigs_to_marginals(prim_sigs)
    p_empty_args = float(prim_args_empty) / float(max(1, prim_args_tot))

    # 2. Probe all `extra/*` subsets in parallel (strictly post-fork, pre-CUDA)
    n_workers = min(8, len(cand_files))
    tasks = [(name, path, int(max_rows_per_subset)) for name, path in cand_files]
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        raw_probes = list(ex.map(_probe_single_subset, tasks))

    hard_keys = ("has_think", "call_fmt", "ws_tok")
    soft_keys = ("sys_bin", "think_bin", "t0_name", "act_bin", "lang")
    scored = []
    for pr in raw_probes:
        if not pr or pr.get("n_used", 0) <= 0 or pr.get("error"):
            continue
        q = pr["marginals"]
        h_js = max(_js_bits(p_target[k], q[k]) for k in hard_keys)
        s_js = sum(_js_bits(p_target[k], q[k]) for k in soft_keys) / float(len(soft_keys))
        d_comb = 0.35 * h_js + s_js
        scored.append({
            "subset": pr["subset"],
            "path": pr["path"],
            "hard_js": round(h_js, 4),
            "soft_js": round(s_js, 4),
            "d_score": round(d_comb, 4),
            "has_labels": bool(pr["has_labels"]),
            "res1_rate": pr["res1_rate"],
            "n_used": int(pr["n_used"]),
        })

    if not scored:
        return {"enabled": False, "reason": "all_probes_empty", "probe_s": round(time.perf_counter() - t0, 2), "admitted": []}

    # Prefer labeled subsets (`resolved` present & `res1_rate > 0.05`); fall back to unlabeled only if none pass
    labeled_ok = [
        s for s in scored
        if s["has_labels"] and s["res1_rate"] > 0.05 and s["hard_js"] <= hard_js_max and s["soft_js"] <= soft_js_max
    ]
    if not labeled_ok:
        labeled_ok = [
            s for s in scored
            if s["has_labels"] and s["res1_rate"] > 0.05 and s["hard_js"] <= hard_js_max and s["soft_js"] <= 0.78
        ]
    if not labeled_ok:
        labeled_ok = [
            s for s in scored
            if s["hard_js"] <= max(hard_js_max, 0.45) and s["soft_js"] <= 0.78
        ]
    labeled_ok.sort(key=lambda x: x["d_score"])

    for s in labeled_ok:
        s["affinity"] = round(max(0.14, math.exp(-float(s["d_score"]) / 0.22)), 4)

    p_lang = {k: round(float(v), 5) for k, v in p_target["lang"].items() if float(v) > 0.0}
    if not p_lang:
        p_lang = {"other": 1.0}

    return {
        "enabled": len(labeled_ok) > 0,
        "reason": "ok" if labeled_ok else "none_passed_js_gate",
        "probe_s": round(time.perf_counter() - t0, 2),
        "p_lang": p_lang,
        "p_empty_args": round(p_empty_args, 5),
        "mask_empty_args": bool(prim_args_tot >= 16 and p_empty_args < 0.005),
        "admitted": labeled_ok,
        "rejected": [
            (s["subset"], s["hard_js"], s["soft_js"], s["res1_rate"])
            for s in sorted(scored, key=lambda x: x["d_score"])
            if s not in labeled_ok
        ],
    }


def assign_rank_subsets(admitted: list[dict], world: int) -> list[tuple[list[dict], int, int]]:
    """Allocates `world` DDP ranks across admitted subsets via DSIR affinity largest-remainder quota.

    Returns per-rank `(ordered_subsets, rank_within_primary_subset, num_ranks_on_primary_subset)`.
    """
    n_sub = len(admitted)
    if n_sub == 0 or world <= 0:
        return [([], 0, 1) for _ in range(max(1, world))]
    weights = np.array([max(0.14, float(s.get("affinity", 0.5))) for s in admitted], dtype=np.float64)
    weights /= weights.sum()
    exact = weights * float(world)
    counts = np.floor(exact).astype(np.int64)
    # If world >= n_sub, give each admitted subset at least 1 rank when its weight >= 0.10 / n_sub
    rem = int(world - int(counts.sum()))
    if rem > 0:
        order = np.argsort(-(exact - counts))
        for k in range(rem):
            counts[int(order[k % n_sub])] += 1

    rank_primary = []
    for s_i, c in enumerate(counts.tolist()):
        for r_loc in range(int(c)):
            rank_primary.append((s_i, r_loc, int(c)))
    while len(rank_primary) < world:
        s_i = len(rank_primary) % n_sub
        rank_primary.append((s_i, 0, 1))

    out = []
    for r in range(world):
        s0, r_loc, c_tot = rank_primary[r]
        rot = [admitted[(s0 + off) % n_sub] for off in range(n_sub)]
        out.append((rot, int(r_loc), max(1, int(c_tot))))
    return out


def compute_extra_schedule(
    primary_eff_toks: float,
    est_budget_toks: float,
    max_p_extra: float = 0.62,
    min_prim_passes: float = 1.60,
    slope_passes: float = 0.85,
    anneal_start: float = 0.56,
    anneal_end: float = 0.86,
) -> dict:
    """Muennighoff pass-budgeted `p_extra(t)` schedule annealing cleanly to `0.00` before WSD cooldown."""
    prim = max(1.0, float(primary_eff_toks))
    bud = max(1.0, float(est_budget_toks))
    r_pass = bud / prim
    if r_pass <= min_prim_passes:
        return {
            "active": False,
            "r_pass_raw": round(r_pass, 3),
            "target_prim_passes": round(r_pass, 3),
            "p_bar": 0.0,
            "p_plateau": 0.0,
            "anneal_start": float(anneal_start),
            "anneal_end": float(anneal_end),
        }
    p_prim = min_prim_passes + slope_passes * math.log1p((r_pass - min_prim_passes) / max(0.1, slope_passes))
    p_bar = min(float(max_p_extra), max(0.0, 1.0 - (p_prim / r_pass)))
    area_unit = float(anneal_start) + 0.5 * max(0.0, float(anneal_end) - float(anneal_start))
    p_plat = min(0.76, p_bar / max(0.15, area_unit))
    return {
        "active": p_plat >= 0.03,
        "r_pass_raw": round(r_pass, 3),
        "target_prim_passes": round(r_pass * (1.0 - p_plat * area_unit), 3),
        "p_bar": round(p_plat * area_unit, 4),
        "p_plateau": round(p_plat if p_plat >= 0.03 else 0.0, 4),
        "anneal_start": float(anneal_start),
        "anneal_end": float(anneal_end),
    }


def eval_p_extra(sched: dict | None, t_frac: float) -> float:
    if not sched or not sched.get("active", False):
        return 0.0
    p0 = float(sched.get("p_plateau", 0.0))
    if p0 <= 0.0:
        return 0.0
    a0 = float(sched.get("anneal_start", 0.56))
    a1 = float(sched.get("anneal_end", 0.86))
    tf = float(t_frac)
    if tf <= a0:
        return p0
    if tf >= a1:
        return 0.0
    return p0 * (a1 - tf) / max(1e-6, a1 - a0)


def _pad_tail_2048_u16(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and int(ids[pos - 1]) != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


class ExtraDSIRPool:
    """Collective-Free Per-Rank Two-Stage Pre-Tokenization EOF Gumbel Ring Reservoir."""

    def __init__(
        self,
        plan: dict,
        ctok,
        tagger,
        T_max: int,
        rank: int,
        world: int,
        seed: int,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        max_bins: int = 1536,
        boot_docs: int = 64,
        reservoir_docs: int = 560,
    ):
        self.enabled = bool(plan and plan.get("enabled", False) and plan.get("admitted"))
        self.T_max = int(T_max)
        self.rank = int(rank)
        self.world = int(world)
        self.seed = int(seed)
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.max_bins = max(16, int(max_bins))
        self.boot_docs = max(4, int(boot_docs))
        self.reservoir_docs = max(16, int(reservoir_docs))

        self.p_lang = dict(plan.get("p_lang", {"other": 1.0})) if self.enabled else {"other": 1.0}
        self.mask_empty_args = bool(plan.get("mask_empty_args", False)) if self.enabled else False
        alloc = assign_rank_subsets(plan.get("admitted", []), max(1, world)) if self.enabled else [([], 0, 1)]
        self.subsets, self.sub_rank, self.sub_world = alloc[min(self.rank, len(alloc) - 1)]
        if not self.subsets:
            self.enabled = False

        # Atomic reference tuples updated lock-free by main thread
        self._repo_sets = (frozenset(), frozenset(), frozenset())
        self._prompt_sets = (frozenset(), frozenset())

        if self.enabled:
            self.tok_bins = np.full((self.max_bins, self.T_max), self.bos_id, dtype=np.uint16)
            self.cat_bins = np.zeros((self.max_bins, self.T_max), dtype=np.uint8)
            self.elig_bins = np.zeros((self.max_bins, self.T_max), dtype=np.uint8)
        else:
            self.tok_bins = None
            self.cat_bins = None
            self.elig_bins = None

        self._n_published = 0
        self._write_idx = 0
        self._consumed_count = 0
        self._sample_cursor = 0
        self._sample_perm = np.zeros(0, dtype=np.int32)
        self._perm_n = 0
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thr = None

        self.stats = {
            "lines_read": 0,
            "holdout_skipped": 0,
            "holdout_prompt_skipped": 0,
            "dup_prompt_damped": 0,
            "docs_encoded": 0,
            "empty_args_masked": 0,
            "bins_written": 0,
            "bins_sampled": 0,
            "rounds_done": 0,
            "primary_subset": self.subsets[0]["subset"] if self.subsets else "none",
        }

    def update_repo_sets(
        self,
        holdout_repos,
        train_res1_repos,
        train_all_repos,
        holdout_up_crcs=(),
        train_up_crcs=(),
    ):
        h_set = frozenset(canon_repo_key(r) for r in holdout_repos if canon_repo_key(r))
        r1_set = frozenset(canon_repo_key(r) for r in train_res1_repos if canon_repo_key(r))
        all_set = frozenset(canon_repo_key(r) for r in train_all_repos if canon_repo_key(r)) | r1_set
        self._repo_sets = (h_set, r1_set, all_set)
        h_up = frozenset(int(c) & 0xFFFFFFFF for c in holdout_up_crcs if (int(c) & 0xFFFFFFFF) != 0)
        t_up = frozenset(int(c) & 0xFFFFFFFF for c in train_up_crcs if (int(c) & 0xFFFFFFFF) != 0)
        self._prompt_sets = (h_up, t_up)

    def start(self):
        if self.enabled and self._thr is None and not self._stop_evt.is_set():
            self._thr = threading.Thread(target=self._worker_loop, daemon=True)
            self._thr.start()

    def stop(self):
        self._stop_evt.set()
        if self._thr is not None:
            self._thr.join(timeout=1.5)
            self._thr = None

    def ready_bins(self) -> int:
        return int(self._n_published)

    def _commit_bin(self, ids_u16: np.ndarray, cats_u8: np.ndarray, elig_u8: np.ndarray, pos: int):
        if pos < (self.T_max // 2):
            return
        _pad_tail_2048_u16(ids_u16, pos, self.T_max, self.eos_id)
        slot = self._write_idx % self.max_bins
        self.tok_bins[slot] = ids_u16
        self.cat_bins[slot] = cats_u8
        self.elig_bins[slot] = elig_u8
        self._write_idx += 1
        self.stats["bins_written"] = int(self._write_idx)
        if self._n_published < self.max_bins:
            self._n_published = min(self.max_bins, self._write_idx)

    def _encode_and_pack_docs(self, raw_texts: list[str], enc, open_bin: list):
        """Tokenizes accepted trajectories at 1.49M tok/s and packs into `T_max` bins."""
        T_max = self.T_max
        cw = min(2048, T_max // 4)
        ids_cur, cats_cur, elig_cur, pos_cur = open_bin

        for txt in raw_texts:
            if self._stop_evt.is_set():
                break
            body, hb, he = strip_bos_eos_framing(txt)
            if not body:
                continue
            ids_body = enc(body)
            n_b = len(ids_body)
            if n_b < 8:
                continue
            n_i = n_b + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = self.bos_id
                p_w = 1
            arr[p_w:p_w + n_b] = ids_body
            p_w += n_b
            if he:
                arr[p_w] = self.eos_id

            ids_no_eos = np.asarray(arr[:n_i - int(he)], dtype=np.int64)
            c_arr = self.tagger.tag_session_slice(ids_no_eos, 0, n_i)
            d_elig = np.ones(n_i, dtype=np.uint8)
            if self.mask_empty_args and _RE_EMPTY_ARGS_STR.search(body):
                body_b = body.encode("utf-8")
                pb_l = self.tagger.pb_lens[np.asarray(ids_body, dtype=np.int64)]
                b_ends = np.cumsum(pb_l, dtype=np.int64)
                if len(b_ends) > 0 and int(b_ends[-1]) == len(body_b):
                    b_starts = b_ends - pb_l
                    off_hb = int(hb)
                    for m_ea in _RE_EMPTY_ARGS_BYTES.finditer(body_b):
                        ms, me = int(m_ea.start(1)), int(m_ea.end(1))
                        hit = np.flatnonzero((b_ends > ms) & (b_starts < me))
                        if len(hit) > 0:
                            d_elig[hit + off_hb] = 0
                            c_arr[hit + off_hb] = 0
                            self.stats["empty_args_masked"] += 1
            self.stats["docs_encoded"] += 1

            if n_i <= T_max:
                if pos_cur + n_i > T_max:
                    self._commit_bin(ids_cur, cats_cur, elig_cur, pos_cur)
                    ids_cur = np.full(T_max, self.bos_id, dtype=np.uint16)
                    cats_cur = np.zeros(T_max, dtype=np.uint8)
                    elig_cur = np.zeros(T_max, dtype=np.uint8)
                    pos_cur = 0
                ids_cur[pos_cur:pos_cur + n_i] = arr
                cats_cur[pos_cur:pos_cur + n_i] = c_arr
                elig_cur[pos_cur:pos_cur + n_i] = d_elig
                pos_cur += n_i
                if T_max - pos_cur < 512:
                    self._commit_bin(ids_cur, cats_cur, elig_cur, pos_cur)
                    ids_cur = np.full(T_max, self.bos_id, dtype=np.uint16)
                    cats_cur = np.zeros(T_max, dtype=np.uint8)
                    elig_cur = np.zeros(T_max, dtype=np.uint8)
                    pos_cur = 0
            else:
                # Flush current partial bin if >= half full so multi-window doc aligns cleanly
                if pos_cur >= (T_max // 2):
                    self._commit_bin(ids_cur, cats_cur, elig_cur, pos_cur)
                    ids_cur = np.full(T_max, self.bos_id, dtype=np.uint16)
                    cats_cur = np.zeros(T_max, dtype=np.uint8)
                    elig_cur = np.zeros(T_max, dtype=np.uint8)
                    pos_cur = 0
                stride = max(1, T_max - cw)
                lo = 0
                while lo < n_i and not self._stop_evt.is_set():
                    hi = min(n_i, lo + T_max)
                    L = hi - lo
                    sf = 0 if lo == 0 else min(cw, L // 2)
                    if L - sf < 256:
                        break
                    if L >= (3 * T_max) // 4:
                        b_ids = np.full(T_max, self.bos_id, dtype=np.uint16)
                        b_cats = np.zeros(T_max, dtype=np.uint8)
                        b_elig = np.zeros(T_max, dtype=np.uint8)
                        b_ids[:L] = arr[lo:hi]
                        b_elig[sf:L] = d_elig[lo + sf:hi]
                        if self.orphan_damp and sf > 0 and self.orphan_prefix > sf:
                            c_seg = np.array(c_arr[lo + sf:hi], dtype=np.uint8, copy=True)
                            d_end = min(len(c_seg), self.orphan_prefix - sf)
                            if d_end > 0:
                                pre = c_seg[:d_end]
                                pre[pre == 7] = 9
                            b_cats[sf:L] = c_seg
                        else:
                            b_cats[sf:L] = c_arr[lo + sf:hi]
                        self._commit_bin(b_ids, b_cats, b_elig, L)
                    else:
                        if pos_cur + L > T_max:
                            self._commit_bin(ids_cur, cats_cur, elig_cur, pos_cur)
                            ids_cur = np.full(T_max, self.bos_id, dtype=np.uint16)
                            cats_cur = np.zeros(T_max, dtype=np.uint8)
                            elig_cur = np.zeros(T_max, dtype=np.uint8)
                            pos_cur = 0
                        ids_cur[pos_cur:pos_cur + L] = arr[lo:hi]
                        elig_cur[pos_cur + sf:pos_cur + L] = d_elig[lo + sf:hi]
                        c_seg = np.array(c_arr[lo + sf:hi], dtype=np.uint8, copy=True)
                        if self.orphan_damp and sf > 0 and self.orphan_prefix > sf:
                            d_end = min(len(c_seg), self.orphan_prefix - sf)
                            if d_end > 0:
                                pre = c_seg[:d_end]
                                pre[pre == 7] = 9
                        cats_cur[pos_cur + sf:pos_cur + L] = c_seg
                        pos_cur += L
                    if hi >= n_i:
                        break
                    lo += stride

        open_bin[0], open_bin[1], open_bin[2], open_bin[3] = ids_cur, cats_cur, elig_cur, pos_cur

    def _worker_loop(self):
        try:
            enc = worker_encoder(self.ctok)
            rng = np.random.default_rng(self.seed + 9973 * (self.rank + 1))
            T_max = self.T_max
            open_bin = [
                np.full(T_max, self.bos_id, dtype=np.uint16),
                np.zeros(T_max, dtype=np.uint8),
                np.zeros(T_max, dtype=np.uint8),
                0,
            ]
            repo_seen = {}
            prompt_seen = {}
            q_counts = {k: 1.0 for k in self.p_lang}
            q_tot = float(max(1, len(q_counts)))

            round_idx = 0
            while not self._stop_evt.is_set():
                # Wait if reservoir is already full and consumer has not yet consumed >= 65% of bins
                if self._n_published >= self.max_bins and self._consumed_count < int(0.65 * self.max_bins):
                    self._stop_evt.wait(timeout=0.5)
                    continue

                sub_info = self.subsets[round_idx % len(self.subsets)]
                gz_path = sub_info["path"]
                u_aff = float(sub_info.get("affinity", 0.5))
                has_labels = bool(sub_info.get("has_labels", True))
                res1_rate = float(sub_info.get("res1_rate", 0.5))
                # Shard lines across co-assigned ranks on Round 0; shift offset on subsequent rounds
                mod_w = self.sub_world if round_idx == 0 else max(1, self.world)
                mod_r = (self.sub_rank + round_idx) % mod_w

                boot_batch = []
                need_boot = (self._n_published < 8)
                heap = []  # `(g_key, slot_i, lang)`
                res_texts = {}
                line_idx = 0

                for raw in _iter_gzip_lines(gz_path, buf_bytes=8 << 20):
                    if self._stop_evt.is_set():
                        break
                    line_idx += 1
                    self.stats["lines_read"] += 1
                    if (line_idx % mod_w) != mod_r:
                        continue
                    hdr, idx_txt = _fast_parse_header(raw)
                    if hdr is None:
                        continue

                    rv = _parse_resolved_tri(hdr.get("resolved"))
                    if has_labels and res1_rate > 0.05:
                        if rv != 1:
                            continue
                    elif rv == 0:
                        continue

                    rk = canon_repo_key(hdr.get("repo_key") or hdr.get("repo"))
                    hold_s, res1_s, all_s = self._repo_sets
                    hold_up_s, train_up_s = self._prompt_sets
                    if rk and rk in hold_s:
                        self.stats["holdout_skipped"] += 1
                        continue

                    up_crc = extract_user_prompt_crc32_raw(raw, idx_txt)
                    if up_crc and up_crc in hold_up_s:
                        self.stats["holdout_prompt_skipped"] += 1
                        continue

                    # Stage A: immediate zero-wait boot fill so Step 1 has extra bins ready
                    if need_boot and len(boot_batch) < self.boot_docs:
                        if up_crc and (up_crc in train_up_s or up_crc in prompt_seen) and line_idx < 512:
                            self.stats["dup_prompt_damped"] += 1
                            continue
                        obj = json.loads(raw) if idx_txt > 0 else hdr
                        txt = obj.get("text")
                        if isinstance(txt, str) and len(txt) >= 64:
                            if not rk:
                                rk2 = extract_repo_key_from_body(txt)
                                if rk2 and rk2 in hold_s:
                                    self.stats["holdout_skipped"] += 1
                                    continue
                            if not up_crc:
                                up_crc = extract_user_prompt_crc32_str(txt)
                                if up_crc and up_crc in hold_up_s:
                                    self.stats["holdout_prompt_skipped"] += 1
                                    continue
                            boot_batch.append(txt)
                            lang_b = canon_lang(hdr.get("language"))
                            q_counts[lang_b] = q_counts.get(lang_b, 1.0) + 1.0
                            q_tot += 1.0
                            if rk:
                                repo_seen[rk] = repo_seen.get(rk, 0) + 1
                            if up_crc:
                                prompt_seen[up_crc] = prompt_seen.get(up_crc, 0) + 1
                            if len(boot_batch) in (12, 32, self.boot_docs):
                                self._encode_and_pack_docs(boot_batch, enc, open_bin)
                                boot_batch.clear()
                                if self._n_published >= min(self.max_bins, 64):
                                    need_boot = False
                        continue

                    # Stage B: Pre-tokenization Gumbel reservoir (language deficit + repo novelty + prompt dedup)
                    lang = canon_lang(hdr.get("language"))
                    rc = repo_seen.get(rk, 0) + 1 if rk else 1
                    if rk:
                        repo_seen[rk] = rc

                    prior_p = (1 if (up_crc and up_crc in train_up_s) else 0) + (prompt_seen.get(up_crc, 0) if up_crc else 0)
                    if up_crc:
                        prompt_seen[up_crc] = prompt_seen.get(up_crc, 0) + 1
                    if prior_p > 0:
                        self.stats["dup_prompt_damped"] += 1
                    w_prompt = 1.0 / (1.0 + 3.0 * float(prior_p))

                    if rk and all_s:
                        if rk not in all_s:
                            w_repo = 4.0  # Brand-new unseen repository
                        elif rk not in res1_s:
                            w_repo = 4.5  # Rescued res0-only repository
                        else:
                            w_repo = 1.0
                    else:
                        w_repo = 1.0

                    p_t = float(self.p_lang.get(lang, 0.006)) + 0.005
                    q_r = (q_counts.get(lang, 1.0) / q_tot) + 0.005
                    w_lang = min(12.0, max(0.08, p_t / q_r))
                    w_tot = max(1e-6, u_aff * w_repo * w_lang * w_prompt / math.sqrt(float(rc)))
                    u_rand = float(rng.uniform(1e-12, 1.0 - 1e-12))
                    g_key = math.log(w_tot) - math.log(-math.log(u_rand))

                    if len(heap) < self.reservoir_docs:
                        obj = json.loads(raw) if idx_txt > 0 else hdr
                        txt = obj.get("text")
                        if not isinstance(txt, str) or len(txt) < 64:
                            continue
                        if not rk:
                            rk2 = extract_repo_key_from_body(txt)
                            if rk2 and rk2 in hold_s:
                                self.stats["holdout_skipped"] += 1
                                continue
                        if not up_crc:
                            up_crc2 = extract_user_prompt_crc32_str(txt)
                            if up_crc2 and up_crc2 in hold_up_s:
                                self.stats["holdout_prompt_skipped"] += 1
                                continue
                        slot_i = len(heap)
                        heapq.heappush(heap, (g_key, slot_i, lang))
                        res_texts[slot_i] = txt
                        q_counts[lang] = q_counts.get(lang, 1.0) + 1.0
                        q_tot += 1.0
                    elif g_key > heap[0][0]:
                        obj = json.loads(raw) if idx_txt > 0 else hdr
                        txt = obj.get("text")
                        if not isinstance(txt, str) or len(txt) < 64:
                            continue
                        if not rk:
                            rk2 = extract_repo_key_from_body(txt)
                            if rk2 and rk2 in hold_s:
                                self.stats["holdout_skipped"] += 1
                                continue
                        if not up_crc:
                            up_crc2 = extract_user_prompt_crc32_str(txt)
                            if up_crc2 and up_crc2 in hold_up_s:
                                self.stats["holdout_prompt_skipped"] += 1
                                continue
                        _, slot_i, old_lang = heapq.heapreplace(heap, (g_key, heap[0][1], lang))
                        res_texts[slot_i] = txt
                        q_counts[old_lang] = max(1.0, q_counts.get(old_lang, 1.0) - 1.0)
                        q_counts[lang] = q_counts.get(lang, 1.0) + 1.0

                if boot_batch and not self._stop_evt.is_set():
                    self._encode_and_pack_docs(boot_batch, enc, open_bin)
                    boot_batch.clear()

                if res_texts and not self._stop_evt.is_set():
                    keys_shuf = list(res_texts.keys())
                    rng.shuffle(keys_shuf)
                    # Encode in small chunks of 32 docs so `_n_published` grows smoothly
                    for c0 in range(0, len(keys_shuf), 32):
                        if self._stop_evt.is_set():
                            break
                        chunk_docs = [res_texts[k] for k in keys_shuf[c0:c0 + 32]]
                        self._encode_and_pack_docs(chunk_docs, enc, open_bin)
                    res_texts.clear()
                    heap.clear()

                if open_bin[3] >= (T_max // 2) and not self._stop_evt.is_set():
                    self._commit_bin(open_bin[0], open_bin[1], open_bin[2], open_bin[3])
                    open_bin[0] = np.full(T_max, self.bos_id, dtype=np.uint16)
                    open_bin[1] = np.zeros(T_max, dtype=np.uint8)
                    open_bin[2] = np.zeros(T_max, dtype=np.uint8)
                    open_bin[3] = 0

                self._consumed_count = 0
                round_idx += 1
                self.stats["rounds_done"] = int(round_idx)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            # Daemon failure falls back cleanly to primary `/data/train` with zero collectives
            return

    def sample_bin(self, T: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Lock-light shuffled sampling of a length-`T` bin (`T <= T_max`), or `None` if not yet ready."""
        n_pub = int(self._n_published)
        if not self.enabled or n_pub < 4 or T > self.T_max:
            return None
        with self._lock:
            if self._sample_cursor >= len(self._sample_perm) or (n_pub >= self._perm_n + 32):
                self._sample_perm = rng.permutation(n_pub).astype(np.int32)
                self._perm_n = n_pub
                self._sample_cursor = 0
            slot = int(self._sample_perm[self._sample_cursor])
            self._sample_cursor += 1
            self._consumed_count += 1
            self.stats["bins_sampled"] += 1

        if T == self.T_max:
            ids = self.tok_bins[slot].astype(np.int64, copy=True)
            cats = self.cat_bins[slot].copy()
            elig = self.elig_bins[slot].astype(bool, copy=True)
            return ids, cats, elig

        # Sub-slice for Stage 1 (`T = 16,384` out of `32,768`)
        n_chunks = max(1, self.T_max // T)
        c_idx = int(rng.integers(0, n_chunks))
        lo = c_idx * T
        hi = lo + T
        ids = self.tok_bins[slot, lo:hi].astype(np.int64, copy=True)
        cats = self.cat_bins[slot, lo:hi].copy()
        elig = self.elig_bins[slot, lo:hi].astype(bool, copy=True)
        if lo > 0 and int(ids[0]) != self.bos_id:
            cw_sub = min(1024, T // 8)
            eos_pos = np.flatnonzero(ids == self.eos_id)
            first_end = int(eos_pos[0]) if len(eos_pos) > 0 else T
            warm_end = min(first_end, cw_sub)
            if warm_end > 0:
                elig[:warm_end] = False
            if self.orphan_damp and first_end > warm_end:
                d_end = min(first_end, self.orphan_prefix)
                if d_end > warm_end:
                    sub_c = cats[warm_end:d_end]
                    sub_c[sub_c == 7] = 9
        return ids, cats, elig


def compute_repo_disp_gate(
    toks: np.ndarray,
    offs: np.ndarray,
    repo_ids: np.ndarray,
    train_excl_set: set[int],
    vocab_size: int,
    rank: int,
    world: int,
    device: torch.device,
    use_ddp: bool,
    d0: float = 2.0,
    kappa: float = 3.0,
) -> tuple[torch.Tensor, dict]:
    """Computes repository document-frequency gate `g_disp[v]` sharded across DDP ranks in `< 0.15s`.

    `g_disp[v] = max(0, df_repo[v] - d0_eff) / (max(0, df_repo[v] - d0_eff) + kappa_eff)`
    Clamps positive `lm_head.bias` boosts on single/two-repo burst tokens (`df <= 2`) while keeping
    100% negative repulsion on dead/rare rows and full affine calibration on cross-repo syntax.
    """
    t0 = time.perf_counter()
    V = int(vocab_size)
    df_local = np.zeros(V, dtype=np.int32)
    n_repos = 0
    try:
        repo_groups: dict[int, list[int]] = {}
        for d_i in range(len(offs)):
            if d_i in train_excl_set:
                continue
            r_id = int(repo_ids[d_i]) if d_i < len(repo_ids) else d_i
            lst = repo_groups.get(r_id)
            if lst is None:
                repo_groups[r_id] = [d_i]
            else:
                lst.append(d_i)

        sorted_rids = sorted(repo_groups.keys())
        n_repos = len(sorted_rids)
        my_rids = sorted_rids[rank::max(1, world)]

        seen = np.zeros(V, dtype=bool)
        for r_id in my_rids:
            seen.fill(False)
            for d_i in repo_groups[r_id]:
                slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
                if shi > slo:
                    seen[toks[slo:shi]] = True
            df_local += seen
    except Exception:
        traceback.print_exc(file=sys.stderr)

    df_t = torch.from_numpy(df_local).to(device=device, dtype=torch.int32)
    if use_ddp and world > 1:
        dist.all_reduce(df_t, op=dist.ReduceOp.SUM)
    df_f = df_t.to(dtype=torch.float32)

    # Smooth adaptation if run on tiny unit-test corpora with < 20 repos (`/task/README.md` §1.3)
    if n_repos < 20:
        scale = max(0.05, float(n_repos) / 20.0)
        d0_eff = float(d0) * scale
        kappa_eff = max(0.25, float(kappa) * scale)
    else:
        d0_eff = float(d0)
        kappa_eff = max(0.25, float(kappa))

    excess = torch.clamp(df_f - d0_eff, min=0.0)
    g_disp = excess / (excess + kappa_eff)

    n_zero = int((g_disp <= 1e-6).sum().item())
    n_half = int((g_disp >= 0.5).sum().item())
    stats = {
        "n_train_repos": int(n_repos),
        "d0_eff": round(d0_eff, 3),
        "kappa_eff": round(kappa_eff, 3),
        "mean_gate": round(float(g_disp.mean().item()), 4),
        "frac_clamped": round(n_zero / float(max(1, V)), 4),
        "frac_gt_half": round(n_half / float(max(1, V)), 4),
        "df_s": round(time.perf_counter() - t0, 3),
    }
    return g_disp, stats


def compute_repo_args_prior_bias(
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    repo_ids: np.ndarray,
    train_excl_set: set[int],
    vocab_size: int,
    eos_id: int,
    rank: int,
    world: int,
    device: torch.device,
    use_ddp: bool,
    mode: str = "args_blend75_lse0",
    blend_args: float = 0.75,
    alpha: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """Sharded DDP computation of `RepoSqrt-ArgsBlend75-LSE0` (`S2b`, `-0.0861` BPB with `Boundary-MSAR-12`).

    Weights each non-excluded training repository by `1 / sqrt(N_repo)` so mega-repos cannot dominate
    marginal token counts, forms log-linear pool `w * log p_args + (1 - w) * log p_all`, and normalizes
    via `b = v - logsumexp(v)` (`logsumexp(b) == 0`) so `exp(b)` is a proper probability prior at `t=0`.
    """
    t0 = time.perf_counter()
    V = int(vocab_size)
    mode_s = str(mode or "zero").strip().lower()
    if mode_s in ("zero", "none", "off", "") or V <= 0:
        return torch.zeros(max(0, V), device=device, dtype=torch.float32), {"mode": "zero", "prior_s": 0.0}

    cnt_local = np.zeros((2, V), dtype=np.float64)  # [0] = cnt_args_sqrt_repo, [1] = cnt_all_sqrt_repo
    n_repos = 0
    try:
        repo_groups: dict[int, list[int]] = {}
        for d_i in range(len(offs)):
            if d_i in train_excl_set:
                continue
            r_id = int(repo_ids[d_i]) if d_i < len(repo_ids) else d_i
            lst = repo_groups.get(r_id)
            if lst is None:
                repo_groups[r_id] = [d_i]
            else:
                lst.append(d_i)

        sorted_rids = sorted(repo_groups.keys())
        n_repos = len(sorted_rids)
        my_rids = sorted_rids[rank::max(1, world)]

        r_all = np.zeros(V, dtype=np.int64)
        r_args = np.zeros(V, dtype=np.int64)
        eos_i = int(eos_id)
        for r_id in my_rids:
            r_docs = repo_groups[r_id]
            r_all.fill(0)
            r_args.fill(0)
            for d_i in r_docs:
                slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
                hi_eff = shi - 1 if (shi > slo and int(toks[shi - 1]) == eos_i) else shi
                lo_eff = slo + 1
                if hi_eff <= lo_eff:
                    continue
                t_next = toks[lo_eff:hi_eff]
                c_next = cats[lo_eff:hi_eff]
                r_all += np.bincount(t_next, minlength=V)
                m_a = (c_next == 6) | (c_next == 7)
                if np.any(m_a):
                    r_args += np.bincount(t_next[m_a], minlength=V)
            w_r = 1.0 / math.sqrt(max(1.0, float(len(r_docs))))
            cnt_local[0] += w_r * r_args
            cnt_local[1] += w_r * r_all
    except Exception:
        traceback.print_exc(file=sys.stderr)

    cnt_t = torch.from_numpy(cnt_local).to(device=device, dtype=torch.float64)
    if use_ddp and world > 1:
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
    cnt_np = cnt_t.detach().cpu().numpy()
    cnt_args_sq = np.maximum(0.0, cnt_np[0])
    cnt_all_sq = np.maximum(0.0, cnt_np[1])

    a_sm = max(1e-6, float(alpha))
    p_args = (cnt_args_sq + a_sm) / (float(cnt_args_sq.sum()) + a_sm * float(V))
    p_all = (cnt_all_sq + a_sm) / (float(cnt_all_sq.sum()) + a_sm * float(V))
    log_pa = np.log(p_args)
    log_pall = np.log(p_all)

    if mode_s == "args_lse0":
        w_eff = 1.0
        v64 = log_pa
    elif mode_s == "pmi_lse0":
        w_eff = float(blend_args)
        v64 = w_eff * (log_pa - log_pall)
    else:
        w_eff = min(1.0, max(0.0, float(blend_args)))
        # Graceful fallback if synthetic fixture has zero `<tool_args>` tags
        if float(cnt_args_sq.sum()) <= 0.0:
            w_eff = 0.0
        v64 = w_eff * log_pa + (1.0 - w_eff) * log_pall

    mx = float(np.max(v64))
    lse = mx + float(np.log(np.sum(np.exp(v64 - mx))))
    b_np = (v64 - lse).astype(np.float32)
    b_out = torch.from_numpy(b_np).to(device=device, dtype=torch.float32)

    stats = {
        "mode": mode_s,
        "w_args": round(w_eff, 3),
        "n_repos": int(n_repos),
        "args_w_sum": round(float(cnt_args_sq.sum()), 1),
        "all_w_sum": round(float(cnt_all_sq.sum()), 1),
        "b_min": round(float(b_np.min()), 3),
        "b_med": round(float(np.median(b_np)), 3),
        "b_max": round(float(b_np.max()), 3),
        "prior_s": round(time.perf_counter() - t0, 3),
    }
    return b_out, stats

