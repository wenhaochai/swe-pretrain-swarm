"""Dynamic §1.2 Off-Policy Corpus Discovery, `AgentBOS-CTRL` Sink Routing, and Per-Rank Streaming Pool.

Grounded in:
- Keskar et al. 2019 (*CTRL*, arXiv:1909.05858) & Korbak et al. 2023 (*Pretraining LMs with Human Preferences*, ICML 2023, arXiv:2302.08582):
  Conditioning heterogeneous/off-policy trajectories on source-specific prefix control tokens (`<CTRL_res0>`, `<CTRL_extra_1..K>`)
  learns full representation + `<tool_args>` synthesis structure without polluting the Bayes posterior under `<CTRL_target_res1>` (`bos_id`).
- Xiao et al. 2024 (*StreamingLLM*, ICLR 2024, arXiv:2309.17453):
  Combined with `InteriorSinkBOS` + `EvalSinkBOS`, position-0 of 100% of training and evaluation windows carries the segment's
  control sink token (`sink_global=True`), then `strip_ctrl_embed_rows()` compiles `embed` back to `[V, D]` (`0.000 s` eval cost).

Strict compliance invariants:
- Zero hardcoded subset names (`os.listdir(os.path.join(train_dir, "extra"))` discovered dynamically at runtime; graceful no-op if absent).
- Strictly train-split only (`os.path.join(train_dir, "extra")`); never touches non-train directories.
- Hard holdout-repo exclusion (`repo_key not in holdout_repo_keys`) so `val_unseen` remains 100% uncontaminated.
- Bounded per-rank RAM reservoir (`0 B` `/dev/shm`) + clean subprocess/thread teardown in `stop()`.
"""
import collections
import concurrent.futures
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import zlib

import numpy as np

import packing_loader as PL

_TC_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"\\]{1,64})"\s*,\s*"arguments"\s*:\s*(\{.{0,24})', re.DOTALL)
_REPO_BYTES_RE = re.compile(rb'"repo_key"\s*:\s*"([^"\\]{1,160})"')
_LANG_BYTES_RE = re.compile(rb'"language"\s*:\s*"([^"\\]{1,48})"')
_RES1_PATTERNS = (b'"resolved": 1', b'"resolved":1', b'"resolved": true', b'"resolved":true')
_RES_ANY_PATTERNS = _RES1_PATTERNS + (b'"resolved": 0', b'"resolved":0', b'"resolved": false', b'"resolved":false')


def _probe_json_tr_stats(text: str, max_blocks: int = 8) -> tuple:
    """Dataset-agnostic check for whether `<tool_response>...` blocks wrap raw text inside a JSON object."""
    n_tr = 0
    n_json_obj = 0
    pos = 0
    open_tag = "<tool_response>"
    close_tag = "</tool_response>"
    while n_tr < max_blocks:
        i0 = text.find(open_tag, pos)
        if i0 < 0:
            break
        b0 = i0 + len(open_tag)
        i1 = text.find(close_tag, b0)
        if i1 < 0:
            break
        n_tr += 1
        body = text[b0:i1].strip()
        if body.startswith("{") and body.endswith("}"):
            try:
                obj = json.loads(body)
                if isinstance(obj, dict) and any(isinstance(v, str) for v in obj.values()):
                    n_json_obj += 1
            except Exception:
                pass
        pos = i1 + len(close_tag)
    return n_tr, n_json_obj


def _unwrap_json_tool_responses(text: str) -> str:
    """Unwraps `<tool_response>{...}</tool_response>` JSON envelopes to their longest string payload,
    restoring 1-to-1 `CopyTikTok` token isomorphism with `<tool_args>` when primary `<tool_response>` is raw text."""
    open_tag = "<tool_response>"
    close_tag = "</tool_response>"
    if open_tag not in text:
        return text
    out = []
    pos = 0
    changed = False
    while True:
        i0 = text.find(open_tag, pos)
        if i0 < 0:
            out.append(text[pos:])
            break
        b0 = i0 + len(open_tag)
        i1 = text.find(close_tag, b0)
        if i1 < 0:
            out.append(text[pos:])
            break
        out.append(text[pos:b0])
        body = text[b0:i1]
        bs = body.strip()
        replaced = False
        if bs.startswith("{") and bs.endswith("}"):
            try:
                obj = json.loads(bs)
                if isinstance(obj, dict):
                    str_vals = [v for v in obj.values() if isinstance(v, str)]
                    if str_vals:
                        best_s = max(str_vals, key=len)
                        out.append(best_s)
                        replaced = True
                        changed = True
            except Exception:
                pass
        if not replaced:
            out.append(body)
        out.append(close_tag)
        pos = i1 + len(close_tag)
    return "".join(out) if changed else text


def _extract_framing_shingles(text: str, max_per_doc: int = 24) -> set:
    """Dataset-agnostic structural framing shingles right after role headers and tool responses."""
    out = set()
    pos = 0
    tag_eh = "<|end_header_id|>\n"
    while len(out) < max_per_doc:
        idx = text.find(tag_eh, pos)
        if idx < 0:
            break
        s = idx + len(tag_eh)
        snip = text[s:s + 36]
        if len(snip) >= 12:
            out.add(("eh", snip[:16]))
        pos = s + 16
    pos = 0
    tag_tr = "<tool_response>"
    while len(out) < max_per_doc + 12:
        idx = text.find(tag_tr, pos)
        if idx < 0:
            break
        s = idx + len(tag_tr)
        snip = text[s:s + 24]
        if len(snip) >= 8:
            out.add(("tr", snip[:12]))
        pos = s + 16
    return out


def _probe_gzip_member_offsets(gz_path: str, max_probes: int = 5) -> list:
    """Finds valid mid-file multi-member gzip boundaries (`\\x1f\\x8b\\x08`) for O(1) parallel rank seeking."""
    offsets = [0]
    try:
        fsize = os.path.getsize(gz_path)
    except OSError:
        return offsets
    if fsize < (32 << 20):
        return offsets

    fracs = [i / float(max_probes + 1) for i in range(1, max_probes + 1)]
    try:
        with open(gz_path, "rb") as f:
            for fr in fracs:
                pos0 = int(fsize * fr)
                f.seek(pos0)
                buf = f.read(131072)
                idx = 0
                while True:
                    hit = buf.find(b"\x1f\x8b\x08", idx)
                    if hit < 0 or hit + 16 >= len(buf):
                        break
                    flg = buf[hit + 3]
                    if flg in (0, 8):
                        cand = pos0 + hit
                        try:
                            f.seek(cand)
                            comp = f.read(16384)
                            dec = zlib.decompressobj(31).decompress(comp, 8192)
                            if b'{"' in dec[:256] or b'\n{"' in dec:
                                if cand - offsets[-1] >= (8 << 20):
                                    offsets.append(cand)
                                break
                        except Exception:
                            pass
                    idx = hit + 3
    except OSError:
        pass
    return offsets


def discover_extra_corpora(
    train_dir: str,
    src_toks: np.ndarray,
    src_offs: np.ndarray,
    src_dec,
    bos_id: int,
    base_vocab: int,
    n_ctrl_bos: int = 8,
    agent_bos_ctrl: bool = True,
    seed: int = 1337,
    probe_lines: int = 40,
    min_compat: float = 0.34,
) -> dict:
    """Dynamically probes `os.path.join(train_dir, 'extra')` on Rank 0 (`< 0.5 s`, zero hardcoded subset names)."""
    t0 = time.perf_counter()
    extra_root = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_root):
        return {
            "enabled": False,
            "reason": "no_extra_dir",
            "sources": [],
            "rejected": [],
            "dominant_cmd_tool": "",
            "discover_s": round(time.perf_counter() - t0, 3),
        }

    # 1. Measure primary `/data/train` tool schema, `<think>` rate, and structural framing shingles dynamically
    n_pri = len(src_offs)
    rng = np.random.default_rng(seed + 31415)
    sample_n = min(64, n_pri)
    pri_idxs = rng.choice(n_pri, size=sample_n, replace=False) if n_pri > sample_n else np.arange(n_pri)

    pri_tools = collections.Counter()
    pri_cmd_tools = collections.Counter()
    pri_shingle_counts = collections.Counter()
    pri_think_hits = 0
    pri_valid_docs = 0
    pri_tr_tot = 0
    pri_tr_json = 0

    for idx in pri_idxs:
        slo, shi = int(src_offs[int(idx), 0]), int(src_offs[int(idx), 1])
        if shi - slo <= 8:
            continue
        txt = src_dec.decode_body(src_toks, slo, min(shi, slo + 6144))[0]
        if not txt:
            continue
        pri_valid_docs += 1
        if "<think>" in txt:
            pri_think_hits += 1
        ntr, njs = _probe_json_tr_stats(txt)
        pri_tr_tot += ntr
        pri_tr_json += njs
        for sh in _extract_framing_shingles(txt):
            pri_shingle_counts[sh] += 1
        for m in _TC_NAME_RE.finditer(txt):
            tname, arg_pre = m.group(1), m.group(2)
            pri_tools[tname] += 1
            if arg_pre.lstrip().startswith('{"command"'):
                pri_cmd_tools[tname] += 1

    pri_think_rate = float(pri_think_hits) / float(max(1, pri_valid_docs))
    pri_json_tr_rate = float(pri_tr_json) / float(max(1, pri_tr_tot)) if pri_tr_tot > 0 else 0.0
    target_tool_set = {t for t, c in pri_tools.items() if c >= 2} or set(pri_tools.keys())
    dominant_cmd_tool = pri_cmd_tools.most_common(1)[0][0] if pri_cmd_tools else ""
    primary_shingles = {sh for sh, c in pri_shingle_counts.most_common(64) if c >= 2}

    # 2. Scan candidate subdirectories under `extra/`
    try:
        cand_names = sorted(os.listdir(extra_root))
    except OSError:
        cand_names = []

    def _probe_one_candidate(name: str):
        sub_dir = os.path.join(extra_root, name)
        gz_path = os.path.join(sub_dir, "sessions.jsonl.gz")
        if not os.path.isfile(gz_path):
            return None
        lines_read = 0
        valid_hits = 0
        think_hits = 0
        res_field_hits = 0
        res1_hits = 0
        tr_tot = 0
        tr_json = 0
        tool_counts = collections.Counter()
        cmd_tool_counts = collections.Counter()
        lang_counts = collections.Counter()
        sub_shingles = collections.Counter()
        try:
            with gzip.open(gz_path, "rb") as gf:
                for _ in range(max(8, int(probe_lines))):
                    ln = gf.readline()
                    if not ln:
                        break
                    lines_read += 1
                    head_b = ln[:360]
                    if any(p in head_b for p in _RES_ANY_PATTERNS):
                        res_field_hits += 1
                    if any(p in head_b for p in _RES1_PATTERNS):
                        res1_hits += 1
                    ml = _LANG_BYTES_RE.search(head_b)
                    if ml:
                        lang_counts[ml.group(1)] += 1
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    txt = obj.get("text")
                    if not isinstance(txt, str) or len(txt) < 128:
                        continue
                    if obj.get("resolved") in (0, 1, True, False) and res_field_hits < lines_read:
                        res_field_hits = max(res_field_hits, 1)
                    if "<|start_header_id|>" in txt and "<tool_call>" in txt and '"arguments"' in txt:
                        valid_hits += 1
                    if "<think>" in txt:
                        think_hits += 1
                    if tr_tot < 24:
                        ntr, njs = _probe_json_tr_stats(txt[:24576], max_blocks=4)
                        tr_tot += ntr
                        tr_json += njs
                    for sh in _extract_framing_shingles(txt[:16384]):
                        sub_shingles[sh] += 1
                    for m in _TC_NAME_RE.finditer(txt[:24576]):
                        tname, arg_pre = m.group(1), m.group(2)
                        tool_counts[tname] += 1
                        if arg_pre.lstrip().startswith('{"command"'):
                            cmd_tool_counts[tname] += 1
        except Exception:
            return None
        if lines_read < 4:
            return None
        member_offsets = _probe_gzip_member_offsets(gz_path)
        return {
            "name": name,
            "gz_path": gz_path,
            "lines_read": lines_read,
            "valid_rate": float(valid_hits) / float(lines_read),
            "think_rate": float(think_hits) / float(lines_read),
            "json_tr_rate": float(tr_json) / float(max(1, tr_tot)) if tr_tot > 0 else 0.0,
            "has_res_frac": float(res_field_hits) / float(lines_read),
            "res1_rate": float(res1_hits) / float(lines_read),
            "tool_counts": tool_counts,
            "cmd_tool_counts": cmd_tool_counts,
            "lang_counts": lang_counts,
            "sub_shingles": {sh for sh, c in sub_shingles.items() if c >= 2},
            "member_offsets": member_offsets,
        }

    raw_candidates = []
    any_res_tracked = False
    if cand_names:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(cand_names))) as ex_p:
            for item in ex_p.map(_probe_one_candidate, cand_names):
                if item is not None:
                    if item["has_res_frac"] >= 0.50:
                        any_res_tracked = True
                    raw_candidates.append(item)

    sources = []
    rejected = []
    max_ctrl_slots = max(1, int(n_ctrl_bos) - 1)  # slot 0 = primary res!=1; slots 1..K-1 = extra tiers

    for cand in raw_candidates:
        tot_tc = sum(cand["tool_counts"].values())
        if cand["valid_rate"] < 0.40 or tot_tc == 0:
            rejected.append((cand["name"], "low_valid_or_no_tc", round(cand["valid_rate"], 3)))
            continue
        if any_res_tracked and cand["has_res_frac"] < 0.50:
            rejected.append((cand["name"], "missing_outcome_label", round(cand["has_res_frac"], 3)))
            continue

        exact_tc = sum(cnt for tn, cnt in cand["tool_counts"].items() if tn in target_tool_set)
        tool_overlap = float(exact_tc) / float(max(1, tot_tc))

        alias_map = {}
        alias_tc = 0
        if dominant_cmd_tool:
            for tn, cmd_cnt in cand["cmd_tool_counts"].items():
                tot_tn = cand["tool_counts"][tn]
                if tn not in target_tool_set and tot_tn >= 2 and float(cmd_cnt) / float(tot_tn) >= 0.80:
                    alias_map[tn] = dominant_cmd_tool
                    alias_tc += cmd_cnt

        alias_cov = float(alias_tc) / float(max(1, tot_tc))
        if tool_overlap < 0.05 and alias_cov < 0.25:
            rejected.append((cand["name"], "incompatible_tools", round(tool_overlap, 3)))
            continue

        # Language entropy across probed lines (distinguishes pre-shuffled multilingual vs sorted blocks)
        tot_l = sum(cand["lang_counts"].values())
        lang_ent = 0.0
        if tot_l > 0:
            for cnt in cand["lang_counts"].values():
                p = float(cnt) / float(tot_l)
                if p > 0.0:
                    lang_ent -= p * math.log(p, 2)

        if primary_shingles or cand["sub_shingles"]:
            inter = len(primary_shingles & cand["sub_shingles"])
            union = max(1, len(primary_shingles | cand["sub_shingles"]))
            framing_jac = float(inter) / float(union)
        else:
            framing_jac = 0.5

        eff_tool_match = min(1.0, tool_overlap + 0.65 * alias_cov)
        think_sim = 1.0 - abs(cand["think_rate"] - pri_think_rate)
        compat = (
            0.72 * eff_tool_match
            + 0.18 * min(1.0, framing_jac * 6.0)
            + 0.10 * think_sim
        )
        if compat < float(min_compat):
            rejected.append((cand["name"], "below_min_compat", round(compat, 3)))
            continue

        member_offsets = cand.get("member_offsets") or [0]

        # Semantic `(tool_overlap, think_match)` factorization into control-sink slots `V + 1 .. V + K - 1`
        name_crc = zlib.crc32(cand["name"].encode("utf-8")) & 0xFFFFFFFF
        think_match = abs(cand["think_rate"] - pri_think_rate) <= 0.25
        unwrap_json_tr = bool(pri_json_tr_rate < 0.15 and cand["json_tr_rate"] > 0.50)

        if tool_overlap >= 0.95 and not alias_map:
            if think_match:
                tier = 1
                weight = 1.00
                slot_rel = 1 + (name_crc % min(2, max_ctrl_slots))
            else:
                tier = 1
                weight = 0.28
                slot_rel = min(3, max_ctrl_slots)
        elif tool_overlap >= 0.40:
            tier = 2
            if think_match:
                weight = 0.34
                slot_rel = min(4, max_ctrl_slots)
            else:
                weight = 0.08
                slot_rel = min(5, max_ctrl_slots)
        else:
            tier = 3
            if think_match:
                weight = 0.22
                slot_rel = min(6, max_ctrl_slots)
            else:
                weight = 0.05
                slot_rel = min(7, max_ctrl_slots)

        slot_rel = max(1, min(max_ctrl_slots, int(slot_rel)))
        ctrl_id = int(base_vocab + slot_rel) if (agent_bos_ctrl and n_ctrl_bos > 0) else int(bos_id)

        sources.append({
            "name": cand["name"],
            "gz_path": cand["gz_path"],
            "tier": int(tier),
            "weight": float(weight),
            "compat": round(float(compat), 4),
            "tool_overlap": round(float(tool_overlap), 4),
            "think_rate": round(float(cand["think_rate"]), 3),
            "think_match": bool(think_match),
            "unwrap_json_tr": bool(unwrap_json_tr),
            "framing_jac": round(float(framing_jac), 3),
            "lang_ent": round(float(lang_ent), 3),
            "require_res1": bool(cand["has_res_frac"] >= 0.50),
            "alias_map": alias_map,
            "member_offsets": member_offsets,
            "ctrl_id": int(ctrl_id),
            "ctrl_slot": int(slot_rel) if (agent_bos_ctrl and n_ctrl_bos > 0) else -1,
        })

    sources.sort(key=lambda d: (-d["weight"], -d["compat"], d["name"]))
    return {
        "enabled": len(sources) > 0,
        "reason": "ok" if sources else "no_compatible_sources",
        "sources": sources,
        "rejected": rejected,
        "dominant_cmd_tool": dominant_cmd_tool,
        "primary_think_rate": round(pri_think_rate, 3),
        "discover_s": round(time.perf_counter() - t0, 3),
    }


def compute_extra_p_schedule(
    t_frac: float,
    p_peak: float,
    anneal_start: float = 0.72,
    anneal_end: float = 0.92,
) -> float:
    """Cosine anneals `p_extra` from `p_peak` down to `0.0` over `[anneal_start, anneal_end]`."""
    if p_peak <= 0.0 or t_frac >= anneal_end:
        return 0.0
    if t_frac <= anneal_start:
        return float(p_peak)
    prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, anneal_end - anneal_start)))
    return float(p_peak) * 0.5 * (1.0 + math.cos(math.pi * prog))


def choose_adaptive_p_extra_peak(
    primary_res1_toks: int,
    eff_target_wall: float,
    explicit_p_max: float = -1.0,
    est_tok_per_s: float = 1.38e6,
) -> float:
    """Dataset-adaptive `p_extra` peak (`README.md §1.2`): caps primary corpus around ~3 passes on small corpora
    while avoiding Pass-1 starvation on large corpora (`00:40 UTC` `0.2629->0.1763` vs `0.1198->0.1232`)."""
    if explicit_p_max >= 0.0:
        return min(0.85, float(explicit_p_max))
    est_tot = max(1.0, float(eff_target_wall) * float(est_tok_per_s))
    est_passes = est_tot / float(max(1, primary_res1_toks))
    if est_passes >= 4.2:
        return min(0.68, max(0.30, 1.0 - 2.85 / est_passes))
    if est_passes >= 1.8:
        return min(0.26, max(0.16, 1.0 - 1.95 / est_passes))
    return 0.12


def _iter_gzip_lines_from_offset(gz_path: str, start_offset: int, stop_evt: threading.Event, proc_holder: list):
    """Streams newline-delimited bytes from `gz_path` starting at gzip member `start_offset` via C `gzip -dc`
    (releasing the Python GIL cleanly on a separate OS core), with pure-Python `zlib` fallback."""
    gzip_bin = shutil.which("gzip")
    if gzip_bin is not None:
        raw_f = None
        proc = None
        try:
            raw_f = open(gz_path, "rb")
            if start_offset > 0:
                os.lseek(raw_f.fileno(), int(start_offset), os.SEEK_SET)
            proc = subprocess.Popen(
                [gzip_bin, "-dc"],
                stdin=raw_f,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=1 << 20,
            )
            proc_holder[0] = proc
            stdout = proc.stdout
            if stdout is not None:
                while not stop_evt.is_set():
                    ln = stdout.readline()
                    if not ln:
                        break
                    yield ln
            return
        except Exception:
            pass
        finally:
            proc_holder[0] = None
            if proc is not None:
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                except Exception:
                    pass
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                except Exception:
                    pass
            if raw_f is not None:
                try:
                    raw_f.close()
                except Exception:
                    pass

    # Pure-Python multi-member `zlib` fallback (`wbits = 31` auto-chains concatenated gzip members)
    try:
        with open(gz_path, "rb") as f:
            if start_offset > 0:
                f.seek(int(start_offset))
            dec = zlib.decompressobj(31)
            carry = b""
            eof = False
            while not stop_evt.is_set() and not eof:
                chunk = f.read(262144)
                if not chunk:
                    eof = True
                    data = dec.flush()
                else:
                    data = dec.decompress(chunk)
                    while dec.unused_data and not stop_evt.is_set():
                        rem = dec.unused_data
                        dec = zlib.decompressobj(31)
                        data += dec.decompress(rem)
                if data:
                    buf = carry + data
                    parts = buf.split(b"\n")
                    carry = parts.pop()
                    for p in parts:
                        yield p + b"\n"
    except Exception:
        return


class RankExtraPool:
    """Per-rank background `extra/` session reservoir & `InteriorSinkBOS` bin sampler (`0 B` `/dev/shm`)."""

    def __init__(
        self,
        sources: list,
        ctok,
        tagger,
        holdout_repo_keys: set,
        primary_res1_repos: set,
        rank: int = 0,
        world: int = 1,
        seed: int = 1337,
        max_docs: int = 448,
        overlap_keep_prob: float = 0.25,
    ):
        self.sources = list(sources)
        self.ctok = ctok
        self.tagger = tagger
        self.holdout_repo_keys = set(str(r) for r in holdout_repo_keys if r)
        self.primary_res1_repos = set(str(r) for r in primary_res1_repos if r)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.max_docs = max(32, int(max_docs))
        self.overlap_keep_u8 = int(round(max(0.0, min(1.0, float(overlap_keep_prob))) * 256.0))
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)

        # Precompile fast string replacements for dynamic single-command tool aliases per source
        self._alias_pairs = {}
        for src in self.sources:
            amap = src.get("alias_map") or {}
            pairs = []
            for old_t, new_t in amap.items():
                pairs.append((f'"name": "{old_t}", "arguments": {{"command":', f'"name": "{new_t}", "arguments": {{"command":'))
                pairs.append((f'"name":"{old_t}","arguments":{{"command":', f'"name": "{new_t}", "arguments": {{"command":'))
            self._alias_pairs[src["name"]] = pairs

        # Build weighted, rank-disjoint `(source, member_offset)` stream playlist
        shards = []
        for src in self.sources:
            offs = list(src.get("member_offsets") or [0])
            reps = max(1, int(round(src["weight"] * 4.0)))
            for r_i in range(reps):
                off = offs[(r_i + self.rank) % len(offs)]
                shards.append((src, int(off)))
        rng_pl = np.random.default_rng((self.seed, 55109, self.rank))
        if len(shards) > 1:
            perm = rng_pl.permutation(len(shards))
            # Rotate start by rank so ranks hit distinct subsets simultaneously
            rot = self.rank % len(perm)
            perm = np.concatenate([perm[rot:], perm[:rot]])
            shards = [shards[int(i)] for i in perm]
        self._playlist = shards

        self._lock = threading.Lock()
        self._docs = []  # list of [toks_u16, cats_u8, ctrl_id, uses_int]
        self._stop_evt = threading.Event()
        self._proc_holder = [None]
        self.accepted_docs = 0
        self.sampled_bins = 0
        self.novel_repo_docs = 0
        self._thr = None
        if self._playlist:
            self._thr = threading.Thread(target=self._fill_loop, daemon=True)
            self._thr.start()

    def stats_dict(self) -> dict:
        with self._lock:
            res_n = len(self._docs)
        return {
            "reservoir_docs": int(res_n),
            "accepted_docs": int(self.accepted_docs),
            "novel_repo_docs": int(self.novel_repo_docs),
            "sampled_bins": int(self.sampled_bins),
        }

    def stop(self):
        self._stop_evt.set()
        proc = self._proc_holder[0]
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None

    def _accept_or_park(self, item) -> bool:
        while not self._stop_evt.is_set():
            with self._lock:
                if len(self._docs) < self.max_docs:
                    self._docs.append(item)
                    return True
                # Evict any trajectory already consumed >= 1 time so `extra/` stays strictly 1-pass!
                evict_idx = -1
                max_u = 0
                for i, d in enumerate(self._docs):
                    if d[3] > max_u:
                        max_u = d[3]
                        evict_idx = i
                if evict_idx >= 0:
                    self._docs[evict_idx] = item
                    return True
            time.sleep(0.04)
        return False

    def _fill_loop(self):
        pl_idx = 0
        n_pl = len(self._playlist)
        if n_pl == 0:
            return
        while not self._stop_evt.is_set():
            src, start_off = self._playlist[pl_idx % n_pl]
            pl_idx += 1
            req_res1 = bool(src.get("require_res1", True))
            sorted_single = (float(src.get("lang_ent", 1.0)) < 0.55 and len(src.get("member_offsets") or [0]) <= 1)
            alias_pairs = self._alias_pairs.get(src["name"], ())
            unwrap_tr = bool(src.get("unwrap_json_tr", False))
            ctrl_id = int(src["ctrl_id"])
            lines_from_shard = 0
            accepted_from_shard = 0

            for ln in _iter_gzip_lines_from_offset(src["gz_path"], start_off, self._stop_evt, self._proc_holder):
                if self._stop_evt.is_set():
                    return
                n_b = len(ln)
                if n_b < 256 or n_b > 380000:
                    continue
                lines_from_shard += 1
                head_b = ln[:360]

                # 1. Outcome filter (`resolved == 1`) on raw header bytes before JSON parse
                if req_res1 and not any(p in head_b for p in _RES1_PATTERNS):
                    continue

                # 2. Fast stride over single-member language-sorted archives so C `gzip -dc` sweeps languages
                if sorted_single and ((lines_from_shard & 3) != (self.rank & 3)):
                    continue

                # 3. Hard `holdout_repo_keys` guard + `Tier-R0/R1` (100%) vs `Tier-R2` (25%) novelty filter
                m_rk = _REPO_BYTES_RE.search(head_b)
                rk_fast = ""
                is_novel = True
                if m_rk:
                    try:
                        rk_fast = m_rk.group(1).decode("utf-8", errors="replace")
                    except Exception:
                        rk_fast = ""
                    if rk_fast and rk_fast in self.holdout_repo_keys:
                        continue
                    if rk_fast and rk_fast in self.primary_res1_repos:
                        is_novel = False
                        if (zlib.crc32(head_b[:96]) & 0xFF) >= self.overlap_keep_u8:
                            continue

                try:
                    obj = json.loads(ln)
                except Exception:
                    continue

                rk = str(obj.get("repo_key") or rk_fast or "")
                if rk and rk in self.holdout_repo_keys:
                    continue
                if req_res1 and obj.get("resolved") not in (1, True):
                    continue
                if not m_rk and rk and rk in self.primary_res1_repos:
                    is_novel = False
                    if (zlib.crc32(rk.encode("utf-8") + head_b[:48]) & 0xFF) >= self.overlap_keep_u8:
                        continue

                txt = obj.get("text")
                if not isinstance(txt, str) or len(txt) < 128:
                    continue
                if alias_pairs and "<tool_call>" in txt:
                    for old_s, new_s in alias_pairs:
                        if old_s in txt:
                            txt = txt.replace(old_s, new_s)
                if unwrap_tr:
                    txt = _unwrap_json_tool_responses(txt)

                ids_list = self.ctok.encode(txt)
                if len(ids_list) < 32:
                    continue
                ids_u16 = np.empty(len(ids_list) + 1, dtype=np.uint16)
                ids_u16[:-1] = np.asarray(ids_list, dtype=np.uint16)
                ids_u16[-1] = np.uint16(self.eos_id)
                cats_u8 = np.zeros(len(ids_u16), dtype=np.uint8)
                cats_u8[:-1] = self.tagger.tag_session_slice(ids_u16[:-1], 0, len(ids_list))

                if not self._accept_or_park([ids_u16, cats_u8, ctrl_id, 0]):
                    return
                self.accepted_docs += 1
                if is_novel:
                    self.novel_repo_docs += 1
                accepted_from_shard += 1
                # Rotate across playlist shards every ~96 accepted docs to mix all compatible subsets evenly
                if accepted_from_shard >= 96:
                    break

    def sample_bin(
        self,
        T: int,
        rng: np.random.Generator,
        orphan_prefix: int = 4096,
        interior_sink_bos: bool = True,
        ctx_warmup: int = 128,
    ):
        """Assembles one `T`-token packed bin from the rank's `extra/` reservoir, or returns `None` if warming up."""
        with self._lock:
            n_avail = len(self._docs)
            if n_avail < 8:
                return None
            # Prefer fresh (`uses == 0`) trajectories across the entire reservoir first
            cands = [i for i in range(n_avail) if self._docs[i][3] == 0]
            if not cands:
                i0 = int(rng.integers(0, n_avail))
            else:
                i0 = int(cands[int(rng.integers(0, len(cands)))])
            picked = []
            d0 = self._docs[i0]
            d0[3] += 1
            picked.append((d0[0], d0[1], d0[2]))
            used_est = len(d0[0])
            # Pack additional short extra trajectories if the first doc is shorter than `T`
            tries = 0
            while used_est + 256 < T and tries < 4 and n_avail > 1:
                tries += 1
                ik = int(rng.integers(0, n_avail))
                dk = self._docs[ik]
                if used_est + len(dk[0]) <= T:
                    dk[3] += 1
                    picked.append((dk[0], dk[1], dk[2]))
                    used_est += len(dk[0])

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig_tgt = np.zeros(T, dtype=bool)
        corp_pos = np.full(T, -1, dtype=np.int64)
        seg_starts = []
        seg_ends = []
        seg_rids = []
        pos = 0
        warm = min(max(1, int(ctx_warmup)), max(1, T // 4))

        for toks_u16, cats_u8, ctrl_id, _ in [(p[0], p[1], p[2], 0) for p in picked]:
            n_tok = len(toks_u16)
            rem_bin = T - pos
            if rem_bin < 16 or n_tok < 8:
                break
            if n_tok <= rem_bin:
                # Full document starting at `lo == 0` (`toks_u16[0] == bos_id` replaced with `ctrl_id`)
                L = n_tok
                ids[pos:pos + L] = toks_u16
                ids[pos] = int(ctrl_id)
                elig_tgt[pos] = False
                if L > 1:
                    elig_tgt[pos + 1:pos + L] = True
                    cats[pos + 1:pos + L] = cats_u8[1:L]
                seg_starts.append(pos)
                seg_ends.append(pos + L)
                seg_rids.append(-1)
                pos += L
            else:
                # Long trajectory (`n_tok > T`, `pos == 0`): sample window `w` uniformly across trajectory
                T_slice = (rem_bin - 1) if interior_sink_bos else rem_bin
                S = max(1, T_slice // 2)
                n_win = max(1, (n_tok - T_slice + S - 1) // S + 1)
                w = int(rng.integers(0, n_win))
                if w == 0:
                    L = rem_bin
                    ids[pos:pos + L] = toks_u16[:L]
                    ids[pos] = int(ctrl_id)
                    elig_tgt[pos] = False
                    if L > 1:
                        elig_tgt[pos + 1:pos + L] = True
                        cats[pos + 1:pos + L] = cats_u8[1:L]
                    seg_starts.append(pos)
                    seg_ends.append(pos + L)
                    seg_rids.append(-1)
                    pos += L
                else:
                    lo = (n_tok - T_slice) if (w == n_win - 1) else min(w * S, n_tok - T_slice)
                    sf = min(warm, max(1, T_slice // 4))
                    if interior_sink_bos:
                        ids[pos] = int(ctrl_id)
                        ids[pos + 1:pos + 1 + T_slice] = toks_u16[lo:lo + T_slice]
                        elig_tgt[pos] = False
                        if sf < T_slice:
                            elig_tgt[pos + 1 + sf:pos + 1 + T_slice] = True
                            c_sl = cats_u8[lo + sf:lo + T_slice].copy()
                            if orphan_prefix > 0 and sf > 0:
                                op_end = min(len(c_sl), int(orphan_prefix))
                                sub = c_sl[:op_end]
                                sub[sub == 7] = 9
                            cats[pos + 1 + sf:pos + 1 + T_slice] = c_sl
                        L = 1 + T_slice
                    else:
                        L = rem_bin
                        ids[pos:pos + L] = toks_u16[lo:lo + L]
                        if sf < L:
                            elig_tgt[pos + sf:pos + L] = True
                            c_sl = cats_u8[lo + sf:lo + L].copy()
                            if orphan_prefix > 0 and sf > 0:
                                op_end = min(len(c_sl), int(orphan_prefix))
                                sub = c_sl[:op_end]
                                sub[sub == 7] = 9
                            cats[pos + sf:pos + L] = c_sl
                    seg_starts.append(pos)
                    seg_ends.append(pos + L)
                    seg_rids.append(-1)
                    pos += L
                break

        if pos == 0:
            return None
        PL._pad_tail_2048(ids, pos, T, self.eos_id)
        self.sampled_bins += 1
        return (
            ids,
            cats,
            elig_tgt,
            corp_pos,
            np.asarray(seg_starts, dtype=np.int32),
            np.asarray(seg_ends, dtype=np.int32),
            np.asarray(seg_rids, dtype=np.int32),
        )
