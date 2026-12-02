"""Runtime Zero-Hardcoding Trajectory-DSIR `/data/train/extra` Discovery, Schema Alignment & Streaming Pool.

Literature grounding:
- Xie et al. 2023 (*Data Selection for Language Models via Importance Resampling / DSIR*, NeurIPS 2023, arXiv:2302.03169):
  Hashed n-gram log-odds importance weighting `log p_tgt(x) / p_pool(x)` selects and weights candidate pools toward the target domain.
- Muennighoff et al. 2023 (*Scaling Data-Constrained Language Models*, NeurIPS 2023, arXiv:2305.16264):
  Mixing fresh unique trajectories caps primary-corpus repetition below the ~4-epoch memorization knee.
- Blakeney et al. 2024 (*Does your data spark joy? Performance gains from domain upsampling at the end of training*, arXiv:2406.03476):
  Annealing auxiliary `p_extra -> 0.0` during WSD cooldown aligns terminal weights and trajectory averages strictly to the target prior.

Strict `README.md §1.2` & pure-static compliance:
- Zero hardcoded subset directory names, tool names, workspace paths, or response wrappers: all target properties are inferred
  dynamically from `/data/train` at runtime, and absence of `train_dir/extra` is an immediate clean no-op.
- Pure training-time data pipeline (`0` inference parameters, `0` `/dev/shm` bytes, `0` child subprocesses).
- Hard canonical-repo + user-prompt fingerprint holdout exclusion (`0.0%` validation leakage).
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import math
import os
import re
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


SYS_HDR = "<|start_header_id|>system<|end_header_id|>\n"
USER_HDR = "<|start_header_id|>user<|end_header_id|>\n"
ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>\n"
EOT_STR = "<|eot_id|>"

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_NON_ALNUM_SEP_RE = re.compile(r"[/_]+")
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_TOP_ROOT_RE = re.compile(r"(?<=[\s\"'`=(])/([A-Za-z][A-Za-z0-9_-]{2,24})/([A-Za-z0-9_.\-+]{2,120})")
_TR_UPPER_HDR_RE = re.compile(r"^\n?([A-Z][A-Z0-9_]{3,24}:\r?\n)")
_ALLCAPS_SENTINEL_RE = re.compile(r"\b([A-Z][A-Z0-9]*(?:_[A-Z0-9]+){3,})\b")
_EMPTY_ARGS_BYTES_RE = re.compile(rb'"arguments"\s*:\s*(\{\s*\})')

_REPO_KEY_BYTES_RE = re.compile(rb'"repo_key"\s*:\s*"([^"\\]{1,180})"')
_REPO_BYTES_RE = re.compile(rb'"repo"\s*:\s*"([^"\\]{1,180})"')
_LANG_BYTES_RE = re.compile(rb'"language"\s*:\s*"([^"\\]{1,48})"')
_RES1_PATTERNS = (b'"resolved": 1', b'"resolved":1', b'"resolved": true', b'"resolved":true')
_RES0_PATTERNS = (b'"resolved": 0', b'"resolved":0', b'"resolved": false', b'"resolved":false')
_RES_ANY_PATTERNS = _RES1_PATTERNS + _RES0_PATTERNS

_DSIR_BINS = 4096


def canon_repo_key(s: Optional[str]) -> str:
    """Canonicalizes repository identifiers across `org/repo`, `org__repo__1.0`, and `org_repo` formats."""
    if not s:
        return ""
    raw = str(s).strip().lower()
    if raw.endswith(".git"):
        raw = raw[:-4]
    raw = _VER_SUFFIX_RE.sub("", raw)
    return _NON_ALNUM_SEP_RE.sub("_", raw).strip("_")


def format_ver_slug(repo: str, repo_key: str, ver_suffix: str = "__1.0") -> str:
    raw = str(repo or "").strip()
    if "/" in raw:
        parts = [p for p in raw.split("/") if p]
        if len(parts) >= 2:
            return f"{parts[0]}__{parts[1]}{ver_suffix}"
    c = canon_repo_key(repo or repo_key)
    if "_" in c:
        idx = c.find("_")
        return f"{c[:idx]}__{c[idx + 1:]}{ver_suffix}"
    return f"{c or 'project'}{ver_suffix}"


def compute_user_prompt_fp(text: str) -> int:
    """64-bit blake2b fingerprint of the first user turn for prompt-disjoint holdout protection."""
    u0 = text.find(USER_HDR)
    if u0 < 0:
        span = text[:1024]
    else:
        s = u0 + len(USER_HDR)
        e = text.find(EOT_STR, s, s + 16384)
        span = text[s:e] if e > s else text[s:s + 2048]
    norm = " ".join(span.strip().lower().split())[:1024]
    if not norm:
        return 0
    return int.from_bytes(hashlib.blake2b(norm.encode("utf-8", "ignore"), digest_size=8, person=b"ex_prm").digest(), "little")


def _accum_dsir_3grams(text: str, counts: np.ndarray, max_asst_turns: int = 8):
    """Accumulates hashed byte 3-grams over assistant turns (`<think>` + `<tool_call>`) into `counts[_DSIR_BINS]`."""
    pos = 0
    turns = 0
    while turns < max_asst_turns:
        i0 = text.find(ASST_HDR, pos)
        if i0 < 0:
            break
        s = i0 + len(ASST_HDR)
        e = text.find(EOT_STR, s, s + 16384)
        chunk = text[s:e] if e > s else text[s:s + 4096]
        pos = (e + len(EOT_STR)) if e > s else (s + 4096)
        turns += 1
        b = chunk[:3072].encode("utf-8", "ignore")
        n = len(b)
        if n < 3:
            continue
        arr = np.frombuffer(b, dtype=np.uint8).astype(np.uint32)
        h = ((arr[:-2] * 1315423911) ^ (arr[1:-1] * 2654435761) ^ arr[2:]) & (_DSIR_BINS - 1)
        counts += np.bincount(h, minlength=_DSIR_BINS)


def _dsir_log_probs(counts: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    smoothed = counts.astype(np.float64) + float(alpha)
    return np.log(smoothed / max(1e-12, float(smoothed.sum())))


@dataclass
class PrimaryCorpusProfile:
    sys_prompt: str = ""
    has_think: bool = True
    think_rate: float = 1.0
    exec1_key_to_tool: Dict[str, str] = field(default_factory=dict)
    term_tool: str = ""
    tool_names: Set[str] = field(default_factory=set)
    empty_args_rate: float = 0.0
    multi_arg_rate: float = 0.0
    tool_resp_is_json: bool = False
    modal_tr_header: str = ""
    ws_root: str = ""
    ws_ver_suffix: str = "__1.0"
    uses_ws_ver: bool = False
    known_sentinels: Set[str] = field(default_factory=set)
    dsir_counts: np.ndarray = field(default_factory=lambda: np.zeros(_DSIR_BINS, dtype=np.int64))
    dsir_log_p: np.ndarray = field(default_factory=lambda: np.full(_DSIR_BINS, -math.log(_DSIR_BINS), dtype=np.float64))
    n_sampled: int = 0


@dataclass
class ExtraSubsetSpec:
    name: str
    gz_path: str
    family: str  # "native" | "norm_twin" | "rejected"
    tier: int
    weight: float
    dsir_kl: float
    think_rate: float
    res1_rate: float
    lang_ent: float
    require_res1: bool
    dominant_lang: bytes
    alias_map: Dict[str, str] = field(default_factory=dict)
    unwrap_json_tr: bool = False
    strip_tr_prefix: str = ""
    src_ws_root: str = ""
    strip_sentinel: str = ""
    mask_empty_args: bool = False
    gz_bytes: int = 0
    member_offsets: List[int] = field(default_factory=lambda: [0])
    reason: str = ""


def profile_primary_corpus(
    toks: np.ndarray,
    offs: np.ndarray,
    excl_doc_set: Set[int],
    ctok,
    max_docs: int = 64,
    seed: int = 1337,
) -> PrimaryCorpusProfile:
    """Profiles retokenized `/data/train` sessions in `< 0.1 s` with zero hardcoded tool or path assumptions."""
    n_tot = len(offs)
    elig = [i for i in range(n_tot) if i not in excl_doc_set and int(offs[i, 1] - offs[i, 0]) > 16]
    if not elig:
        elig = list(range(n_tot))
    rng = np.random.default_rng((int(seed), 424242))
    if len(elig) > max_docs:
        chosen = rng.choice(elig, size=int(max_docs), replace=False)
    else:
        chosen = elig

    sys_counts = collections.Counter()
    exec1_by_key: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    term_counts = collections.Counter()
    tool_counts = collections.Counter()
    root_counts = collections.Counter()
    ver_suf_counts = collections.Counter()
    tr_hdr_counts = collections.Counter()
    sentinels: Set[str] = set()
    dsir_counts = np.zeros(_DSIR_BINS, dtype=np.int64)

    n_docs = 0
    n_think = 0
    n_tc_tot = 0
    n_tc_empty = 0
    n_tc_multi = 0
    n_tr_tot = 0
    n_tr_json = 0
    n_ws_ver_docs = 0
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)

    for idx in chosen:
        slo, shi = int(offs[int(idx), 0]), int(offs[int(idx), 1])
        if shi - slo <= 4:
            continue
        a_lo = slo + (1 if int(toks[slo]) == bos_id else 0)
        a_hi = shi - (1 if int(toks[shi - 1]) == eos_id else 0)
        if a_hi <= a_lo:
            continue
        # Decode head + tail slices so both system prompt and terminal tool call are observed fast
        if a_hi - a_lo <= 12288:
            text = ctok.decode(toks[a_lo:a_hi].tolist())
        else:
            t_head = ctok.decode(toks[a_lo:a_lo + 8192].tolist())
            t_tail = ctok.decode(toks[a_hi - 4096:a_hi].tolist())
            text = t_head + "\n" + t_tail
        if not text:
            continue
        n_docs += 1
        s0 = text.find(SYS_HDR)
        if s0 >= 0:
            bs = s0 + len(SYS_HDR)
            be = text.find(EOT_STR, bs, bs + 32768)
            if be > bs:
                sys_counts[text[bs:be]] += 1
        if "<think>" in text:
            n_think += 1
        _accum_dsir_3grams(text, dsir_counts)

        doc_has_ver = False
        last_tname = ""
        for m in _TOOL_CALL_RE.finditer(text):
            try:
                obj = json.loads(m.group(1))
            except Exception:
                continue
            tname = obj.get("name")
            targs = obj.get("arguments")
            if isinstance(targs, str):
                try:
                    targs = json.loads(targs)
                except Exception:
                    targs = {}
            if not isinstance(tname, str) or not isinstance(targs, dict):
                continue
            n_tc_tot += 1
            tool_counts[tname] += 1
            last_tname = tname
            if len(targs) == 0:
                n_tc_empty += 1
            elif len(targs) == 1:
                k_only, v_only = next(iter(targs.items()))
                if isinstance(v_only, str) and len(v_only) >= 2:
                    exec1_by_key[k_only][tname] += 1
            else:
                n_tc_multi += 1
            raw_tc = m.group(1)
            for sm in _ALLCAPS_SENTINEL_RE.finditer(raw_tc):
                sentinels.add(sm.group(1))
            for rm in _TOP_ROOT_RE.finditer(raw_tc):
                r_root, r_sub = rm.group(1), rm.group(2)
                root_counts[r_root] += 1
                vm = _VER_SUFFIX_RE.search(r_sub)
                if vm:
                    doc_has_ver = True
                    ver_suf_counts[vm.group(0)] += 1
        if last_tname:
            term_counts[last_tname] += 1
        if doc_has_ver:
            n_ws_ver_docs += 1

        for m in _TOOL_RESP_RE.finditer(text):
            body = m.group(1)
            bs = body.strip()
            if not bs:
                continue
            n_tr_tot += 1
            if bs.startswith("{") and bs.endswith("}"):
                try:
                    robj = json.loads(bs)
                    if isinstance(robj, dict) and any(isinstance(v, str) for v in robj.values()):
                        n_tr_json += 1
                except Exception:
                    pass
            hm = _TR_UPPER_HDR_RE.match(body)
            if hm:
                tr_hdr_counts[hm.group(1)] += 1

    top_sys = ""
    if sys_counts:
        cand_sys, cand_cnt = sys_counts.most_common(1)[0]
        if cand_cnt >= max(2, int(0.35 * max(1, n_docs))):
            top_sys = cand_sys

    exec1_map = {k: cnts.most_common(1)[0][0] for k, cnts in exec1_by_key.items() if cnts}
    term_tool = term_counts.most_common(1)[0][0] if term_counts else ""
    tot_tc = max(1, sum(tool_counts.values()))
    keep_tools = {t for t, c in tool_counts.items() if c >= max(2, int(0.005 * tot_tc))}
    if term_tool:
        keep_tools.add(term_tool)
    keep_tools.update(exec1_map.values())

    modal_tr_hdr = ""
    if tr_hdr_counts and n_tr_tot > 0:
        hdr_s, hdr_c = tr_hdr_counts.most_common(1)[0]
        if hdr_c >= 0.25 * n_tr_tot:
            modal_tr_hdr = hdr_s

    ws_root = ""
    if root_counts and n_docs > 0:
        r_s, r_c = root_counts.most_common(1)[0]
        if r_c >= max(2, int(0.35 * n_docs)):
            ws_root = r_s
    ws_ver = ver_suf_counts.most_common(1)[0][0] if ver_suf_counts else "__1.0"
    think_rate = float(n_think) / float(max(1, n_docs))

    return PrimaryCorpusProfile(
        sys_prompt=top_sys,
        has_think=(think_rate >= 0.50),
        think_rate=think_rate,
        exec1_key_to_tool=exec1_map,
        term_tool=term_tool,
        tool_names=keep_tools,
        empty_args_rate=float(n_tc_empty) / float(max(1, n_tc_tot)),
        multi_arg_rate=float(n_tc_multi) / float(max(1, n_tc_tot)),
        tool_resp_is_json=(float(n_tr_json) / float(max(1, n_tr_tot)) >= 0.50) if n_tr_tot > 0 else False,
        modal_tr_header=modal_tr_hdr,
        ws_root=ws_root,
        ws_ver_suffix=ws_ver,
        uses_ws_ver=(float(n_ws_ver_docs) / float(max(1, n_docs)) >= 0.35),
        known_sentinels=sentinels,
        dsir_counts=dsir_counts,
        dsir_log_p=_dsir_log_probs(dsir_counts),
        n_sampled=n_docs,
    )


def _iter_gz_lines(gz_path: str, start_offset: int = 0, stop_evt: Optional[threading.Event] = None):
    """Streams newline-delimited UTF-8 byte lines via C++ `pyarrow.input_stream` (when offset==0) or multi-member `zlib`."""
    if start_offset <= 0:
        try:
            import pyarrow as pa

            with pa.input_stream(gz_path, compression="gzip", buffer_size=8388608) as stream:
                rem = b""
                while stop_evt is None or not stop_evt.is_set():
                    chunk = stream.read(2097152)
                    if not chunk:
                        if rem:
                            yield rem
                        return
                    parts = (rem + chunk).split(b"\n")
                    rem = parts.pop()
                    for ln in parts:
                        if ln:
                            yield ln
                return
        except Exception:
            pass

    try:
        with open(gz_path, "rb") as fp:
            if start_offset > 0:
                fp.seek(int(start_offset))
            dec = zlib.decompressobj(31)
            rem = b""
            eof = False
            while (stop_evt is None or not stop_evt.is_set()) and not eof:
                raw = fp.read(524288)
                if not raw:
                    eof = True
                    out = dec.flush()
                else:
                    out = dec.decompress(raw)
                    while dec.unused_data and (stop_evt is None or not stop_evt.is_set()):
                        leftover = dec.unused_data
                        dec = zlib.decompressobj(31)
                        out += dec.decompress(leftover)
                if out:
                    parts = (rem + out).split(b"\n")
                    rem = parts.pop()
                    for ln in parts:
                        if ln:
                            yield ln
            if rem and (stop_evt is None or not stop_evt.is_set()):
                yield rem
    except Exception:
        return


def _probe_gzip_member_offsets(gz_path: str, max_probes: int = 7) -> List[int]:
    """Finds valid mid-file multi-member gzip boundaries (`\\x1f\\x8b\\x08`) for O(1) rank-disjoint seeking."""
    offsets = [0]
    try:
        fsize = os.path.getsize(gz_path)
    except OSError:
        return offsets
    if fsize < (24 << 20):
        return offsets
    try:
        with open(gz_path, "rb") as fp:
            for i in range(1, max_probes + 1):
                pos0 = int(fsize * (i / float(max_probes + 1)))
                fp.seek(pos0)
                buf = fp.read(131072)
                idx = 0
                while True:
                    hit = buf.find(b"\x1f\x8b\x08", idx)
                    if hit < 0 or hit + 16 >= len(buf):
                        break
                    if buf[hit + 3] in (0, 8):
                        cand = pos0 + hit
                        try:
                            fp.seek(cand)
                            comp = fp.read(16384)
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


def _unwrap_json_tr_match(match: re.Match) -> str:
    body = match.group(1)
    bs = body.strip()
    if bs.startswith("{") and bs.endswith("}"):
        try:
            obj = json.loads(bs)
            if isinstance(obj, dict):
                strs = [v for v in obj.values() if isinstance(v, str)]
                if strs:
                    best = max(strs, key=len)
                    return f"<tool_response>{best}</tool_response>"
        except Exception:
            pass
    return match.group(0)


def normalize_extra_text(
    text: str,
    repo: str,
    repo_key: str,
    spec: ExtraSubsetSpec,
    prof: PrimaryCorpusProfile,
) -> str:
    """Applies runtime-inferred schema alignment (`system` swap, tool aliases, `<tool_response>` unwrap, root slug)."""
    if not text:
        return text

    # 1. Align system prompt to target corpus (`CopyTikTok` superword compression + uniform conditioning)
    sys_changed = False
    if prof.sys_prompt:
        s0 = text.find(SYS_HDR)
        if s0 >= 0:
            bs = s0 + len(SYS_HDR)
            be = text.find(EOT_STR, bs, bs + 32768)
            if be > bs and text[bs:be] != prof.sys_prompt:
                text = text[:bs] + prof.sys_prompt + text[be:]
                sys_changed = True

    if spec.family == "native":
        if sys_changed and prof.uses_ws_ver and prof.ws_root:
            root_p = f"/{prof.ws_root}/"
            if root_p in text:
                ver_slug = format_ver_slug(repo, repo_key, prof.ws_ver_suffix)
                short_name = (
                    repo.rsplit("/", 1)[-1]
                    if "/" in repo
                    else (repo_key.rsplit("__", 1)[-1] if "__" in repo_key else repo_key.rsplit("_", 1)[-1])
                )
                if short_name and ver_slug and short_name != ver_slug:
                    old_p = f"/{prof.ws_root}/{short_name}"
                    new_p = f"/{prof.ws_root}/{ver_slug}"
                    if old_p in text and new_p not in text:
                        for suf in ("/", '"', "'", " ", "\n", "\\", ")"):
                            text = text.replace(old_p + suf, new_p + suf)
        return text

    # 2. Align tool names sharing identical structural JSON argument signatures
    if spec.alias_map and "<tool_call>" in text:
        for src_t, tgt_t in spec.alias_map.items():
            text = text.replace(f'"name": "{src_t}"', f'"name": "{tgt_t}"')
            text = text.replace(f'"name":"{src_t}"', f'"name":"{tgt_t}"')

    # 3. Align alternate top-level workspace root (`/<src_root>` -> `/<tgt_root>/<ver_slug>`)
    if spec.src_ws_root and prof.uses_ws_ver and prof.ws_root and spec.src_ws_root != prof.ws_root:
        src_tok = f"/{spec.src_ws_root}"
        if src_tok in text:
            tgt_tok = f"/{prof.ws_root}/{format_ver_slug(repo, repo_key, prof.ws_ver_suffix)}"
            text = text.replace(src_tok, tgt_tok)

    # 4. Unwrap JSON `<tool_response>` envelopes or strip constant non-target response header line
    if spec.unwrap_json_tr and "<tool_response>" in text:
        text = _TOOL_RESP_RE.sub(_unwrap_json_tr_match, text)
    elif spec.strip_tr_prefix and "<tool_response>" in text:
        pref = spec.strip_tr_prefix
        text = text.replace(f"<tool_response>{pref}", "<tool_response>")
        if not pref.startswith("\n"):
            text = text.replace(f"<tool_response>\n{pref}", "<tool_response>")

    # 5. Strip synthetic terminal all-caps sentinel turn absent from `/data/train`
    if spec.strip_sentinel and spec.strip_sentinel in text:
        first_asst = text.find(ASST_HDR)
        if first_asst >= 0:
            hit = text.rfind(spec.strip_sentinel)
            if hit > first_asst:
                turn_s = text.rfind(ASST_HDR, first_asst, hit)
                if turn_s > first_asst:
                    text = text[:turn_s]

    return text


def _probe_single_subset(name: str, gz_path: str, prof: PrimaryCorpusProfile, probe_docs: int = 16, max_scan: int = 140):
    """Probes one `extra/<name>/sessions.jsonl.gz` stream (`< 0.4 s`) to infer compatibility, schema map, and DSIR KL."""
    n_scanned = 0
    n_res_labeled = 0
    n_res1 = 0
    n_valid = 0
    n_think = 0
    n_tc_tot = 0
    n_tc_empty = 0
    n_tc_multi = 0
    n_tr_tot = 0
    n_tr_json = 0

    tool_counts = collections.Counter()
    exec1_by_key: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    empty_tool_counts = collections.Counter()
    term_counts = collections.Counter()
    tr_hdr_counts = collections.Counter()
    root_counts = collections.Counter()
    term_sentinel_counts = collections.Counter()
    lang_counts = collections.Counter()
    raw_samples: List[Tuple[str, str, str]] = []

    try:
        for ln in _iter_gz_lines(gz_path, start_offset=0):
            if n_scanned >= max_scan or n_valid >= probe_docs:
                break
            n_scanned += 1
            head_b = ln[:420]
            ml = _LANG_BYTES_RE.search(head_b)
            if ml:
                lang_counts[ml.group(1)] += 1
            has_r1 = any(p in head_b for p in _RES1_PATTERNS)
            has_r0 = any(p in head_b for p in _RES0_PATTERNS)
            if has_r1 or has_r0:
                n_res_labeled += 1
            if has_r0 and not has_r1:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            r_val = obj.get("resolved")
            if r_val in (0, 1, True, False):
                n_res_labeled = max(n_res_labeled, 1)
                if r_val not in (1, True):
                    continue
                n_res1 += 1
            text = obj.get("text")
            if not isinstance(text, str) or len(text) < 128:
                continue
            if "<|start_header_id|>" not in text or "<tool_call>" not in text:
                continue
            n_valid += 1
            if "<think>" in text:
                n_think += 1
            raw_samples.append((text, str(obj.get("repo") or ""), str(obj.get("repo_key") or "")))

            last_tc_raw = ""
            last_tname = ""
            scan_text = text if len(text) <= 49152 else (text[:32768] + "\n" + text[-16384:])
            for m in _TOOL_CALL_RE.finditer(scan_text):
                try:
                    tc_obj = json.loads(m.group(1))
                except Exception:
                    continue
                tname = tc_obj.get("name")
                targs = tc_obj.get("arguments")
                if isinstance(targs, str):
                    try:
                        targs = json.loads(targs)
                    except Exception:
                        targs = {}
                if not isinstance(tname, str) or not isinstance(targs, dict):
                    continue
                n_tc_tot += 1
                tool_counts[tname] += 1
                last_tname = tname
                last_tc_raw = m.group(1)
                if len(targs) == 0:
                    n_tc_empty += 1
                    empty_tool_counts[tname] += 1
                elif len(targs) == 1:
                    k_only, v_only = next(iter(targs.items()))
                    if isinstance(v_only, str) and len(v_only) >= 2:
                        exec1_by_key[k_only][tname] += 1
                else:
                    n_tc_multi += 1
                for rm in _TOP_ROOT_RE.finditer(m.group(1)):
                    root_counts[rm.group(1)] += 1
            if last_tname:
                term_counts[last_tname] += 1
            if last_tc_raw:
                for sm in _ALLCAPS_SENTINEL_RE.finditer(last_tc_raw):
                    tok_s = sm.group(1)
                    if tok_s not in prof.known_sentinels:
                        term_sentinel_counts[tok_s] += 1

            for m in _TOOL_RESP_RE.finditer(text[:32768]):
                body = m.group(1)
                bs = body.strip()
                if not bs:
                    continue
                n_tr_tot += 1
                if bs.startswith("{") and bs.endswith("}"):
                    try:
                        robj = json.loads(bs)
                        if isinstance(robj, dict) and any(isinstance(v, str) for v in robj.values()):
                            n_tr_json += 1
                    except Exception:
                        pass
                hm = _TR_UPPER_HDR_RE.match(body)
                if hm:
                    tr_hdr_counts[hm.group(1)] += 1

            # Fast early exit on 0%-think subsets when target requires `<think>`
            if prof.has_think and n_valid >= 6 and n_think == 0:
                return {
                    "name": name,
                    "gz_path": gz_path,
                    "has_res_labels": (n_res_labeled >= max(1, n_scanned // 2)),
                    "rejected_reason": "low_think(0.00)",
                }
    except Exception as exc:
        return {"name": name, "gz_path": gz_path, "has_res_labels": False, "rejected_reason": f"probe_err:{exc}"}

    has_res_labels = (n_res_labeled >= max(2, n_scanned // 3))
    if n_valid < 4 or n_tc_tot == 0:
        return {
            "name": name,
            "gz_path": gz_path,
            "has_res_labels": has_res_labels,
            "rejected_reason": f"insufficient_valid({n_valid}/{n_scanned})",
        }

    think_rate = float(n_think) / float(max(1, n_valid))
    if prof.has_think and think_rate < 0.50:
        return {
            "name": name,
            "gz_path": gz_path,
            "has_res_labels": has_res_labels,
            "rejected_reason": f"low_think({think_rate:.2f})",
        }

    # Build structural tool alias map from matching 1-arg JSON keys + terminal empty-arg tool
    alias_map: Dict[str, str] = {}
    for arg_k, tgt_tool in prof.exec1_key_to_tool.items():
        sub_cnts = exec1_by_key.get(arg_k)
        if sub_cnts:
            src_tool, src_c = sub_cnts.most_common(1)[0]
            if src_tool != tgt_tool and src_tool not in prof.tool_names and src_c >= 2:
                alias_map[src_tool] = tgt_tool
    if prof.term_tool and empty_tool_counts:
        src_emp, emp_c = empty_tool_counts.most_common(1)[0]
        if src_emp != prof.term_tool and src_emp not in prof.tool_names and emp_c >= 2:
            alias_map[src_emp] = prof.term_tool

    native_tc = sum(c for t, c in tool_counts.items() if t in prof.tool_names)
    compat_tc = sum(c for t, c in tool_counts.items() if (t in prof.tool_names or t in alias_map))
    native_share = float(native_tc) / float(max(1, n_tc_tot))
    compat_share = float(compat_tc) / float(max(1, n_tc_tot))
    sub_multi_rate = float(n_tc_multi) / float(max(1, n_tc_tot))

    if compat_share < 0.95:
        return {
            "name": name,
            "gz_path": gz_path,
            "has_res_labels": has_res_labels,
            "rejected_reason": f"tool_mismatch(nat={native_share:.2f},compat={compat_share:.2f})",
        }
    if prof.multi_arg_rate >= 0.20 and sub_multi_rate < 0.10:
        return {
            "name": name,
            "gz_path": gz_path,
            "has_res_labels": has_res_labels,
            "rejected_reason": f"missing_multi_arg_tools({sub_multi_rate:.2f}<0.10)",
        }

    json_tr_rate = float(n_tr_json) / float(max(1, n_tr_tot)) if n_tr_tot > 0 else 0.0
    unwrap_json_tr = bool((not prof.tool_resp_is_json) and json_tr_rate >= 0.50)

    strip_tr_prefix = ""
    if tr_hdr_counts and n_tr_tot > 0:
        hdr_s, hdr_c = tr_hdr_counts.most_common(1)[0]
        if float(hdr_c) / float(n_tr_tot) >= 0.30 and hdr_s != prof.modal_tr_header:
            strip_tr_prefix = hdr_s

    src_ws_root = ""
    if prof.uses_ws_ver and prof.ws_root and root_counts:
        r_s, r_c = root_counts.most_common(1)[0]
        if r_s != prof.ws_root and r_c >= max(2, int(0.30 * n_valid)):
            src_ws_root = r_s

    strip_sentinel = ""
    if term_sentinel_counts:
        s_tok, s_cnt = term_sentinel_counts.most_common(1)[0]
        if s_cnt >= max(2, int(0.25 * n_valid)):
            strip_sentinel = s_tok

    sub_empty_rate = float(n_tc_empty) / float(max(1, n_tc_tot))
    mask_empty_args = bool(prof.empty_args_rate < 0.01 and sub_empty_rate >= 0.015)

    is_native = (
        native_share >= 0.80
        and not alias_map
        and not unwrap_json_tr
        and not strip_tr_prefix
    )
    family = "native" if is_native else "norm_twin"
    tier = 0 if is_native else 1

    tmp_spec = ExtraSubsetSpec(
        name=name,
        gz_path=gz_path,
        family=family,
        tier=tier,
        weight=1.0,
        dsir_kl=0.0,
        think_rate=think_rate,
        res1_rate=float(n_res1) / float(max(1, n_scanned)),
        lang_ent=1.0,
        require_res1=has_res_labels,
        dominant_lang=b"",
        alias_map=alias_map,
        unwrap_json_tr=unwrap_json_tr,
        strip_tr_prefix=strip_tr_prefix,
        src_ws_root=src_ws_root,
        strip_sentinel=strip_sentinel,
        mask_empty_args=mask_empty_args,
    )

    # Compute post-normalization Trajectory-DSIR KL (`KL(P_tgt || P_sub_norm)`) over assistant turns
    sub_dsir = np.zeros(_DSIR_BINS, dtype=np.int64)
    for raw_txt, r_str, rk_str in raw_samples:
        norm_txt = normalize_extra_text(raw_txt, r_str, rk_str, tmp_spec, prof)
        _accum_dsir_3grams(norm_txt, sub_dsir)
    sub_log_p = _dsir_log_probs(sub_dsir)
    p_tgt = np.exp(prof.dsir_log_p)
    dsir_kl = float(np.sum(p_tgt * (prof.dsir_log_p - sub_log_p)))

    tot_l = sum(lang_counts.values())
    lang_ent = 0.0
    dom_lang = b""
    if tot_l > 0:
        dom_lang_cand, dom_c = lang_counts.most_common(1)[0]
        if float(dom_c) / float(tot_l) >= 0.55:
            dom_lang = dom_lang_cand
        for cnt in lang_counts.values():
            p = float(cnt) / float(tot_l)
            if p > 0.0:
                lang_ent -= p * math.log(p, 2)

    try:
        gz_bytes = int(os.path.getsize(gz_path))
    except OSError:
        gz_bytes = 0
    member_offsets = _probe_gzip_member_offsets(gz_path)
    base_w = 1.00 if is_native else 0.30
    dsir_factor = math.exp(-0.55 * max(0.0, min(dsir_kl, 2.5)))
    tmp_spec.dsir_kl = round(dsir_kl, 4)
    tmp_spec.lang_ent = round(lang_ent, 3)
    tmp_spec.dominant_lang = dom_lang
    tmp_spec.gz_bytes = gz_bytes
    tmp_spec.member_offsets = member_offsets
    tmp_spec.weight = round(float(base_w * dsir_factor), 4)
    tmp_spec.reason = f"{family}(kl={dsir_kl:.3f},nat={native_share:.2f})"
    return {
        "name": name,
        "gz_path": gz_path,
        "has_res_labels": has_res_labels,
        "spec": tmp_spec,
    }


def discover_extra_subsets_ddp(
    train_dir: str,
    prof: PrimaryCorpusProfile,
    rank: int = 0,
    world: int = 1,
    dist_mod=None,
    probe_docs: int = 16,
    max_scan: int = 140,
) -> Tuple[List[ExtraSubsetSpec], dict]:
    """Discovers and scores `os.path.join(train_dir, 'extra', '*', 'sessions.jsonl.gz')` across DDP ranks."""
    t0 = time.perf_counter()
    extra_root = os.path.join(str(train_dir), "extra")
    if not os.path.isdir(extra_root):
        return [], {"enabled": False, "reason": "no_extra_dir", "discover_s": 0.0}

    paths = sorted(glob.glob(os.path.join(extra_root, "*", "sessions.jsonl.gz")))
    if not paths:
        return [], {"enabled": False, "reason": "empty_extra_dir", "discover_s": 0.0}

    eff_world = max(1, int(world))
    my_paths = [p for i, p in enumerate(paths) if (i % eff_world) == int(rank)]
    local_res = []
    for p in my_paths:
        sub_name = os.path.basename(os.path.dirname(p))
        local_res.append(_probe_single_subset(sub_name, p, prof, probe_docs=probe_docs, max_scan=max_scan))

    if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized() and eff_world > 1:
        gathered = [None for _ in range(eff_world)]
        dist_mod.all_gather_object(gathered, local_res)
        all_res = [item for sub in gathered for item in (sub or [])]
    else:
        all_res = local_res

    any_res_labels = any(bool(r.get("has_res_labels", False)) for r in all_res)
    kept: List[ExtraSubsetSpec] = []
    rejected = []
    for r in all_res:
        spec: Optional[ExtraSubsetSpec] = r.get("spec")
        if spec is None:
            rejected.append((r["name"], r.get("rejected_reason", "unknown")))
            continue
        if any_res_labels and not r.get("has_res_labels", False):
            rejected.append((r["name"], "missing_outcome_labels"))
            continue
        spec.require_res1 = bool(any_res_labels)
        kept.append(spec)

    est_native_res1_bytes = sum(
        float(s.gz_bytes or (os.path.getsize(s.gz_path) if os.path.isfile(s.gz_path) else 0))
        * (max(0.08, float(s.res1_rate)) if s.require_res1 else 1.0)
        for s in kept
        if s.family == "native"
    )
    twin_base = 0.25 if est_native_res1_bytes >= float(512 << 20) else 0.55
    for s in kept:
        if s.family != "native":
            dsir_f = math.exp(-0.55 * max(0.0, min(s.dsir_kl, 2.5)))
            s.weight = round(float(twin_base * dsir_f), 4)

    kept.sort(key=lambda s: (-s.weight, s.dsir_kl, s.name))
    summary = {
        "enabled": len(kept) > 0,
        "reason": "ok" if kept else "no_compatible_subsets",
        "discover_s": round(time.perf_counter() - t0, 3),
        "n_kept": len(kept),
        "n_rejected": len(rejected),
        "kept": [
            {
                "name": s.name,
                "family": s.family,
                "w": s.weight,
                "kl": s.dsir_kl,
                "alias": dict(s.alias_map),
                "json_tr": s.unwrap_json_tr,
                "tr_hdr": bool(s.strip_tr_prefix),
                "mEA": s.mask_empty_args,
                "offs": len(s.member_offsets),
            }
            for s in kept
        ],
        "rejected": rejected,
    }
    return kept, summary


def choose_adaptive_p_extra_peak(
    primary_toks: int,
    step_budget_s: float,
    explicit_p_max: float = -1.0,
    anneal_start: float = 0.60,
    anneal_end: float = 0.80,
    est_tok_per_s: float = 0.92e6,
) -> float:
    """Dataset-adaptive `p_extra` peak (`README.md §1.2`): caps primary corpus near ~1.3 passes on multi-epoch
    regimes while shutting off cleanly (`0.0`) on genuine sub-epoch (`<=0.65`-pass) runs."""
    if explicit_p_max >= 0.0:
        return min(0.80, float(explicit_p_max))
    est_tot_toks = max(1.0, float(step_budget_s) * float(est_tok_per_s))
    est_passes = est_tot_toks / float(max(1, int(primary_toks)))
    if est_passes <= 0.65:
        return 0.0
    active_integral = max(0.20, float(anneal_start) + 0.5 * max(0.0, float(anneal_end) - float(anneal_start)))
    tgt_passes = min(1.35, 0.64 * est_passes)
    p_need = (1.0 - tgt_passes / est_passes) / active_integral
    return float(min(0.68, max(0.22, p_need)))


def compute_extra_p_schedule(
    t_frac: float,
    p_peak: float,
    anneal_start: float = 0.65,
    anneal_end: float = 0.86,
) -> float:
    """Cosine anneals `p_extra` from `p_peak` to `0.0` over `[anneal_start, anneal_end]` (`0.0` in cooldown tail)."""
    if p_peak <= 0.0 or t_frac >= anneal_end:
        return 0.0
    if t_frac <= anneal_start:
        return float(p_peak)
    prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, anneal_end - anneal_start)))
    return float(p_peak) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _compute_empty_args_token_mask(text_utf8: bytes, ids_no_eos: np.ndarray, pb_lens: np.ndarray) -> Optional[np.ndarray]:
    """Marks `{}` tokens of empty `"arguments": {}` tool calls False (`mEA`) so empty stubs are not reinforced."""
    spans = [m.span(1) for m in _EMPTY_ARGS_BYTES_RE.finditer(text_utf8)]
    if not spans:
        return None
    tok_lens = pb_lens[ids_no_eos]
    tok_ends = np.cumsum(tok_lens, dtype=np.int64)
    tok_starts = tok_ends - tok_lens
    keep = np.ones(len(ids_no_eos) + 1, dtype=bool)
    for b0, b1 in spans:
        i_lo = int(np.searchsorted(tok_ends, b0, side="right"))
        i_hi = int(np.searchsorted(tok_starts, b1, side="left"))
        if i_hi > i_lo:
            keep[i_lo:i_hi] = False
    return keep


def _pad_tail_2048_local(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos >= T:
        return
    rem = T - pos
    step = 2048
    cur = pos
    if rem > step:
        n_blocks = (rem - 1) // step
        for _ in range(n_blocks):
            cur += step
            ids[cur - 1] = eos_id
    ids[T - 1] = eos_id


class ExtraStreamEngine:
    """Per-rank background `/data/train/extra` streamer & `T`-token bin assembler (`0 B` `/dev/shm`, `0.0 ms` GPU wait)."""

    def __init__(
        self,
        specs: Sequence[ExtraSubsetSpec],
        prof: PrimaryCorpusProfile,
        ctok,
        tagger,
        holdout_repos: Iterable[str],
        holdout_prompt_fps: Iterable[int],
        primary_res1_repos: Iterable[str],
        rank: int = 0,
        world: int = 1,
        seed: int = 1337,
        max_docs: int = 384,
        overlap_keep_prob: float = 0.25,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
    ):
        self.specs = list(specs)
        self.prof = prof
        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.max_docs = max(32, int(max_docs))
        self.overlap_keep_u8 = int(round(max(0.0, min(1.0, float(overlap_keep_prob))) * 256.0))
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)

        self._lock = threading.Lock()
        self.holdout_canon_repos: Set[str] = {canon_repo_key(r) for r in holdout_repos if canon_repo_key(r)}
        self.holdout_prompt_fps: Set[int] = {int(h) for h in holdout_prompt_fps if int(h) != 0}
        self.primary_canon_repos: Set[str] = {canon_repo_key(r) for r in primary_res1_repos if canon_repo_key(r)}

        # Build weighted, rank-disjoint `(spec, start_offset)` playlist
        shards: List[Tuple[ExtraSubsetSpec, int]] = []
        for sp in self.specs:
            offs = list(sp.member_offsets or [0])
            reps = max(1, int(round(sp.weight * 4.0)))
            for r_i in range(reps):
                off = offs[(r_i + self.rank) % len(offs)]
                shards.append((sp, int(off)))
        rng_pl = np.random.default_rng((self.seed, 66109, self.rank))
        if len(shards) > 1:
            perm = rng_pl.permutation(len(shards))
            rot = self.rank % len(perm)
            perm = np.concatenate([perm[rot:], perm[:rot]])
            shards = [shards[int(i)] for i in perm]
        self._playlist = shards

        # Reservoir entries: `[ids_u16, cats_u8, keep_mask_or_None, canon_rk, prompt_fp, uses_int]`
        self._docs: List[list] = []
        self._pack_rng = np.random.default_rng((self.seed, 88421, self.rank))
        self._stop_evt = threading.Event()
        self._paused = False
        self.accepted_docs = 0
        self.novel_repo_docs = 0
        self.holdout_dropped = 0
        self.sampled_bins = 0
        self._thr: Optional[threading.Thread] = None
        if self._playlist:
            self._thr = threading.Thread(target=self._fill_loop, daemon=True)
            self._thr.start()

    def set_paused(self, paused: bool):
        self._paused = bool(paused)

    def update_holdout(self, holdout_repos: Iterable[str], holdout_prompt_fps: Iterable[int]):
        new_r = {canon_repo_key(r) for r in holdout_repos if canon_repo_key(r)}
        new_p = {int(h) for h in holdout_prompt_fps if int(h) != 0}
        with self._lock:
            self.holdout_canon_repos |= new_r
            self.holdout_prompt_fps |= new_p
            if self._docs:
                self._docs = [
                    d for d in self._docs
                    if (not d[3] or d[3] not in self.holdout_canon_repos)
                    and (d[4] == 0 or d[4] not in self.holdout_prompt_fps)
                ]

    def stats_dict(self) -> dict:
        with self._lock:
            res_n = len(self._docs)
        return {
            "reservoir_docs": int(res_n),
            "accepted_docs": int(self.accepted_docs),
            "novel_repo_docs": int(self.novel_repo_docs),
            "holdout_dropped": int(self.holdout_dropped),
            "sampled_bins": int(self.sampled_bins),
        }

    def stop(self):
        self._stop_evt.set()
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None

    def _park_doc(self, entry: list) -> bool:
        while not self._stop_evt.is_set():
            if self._paused:
                time.sleep(0.05)
                continue
            with self._lock:
                if entry[3] and entry[3] in self.holdout_canon_repos:
                    self.holdout_dropped += 1
                    return True
                if entry[4] != 0 and entry[4] in self.holdout_prompt_fps:
                    self.holdout_dropped += 1
                    return True
                if len(self._docs) < self.max_docs:
                    self._docs.append(entry)
                    return True
                # Evict any trajectory already consumed >= 1 time (highest `uses` first) to stay 1-pass fresh
                best_i = -1
                best_u = 0
                for i, d in enumerate(self._docs):
                    if d[5] > best_u:
                        best_u = d[5]
                        best_i = i
                if best_i >= 0:
                    self._docs[best_i] = entry
                    return True
            time.sleep(0.03)
        return False

    def _fill_loop(self):
        pl_idx = 0
        n_pl = len(self._playlist)
        if n_pl == 0:
            return
        gens = {}
        line_ctrs = {}
        pass_ctrs = {}
        try:
            while not self._stop_evt.is_set():
                if self._paused:
                    time.sleep(0.05)
                    continue
                sp, start_off = self._playlist[pl_idx % n_pl]
                pl_idx += 1
                key = (sp.name, int(start_off))
                gen = gens.get(key)
                if gen is None:
                    gen = _iter_gz_lines(sp.gz_path, start_offset=start_off, stop_evt=self._stop_evt)
                    gens[key] = gen
                    line_ctrs[key] = 0
                    pass_ctrs.setdefault(key, 0)
                sorted_single = (sp.lang_ent < 0.60 and len(sp.member_offsets) <= 1)
                stride = (
                    max(3, min(8, int(round(float(max(0, sp.gz_bytes)) / float(80 << 20)))))
                    if sorted_single
                    else 1
                )
                pass_mod = int(pass_ctrs.get(key, 0)) % stride
                accepted_in_turn = 0
                hit_eof = True

                for ln in gen:
                    if self._stop_evt.is_set() or self._paused:
                        hit_eof = False
                        break
                    l_idx = line_ctrs[key]
                    line_ctrs[key] = l_idx + 1
                    # Partition stream disjointly across all DDP ranks before decompression/JSON work
                    if (l_idx % self.world) != self.rank:
                        continue
                    # Pass-rotating adaptive stride across sorted single-member archives to cover all disk languages
                    if stride > 1 and (((l_idx // self.world) % stride) != pass_mod):
                        continue
                    n_b = len(ln)
                    if n_b < 256 or n_b > 420000:
                        continue
                    head_b = ln[:420]

                    # 1. Outcome filter (`resolved == 1`) on raw header bytes before JSON parse
                    if sp.require_res1 and not any(p in head_b for p in _RES1_PATTERNS):
                        continue

                    # 2. Fast byte-header repo guard + novel-repo / minority-language priority before `json.loads`
                    m_rk = _REPO_KEY_BYTES_RE.search(head_b) or _REPO_BYTES_RE.search(head_b)
                    c_rk_fast = ""
                    if m_rk:
                        try:
                            c_rk_fast = canon_repo_key(m_rk.group(1).decode("utf-8", "ignore"))
                        except Exception:
                            c_rk_fast = ""
                        if c_rk_fast:
                            with self._lock:
                                in_hold = c_rk_fast in self.holdout_canon_repos
                            if in_hold:
                                self.holdout_dropped += 1
                                continue
                            if c_rk_fast in self.primary_canon_repos:
                                ml = _LANG_BYTES_RE.search(head_b)
                                is_dom_lang = (not sp.dominant_lang) or (ml is not None and ml.group(1) == sp.dominant_lang)
                                if is_dom_lang and (zlib.crc32(head_b[:96]) & 0xFF) >= self.overlap_keep_u8:
                                    continue

                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue

                    if sp.require_res1 and obj.get("resolved") not in (1, True):
                        continue
                    raw_repo = str(obj.get("repo") or "")
                    raw_rk = str(obj.get("repo_key") or "")
                    c_rk = canon_repo_key(raw_rk or raw_repo) or c_rk_fast
                    is_novel = (not c_rk) or (c_rk not in self.primary_canon_repos)

                    raw_text = obj.get("text")
                    if not isinstance(raw_text, str) or len(raw_text) < 128:
                        continue
                    pfp = compute_user_prompt_fp(raw_text)
                    with self._lock:
                        if (c_rk and c_rk in self.holdout_canon_repos) or (pfp != 0 and pfp in self.holdout_prompt_fps):
                            self.holdout_dropped += 1
                            continue

                    if not m_rk and not is_novel:
                        if (zlib.crc32(c_rk.encode("utf-8") + head_b[:48]) & 0xFF) >= self.overlap_keep_u8:
                            continue

                    norm_text = normalize_extra_text(raw_text, raw_repo, raw_rk, sp, self.prof)
                    body_ids = self.ctok.encode_to_numpy(norm_text)
                    if len(body_ids) < 32:
                        continue

                    prepend_bos = (int(body_ids[0]) != self.bos_id)
                    append_eos = (int(body_ids[-1]) != self.eos_id)
                    b_off = 1 if prepend_bos else 0
                    L = len(body_ids) + b_off + (1 if append_eos else 0)
                    ids_u16 = np.empty(L, dtype=np.uint16)
                    if prepend_bos:
                        ids_u16[0] = np.uint16(self.bos_id)
                    ids_u16[b_off : b_off + len(body_ids)] = body_ids
                    if append_eos:
                        ids_u16[-1] = np.uint16(self.eos_id)

                    ids_no_eos = ids_u16[:-1].astype(np.int64)
                    cats_u8 = self.tagger.tag_session_slice(ids_no_eos, 0, L)

                    keep_mask = None
                    if sp.mask_empty_args:
                        # `body_ids` aligns 1-to-1 with `norm_text.encode('utf-8')`
                        m_sub = _compute_empty_args_token_mask(
                            norm_text.encode("utf-8"), body_ids.astype(np.int64), self.pb_lens
                        )
                        if m_sub is not None:
                            keep_mask = np.ones(L, dtype=bool)
                            keep_mask[b_off : b_off + len(body_ids)] = m_sub[:len(body_ids)]

                    if not self._park_doc([ids_u16, cats_u8, keep_mask, c_rk, pfp, 0]):
                        return
                    self.accepted_docs += 1
                    if is_novel:
                        self.novel_repo_docs += 1
                    accepted_in_turn += 1
                    if accepted_in_turn >= 16:
                        hit_eof = False
                        break

                if hit_eof:
                    gens.pop(key, None)
                    pass_ctrs[key] = int(pass_ctrs.get(key, 0)) + 1
        finally:
            for g in list(gens.values()):
                try:
                    g.close()
                except Exception:
                    pass

    def pop_bin(self, T: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Non-blocking assembly of one `T`-token bin `(ids_i64, cats_u8, elig_bool)` from the per-rank reservoir."""
        T = int(T)
        picked_segs = []
        rem = T
        with self._lock:
            n_avail = len(self._docs)
            if n_avail < 8:
                return None
            # Prefer unused (`uses == 0`) trajectories first
            for _ in range(min(12, n_avail)):
                if rem < 64:
                    break
                idx = int(self._pack_rng.integers(0, n_avail))
                if self._docs[idx][5] > 0 and n_avail >= 16:
                    idx2 = int(self._pack_rng.integers(0, n_avail))
                    if self._docs[idx2][5] < self._docs[idx][5]:
                        idx = idx2
                d = self._docs[idx]
                d[5] += 1
                ids_u16, cats_u8, keep_m = d[0], d[1], d[2]
                doc_len = len(ids_u16)
                if doc_len <= rem:
                    picked_segs.append((ids_u16, cats_u8, keep_m, 0, doc_len, False))
                    rem -= doc_len
                else:
                    if len(picked_segs) == 0:
                        max_start = doc_len - T
                        a_lo = int(self._pack_rng.integers(0, max_start + 1)) if max_start > 0 else 0
                        picked_segs.append((ids_u16, cats_u8, keep_m, a_lo, a_lo + T, a_lo > 0))
                        rem = 0
                    break

        if not picked_segs:
            return None

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        for ids_u16, cats_u8, keep_m, a_lo, a_hi, is_mid_slice in picked_segs:
            L = a_hi - a_lo
            ids[pos:pos + L] = ids_u16[a_lo:a_hi]
            elig[pos:pos + L] = True if keep_m is None else keep_m[a_lo:a_hi]
            if self.orphan_damp and is_mid_slice and self.orphan_prefix > 0:
                c_seg = np.array(cats_u8[a_lo:a_hi], dtype=np.uint8, copy=True)
                damp_end = min(L, self.orphan_prefix)
                pre = c_seg[:damp_end]
                pre[pre == 7] = 9
                cats[pos:pos + L] = c_seg
            else:
                cats[pos:pos + L] = cats_u8[a_lo:a_hi]
            pos += L

        _pad_tail_2048_local(ids, pos, T, self.eos_id)
        self.sampled_bins += 1
        return ids, cats, elig
