"""In-sandbox tokenizer fitting and parallel FRAC pre-tokenizer for Main Line v2 (`v1_130m`).

Reads ONLY sandbox-mounted `/data/train` (`tokens.bin`, `offsets.npy`, `sessions.jsonl.gz`,
`extra/<subset>/{sessions.jsonl.gz,stats.json}`) and `/data/tokenizer/tokenizer.json`
(with `/task/tokenizer/tokenizer.json` fallback).

At any `0 < FRAC <= 1.0`:
  1. Fits deterministic `SystemBodyMacro + IsoHomoCopyTikTok` (`V = 32,768`, `seed = 0`),
     bit-identical to `nanotb_overtrain_inkling/custom_tok.json`.
  2. Discovers `train` + all natural-sorted `extra/*` subsets (`1,756,559` total sessions),
     permutes all sessions with `perm = np.random.default_rng(seed).permutation(N_sess)`
     (identical to `train_ot_ink.py` / `w7877`), and selects `sel = perm[:round(FRAC * N_sess)]`.
  3. Decompresses, encodes (`CopyTikTok` uint16), and 9-category tags (`ToolArgsTokenTagger` uint8)
     the selected sessions across all DDP ranks and spawned CPU workers into per-source memmaps
     under `$TMPDIR`, preserving the exact `perm[:k_sess]` stream order with zero merge copy.
"""
from __future__ import annotations

import collections
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

import model as M
import source_bytes as SB

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)

CANONICAL_SPECIALS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]
BOS_LITERAL = "<|begin_of_text|>"


def _nat_key(s: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class SourceDecoder:
    """Byte-exact decoder for `train/tokens.bin` + `tokenizer.json`."""

    def __init__(self, tok_path: str):
        u2b = _bytes_to_unicode()
        with open(tok_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = raw.get("model", {}).get("vocab", {})
        added = raw.get("added_tokens", [])
        spec_b = {int(t["id"]): t["content"].encode("utf-8") for t in added}
        spec_s = {t["content"]: int(t["id"]) for t in added}
        max_id = max(
            max(vocab.values()) if vocab else 0,
            max(spec_b.keys()) if spec_b else 0,
        )
        pb = [b""] * (max_id + 1)
        for k, i in vocab.items():
            try:
                pb[int(i)] = bytes(u2b[c] for c in k)
            except KeyError:
                pb[int(i)] = k.encode("utf-8")
        for i, b in spec_b.items():
            pb[i] = b
        self.pb = pb
        self._packed = SB.PackedBytes(pb)
        self.bos_id = spec_s.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", M.EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        return self._packed.text(toks[lo:hi]), has_bos, has_eos


def _sample_gz_lines(path: str, max_lines: int = 24) -> list[bytes]:
    out: list[bytes] = []
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=64 * 1024)
                for _ in range(max_lines):
                    ln = buf.readline()
                    if not ln:
                        break
                    out.append(ln)
            return out
        except Exception:
            out.clear()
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


def discover_schema_matched_extra_gz(
    train_dir: str,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
) -> list[str]:
    """Identical runtime discovery used by `build_store.py` (`extra_stream.auto_discover_subsets`) when fitting `CopyTikTok`."""
    extra_dir = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_dir):
        return []

    prim_path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_path = p
            break

    prim_tools: set[str] = set()
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    require_res1 = True
    if prim_path is not None:
        prim_objs = []
        for raw in _sample_gz_lines(prim_path, primary_sample_lines):
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        require_res1 = bool(any(o.get("resolved") in (1, True) for o in prim_objs))
        for obj in prim_objs:
            if require_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_res1 += 1
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    require_think = bool(prim_think_rate >= 0.50)
    require_tool_call = bool(prim_tc_rate >= 0.50)

    kept_paths: list[str] = []
    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is None:
            continue
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            continue
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        tc_tot = 0
        tc_match = 0
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            if require_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            if "<think>" in txt:
                n_think += 1
            tcs = _TOOL_NAME_RE.findall(txt)
            if tcs:
                n_tc_docs += 1
                tc_tot += len(tcs)
                if prim_tools:
                    tc_match += sum(1 for t in tcs if t in prim_tools)
        if n_tot == 0 or n_elig == 0:
            continue
        if require_think and (n_think / n_elig) < max(0.25, 0.50 * prim_think_rate):
            continue
        if require_tool_call:
            if n_tc_docs == 0:
                continue
            if prim_tools and tc_tot > 0 and (tc_match / tc_tot) < 0.80:
                continue
        kept_paths.append(gz_path)
    return kept_paths


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    scan = s[user_start : user_start + 32768] if user_start > 0 else s[:32768]
    c: collections.Counter[str] = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


ENABLE_WATERFILL_PPS = True
_USER_HDR_STR = "<|start_header_id|>user<|end_header_id|>"
_EOT_STR = "<|eot_id|>"
_VER_SUFFIX_RE = re.compile(r"__[0-9][A-Za-z0-9_.\-]*$")
_MULTI_US_RE = re.compile(r"__+")


def _canon_repo_name_to_hash(raw_name: str) -> int:
    s = raw_name.strip().lower().replace("/", "_")
    if not s:
        return 0
    s = _VER_SUFFIX_RE.sub("", s)
    s = _MULTI_US_RE.sub("_", s).strip("_")
    return _hash64_nonzero(s.encode("utf-8")) if s else 0


def _extract_canon_repo_hash(body: str, user_start: int = 0, repo_hint: object = None) -> int:
    if isinstance(repo_hint, str) and repo_hint.strip():
        h = _canon_repo_name_to_hash(repo_hint)
        if h != 0:
            return h
    scan = body[user_start : user_start + 32768] if user_start > 0 else body[:32768]
    c: collections.Counter[str] = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    return _canon_repo_name_to_hash(c.most_common(1)[0][0])


def _extract_prompt_and_repo_hash_str(body: str, repo_hint: object = None) -> tuple[int, int]:
    """Extracts 63-bit normalized first-user-prompt hash and canonical repo hash (with path fallback)."""
    u0 = body.find(_USER_HDR_STR)
    if u0 >= 0:
        c0 = u0 + len(_USER_HDR_STR)
        c1 = body.find(_EOT_STR, c0)
        u_txt = body[c0 : (c1 if c1 >= 0 else c0 + 8192)]
        r_start = u0
    else:
        u_txt = body[:4096]
        r_start = 0
    norm = " ".join(u_txt[:8192].split()).lower()[:2048]
    phash = _hash64_nonzero(norm.encode("utf-8")) if len(norm) >= 16 else 0
    rhash = _extract_canon_repo_hash(body, user_start=r_start, repo_hint=repo_hint)
    return phash, rhash


def _profile_sources_waterfill(
    train_dir: str,
    sources: list[dict],
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    primary_sample_docs: int = 64,
    subset_sample_lines: int = 96,
) -> list[dict]:
    """Runtime source profiler deriving SWE-rate gate and tool-schema affinity solely from `--data/train`."""
    prim_tools: set[str] = set()
    n_prim = min(len(src_offs), max(1, int(primary_sample_docs)))
    prim_repo_hits = 0
    for idx in range(n_prim):
        body, _, _ = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
        if not body:
            continue
        if _extract_repo_hash_str(body) != 0:
            prim_repo_hits += 1
        if "<tool_call>" in body:
            prim_tools.update(_TOOL_NAME_RE.findall(body))
    prim_repo_rate = prim_repo_hits / max(1, n_prim)
    swe_gate_thresh = 0.50 if prim_repo_rate >= 0.50 else max(0.10, 0.50 * prim_repo_rate)

    prim_default_res = 1
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            r_vals = []
            for raw in _sample_gz_lines(p, 48):
                try:
                    o = json.loads(raw)
                    rv = o.get("resolved")
                    if rv in (1, True):
                        r_vals.append(1)
                    elif rv in (0, False):
                        r_vals.append(0)
                except Exception:
                    continue
            if r_vals and (sum(r_vals) / len(r_vals)) < 0.50:
                prim_default_res = 0
            break

    profiles: list[dict] = []
    for s in sources:
        sk = int(s["sk"])
        if sk == 0 or s["kind"] == "bin":
            profiles.append({
                "sk": sk,
                "w_src": 5.0,
                "r1_rate": 1.0 if prim_default_res == 1 else 0.50,
                "repo_rate": round(prim_repo_rate, 4),
                "tc_match_rate": 1.0,
                "prim_default_res": prim_default_res,
            })
            continue

        lines = _sample_gz_lines(str(s["gz_path"]), subset_sample_lines)
        n_valid = 0
        n_repo = 0
        n_r1 = 0
        n_has_res = 0
        tc_tot = 0
        tc_match = 0
        bos_len = len(BOS_LITERAL)
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            body = txt[bos_len:] if txt.startswith(BOS_LITERAL) else txt
            n_valid += 1
            rv = obj.get("resolved")
            if rv in (1, True):
                n_r1 += 1
                n_has_res += 1
            elif rv in (0, False):
                n_has_res += 1
            if _extract_canon_repo_hash(body, repo_hint=obj.get("repo_key")) != 0:
                n_repo += 1
            tcs = _TOOL_NAME_RE.findall(body)
            if tcs:
                tc_tot += len(tcs)
                if prim_tools:
                    tc_match += sum(1 for t in tcs if t in prim_tools)

        if n_valid == 0:
            profiles.append({
                "sk": sk,
                "w_src": 0.0,
                "r1_rate": 0.0,
                "repo_rate": 0.0,
                "tc_match_rate": 0.0,
                "prim_default_res": 1,
            })
            continue

        repo_rate = n_repo / n_valid
        r1_rate = (n_r1 / n_valid) if n_has_res > 0 else 0.50
        if prim_tools:
            tc_match_rate = (tc_match / tc_tot) if tc_tot > 0 else 0.0
        else:
            tc_match_rate = 1.0

        if repo_rate < swe_gate_thresh:
            w_src = 0.0
        else:
            w_src = 0.08 + 0.92 * (tc_match_rate ** 1.5)

        profiles.append({
            "sk": sk,
            "w_src": float(w_src),
            "r1_rate": float(r1_rate),
            "repo_rate": round(repo_rate, 4),
            "tc_match_rate": round(tc_match_rate, 4),
            "prim_default_res": 1,
        })
    return profiles


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int = 32768,
    fit_docs: int = 2800,
    seed: int = 0,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    slice_toks: int = 4096,
    max_mb: float = 48.0,
    tc_frac: float = 0.10,
    extra_gz_paths: list[str] | None = None,
) -> M.CopyTikTok:
    """Fits deterministic `SystemBodyMacro + IsoHomoCopyTikTok` (`V=32,768`, `seed=0`), bit-exact to `build_store.py`."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    avail = list(range(len(src_offs)))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)

    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(avail)
        rng.shuffle(cand_idxs)

    texts: list[str] = []
    overflow: list[str] = []
    seen_repos: set[int] = set()
    raw_bytes = 0
    for k_i, idx in enumerate(cand_idxs):
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L <= 2:
            continue
        if L <= sl_toks:
            a, b = slo, shi
        elif k_i % 20 == 0:
            a, b = slo, slo + sl_toks
        else:
            if src_dec.eot_id is not None:
                h_end = min(shi, slo + max(sl_toks, L // 4))
                eots_h = np.flatnonzero(src_toks[slo:h_end] == src_dec.eot_id)
                sys_end = (int(eots_h[0]) + 1) if len(eots_h) > 0 else 0
            else:
                sys_end = 0
            sys_skip = min(sys_end, max(0, L - sl_toks))
            max_lo = max(sys_skip, L - sl_toks)
            off_s = int(rng.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
            a, b = slo + off_s, slo + off_s + sl_toks
        s, _, _ = src_dec.decode_body(src_toks, a, b)
        if not s:
            continue
        rh = _extract_repo_hash_str(s)
        if rh == 0 or rh not in seen_repos:
            if rh != 0:
                seen_repos.add(rh)
            texts.append(s)
            raw_bytes += len(s)
            if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(64, n_avail):
                break
        elif len(overflow) < n_fit:
            overflow.append(s)

    if raw_bytes < raw_budget and len(texts) < n_fit and overflow:
        for s in overflow:
            texts.append(s)
            raw_bytes += len(s)
            if len(texts) >= n_fit or raw_bytes >= raw_budget:
                break

    tc_spans: list[str] = []
    tc_bytes = 0
    if tc_budget > 0:
        for s in texts:
            pos_tc = 0
            while tc_bytes < tc_budget:
                p0 = s.find("<tool_call>", pos_tc)
                if p0 < 0:
                    break
                p1 = s.find("</tool_call>", p0 + 11)
                if p1 < 0:
                    break
                span = s[p0 : p1 + 12]
                tc_spans.append(span)
                tc_bytes += len(span)
                pos_tc = p1 + 12
            if tc_bytes >= tc_budget:
                break

    specials = list(CANONICAL_SPECIALS)
    special_set = set(specials)
    sample_join = "\n".join(texts[: min(48, len(texts))])
    for content in src_dec.added_contents:
        if content not in special_set and len(content) >= 3 and content in sample_join:
            specials.append(content)
            special_set.add(content)
            if len(specials) >= 64:
                break

    sys_counts: collections.Counter[str] = collections.Counter()
    sys_sample_texts: list[str] = []
    for idx in cand_idxs[:128]:
        lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if src_dec.eot_id is None:
            continue
        ends = np.flatnonzero(src_toks[lo : min(hi, lo + 16384)] == src_dec.eot_id)
        if len(ends):
            pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
            if pref.startswith(M.SYSTEM_HEADER):
                body = pref[len(M.SYSTEM_HEADER) :]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
                    if len(sys_sample_texts) < 4:
                        sys_sample_texts.append(pref + "<|eot_id|>\nhello")
    if extra_gz_paths:
        eot_s = "<|eot_id|>"
        hdr_s = M.SYSTEM_HEADER
        for gz_p in extra_gz_paths:
            for raw_ln in _sample_gz_lines(gz_p, max_lines=16):
                try:
                    rec = json.loads(raw_ln)
                except Exception:
                    continue
                txt = rec.get("text") if isinstance(rec, dict) else None
                if not isinstance(txt, str) or not txt:
                    continue
                p_hdr = txt.find(hdr_s, 0, 128)
                if p_hdr < 0:
                    continue
                b0 = p_hdr + len(hdr_s)
                b1 = txt.find(eot_s, b0, b0 + 32768)
                if b1 < 0:
                    continue
                body = txt[b0:b1]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
                    if len(sys_sample_texts) < 6:
                        sys_sample_texts.append(hdr_s + body + eot_s + "\nhello")
    bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]

    chunks: list[str] = []
    for s in texts:
        sc = s
        for bd in bodies:
            if bd in sc:
                sc = sc.replace(bd, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j : j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
    rt = json.loads(tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1

    system_bodies = {body: nxt + j for j, body in enumerate(bodies)}
    nxt += len(bodies)

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=system_bodies,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
    )

    for s in list(texts[: min(8, len(texts))]) + sys_sample_texts:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        ids_np = ctok.encode_to_numpy(s).tolist()
        assert ids_np == ids, "CopyTikTok encode_to_numpy mismatch!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


class ToolArgsTokenTagger:
    """Exact 9-category escape-aware 2-gram prequential + hindsight copy-source tagger (`data_ref` v2)."""

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.phi_arr = phi_train
        self.bij_lut = bij_lut
        self.canon_lut = canon_lut
        self.conj_stats = conj_stats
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
        if rl > 1:
            for k in range(1, rl):
                if ids[p + 1 + k] != role_ids[k]:
                    return False
        return True

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_ids - 1
                    has_eot = False
                if c_start > q:
                    continue

                body_end = q if has_eot else (q + 1)
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 0
                    if b_raw.startswith(b"\n"):
                        pos = 1
                    if b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[: len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                        body_cat[is_tc] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                        body_cat[is_arg] = 6

                full_cat[c_start : q + 1] = loc_cat

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 1

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


def resolve_tokenizer_json(data_dir: str) -> str:
    cands = [
        os.path.join(data_dir, "tokenizer", "tokenizer.json"),
        os.environ.get("NANOTB_TOKENIZER", ""),
        "/data/tokenizer/tokenizer.json",
        "/task/tokenizer/tokenizer.json",
    ]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError("Could not locate tokenizer.json under --data/tokenizer or /task/tokenizer")


def _count_gz_lines_fallback(gz_path: str) -> int:
    n = 0
    with gzip.open(gz_path, "rb") as f:
        for ln in f:
            if ln.strip():
                n += 1
    return n


def discover_all_sources(train_dir: str, include_extra: bool = True) -> list[dict]:
    """Discovers primary `train` + natural-sorted `extra/<sub_name>` sources (`1,756,559` sessions on full sandbox)."""
    offs_p = os.path.join(train_dir, "offsets.npy")
    toks_p = os.path.join(train_dir, "tokens.bin")
    offs = np.load(offs_p)
    sources = [{
        "sk": 0,
        "name": "train",
        "kind": "bin",
        "tokens_bin": toks_p,
        "offsets_npy": offs_p,
        "gz_path": "",
        "sessions": int(len(offs)),
        "size_bytes": int(os.path.getsize(toks_p)) // 2 if os.path.isfile(toks_p) else 1,
    }]
    extra_dir = os.path.join(train_dir, "extra")
    if include_extra and os.path.isdir(extra_dir):
        subs = []
        for d in os.listdir(extra_dir):
            sd = os.path.join(extra_dir, d)
            gz = os.path.join(sd, "sessions.jsonl.gz")
            if os.path.isdir(sd) and os.path.isfile(gz):
                subs.append(d)
        subs.sort(key=_nat_key)
        for sub in subs:
            sd = os.path.join(extra_dir, sub)
            gz = os.path.join(sd, "sessions.jsonl.gz")
            st_p = os.path.join(sd, "stats.json")
            if os.path.isfile(st_p):
                n_s = int(json.loads(open(st_p, encoding="utf-8").read())["sessions"])
            else:
                n_s = _count_gz_lines_fallback(gz)
            sources.append({
                "sk": len(sources),
                "name": sub,
                "kind": "gz",
                "tokens_bin": "",
                "offsets_npy": "",
                "gz_path": gz,
                "sessions": n_s,
                "size_bytes": int(os.path.getsize(gz)),
            })
    return sources


def _encode_one_source_task(task: dict) -> dict:
    """Spawn-safe pure-CPU worker: encodes & tags sorted local indices of one source into `src_{sk}.{u16,u8,offs.npy}`."""
    from concurrent.futures import ThreadPoolExecutor

    os.environ["RAYON_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    sk = int(task["sk"])
    name = str(task["name"])
    kind = str(task["kind"])
    ctok_path = str(task["ctok_path"])
    tok_json = str(task["tok_json"])
    tmp_dir = str(task["tmp_dir"])
    sorted_lines = np.load(task["lines_npy"])
    n_want = int(len(sorted_lines))

    u16_path = os.path.join(tmp_dir, f"src_{sk:02d}.u16")
    u8_path = os.path.join(tmp_dir, f"src_{sk:02d}.u8")
    offs_out_path = os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy")

    if n_want == 0:
        open(u16_path, "wb").close()
        open(u8_path, "wb").close()
        np.save(offs_out_path, np.zeros((0, 2), dtype=np.int64))
        return {"sk": sk, "name": name, "docs": 0, "tokens": 0, "elapsed_s": 0.0}

    ctok = M.CopyTikTok.load(ctok_path)
    tagger = ToolArgsTokenTagger(ctok)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")
    lens = np.empty(n_want, dtype=np.int64)
    tok_parts: list[np.ndarray] = []
    cat_parts: list[np.ndarray] = []
    buf_toks = 0
    batch_items: list[tuple[str, bool, bool, int]] = []
    pool = ThreadPoolExecutor(max_workers=3) if (use_enc_np and n_want >= 16) else None

    def _flush_batch(ft, fc):
        nonlocal buf_toks
        if not batch_items:
            return
        bodies = [b[0] for b in batch_items]
        if pool is not None:
            enc_list = list(pool.map(ctok.encode_to_numpy, bodies))
        elif use_enc_np:
            enc_list = [ctok.encode_to_numpy(s) for s in bodies]
        else:
            enc_list = [np.asarray(ctok.encode(s), dtype=np.uint16) for s in bodies]
        for ids, (_, hb, he, out_k) in zip(enc_list, batch_items):
            n_ids = int(len(ids))
            L = n_ids + int(hb) + int(he)
            arr = np.empty(L, dtype=np.uint16)
            pos = 0
            if hb:
                arr[0] = bos_id
                pos = 1
            if n_ids > 0:
                arr[pos : pos + n_ids] = ids
                pos += n_ids
            if he:
                arr[pos] = eos_id
            ids_no_eos = arr[:-1].astype(np.int64) if he else arr.astype(np.int64)
            cats = tagger.tag_session_slice(ids_no_eos, 0, L)
            lens[out_k] = L
            tok_parts.append(arr)
            cat_parts.append(cats)
            buf_toks += L
        batch_items.clear()
        if buf_toks >= (4 << 20):
            ft.write(np.concatenate(tok_parts).tobytes())
            fc.write(np.concatenate(cat_parts).tobytes())
            tok_parts.clear()
            cat_parts.clear()
            buf_toks = 0

    try:
        with open(u16_path, "wb") as ft, open(u8_path, "wb") as fc:
            if kind == "bin":
                src_dec = SourceDecoder(tok_json)
                src_offs = np.load(task["offsets_npy"])
                total_src_toks = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
                src_toks = (
                    np.memmap(task["tokens_bin"], dtype=np.uint32, mode="r", shape=(total_src_toks,))
                    if total_src_toks > 0
                    else np.zeros(0, dtype=np.uint32)
                )
                for k, idx in enumerate(sorted_lines):
                    ii = int(idx)
                    body, hb, he = src_dec.decode_body(src_toks, int(src_offs[ii, 0]), int(src_offs[ii, 1]))
                    batch_items.append((body, hb, he, k))
                    if len(batch_items) >= 32:
                        _flush_batch(ft, fc)
                _flush_batch(ft, fc)
            else:
                gz_path = str(task["gz_path"])
                decomp = shutil.which("pigz") or shutil.which("gzip")
                proc = None
                ptr = 0
                next_want = int(sorted_lines[0])
                bos_len = len(BOS_LITERAL)
                try:
                    if decomp is not None:
                        proc = subprocess.Popen([decomp, "-dc", gz_path], stdout=subprocess.PIPE, bufsize=1 << 23)
                        assert proc.stdout is not None
                        line_iter = enumerate(proc.stdout)
                    elif _HAS_PA:
                        raw_in = _pa.input_stream(gz_path, compression="gzip")
                        line_iter = enumerate(io.BufferedReader(raw_in, buffer_size=4 << 20))
                    else:
                        line_iter = enumerate(gzip.open(gz_path, "rb"))

                    for line_no, raw_ln in line_iter:
                        if line_no < next_want:
                            continue
                        rec = json.loads(raw_ln)
                        t = rec["text"]
                        body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
                        batch_items.append((body, True, True, ptr))
                        if len(batch_items) >= 32:
                            _flush_batch(ft, fc)
                        ptr += 1
                        if ptr >= n_want:
                            break
                        next_want = int(sorted_lines[ptr])
                    _flush_batch(ft, fc)
                finally:
                    if proc is not None:
                        try:
                            if proc.stdout is not None:
                                proc.stdout.close()
                        except Exception:
                            pass
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=3.0)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                if ptr != n_want:
                    raise RuntimeError(f"Source {name}: expected {n_want} selected lines, decoded {ptr}")

            if tok_parts:
                ft.write(np.concatenate(tok_parts).tobytes())
                fc.write(np.concatenate(cat_parts).tobytes())
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    ends = np.cumsum(lens, dtype=np.int64)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    np.save(offs_out_path, np.stack([starts, ends], axis=1))
    return {
        "sk": sk,
        "name": name,
        "docs": n_want,
        "tokens": int(ends[-1]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _encode_one_source_waterfill_task(task: dict) -> dict:
    """Single-pass Stage-1 Poisson-thinning encoder + exact baseline token counter for `ENABLE_WATERFILL_PPS`."""
    from concurrent.futures import ThreadPoolExecutor

    os.environ["RAYON_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    sk = int(task["sk"])
    name = str(task["name"])
    kind = str(task["kind"])
    n_sessions = int(task["sessions"])
    ctok_path = str(task["ctok_path"])
    tok_json = str(task["tok_json"])
    tmp_dir = str(task["tmp_dir"])
    seed = int(task["seed"])
    p_env = float(task["p_env"])
    p_res0_cond = float(task["p_res0_cond"])
    prim_default_res = int(task.get("prim_default_res", 1))
    sorted_base = np.load(task["lines_npy"])
    n_base = int(len(sorted_base))

    u16_path = os.path.join(tmp_dir, f"src_{sk:02d}.u16")
    u8_path = os.path.join(tmp_dir, f"src_{sk:02d}.u8")
    offs_out_path = os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy")
    meta_out_path = os.path.join(tmp_dir, f"src_{sk:02d}.meta.npz")

    if p_env > 0.0 and n_sessions > 0:
        rng1 = np.random.default_rng(seed * 1000003 + sk * 9176 + 17)
        u1 = rng1.random(n_sessions)
        outer_lines = np.flatnonzero(u1 < p_env).astype(np.int64)
        n_outer = int(len(outer_lines))
        rng2 = np.random.default_rng(seed * 1000003 + sk * 9176 + 53)
        u2_outer = rng2.random(n_outer) if n_outer > 0 else np.zeros(0, dtype=np.float64)
    else:
        outer_lines = np.zeros(0, dtype=np.int64)
        n_outer = 0
        u2_outer = np.zeros(0, dtype=np.float64)

    if n_base == 0 and n_outer == 0:
        open(u16_path, "wb").close()
        open(u8_path, "wb").close()
        np.save(offs_out_path, np.zeros((0, 2), dtype=np.int64))
        np.savez(
            meta_out_path,
            local_idx=np.zeros(0, dtype=np.int64),
            rhash=np.zeros(0, dtype=np.int64),
            phash=np.zeros(0, dtype=np.int64),
            res=np.zeros(0, dtype=np.int8),
            ps1=np.zeros(0, dtype=np.float64),
        )
        return {"sk": sk, "name": name, "docs": 0, "tokens": 0, "base_tokens": 0, "elapsed_s": 0.0}

    ctok = M.CopyTikTok.load(ctok_path)
    tagger = ToolArgsTokenTagger(ctok) if n_outer > 0 else None
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")
    pool = ThreadPoolExecutor(max_workers=3) if (use_enc_np and (n_base + n_outer) >= 16) else None

    base_tokens_acc = 0
    cand_lens: list[int] = []
    meta_local: list[int] = []
    meta_rhash: list[int] = []
    meta_phash: list[int] = []
    meta_res: list[int] = []
    meta_ps1: list[float] = []
    tok_parts: list[np.ndarray] = []
    cat_parts: list[np.ndarray] = []
    buf_toks = 0
    seen_rhash_local: set[int] = set()

    cand_batch: list[tuple[str, bool, bool, bool, int, int, int, int, float]] = []
    base_only_batch: list[tuple[str, bool, bool]] = []

    def _encode_bodies(bodies: list[str]) -> list[np.ndarray]:
        if pool is not None:
            return list(pool.map(ctok.encode_to_numpy, bodies))
        if use_enc_np:
            return [ctok.encode_to_numpy(s) for s in bodies]
        return [np.asarray(ctok.encode(s), dtype=np.uint16) for s in bodies]

    def _flush_base_only():
        nonlocal base_tokens_acc
        if not base_only_batch:
            return
        enc_list = _encode_bodies([b[0] for b in base_only_batch])
        for ids, (_, hb, he) in zip(enc_list, base_only_batch):
            base_tokens_acc += int(len(ids)) + int(hb) + int(he)
        base_only_batch.clear()

    def _flush_cands(ft, fc):
        nonlocal buf_toks, base_tokens_acc
        if not cand_batch:
            return
        assert tagger is not None
        enc_list = _encode_bodies([b[0] for b in cand_batch])
        for ids, (_, hb, he, in_b, loc_i, ph_i, rh_i, rs_i, ps_i) in zip(enc_list, cand_batch):
            n_ids = int(len(ids))
            L = n_ids + int(hb) + int(he)
            if in_b:
                base_tokens_acc += L
            arr = np.empty(L, dtype=np.uint16)
            pos = 0
            if hb:
                arr[0] = bos_id
                pos = 1
            if n_ids > 0:
                arr[pos : pos + n_ids] = ids
                pos += n_ids
            if he:
                arr[pos] = eos_id
            ids_no_eos = arr[:-1].astype(np.int64) if he else arr.astype(np.int64)
            cats = tagger.tag_session_slice(ids_no_eos, 0, L)
            cand_lens.append(L)
            meta_local.append(loc_i)
            meta_phash.append(ph_i)
            meta_rhash.append(rh_i)
            meta_res.append(rs_i)
            meta_ps1.append(ps_i)
            tok_parts.append(arr)
            cat_parts.append(cats)
            buf_toks += L
        cand_batch.clear()
        if buf_toks >= (4 << 20):
            ft.write(np.concatenate(tok_parts).tobytes())
            fc.write(np.concatenate(cat_parts).tobytes())
            tok_parts.clear()
            cat_parts.clear()
            buf_toks = 0

    try:
        with open(u16_path, "wb") as ft, open(u8_path, "wb") as fc:
            if kind == "bin":
                src_dec = SourceDecoder(tok_json)
                src_offs = np.load(task["offsets_npy"])
                total_src_toks = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
                src_toks = (
                    np.memmap(task["tokens_bin"], dtype=np.uint32, mode="r", shape=(total_src_toks,))
                    if total_src_toks > 0
                    else np.zeros(0, dtype=np.uint32)
                )
                b_ptr = 0
                c_ptr = 0
                while b_ptr < n_base or c_ptr < n_outer:
                    nb = int(sorted_base[b_ptr]) if b_ptr < n_base else (1 << 60)
                    nc = int(outer_lines[c_ptr]) if c_ptr < n_outer else (1 << 60)
                    ii = nb if nb <= nc else nc
                    in_b = ii == nb
                    in_c = ii == nc
                    if in_b:
                        b_ptr += 1
                    if in_c:
                        c_ptr += 1
                    body, hb, he = src_dec.decode_body(src_toks, int(src_offs[ii, 0]), int(src_offs[ii, 1]))
                    if in_c:
                        ph_i, rh_i = _extract_prompt_and_repo_hash_str(body)
                        if rh_i != 0:
                            seen_rhash_local.add(rh_i)
                        cand_batch.append((body, hb, he, in_b, ii, ph_i, rh_i, prim_default_res, p_env))
                        if len(cand_batch) >= 32:
                            _flush_cands(ft, fc)
                    else:
                        base_only_batch.append((body, hb, he))
                        if len(base_only_batch) >= 64:
                            _flush_base_only()
                _flush_cands(ft, fc)
                _flush_base_only()
            else:
                gz_path = str(task["gz_path"])
                decomp = shutil.which("pigz") or shutil.which("gzip")
                proc = None
                b_ptr = 0
                c_ptr = 0
                last_needed = max(
                    int(sorted_base[-1]) if n_base > 0 else -1,
                    int(outer_lines[-1]) if n_outer > 0 else -1,
                )
                bos_len = len(BOS_LITERAL)
                try:
                    if decomp is not None:
                        proc = subprocess.Popen([decomp, "-dc", gz_path], stdout=subprocess.PIPE, bufsize=1 << 23)
                        assert proc.stdout is not None
                        line_iter = enumerate(proc.stdout)
                    elif _HAS_PA:
                        raw_in = _pa.input_stream(gz_path, compression="gzip")
                        line_iter = enumerate(io.BufferedReader(raw_in, buffer_size=4 << 20))
                    else:
                        line_iter = enumerate(gzip.open(gz_path, "rb"))

                    for line_no, raw_ln in line_iter:
                        if line_no > last_needed:
                            break
                        in_b = (b_ptr < n_base) and (line_no == int(sorted_base[b_ptr]))
                        in_c = (c_ptr < n_outer) and (line_no == int(outer_lines[c_ptr]))
                        if not in_b and not in_c:
                            continue
                        if in_b:
                            b_ptr += 1
                        u2_val = 1.0
                        if in_c:
                            u2_val = float(u2_outer[c_ptr])
                            c_ptr += 1
                        rec = json.loads(raw_ln)
                        t = rec["text"]
                        body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
                        keep_cand = False
                        ph_i = 0
                        rh_i = 0
                        rs_i = 0
                        ps_i = p_env
                        if in_c:
                            rv = rec.get("resolved")
                            rs_i = 1 if rv in (1, True) else (0 if rv in (0, False) else -1)
                            ph_i, rh_i = _extract_prompt_and_repo_hash_str(body, repo_hint=rec.get("repo_key"))
                            if rs_i == 1 or rs_i == -1:
                                keep_cand = True
                                ps_i = p_env
                                if rh_i != 0:
                                    seen_rhash_local.add(rh_i)
                            else:
                                if rh_i != 0 and rh_i not in seen_rhash_local:
                                    seen_rhash_local.add(rh_i)
                                    keep_cand = True
                                    ps_i = p_env
                                elif u2_val < p_res0_cond:
                                    keep_cand = True
                                    ps_i = p_env * p_res0_cond
                        if keep_cand:
                            cand_batch.append((body, True, True, in_b, line_no, ph_i, rh_i, rs_i, ps_i))
                            if len(cand_batch) >= 32:
                                _flush_cands(ft, fc)
                        elif in_b:
                            base_only_batch.append((body, True, True))
                            if len(base_only_batch) >= 64:
                                _flush_base_only()
                    _flush_cands(ft, fc)
                    _flush_base_only()
                finally:
                    if proc is not None:
                        try:
                            if proc.stdout is not None:
                                proc.stdout.close()
                        except Exception:
                            pass
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=3.0)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                if b_ptr != n_base:
                    raise RuntimeError(f"Source {name}: expected {n_base} base lines, visited {b_ptr}")

            if tok_parts:
                ft.write(np.concatenate(tok_parts).tobytes())
                fc.write(np.concatenate(cat_parts).tobytes())
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    m_cnt = len(cand_lens)
    if m_cnt == 0:
        np.save(offs_out_path, np.zeros((0, 2), dtype=np.int64))
        total_cand_toks = 0
    else:
        lens_arr = np.asarray(cand_lens, dtype=np.int64)
        ends = np.cumsum(lens_arr, dtype=np.int64)
        starts = np.empty_like(ends)
        starts[0] = 0
        if m_cnt > 1:
            starts[1:] = ends[:-1]
        np.save(offs_out_path, np.stack([starts, ends], axis=1))
        total_cand_toks = int(ends[-1])

    np.savez(
        meta_out_path,
        local_idx=np.asarray(meta_local, dtype=np.int64),
        rhash=np.asarray(meta_rhash, dtype=np.int64),
        phash=np.asarray(meta_phash, dtype=np.int64),
        res=np.asarray(meta_res, dtype=np.int8),
        ps1=np.asarray(meta_ps1, dtype=np.float64),
    )
    return {
        "sk": sk,
        "name": name,
        "docs": m_cnt,
        "tokens": total_cand_toks,
        "base_tokens": int(base_tokens_acc),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _select_waterfill_pass(
    cand_len: np.ndarray,
    s_raw: np.ndarray,
    cand_ps1: np.ndarray,
    perm_rank: np.ndarray,
    need_tokens: int,
    T: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Selects Stage-2 candidates via exact waterfilling bisection `min(1, c * s_raw / p_s1)` in `perm_rank` order."""
    M_cnt = int(len(cand_len))
    pool_tokens = int(cand_len.sum())
    if pool_tokens <= need_tokens:
        order = np.argsort(perm_rank, kind="mergesort")
        return order, float("inf")

    aim_tokens = min(float(pool_tokens), float(need_tokens) * 1.012 + float(2 * T) + 32768.0)
    ratio = s_raw / np.maximum(cand_ps1, 1e-12)
    pos_r = ratio[ratio > 0]
    hi = float(1.0 / np.min(pos_r)) * 1.01 if len(pos_r) > 0 else 1.0
    lo = 0.0
    len_f = cand_len.astype(np.float64)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if float(np.dot(len_f, np.minimum(1.0, mid * ratio))) >= aim_tokens:
            hi = mid
        else:
            lo = mid
    c_star = hi
    p_cond = np.minimum(1.0, c_star * ratio)
    u_s2 = rng.random(M_cnt)
    keep = u_s2 < p_cond

    got_tokens = int(cand_len[keep].sum())
    if got_tokens < need_tokens:
        rem_idx = np.flatnonzero(~keep)
        if len(rem_idx) > 0:
            slack = p_cond[rem_idx] - u_s2[rem_idx]
            rem_ord = rem_idx[np.argsort(-slack, kind="mergesort")]
            rem_cum = np.cumsum(cand_len[rem_ord], dtype=np.int64)
            k_need = int(np.searchsorted(rem_cum, need_tokens - got_tokens, side="left"))
            keep[rem_ord[: min(len(rem_ord), k_need + 1)]] = True

    sel_m = np.flatnonzero(keep)
    sel_m = sel_m[np.argsort(perm_rank[sel_m], kind="mergesort")]
    return sel_m, c_star


def _assemble_waterfill_stream(
    tmp_dir: str,
    sources: list[dict],
    src_profiles: list[dict],
    g_bounds: np.ndarray,
    perm: np.ndarray,
    target_tokens: int,
    T: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Stage-2 vectorized canonical repo-anchor + cross-source prompt-dedup waterfilling to exact `target_tokens`."""
    S = len(sources)
    sk_parts: list[np.ndarray] = []
    loc_parts: list[np.ndarray] = []
    st_parts: list[np.ndarray] = []
    ln_parts: list[np.ndarray] = []
    rh_parts: list[np.ndarray] = []
    ph_parts: list[np.ndarray] = []
    rs_parts: list[np.ndarray] = []
    ps_parts: list[np.ndarray] = []

    for sk in range(S):
        offs_sk = np.load(os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy"))
        if len(offs_sk) == 0:
            continue
        meta = np.load(os.path.join(tmp_dir, f"src_{sk:02d}.meta.npz"))
        m_sk = len(offs_sk)
        sk_parts.append(np.full(m_sk, sk, dtype=np.int16))
        loc_parts.append(meta["local_idx"])
        st_parts.append(offs_sk[:, 0])
        ln_parts.append(offs_sk[:, 1] - offs_sk[:, 0])
        rh_parts.append(meta["rhash"])
        ph_parts.append(meta["phash"])
        rs_parts.append(meta["res"])
        ps_parts.append(meta["ps1"])

    if not sk_parts or target_tokens <= 0:
        raise RuntimeError(f"Empty Stage-2 waterfill candidate pool for target_tokens={target_tokens}")

    cand_sk = np.concatenate(sk_parts)
    cand_loc = np.concatenate(loc_parts)
    cand_start = np.concatenate(st_parts)
    cand_len = np.concatenate(ln_parts)
    cand_rh = np.concatenate(rh_parts)
    cand_ph = np.concatenate(ph_parts)
    cand_res = np.concatenate(rs_parts)
    cand_ps1 = np.concatenate(ps_parts)
    M_cnt = len(cand_len)

    N_sess = len(perm)
    inv_perm = np.empty(N_sess, dtype=np.int64)
    inv_perm[perm] = np.arange(N_sess, dtype=np.int64)
    cand_gidx = g_bounds[cand_sk] + cand_loc
    cand_perm_rank = inv_perm[cand_gidx]

    # 1. Canonical repo anchor: min over `(res != 1, sk, local_idx)` per unique `rhash != 0`
    is_repo_anchor = np.zeros(M_cnt, dtype=bool)
    nz_r = np.flatnonzero(cand_rh != 0)
    if len(nz_r) > 0:
        ord_r = np.lexsort((nz_r, (cand_res[nz_r] != 1).astype(np.int8), cand_rh[nz_r]))
        rh_s = cand_rh[nz_r[ord_r]]
        first_r = np.empty(len(ord_r), dtype=bool)
        first_r[0] = True
        if len(ord_r) > 1:
            first_r[1:] = rh_s[1:] != rh_s[:-1]
        is_repo_anchor[nz_r[ord_r[first_r]]] = True

    # 2. Cross-source prompt deduplication primary: min over `(res != 1, -w_src, perm_rank)` per unique `phash != 0`
    src_w_arr = np.asarray([float(p["w_src"]) for p in src_profiles], dtype=np.float64)
    is_prompt_primary = np.ones(M_cnt, dtype=bool)
    nz_p = np.flatnonzero(cand_ph != 0)
    if len(nz_p) > 0:
        is_prompt_primary[nz_p] = False
        ord_p = np.lexsort((
            cand_perm_rank[nz_p],
            -src_w_arr[cand_sk[nz_p]],
            (cand_res[nz_p] != 1).astype(np.int8),
            cand_ph[nz_p],
        ))
        ph_s = cand_ph[nz_p[ord_p]]
        first_p = np.empty(len(ord_p), dtype=bool)
        first_p[0] = True
        if len(ord_p) > 1:
            first_p[1:] = ph_s[1:] != ph_s[:-1]
        is_prompt_primary[nz_p[ord_p[first_p]]] = True

    # 3. Raw waterfilling priority `s_raw = w_src * q_out * q_dup` (`C6_waterfill_sharp`)
    q_out = np.where(
        cand_res == 1,
        1.0,
        np.where(
            is_repo_anchor & (cand_sk == 0),
            1.0,
            np.where(is_repo_anchor, 0.35, np.where(cand_res == -1, 0.20, 0.06)),
        ),
    )
    q_dup = np.where((cand_ph != 0) & (~is_prompt_primary), 0.20, 1.0)
    s_raw = src_w_arr[cand_sk] * q_out * q_dup

    rng_s2 = np.random.default_rng(int(seed) * 1000003 + 77777)
    sel_chunks: list[np.ndarray] = []
    acc_tokens = 0
    pass_idx = 0
    c_first = 0.0
    while acc_tokens < target_tokens:
        need = target_tokens - acc_tokens
        if pass_idx == 0:
            p_rank = cand_perm_rank
            ps1_eff = cand_ps1
        else:
            p_rank = np.random.default_rng(int(seed) + pass_idx * 99991).permutation(M_cnt)
            ps1_eff = np.ones(M_cnt, dtype=np.float64)
        sel_m, c_val = _select_waterfill_pass(cand_len, s_raw, ps1_eff, p_rank, need, T, rng_s2)
        if pass_idx == 0:
            c_first = c_val
        sel_chunks.append(sel_m)
        acc_tokens += int(cand_len[sel_m].sum())
        pass_idx += 1

    all_sel = np.concatenate(sel_chunks)
    cum_len = np.cumsum(cand_len[all_sel], dtype=np.int64)
    last_k = int(np.searchsorted(cum_len, target_tokens, side="left"))
    all_sel = all_sel[: last_k + 1]
    out_src = cand_sk[all_sel].copy()
    out_start = cand_start[all_sel].copy()
    out_len = cand_len[all_sel].copy()
    excess = int(cum_len[last_k] - target_tokens)
    if excess > 0:
        out_len[-1] -= excess

    r1_toks = int(out_len[cand_res[all_sel] == 1].sum())
    dup_toks = int(out_len[(cand_ph[all_sel] != 0) & (~is_prompt_primary[all_sel])].sum())
    wf_summary = {
        "waterfill_pps": True,
        "pool_docs": int(M_cnt),
        "pool_tokens": int(cand_len.sum()),
        "target_tokens": int(target_tokens),
        "c_waterfill": round(float(c_first), 6) if np.isfinite(c_first) else -1.0,
        "passes": int(pass_idx),
        "unique_repos_pool": int(is_repo_anchor.sum()),
        "unique_prompts_pool": int(is_prompt_primary[nz_p].sum()) if len(nz_p) > 0 else 0,
        "stream_r1_tok_frac": round(r1_toks / max(1, target_tokens), 4),
        "stream_dup_tok_frac": round(dup_toks / max(1, target_tokens), 4),
        "primary_src_tok_frac": round(int(out_len[out_src == 0].sum()) / max(1, target_tokens), 4),
    }
    return out_src, out_start, out_len, wf_summary


class FracInklingStream:
    """Exact `InklingStream` over pre-tokenized per-source memmaps ordered by `perm[:k_sess]`."""

    def __init__(
        self,
        tok_mmaps: list[np.ndarray],
        cat_mmaps: list[np.ndarray],
        start: np.ndarray,
        length: np.ndarray,
        src: np.ndarray,
        T: int,
        total_universe_sessions: int,
    ):
        self.toks = tok_mmaps
        self.cats = cat_mmaps
        self.start = start
        self.len = length
        self.src = src
        self.cum = np.concatenate([[0], np.cumsum(self.len, dtype=np.int64)])
        self.sessions = int(len(self.len))
        self.total_universe_sessions = int(total_universe_sessions)
        self.tokens = int(self.cum[-1])
        self.T = int(T)
        self.n = self.tokens // self.T
        if self.n <= 0:
            raise RuntimeError(f"Stream tokens {self.tokens} < seq_len {self.T}")

    def window(self, w: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = w * self.T, (w + 1) * self.T
        k = int(np.searchsorted(self.cum, lo, "right")) - 1
        out_t = np.empty(self.T, dtype=np.int64)
        out_c = np.empty(self.T, dtype=np.uint8)
        pos = lo
        while pos < hi:
            a = pos - int(self.cum[k])
            take = min(int(self.len[k] - a), hi - pos)
            s0 = int(self.start[k] + a)
            sk = int(self.src[k])
            dst0 = pos - lo
            out_t[dst0 : dst0 + take] = self.toks[sk][s0 : s0 + take]
            out_c[dst0 : dst0 + take] = self.cats[sk][s0 : s0 + take]
            pos += take
            k += 1
        return out_t, out_c


def build_sandbox_frac_store(
    data_dir: str,
    out_dir: str,
    seed: int,
    frac: float,
    T: int,
    B: int,
    rank: int,
    world: int,
    use_ddp: bool,
    is_cpu_only: bool = False,
    use_waterfill_pps: bool | None = None,
):
    """Fits `CopyTikTok` (`seed=0`) and builds the `FRAC` mmap store across all DDP ranks."""
    import torch.distributed as dist

    if not (0.0 < frac <= 1.0):
        raise ValueError(f"FRAC must satisfy 0 < FRAC <= 1.0, got {frac}")

    wf_active = ENABLE_WATERFILL_PPS if use_waterfill_pps is None else bool(use_waterfill_pps)
    t0 = time.perf_counter()
    train_dir = os.path.join(data_dir, "train")
    tok_json = resolve_tokenizer_json(data_dir)
    ctok_out_path = os.path.join(out_dir, "custom_tok.json")
    sources = discover_all_sources(train_dir, include_extra=(not is_cpu_only))

    if rank == 0:
        try:
            os.makedirs(out_dir, exist_ok=True)
            t_fit = time.perf_counter()
            src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
            n_tr_toks = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
            src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r", shape=(n_tr_toks,))
            src_dec = SourceDecoder(tok_json)
            extra_gz_p = [] if is_cpu_only else discover_schema_matched_extra_gz(train_dir)
            fit_docs = 256 if is_cpu_only else 2800
            ctok_r0 = fit_copy_tokenizer(
                src_toks,
                src_offs,
                src_dec,
                target_vocab=32768,
                fit_docs=fit_docs,
                seed=0,
                slice_toks=4096,
                max_mb=48.0,
                tc_frac=0.10,
                extra_gz_paths=extra_gz_p,
            )
            ctok_r0.save(ctok_out_path)
            fit_s = round(time.perf_counter() - t_fit, 2)
            src_profiles_r0 = (
                _profile_sources_waterfill(train_dir, sources, src_toks, src_offs, src_dec)
                if wf_active
                else []
            )
            tmp_dir = tempfile.mkdtemp(prefix="nanotb_v2_store_")
            meta_bcast = [True, "", tmp_dir, fit_s, src_profiles_r0]
        except Exception as exc:
            meta_bcast = [False, repr(exc), "", 0.0, []]
    else:
        meta_bcast = [False, "", None, 0.0, []]

    if use_ddp:
        dist.broadcast_object_list(meta_bcast, src=0)
    if not meta_bcast[0]:
        raise RuntimeError(f"Rank-0 tokenizer/profile init failed: {meta_bcast[1]}")
    tmp_dir = str(meta_bcast[2])
    fit_s = float(meta_bcast[3])
    src_profiles: list[dict] = list(meta_bcast[4])
    ctok = M.CopyTikTok.load(ctok_out_path)

    is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
    eff_frac = min(frac, 0.02) if (is_smoke_lane and frac > 0.02) else frac
    src_counts = [int(s["sessions"]) for s in sources]
    N_sess = int(sum(src_counts))
    perm = np.random.default_rng(int(seed)).permutation(N_sess)
    if is_cpu_only:
        k_sess = min(N_sess, max(64, int(B) * 8))
    else:
        k_sess = max(1, min(N_sess, int(round(eff_frac * N_sess))))
    sel = perm[:k_sess]

    if wf_active:
        denom = sum(
            src_counts[sk] * float(p["w_src"]) * max(0.25, float(p["r1_rate"]) + 0.15 * (1.0 - float(p["r1_rate"])))
            for sk, p in enumerate(src_profiles)
        )
        swe_sess = sum(src_counts[sk] for sk, p in enumerate(src_profiles) if float(p["w_src"]) > 0.0)
        saturate_all = swe_sess > 0 and k_sess >= int(0.85 * swe_sess)
        c_env = max(2.8 * (k_sess / max(1.0, denom)), 2.5 * (k_sess / max(1, swe_sess)))
    else:
        saturate_all = False
        c_env = 0.0

    # Partition selected sessions by source while keeping exact `perm_pos` (`0..k_sess-1`) mapping
    g_bounds = np.concatenate([[0], np.cumsum(src_counts, dtype=np.int64)])
    per_source_plan: list[tuple[np.ndarray, np.ndarray]] = []
    tasks_all: list[dict] = []
    for s in sources:
        sk = int(s["sk"])
        g0, g1 = int(g_bounds[sk]), int(g_bounds[sk + 1])
        mask = (sel >= g0) & (sel < g1)
        perm_pos = np.flatnonzero(mask)
        local_idx = sel[perm_pos] - g0
        order = np.argsort(local_idx, kind="mergesort")
        sorted_lines = local_idx[order].astype(np.int64)
        perm_pos_sorted = perm_pos[order]
        per_source_plan.append((perm_pos_sorted, sorted_lines))

        lines_npy = os.path.join(tmp_dir, f"want_{sk:02d}.npy")
        if rank == 0:
            np.save(lines_npy, sorted_lines)
        t_dict = {
            **s,
            "ctok_path": ctok_out_path,
            "tok_json": tok_json,
            "tmp_dir": tmp_dir,
            "lines_npy": lines_npy,
            "n_want": int(len(sorted_lines)),
        }
        if wf_active:
            p_info = src_profiles[sk]
            w_s = float(p_info["w_src"])
            if w_s <= 0.0:
                p_env_sk = 0.0
                p_res0_sk = 0.0
            elif saturate_all:
                p_env_sk = 1.0
                p_res0_sk = 1.0
            else:
                min_floor = min(1.0, 32.0 / max(1, src_counts[sk]))
                p_env_sk = min(1.0, max(min_floor, c_env * w_s))
                p_res0_sk = min(1.0, max(0.15, c_env * w_s * 0.12))
            t_dict["seed"] = int(seed)
            t_dict["p_env"] = float(p_env_sk)
            t_dict["p_res0_cond"] = float(p_res0_sk)
            t_dict["prim_default_res"] = int(p_info.get("prim_default_res", 1))
            active_s = (len(sorted_lines) > 0) or (p_env_sk > 0.0)
            t_dict["est_load"] = int(int(s["size_bytes"]) * (0.35 + 1.65 * p_env_sk)) if active_s else 1
        tasks_all.append(t_dict)

    if use_ddp:
        dist.barrier()

    # LPT load-balance non-empty source tasks across DDP ranks
    rank_loads = [0] * world
    rank_tasks: list[list[dict]] = [[] for _ in range(world)]
    sort_key = (lambda x: int(x["est_load"])) if wf_active else (lambda x: int(x["size_bytes"]))
    for t in sorted(tasks_all, key=sort_key, reverse=True):
        best_r = min(range(world), key=lambda r: rank_loads[r])
        rank_tasks[best_r].append(t)
        if wf_active:
            rank_loads[best_r] += int(t["est_load"])
        else:
            rank_loads[best_r] += int(t["size_bytes"]) if t["n_want"] > 0 else 1

    worker_fn = _encode_one_source_waterfill_task if wf_active else _encode_one_source_task
    my_tasks = rank_tasks[rank]
    my_stats: list[dict] = []
    if my_tasks:
        if is_cpu_only or len(my_tasks) == 1:
            for t in my_tasks:
                my_stats.append(worker_fn(t))
        else:
            ctx = mp.get_context("spawn")
            n_workers = min(len(my_tasks), 4)
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                for res in ex.map(worker_fn, my_tasks):
                    my_stats.append(res)

    if use_ddp:
        gathered_stats: list[list[dict]] = [[] for _ in range(world)]
        dist.all_gather_object(gathered_stats, my_stats)
        all_stats = [x for sub_l in gathered_stats for x in sub_l]
        dist.barrier()
    else:
        all_stats = my_stats

    all_stats.sort(key=lambda x: int(x["sk"]))
    tok_mmaps: list[np.ndarray] = []
    cat_mmaps: list[np.ndarray] = []

    if wf_active:
        target_tokens = int(sum(int(x["base_tokens"]) for x in all_stats))
        wf_npz_path = os.path.join(tmp_dir, "wf_stream.npz")
        if rank == 0:
            try:
                s_src, s_start, s_len, wf_summary = _assemble_waterfill_stream(
                    tmp_dir=tmp_dir,
                    sources=sources,
                    src_profiles=src_profiles,
                    g_bounds=g_bounds,
                    perm=perm,
                    target_tokens=target_tokens,
                    T=T,
                    seed=int(seed),
                )
                np.savez(wf_npz_path, src=s_src, start=s_start, length=s_len)
                wf_bcast = [True, "", wf_summary]
            except Exception as exc:
                wf_bcast = [False, repr(exc), {}]
        else:
            wf_bcast = [False, "", {}]

        if use_ddp:
            dist.broadcast_object_list(wf_bcast, src=0)
        if not wf_bcast[0]:
            raise RuntimeError(f"Rank-0 Stage-2 waterfill assembly failed: {wf_bcast[1]}")
        wf_summary = dict(wf_bcast[2])
        wf_arrs = np.load(wf_npz_path)
        stream_src = wf_arrs["src"]
        stream_start = wf_arrs["start"]
        stream_len = wf_arrs["length"]

        for sk in range(len(sources)):
            offs_sk = np.load(os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy"))
            u16_p = os.path.join(tmp_dir, f"src_{sk:02d}.u16")
            u8_p = os.path.join(tmp_dir, f"src_{sk:02d}.u8")
            if len(offs_sk) == 0:
                tok_mmaps.append(np.zeros(0, dtype=np.uint16))
                cat_mmaps.append(np.zeros(0, dtype=np.uint8))
                continue
            n_t = int(offs_sk[-1, 1])
            tok_mmaps.append(np.memmap(u16_p, dtype=np.uint16, mode="r", shape=(n_t,)))
            cat_mmaps.append(np.memmap(u8_p, dtype=np.uint8, mode="r", shape=(n_t,)))
    else:
        wf_summary = {"waterfill_pps": False}
        stream_start = np.empty(k_sess, dtype=np.int64)
        stream_len = np.empty(k_sess, dtype=np.int64)
        stream_src = np.empty(k_sess, dtype=np.int16)

        for sk, (perm_pos_sorted, _) in enumerate(per_source_plan):
            offs_sk = np.load(os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy"))
            u16_p = os.path.join(tmp_dir, f"src_{sk:02d}.u16")
            u8_p = os.path.join(tmp_dir, f"src_{sk:02d}.u8")
            if len(offs_sk) == 0:
                tok_mmaps.append(np.zeros(0, dtype=np.uint16))
                cat_mmaps.append(np.zeros(0, dtype=np.uint8))
                continue
            n_t = int(offs_sk[-1, 1])
            tok_mmaps.append(np.memmap(u16_p, dtype=np.uint16, mode="r", shape=(n_t,)))
            cat_mmaps.append(np.memmap(u8_p, dtype=np.uint8, mode="r", shape=(n_t,)))
            stream_src[perm_pos_sorted] = sk
            stream_start[perm_pos_sorted] = offs_sk[:, 0]
            stream_len[perm_pos_sorted] = offs_sk[:, 1] - offs_sk[:, 0]

    stream = FracInklingStream(
        tok_mmaps=tok_mmaps,
        cat_mmaps=cat_mmaps,
        start=stream_start,
        length=stream_len,
        src=stream_src,
        T=T,
        total_universe_sessions=N_sess,
    )
    prep_info = {
        "frac_requested": float(frac),
        "frac_effective": float(eff_frac),
        "smoke_lane": bool(is_smoke_lane),
        "sources_count": len(sources),
        "source_names": [s["name"] for s in sources],
        "universe_sessions": N_sess,
        "selected_sessions": stream.sessions,
        "selected_tokens": stream.tokens,
        "windows": stream.n,
        "fit_tok_s": fit_s,
        "prep_total_s": round(time.perf_counter() - t0, 2),
        "slowest_source_s": max((float(x["elapsed_s"]) for x in all_stats), default=0.0),
        "tmp_dir": tmp_dir,
        **wf_summary,
    }
    return ctok, ctok_out_path, stream, tmp_dir, prep_info
