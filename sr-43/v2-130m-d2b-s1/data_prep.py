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


def _probe_primary_schema(
    train_dir: str,
    primary_sample_lines: int = 48,
    tok_json: str = "",
) -> tuple[set[str], float, float, bool]:
    """Extracts `(prim_tools, prim_think_rate, prim_tc_rate, require_res1)` from `--data/train` dynamically."""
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
    elif tok_json and os.path.isfile(tok_json):
        offs_p = os.path.join(train_dir, "offsets.npy")
        toks_p = os.path.join(train_dir, "tokens.bin")
        if os.path.isfile(offs_p) and os.path.isfile(toks_p):
            src_offs = np.load(offs_p)
            n_tr = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
            if n_tr > 0:
                src_toks = np.memmap(toks_p, dtype=np.uint32, mode="r", shape=(n_tr,))
                src_dec = SourceDecoder(tok_json)
                n_samp = min(len(src_offs), int(primary_sample_lines))
                for ii in range(n_samp):
                    body, _, _ = src_dec.decode_body(src_toks, int(src_offs[ii, 0]), int(src_offs[ii, 1]))
                    if not body:
                        continue
                    prim_res1 += 1
                    if "<think>" in body:
                        prim_think += 1
                    if "<tool_call>" in body:
                        prim_tc_docs += 1
                        prim_tools.update(_TOOL_NAME_RE.findall(body))

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    return prim_tools, prim_think_rate, prim_tc_rate, require_res1


def discover_schema_matched_extra_gz(
    train_dir: str,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
    tok_json: str = "",
) -> list[str]:
    """Identical runtime discovery used by `build_store.py` (`extra_stream.auto_discover_subsets`) when fitting `CopyTikTok`."""
    extra_dir = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_dir):
        return []

    prim_tools, prim_think_rate, prim_tc_rate, require_res1 = _probe_primary_schema(
        train_dir, primary_sample_lines=primary_sample_lines, tok_json=tok_json
    )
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


def probe_extra_source_tiers(
    train_dir: str,
    tok_json: str,
    sources: list[dict],
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
) -> list[dict]:
    """Classifies discovered sources dynamically into schema/outcome tiers (`0` hardcoded names):
    - `tier 3`: primary `--data/train` (`sk == 0`)
    - `tier 2`: `<think> + <tool_call>` target-schema matched `extra/*` (`resolved == 1`)
    - `tier 1`: `<tool_call>` target-schema matched `extra/*` without `<think>` (`resolved == 1`)
    - `tier 0`: remaining `extra/*` (`has_res1` distinguishes SWE `resolved == 1` vs unlabeled)
    """
    if len(sources) <= 1:
        return [{"tier": 3, "res1_est": int(sources[0]["sessions"]), "has_res1": True}] if sources else []

    prim_tools, prim_think_rate, prim_tc_rate, require_res1 = _probe_primary_schema(
        train_dir, primary_sample_lines=primary_sample_lines, tok_json=tok_json
    )
    require_think = bool(prim_think_rate >= 0.50)
    require_tool_call = bool(prim_tc_rate >= 0.50)

    infos: list[dict] = []
    for s in sources:
        sk = int(s["sk"])
        n_sess = int(s["sessions"])
        if sk == 0 or str(s["kind"]) == "bin":
            infos.append({"tier": 3, "res1_est": n_sess, "has_res1": True})
            continue

        gz_path = str(s["gz_path"])
        st_path = os.path.join(os.path.dirname(gz_path), "stats.json")
        res1_est = -1
        if os.path.isfile(st_path):
            try:
                st_obj = json.loads(open(st_path, encoding="utf-8").read())
                rv = st_obj.get("resolved")
                if isinstance(rv, (int, float)) and not isinstance(rv, bool):
                    res1_est = max(0, int(rv))
                elif isinstance(rv, dict):
                    res1_est = max(0, int(rv.get("1", rv.get(1, 0)) or 0))
                elif rv is None or rv is False:
                    res1_est = 0
            except Exception:
                res1_est = -1

        if require_res1 and res1_est == 0:
            infos.append({"tier": 0, "res1_est": 0, "has_res1": False})
            continue

        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        n_tot = n_elig = n_think = n_tc_docs = tc_tot = tc_match = 0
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

        if res1_est < 0:
            res1_est = int(round(n_sess * (n_elig / max(1, n_tot)))) if n_tot > 0 else 0
        has_res1 = bool(res1_est > 0)
        if not has_res1 or n_elig == 0:
            infos.append({"tier": 0, "res1_est": max(0, res1_est), "has_res1": has_res1})
            continue

        tc_ok = (not require_tool_call) or (
            n_tc_docs > 0 and ((not prim_tools) or tc_tot == 0 or (tc_match / tc_tot) >= 0.80)
        )
        think_ok = (not require_think) or ((n_think / n_elig) >= max(0.25, 0.50 * prim_think_rate))
        if tc_ok and think_ok:
            tier = 2
        elif tc_ok:
            tier = 1
        else:
            tier = 0
        infos.append({"tier": tier, "res1_est": max(0, res1_est), "has_res1": has_res1})
    return infos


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
                    b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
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


def d2b_p_extra(
    t_frac: float,
    p0: float = 0.45,
    anneal_start: float = 0.58,
    anneal_end: float = 0.76,
) -> float:
    """`data_ref` v2 domain schedule: `p0=0.45` on `[0, 0.58]`, linear `0.45 -> 0.0` on `[0.58, 0.76]`, `0.0` in cooldown `[0.76, 1.00]` (`mean = 0.3015`)."""
    if t_frac <= anneal_start:
        return float(p0)
    if t_frac >= anneal_end:
        return 0.0
    return float(p0) * (anneal_end - t_frac) / max(1e-9, anneal_end - anneal_start)


def _solve_bounded_slot_mask(raw_weights: np.ndarray, k_true: int) -> np.ndarray:
    """Deterministic error-diffused boolean mask of length `M` with exact sum `k_true` (`0 <= k_true <= M`)."""
    M_len = int(len(raw_weights))
    if k_true <= 0:
        return np.zeros(M_len, dtype=bool)
    if k_true >= M_len:
        return np.ones(M_len, dtype=bool)
    w = np.maximum(np.asarray(raw_weights, dtype=np.float64), 1e-9)
    lo_a = 0.0
    hi_a = max(1.0, float(k_true) / float(np.min(w)))
    for _ in range(60):
        mid = 0.5 * (lo_a + hi_a)
        s = float(np.minimum(1.0, mid * w).sum())
        if s < float(k_true):
            lo_a = mid
        else:
            hi_a = mid
    u = np.minimum(1.0, 0.5 * (lo_a + hi_a) * w)
    cum = np.concatenate([[0.0], np.cumsum(u)])
    c_int = np.floor(cum + 0.5).astype(np.int64)
    c_int[0] = 0
    c_int[-1] = int(k_true)
    # Enforce monotone unit steps `0 <= c_int[i+1] - c_int[i] <= 1`
    for i in range(M_len - 1, 0, -1):
        c_int[i] = min(c_int[i + 1], max(c_int[i], c_int[i + 1] - 1))
    for i in range(1, M_len):
        c_int[i] = max(c_int[i - 1], min(c_int[i], c_int[i - 1] + 1))
    mask = (c_int[1:] - c_int[:-1]) > 0
    diff = int(k_true) - int(mask.sum())
    if diff > 0:
        idx0 = np.flatnonzero(~mask)
        mask[idx0[-diff:]] = True
    elif diff < 0:
        idx1 = np.flatnonzero(mask)
        mask[idx1[:-diff]] = False
    return mask


def _encode_one_source_task(task: dict) -> dict:
    """Spawn-safe pure-CPU worker: tallies exact `base_tokens` on `sel_base` and encodes/tags candidate pool lines."""
    from concurrent.futures import ThreadPoolExecutor

    os.environ["RAYON_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    vsk = int(task["vsk"])
    orig_sk = int(task["orig_sk"])
    tier = int(task["tier"])
    pool_mode = str(task["pool_mode"])
    name = str(task["name"])
    kind = str(task["kind"])
    ctok_path = str(task["ctok_path"])
    tok_json = str(task["tok_json"])
    tmp_dir = str(task["tmp_dir"])
    scan_mat = np.load(task["scan_npy"])
    n_scan = int(len(scan_mat))

    u16_path = os.path.join(tmp_dir, f"src_{vsk:03d}.u16")
    u8_path = os.path.join(tmp_dir, f"src_{vsk:03d}.u8")
    offs_out_path = os.path.join(tmp_dir, f"src_{vsk:03d}.offs.npy")

    if n_scan == 0:
        open(u16_path, "wb").close()
        open(u8_path, "wb").close()
        np.save(offs_out_path, np.zeros((0, 4), dtype=np.int64))
        return {
            "vsk": vsk,
            "orig_sk": orig_sk,
            "tier": tier,
            "name": name,
            "scanned": 0,
            "kept_docs": 0,
            "kept_tokens": 0,
            "base_tokens": 0,
            "elapsed_s": 0.0,
        }

    ctok = M.CopyTikTok.load(ctok_path)
    need_tagger = pool_mode != "base_only"
    tagger = ToolArgsTokenTagger(ctok) if need_tagger else None
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")

    base_tokens = 0
    kept_lens: list[int] = []
    kept_ppos: list[int] = []
    kept_res1: list[int] = []
    tok_parts: list[np.ndarray] = []
    cat_parts: list[np.ndarray] = []
    buf_toks = 0
    batch_items: list[tuple[str, bool, bool, bool, bool, int, int]] = []
    pool = ThreadPoolExecutor(max_workers=3) if (use_enc_np and n_scan >= 16) else None

    def _flush_batch(ft, fc):
        nonlocal buf_toks, base_tokens
        if not batch_items:
            return
        bodies = [b[0] for b in batch_items]
        if pool is not None:
            enc_list = list(pool.map(ctok.encode_to_numpy, bodies))
        elif use_enc_np:
            enc_list = [ctok.encode_to_numpy(s) for s in bodies]
        else:
            enc_list = [np.asarray(ctok.encode(s), dtype=np.uint16) for s in bodies]
        for ids, (_, hb, he, is_b, keep_p, c_ppos, is_r1) in zip(enc_list, batch_items):
            n_ids = int(len(ids))
            L = n_ids + int(hb) + int(he)
            if is_b:
                base_tokens += L
            if keep_p and tagger is not None:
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
                kept_lens.append(L)
                kept_ppos.append(c_ppos)
                kept_res1.append(is_r1)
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
                for r in range(n_scan):
                    ii = int(scan_mat[r, 0])
                    is_b = bool(scan_mat[r, 1])
                    c_ppos = int(scan_mat[r, 2])
                    keep_p = (pool_mode != "base_only") and (c_ppos >= 0)
                    if not is_b and not keep_p:
                        continue
                    body, hb, he = src_dec.decode_body(src_toks, int(src_offs[ii, 0]), int(src_offs[ii, 1]))
                    batch_items.append((body, hb, he, is_b, keep_p, c_ppos, 1))
                    if len(batch_items) >= 32:
                        _flush_batch(ft, fc)
                _flush_batch(ft, fc)
            else:
                gz_path = str(task["gz_path"])
                pigz_bin = shutil.which("pigz")
                gzip_bin = shutil.which("gzip")
                proc = None
                raw_in = None
                buf_in = None
                gz_fh = None
                ptr = 0
                next_want = int(scan_mat[0, 0])
                bos_len = len(BOS_LITERAL)
                try:
                    if pigz_bin is not None:
                        proc = subprocess.Popen([pigz_bin, "-dc", gz_path], stdout=subprocess.PIPE, bufsize=1 << 23)
                        assert proc.stdout is not None
                        line_iter = enumerate(proc.stdout)
                    elif _HAS_PA:
                        raw_in = _pa.input_stream(gz_path, compression="gzip")
                        buf_in = io.BufferedReader(raw_in, buffer_size=8 << 20)
                        line_iter = enumerate(buf_in)
                    elif gzip_bin is not None:
                        proc = subprocess.Popen([gzip_bin, "-dc", gz_path], stdout=subprocess.PIPE, bufsize=1 << 23)
                        assert proc.stdout is not None
                        line_iter = enumerate(proc.stdout)
                    else:
                        gz_fh = gzip.open(gz_path, "rb")
                        line_iter = enumerate(gz_fh)

                    for line_no, raw_ln in line_iter:
                        if line_no < next_want:
                            continue
                        is_b = bool(scan_mat[ptr, 1])
                        c_ppos = int(scan_mat[ptr, 2])
                        fast_skip_res0 = False
                        if (not is_b) and pool_mode == "res1":
                            hdr = raw_ln[:256]
                            tp = hdr.find(b'"text":')
                            if tp > 0:
                                pre = hdr[:tp]
                                if (
                                    b'"resolved": 0,' in pre
                                    or b'"resolved":0,' in pre
                                    or b'"resolved": -1,' in pre
                                    or b'"resolved":-1,' in pre
                                    or b'"resolved": false,' in pre
                                    or b'"resolved":false,' in pre
                                    or b'"resolved": null,' in pre
                                    or b'"resolved":null,' in pre
                                ):
                                    fast_skip_res0 = True

                        if not fast_skip_res0:
                            rec = json.loads(raw_ln)
                            is_r1 = 1 if (rec.get("resolved") in (1, True)) else 0
                            if pool_mode == "base_only" or c_ppos < 0:
                                keep_p = False
                            elif pool_mode == "res1":
                                keep_p = bool(is_r1)
                            else:
                                keep_p = True

                            if is_b or keep_p:
                                t = rec["text"]
                                body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
                                batch_items.append((body, True, True, is_b, keep_p, c_ppos, is_r1))
                                if len(batch_items) >= 32:
                                    _flush_batch(ft, fc)
                        ptr += 1
                        if ptr >= n_scan:
                            break
                        next_want = int(scan_mat[ptr, 0])
                    _flush_batch(ft, fc)
                finally:
                    if buf_in is not None:
                        try:
                            buf_in.close()
                        except Exception:
                            pass
                    if raw_in is not None:
                        try:
                            raw_in.close()
                        except Exception:
                            pass
                    if gz_fh is not None:
                        try:
                            gz_fh.close()
                        except Exception:
                            pass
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
                if ptr != n_scan:
                    raise RuntimeError(f"Source {name}: expected {n_scan} scan lines, visited {ptr}")

            if tok_parts:
                ft.write(np.concatenate(tok_parts).tobytes())
                fc.write(np.concatenate(cat_parts).tobytes())
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    n_kept = len(kept_lens)
    if n_kept > 0:
        lens_arr = np.asarray(kept_lens, dtype=np.int64)
        ends = np.cumsum(lens_arr, dtype=np.int64)
        starts = np.empty_like(ends)
        starts[0] = 0
        if n_kept > 1:
            starts[1:] = ends[:-1]
        ppos_arr = np.asarray(kept_ppos, dtype=np.int64)
        res1_arr = np.asarray(kept_res1, dtype=np.int64)
        np.save(offs_out_path, np.stack([starts, ends, ppos_arr, res1_arr], axis=1))
        kept_toks = int(ends[-1])
    else:
        np.save(offs_out_path, np.zeros((0, 4), dtype=np.int64))
        kept_toks = 0

    return {
        "vsk": vsk,
        "orig_sk": orig_sk,
        "tier": tier,
        "name": name,
        "scanned": n_scan,
        "kept_docs": n_kept,
        "kept_tokens": kept_toks,
        "base_tokens": int(base_tokens),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


class FracInklingStream:
    """Exact `InklingStream` over pre-tokenized memmaps with optional `D2b` domain-annealed `win_order`."""

    def __init__(
        self,
        tok_mmaps: list[np.ndarray],
        cat_mmaps: list[np.ndarray],
        start: np.ndarray,
        length: np.ndarray,
        src: np.ndarray,
        T: int,
        total_universe_sessions: int,
        win_order: np.ndarray | None = None,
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
        self.win_order = win_order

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


def _append_pool_passes(
    pool_vsk: np.ndarray,
    pool_start: np.ndarray,
    pool_len: np.ndarray,
    budget_tokens: int,
    seed_base: int,
    max_passes: int | None,
    trim_final: bool,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], int, int]:
    """Appends whole-session seeded passes from a pool up to `budget_tokens` (trimming only if `trim_final=True`)."""
    n_docs = int(len(pool_len))
    if n_docs == 0 or budget_tokens <= 0:
        return [], [], [], 0, 0

    out_v: list[np.ndarray] = []
    out_s: list[np.ndarray] = []
    out_l: list[np.ndarray] = []
    acc = 0
    pass0_toks = 0
    ep = 0
    while acc < budget_tokens and (max_passes is None or ep < max_passes):
        if ep == 0:
            idx = np.arange(n_docs, dtype=np.int64)
        else:
            idx = np.random.default_rng(int(seed_base) + 10007 * ep).permutation(n_docs)
        v_ep = pool_vsk[idx]
        s_ep = pool_start[idx]
        l_ep = pool_len[idx].copy()
        rem = budget_tokens - acc
        csum = np.cumsum(l_ep, dtype=np.int64)
        if int(csum[-1]) <= rem:
            out_v.append(v_ep)
            out_s.append(s_ep)
            out_l.append(l_ep)
            acc += int(csum[-1])
            if ep == 0:
                pass0_toks = int(csum[-1])
        else:
            cut = int(np.searchsorted(csum, rem, side="left"))
            if trim_final:
                take_n = cut + 1
                v_sub = v_ep[:take_n]
                s_sub = s_ep[:take_n]
                l_sub = l_ep[:take_n].copy()
                prev = int(csum[cut - 1]) if cut > 0 else 0
                l_sub[-1] = rem - prev
                out_v.append(v_sub)
                out_s.append(s_sub)
                out_l.append(l_sub)
                acc += rem
                if ep == 0:
                    pass0_toks = rem
            else:
                if cut > 0:
                    out_v.append(v_ep[:cut])
                    out_s.append(s_ep[:cut])
                    out_l.append(l_ep[:cut])
                    acc += int(csum[cut - 1])
                    if ep == 0:
                        pass0_toks = int(csum[cut - 1])
            break
        ep += 1
    return out_v, out_s, out_l, acc, pass0_toks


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
):
    """Fits `CopyTikTok` (`seed=0`) and builds the `D2b` equal-token/equal-step `FRAC` store across all DDP ranks."""
    import torch.distributed as dist

    if not (0.0 < frac <= 1.0):
        raise ValueError(f"FRAC must satisfy 0 < FRAC <= 1.0, got {frac}")

    t0 = time.perf_counter()
    train_dir = os.path.join(data_dir, "train")
    tok_json = resolve_tokenizer_json(data_dir)
    ctok_out_path = os.path.join(out_dir, "custom_tok.json")

    is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
    eff_frac = min(frac, 0.02) if (is_smoke_lane and frac > 0.02) else frac
    sources = discover_all_sources(train_dir, include_extra=(not is_cpu_only))

    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        t_fit = time.perf_counter()
        src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
        n_tr_toks = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
        src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r", shape=(n_tr_toks,))
        src_dec = SourceDecoder(tok_json)
        extra_gz_p = [] if is_cpu_only else discover_schema_matched_extra_gz(train_dir, tok_json=tok_json)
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
        tier_infos = probe_extra_source_tiers(train_dir, tok_json, sources) if not is_cpu_only else [
            {"tier": 3 if int(s["sk"]) == 0 else 0, "res1_est": int(s["sessions"]), "has_res1": True} for s in sources
        ]
        tmp_dir = tempfile.mkdtemp(prefix="nanotb_v2_store_")
        meta_bcast = [tmp_dir, fit_s, tier_infos]
    else:
        meta_bcast = [None, 0.0, None]

    if use_ddp:
        dist.broadcast_object_list(meta_bcast, src=0)
    tmp_dir = str(meta_bcast[0])
    fit_s = float(meta_bcast[1])
    tier_infos = list(meta_bcast[2])
    ctok = M.CopyTikTok.load(ctok_out_path)

    src_counts = [int(s["sessions"]) for s in sources]
    N_sess = int(sum(src_counts))
    perm = np.random.default_rng(int(seed)).permutation(N_sess)
    if is_cpu_only:
        k_sess = min(N_sess, max(64, int(B) * 8))
    else:
        k_sess = max(1, min(N_sess, int(round(eff_frac * N_sess))))

    has_extra_sources = len(sources) > 1 and not is_cpu_only
    t2_res1_est = sum(int(inf["res1_est"]) for s, inf in zip(sources, tier_infos) if int(inf["tier"]) == 2)
    t1_res1_est = sum(int(inf["res1_est"]) for s, inf in zip(sources, tier_infos) if int(inf["tier"]) == 1)

    if not has_extra_sources:
        prim_scan_frac = float(k_sess) / max(1.0, float(src_counts[0]))
        t2_scan_frac = 0.0
        need_tier1 = False
        need_tier0 = False
    else:
        prim_scan_frac = 1.0 if eff_frac >= 0.04 else min(1.0, max(eff_frac, 32.0 * eff_frac))
        if t2_res1_est > 0:
            t2_scan_frac = min(1.0, max(eff_frac, (1.45 * 0.32 * float(k_sess)) / float(t2_res1_est)))
        else:
            t2_scan_frac = 0.0
        est_prim_t2_cap = 3.0 * float(src_counts[0]) * prim_scan_frac + 0.85 * float(t2_res1_est) * t2_scan_frac
        need_tier1 = est_prim_t2_cap < (1.10 * float(k_sess))
        est_prim_t2_t1_cap = est_prim_t2_cap + (2.5 * float(t1_res1_est) if need_tier1 else 0.0)
        need_tier0 = est_prim_t2_t1_cap < (1.15 * float(k_sess))

    g_bounds = np.concatenate([[0], np.cumsum(src_counts, dtype=np.int64)])
    tasks_all: list[dict] = []
    vsk_counter = 0

    for s, inf in zip(sources, tier_infos):
        orig_sk = int(s["sk"])
        tier = int(inf["tier"])
        g0, g1 = int(g_bounds[orig_sk]), int(g_bounds[orig_sk + 1])
        n_s = int(s["sessions"])

        mask_all = (perm >= g0) & (perm < g1)
        ppos_all = np.flatnonzero(mask_all)
        loc_all = perm[ppos_all] - g0
        n_base_sk = int(np.searchsorted(ppos_all, k_sess, side="left"))

        if not has_extra_sources:
            pool_mode = "all"
            n_cand_sk = n_base_sk
        elif tier == 3:
            pool_mode = "all"
            n_cand_sk = max(n_base_sk, min(n_s, int(round(prim_scan_frac * n_s))))
        elif tier == 2:
            pool_mode = "res1"
            n_cand_sk = max(n_base_sk, min(n_s, int(round(t2_scan_frac * n_s))))
        elif tier == 1 and need_tier1:
            pool_mode = "res1"
            n_cand_sk = n_s
        elif need_tier0:
            pool_mode = "all_flagged"
            n_cand_sk = n_base_sk
        else:
            pool_mode = "base_only"
            n_cand_sk = 0

        n_union = max(n_base_sk, n_cand_sk)
        if n_union == 0:
            union_mat = np.zeros((0, 3), dtype=np.int64)
        else:
            sub_loc = loc_all[:n_union]
            sub_ppos = ppos_all[:n_union]
            is_b_arr = (sub_ppos < k_sess).astype(np.int64)
            c_ppos_arr = np.where(np.arange(n_union) < n_cand_sk, sub_ppos, -1).astype(np.int64)
            ord_u = np.argsort(sub_loc, kind="mergesort")
            union_mat = np.stack([sub_loc[ord_u], is_b_arr[ord_u], c_ppos_arr[ord_u]], axis=1).astype(np.int64)

        if is_cpu_only or len(union_mat) == 0:
            n_shards = 1
        elif str(s["kind"]) == "bin":
            n_shards = max(1, min(16, world * 2, (len(union_mat) + 511) // 512))
        elif pool_mode != "base_only":
            est_tag_docs = int(round(float(n_cand_sk) * (float(inf["res1_est"]) / max(1.0, float(n_s))))) if pool_mode == "res1" else n_cand_sk
            sz_shards = 3 if int(s["size_bytes"]) >= (4 << 30) else (2 if int(s["size_bytes"]) >= (2 << 30) else 1)
            n_shards = max(sz_shards, min(6, (est_tag_docs + 5499) // 5500))
        else:
            n_shards = 3 if int(s["size_bytes"]) >= (4 << 30) else (2 if int(s["size_bytes"]) >= (2 << 30) else 1)

        bounds_sh = np.linspace(0, len(union_mat), n_shards + 1, dtype=np.int64)
        for sh in range(n_shards):
            u0, u1 = int(bounds_sh[sh]), int(bounds_sh[sh + 1])
            sh_mat = union_mat[u0:u1]
            vsk = vsk_counter
            vsk_counter += 1
            scan_npy = os.path.join(tmp_dir, f"scan_{vsk:03d}.npy")
            if rank == 0:
                np.save(scan_npy, sh_mat)
            if len(sh_mat) == 0:
                est_cost = 1
            elif str(s["kind"]) == "bin":
                est_cost = int(len(sh_mat)) * 220_000
            elif pool_mode == "base_only":
                frac_file = float(sh_mat[-1, 0] + 1) / max(1.0, float(n_s))
                est_cost = int(frac_file * float(s["size_bytes"])) + int(len(sh_mat)) * 40_000
            else:
                frac_file = float(sh_mat[-1, 0] + 1) / max(1.0, float(n_s))
                n_cand_sh = int(np.sum(sh_mat[:, 2] >= 0))
                res_f = (float(inf["res1_est"]) / max(1.0, float(n_s))) if pool_mode == "res1" else 1.0
                est_cost = int(frac_file * float(s["size_bytes"])) + int(n_cand_sh * res_f * 180_000)
            tasks_all.append({
                **s,
                "vsk": vsk,
                "orig_sk": orig_sk,
                "tier": tier,
                "pool_mode": pool_mode,
                "name": f"{s['name']}" if n_shards == 1 else f"{s['name']}#{sh}",
                "ctok_path": ctok_out_path,
                "tok_json": tok_json,
                "tmp_dir": tmp_dir,
                "scan_npy": scan_npy,
                "n_scan": int(len(sh_mat)),
                "est_cost": max(1, est_cost),
            })

    if use_ddp:
        dist.barrier()

    rank_loads = [0] * world
    rank_tasks: list[list[dict]] = [[] for _ in range(world)]
    for t in sorted(tasks_all, key=lambda x: int(x["est_cost"]), reverse=True):
        best_r = min(range(world), key=lambda r: rank_loads[r])
        rank_tasks[best_r].append(t)
        rank_loads[best_r] += int(t["est_cost"])

    my_tasks = rank_tasks[rank]
    my_stats: list[dict] = []
    if my_tasks:
        if is_cpu_only or len(my_tasks) == 1:
            for t in my_tasks:
                my_stats.append(_encode_one_source_task(t))
        else:
            ctx = mp.get_context("spawn")
            n_workers = min(len(my_tasks), 6)
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                for res in ex.map(_encode_one_source_task, my_tasks):
                    my_stats.append(res)

    if use_ddp:
        gathered_stats: list[list[dict]] = [[] for _ in range(world)]
        dist.all_gather_object(gathered_stats, my_stats)
        all_stats = [x for sub_l in gathered_stats for x in sub_l]
        dist.barrier()
    else:
        all_stats = my_stats

    all_stats.sort(key=lambda x: int(x["vsk"]))
    target_tokens = int(sum(int(x["base_tokens"]) for x in all_stats))
    n_vsk = len(all_stats)
    tok_mmaps: list[np.ndarray] = []
    cat_mmaps: list[np.ndarray] = []

    # Collect kept candidate sessions per quality bucket: 3=primary, 2=tier2_res1, 1=tier1_res1, 0=tier0_res1, -1=tier0_rest
    bucket_rows: dict[int, list[np.ndarray]] = {3: [], 2: [], 1: [], 0: [], -1: []}
    for st_rec in all_stats:
        vsk = int(st_rec["vsk"])
        tier = int(st_rec["tier"])
        offs_v = np.load(os.path.join(tmp_dir, f"src_{vsk:03d}.offs.npy"))
        u16_p = os.path.join(tmp_dir, f"src_{vsk:03d}.u16")
        u8_p = os.path.join(tmp_dir, f"src_{vsk:03d}.u8")
        if len(offs_v) == 0:
            tok_mmaps.append(np.zeros(0, dtype=np.uint16))
            cat_mmaps.append(np.zeros(0, dtype=np.uint8))
            continue
        n_t = int(offs_v[-1, 1])
        tok_mmaps.append(np.memmap(u16_p, dtype=np.uint16, mode="r", shape=(n_t,)))
        cat_mmaps.append(np.memmap(u8_p, dtype=np.uint8, mode="r", shape=(n_t,)))

        v_col = np.full(len(offs_v), vsk, dtype=np.int64)
        s_col = offs_v[:, 0]
        l_col = offs_v[:, 1] - offs_v[:, 0]
        p_col = offs_v[:, 2]
        r_col = offs_v[:, 3]
        mat = np.stack([p_col, v_col, s_col, l_col], axis=1)
        if tier in (3, 2, 1):
            bucket_rows[tier].append(mat)
        else:
            m_r1 = r_col == 1
            if np.any(m_r1):
                bucket_rows[0].append(mat[m_r1])
            if np.any(~m_r1):
                bucket_rows[-1].append(mat[~m_r1])

    pools: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
    for bk in (3, 2, 1, 0, -1):
        if bucket_rows[bk]:
            cat_m = np.concatenate(bucket_rows[bk], axis=0)
            ord_p = np.argsort(cat_m[:, 0], kind="mergesort")
            cat_m = cat_m[ord_p]
            v_a = cat_m[:, 1].astype(np.int16)
            s_a = cat_m[:, 2].astype(np.int64)
            l_a = cat_m[:, 3].astype(np.int64)
            pools[bk] = (v_a, s_a, l_a, int(l_a.sum()))
        else:
            pools[bk] = (np.zeros(0, dtype=np.int16), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), 0)

    n_win_total = target_tokens // int(T)
    if n_win_total <= 0:
        raise RuntimeError(f"Target tokens {target_tokens} < seq_len {T}")
    total_steps_est = max(1, n_win_total // int(B))
    n_win_used = min(n_win_total, total_steps_est * int(B))

    prim_v, prim_s, prim_l, prim_pool_toks = pools[3]
    extra_unique_toks = sum(pools[bk][3] for bk in (2, 1, 0, -1))

    if not has_extra_sources or extra_unique_toks == 0:
        # CPU preflight / single-source fallback: exact `perm[:k_sess]` primary stream
        stream_src = prim_v
        stream_start = prim_s
        stream_len = prim_l
        stream = FracInklingStream(
            tok_mmaps=tok_mmaps,
            cat_mmaps=cat_mmaps,
            start=stream_start,
            length=stream_len,
            src=stream_src,
            T=T,
            total_universe_sessions=N_sess,
            win_order=None,
        )
        d2b_stats = {
            "mode": "primary_only_fallback",
            "prim_windows": int(stream.n),
            "extra_windows": 0,
            "prim_share": 1.0,
            "cooldown_prim_share": 1.0,
        }
    else:
        raw_extra = sum(float(B) * d2b_p_extra((s + 0.5) / float(total_steps_est)) for s in range(total_steps_est))
        want_extra_used = min(n_win_used, max(0, int(round(raw_extra))))
        want_prim_used = n_win_used - want_extra_used

        prim_cap_toks = 3 * prim_pool_toks
        extra_cap_toks = 3 * pools[2][3] + 3 * pools[1][3] + 2 * pools[0][3] + 2 * pools[-1][3]
        max_prim_win = min(n_win_used, prim_cap_toks // int(T))
        min_prim_win = max(0, (target_tokens - extra_cap_toks + int(T) - 1) // int(T))
        n_prim_win = min(n_win_used, max(min_prim_win, min(want_prim_used, max_prim_win)))

        tokens_P = n_prim_win * int(T)
        tokens_E = target_tokens - tokens_P
        n_extra_win = n_win_total - n_prim_win
        n_extra_used = n_win_used - n_prim_win

        all_v_parts: list[np.ndarray] = []
        all_s_parts: list[np.ndarray] = []
        all_l_parts: list[np.ndarray] = []

        pass0_toks = 0
        if tokens_P > 0:
            vp, sp, lp, got_p, pass0_toks = _append_pool_passes(
                prim_v, prim_s, prim_l, tokens_P, seed_base=int(seed) + 101, max_passes=None, trim_final=True
            )
            if got_p != tokens_P:
                raise RuntimeError(f"Primary pool failed to fill {tokens_P} tokens (got {got_p})")
            all_v_parts.extend(vp)
            all_s_parts.extend(sp)
            all_l_parts.extend(lp)
        n_pass0_win = min(n_prim_win, pass0_toks // int(T))

        # Fill Zone E (`tokens_E`) in clean->broad order while recording per-bucket token boundaries
        ze_acc = 0
        ze_tier_tok_ends: list[tuple[int, int]] = []
        extra_order_specs = [(2, 3, 202), (1, 3, 303), (0, 2, 404), (-1, 2, 505)]
        nonempty_specs = [(bk, mp_cap, s_off) for (bk, mp_cap, s_off) in extra_order_specs if pools[bk][3] > 0]
        for idx_sp, (bk, mp_cap, s_off) in enumerate(nonempty_specs):
            rem_e = tokens_E - ze_acc
            if rem_e <= 0:
                break
            bv, bs, bl, _ = pools[bk]
            is_last_pool = idx_sp == (len(nonempty_specs) - 1)
            max_p_here = None if is_last_pool else mp_cap
            # Trim only if this pool reaches `tokens_E`; keep whole `<eos>`-ended sessions on interior transitions
            est_cap_here = rem_e if max_p_here is None else (max_p_here * int(bl.sum()))
            will_finish = est_cap_here >= rem_e
            ve, se, le, got_e, _ = _append_pool_passes(
                bv, bs, bl, rem_e, seed_base=int(seed) + s_off, max_passes=max_p_here, trim_final=will_finish
            )
            if got_e > 0:
                all_v_parts.extend(ve)
                all_s_parts.extend(se)
                all_l_parts.extend(le)
                ze_acc += got_e
                ze_tier_tok_ends.append((bk, ze_acc))

        if ze_acc < tokens_E:
            # Emergency top-off if all extra pools exhausted
            rem_e = tokens_E - ze_acc
            fb_bk = nonempty_specs[0][0]
            bv, bs, bl, _ = pools[fb_bk]
            ve, se, le, got_e, _ = _append_pool_passes(
                bv, bs, bl, rem_e, seed_base=int(seed) + 909, max_passes=None, trim_final=True
            )
            all_v_parts.extend(ve)
            all_s_parts.extend(se)
            all_l_parts.extend(le)
            ze_acc += got_e
            ze_tier_tok_ends.append((fb_bk, ze_acc))

        stream_src = np.concatenate(all_v_parts)
        stream_start = np.concatenate(all_s_parts)
        stream_len = np.concatenate(all_l_parts)

        # Build deterministic `win_order` (`seed = 42 + seed`, matching `InklingLoader`)
        rng_w = np.random.default_rng(42 + int(seed))
        if n_prim_win > 0:
            early_p = n_pass0_win + rng_w.permutation(n_prim_win - n_pass0_win)
            cool_p = rng_w.permutation(n_pass0_win)
            prim_queue = np.concatenate([early_p, cool_p]).astype(np.int32)
        else:
            prim_queue = np.zeros(0, dtype=np.int32)

        if n_extra_win > 0:
            # Zone E stores `[tier2, tier1, tier0, rest]`; shuffle within each segment and place lower tiers first
            seg_queues: list[np.ndarray] = []
            prev_w = 0
            for _bk, tok_end in ze_tier_tok_ends:
                w_end = min(n_extra_win, tok_end // int(T))
                if w_end > prev_w:
                    seg_w = n_prim_win + prev_w + rng_w.permutation(w_end - prev_w)
                    seg_queues.append(seg_w.astype(np.int32))
                    prev_w = w_end
            if prev_w < n_extra_win:
                seg_queues.append((n_prim_win + prev_w + rng_w.permutation(n_extra_win - prev_w)).astype(np.int32))
            # Reverse segment order so lowest-tier segments sit at the front (for remainder + early steps) and tier 2 sits last
            ordered_extra_all = np.concatenate(list(reversed(seg_queues))) if seg_queues else np.zeros(0, dtype=np.int32)
            n_rem = n_extra_win - n_extra_used
            extra_rem = ordered_extra_all[:n_rem]
            extra_active = ordered_extra_all[n_rem:]
        else:
            extra_rem = np.zeros(0, dtype=np.int32)
            extra_active = np.zeros(0, dtype=np.int32)

        step_idx_per_slot = np.arange(n_win_used, dtype=np.int64) // int(B)
        t_per_slot = (step_idx_per_slot.astype(np.float64) + 0.5) / float(total_steps_est)
        cool_slots = np.flatnonzero(t_per_slot >= 0.76)
        i_cool = int(cool_slots[0]) if len(cool_slots) > 0 else n_win_used
        n_cool = n_win_used - i_cool

        is_prim_slot = np.zeros(n_win_used, dtype=bool)
        if n_prim_win >= n_cool:
            if n_cool > 0:
                is_prim_slot[i_cool:] = True
            n_prim_pre = n_prim_win - n_cool
            if i_cool > 0 and n_prim_pre > 0:
                w_pre = np.array([1.0 - d2b_p_extra(float(t)) for t in t_per_slot[:i_cool]], dtype=np.float64)
                is_prim_slot[:i_cool] = _solve_bounded_slot_mask(w_pre, n_prim_pre)
        else:
            w_all = np.where(
                t_per_slot < 0.58,
                0.10,
                np.where(
                    t_per_slot < 0.76,
                    0.10 + 0.90 * (t_per_slot - 0.58) / 0.18,
                    1.00 + 5.00 * (t_per_slot - 0.76) / 0.24,
                ),
            )
            is_prim_slot[:] = _solve_bounded_slot_mask(w_all, n_prim_win)

        win_order = np.empty(n_win_total, dtype=np.int32)
        win_order[:n_win_used][is_prim_slot] = prim_queue
        win_order[:n_win_used][~is_prim_slot] = extra_active
        if len(extra_rem) > 0:
            win_order[n_win_used:] = extra_rem

        stream = FracInklingStream(
            tok_mmaps=tok_mmaps,
            cat_mmaps=cat_mmaps,
            start=stream_start,
            length=stream_len,
            src=stream_src,
            T=T,
            total_universe_sessions=N_sess,
            win_order=win_order,
        )
        cool_prim_share = float(is_prim_slot[i_cool:].mean()) if n_cool > 0 else 1.0
        d2b_stats = {
            "mode": "d2b_annealed",
            "tiers": {s["name"]: int(inf["tier"]) for s, inf in zip(sources, tier_infos)},
            "prim_pool_tokens": int(prim_pool_toks),
            "tier2_pool_tokens": int(pools[2][3]),
            "tier1_pool_tokens": int(pools[1][3]),
            "prim_windows": int(n_prim_win),
            "prim_pass0_windows": int(n_pass0_win),
            "extra_windows_used": int(n_extra_used),
            "prim_share_used": round(float(n_prim_win) / max(1, n_win_used), 6),
            "cooldown_windows": int(n_cool),
            "cooldown_prim_share": round(cool_prim_share, 6),
            "virtual_shards": int(n_vsk),
        }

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
        "d2b": d2b_stats,
        "fit_tok_s": fit_s,
        "prep_total_s": round(time.perf_counter() - t0, 2),
        "slowest_source_s": max((float(x["elapsed_s"]) for x in all_stats), default=0.0),
        "tmp_dir": tmp_dir,
    }
    return ctok, ctok_out_path, stream, tmp_dir, prep_info
