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
import shlex
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from typing import Optional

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
EMPTY_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}<]*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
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

    def __init__(self, tok: M.CopyTikTok, mask_empty_args: bool = False):
        self.mask_empty_args = bool(mask_empty_args)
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
        pb_get = self.pb.__getitem__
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
                    b_raw = b"".join(map(pb_get, body_ids.tolist()))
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
                    if self.mask_empty_args and tc_spans:
                        emp_spans = [(m.start(), m.end()) for m in EMPTY_ARGS_B.finditer(b_raw, pos)]
                        if emp_spans:
                            es_arr = np.array([x[0] for x in emp_spans], dtype=np.int64)
                            ee_arr = np.array([x[1] for x in emp_spans], dtype=np.int64)
                            je = np.searchsorted(es_arr, last_b, side="right") - 1
                            is_emp = is_sc & (je >= 0) & (last_b < ee_arr[np.clip(je, 0, None)])
                            body_cat[is_emp] = 1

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




# --- Zero-Hardcoding Runtime Universal Schema Transduction (UST) ---
_BOS_LIT = "<|begin_of_text|>"
_EOS_LIT = "<|end_of_text|>"


def strip_bos_eos_text(text: str) -> str:
    """Strip literal BOS/EOS wrappers so extra JSONL matches SourceDecoder.decode_body()."""
    if text.startswith(_BOS_LIT):
        text = text[len(_BOS_LIT):]
    if text.endswith(_EOS_LIT):
        text = text[:-len(_EOS_LIT)]
    return text

_RE_VER_SUFFIX = re.compile(r"__\d+(?:\.\d+)*$")
_RE_EMPTY_ARGS = re.compile(r'"arguments"\s*:\s*\{\s*\}')


def canon_repo_key(s: str) -> str:
    """Canonicalize repo identifiers across `org/repo`, `org__repo__1.0`, and `org_repo`."""
    if not s:
        return ""
    c = _RE_VER_SUFFIX.sub("", str(s).strip().lower())
    return c.replace("/", "_").replace("__", "_")

_RE_TC_FULL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_RE_RESP_LBL = re.compile(r"<tool_response>([A-Z_]{4,20}:\r?\n)")
_RE_UPPER_SENTINEL = re.compile(r"\b[A-Z][A-Z0-9_]{15,}\b")
_RE_ABS_PATH = re.compile(r"(?:^|[\s\"'=])(/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)")
_SYS_IGNORE_DIRS = frozenset(("tmp", "etc", "usr", "var", "proc", "dev", "opt", "bin", "lib", "root", "home"))
_PATH_BOUND_TAIL = r'(?=[/"\'`\s<>:;,\)\]\}]|\.(?=\s|$)|$)'
_RE_IDENT_DISC = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")
_RE_PATH_LIKE = re.compile(r"^/[A-Za-z0-9_./~-]+$")
_RE_NUM_LINE = re.compile(r"^(\s*)(\d+)(\t|: )(.*)$")
_RE_XML_CLOSE = re.compile(r"</([a-zA-Z_][a-zA-Z0-9_-]*)>\s*$")
_RE_PAREN_FOOTER = re.compile(r"^\([^)\n]{8,180}\)$")
_RE_THINK = re.compile(r"<think>[\s\S]*?</think>")
_RE_TR_FULL = re.compile(r"<tool_response>([\s\S]*?)</tool_response>")
_RE_TC_SPAN = re.compile(r"<tool_call>(\s*)(\{[\s\S]*?\})(\s*)</tool_call>")
_RE_SHELL_SYNTAX = re.compile(
    r"(&&|\|\||[|;<>`]|2>&1|\s--?[a-zA-Z0-9]|\./|/[a-zA-Z0-9_.-]+|\$\(|\$[A-Z_]|==|\n)"
)


def _is_path_val(v) -> bool:
    if not isinstance(v, str) or len(v) < 2 or len(v) > 512 or "\n" in v or " " in v:
        return False
    return bool(_RE_PATH_LIKE.match(v))


def _is_glob_val(v) -> bool:
    if not isinstance(v, str) or not (1 <= len(v) <= 200) or "\n" in v or " " in v or "\t" in v:
        return False
    return ("*" in v) or ("?" in v)


def _is_range_pair(v) -> bool:
    return (
        isinstance(v, list)
        and len(v) == 2
        and isinstance(v[0], int) and not isinstance(v[0], bool)
        and isinstance(v[1], int) and not isinstance(v[1], bool)
        and v[0] >= 1
        and (v[1] >= v[0] or v[1] == -1)
    )


def _is_shell_cmd(v) -> bool:
    if not isinstance(v, str) or not v.strip() or _is_path_val(v):
        return False
    return bool(_RE_SHELL_SYNTAX.search(v))


def _parse_numbered_resp(resp: str) -> Optional[dict]:
    """Detect numbered file-view responses (e.g. `cat -n` tab gutter or `1: ` colon gutter)."""
    if not resp or "\n" not in resp:
        return None
    lines = resp.splitlines()
    first_idx = -1
    first_ln = -1
    sep = None
    widths = []
    n_num = 0
    for i, ln in enumerate(lines[:60]):
        m = _RE_NUM_LINE.match(ln)
        if m:
            if first_idx < 0:
                first_idx = i
                first_ln = int(m.group(2))
                sep = m.group(3)
            if m.group(3) == sep:
                n_num += 1
                widths.append(len(m.group(1)) + len(m.group(2)))
        elif first_idx >= 0 and n_num >= 2:
            break
        elif i >= 12 and first_idx < 0:
            return None
    if n_num < 2:
        return None
    pre_lines = lines[:first_idx]
    pad_w = int(statistics.median(widths)) if (widths and any(w > len(str(first_ln)) for w in widths)) else 0
    return {
        "first_idx": first_idx,
        "first_ln": first_ln,
        "n_num": n_num,
        "sep": sep,
        "pad_w": pad_w,
        "pre_lines": pre_lines,
    }


def _diff_lines_hit_prior(a_str: str, b_str: str, prior_blob: str) -> tuple:
    """Compare ONLY lines unique to `a_str` vs `b_str` against prior `<tool_response>` context."""
    a_lines = [ln.strip() for ln in a_str.splitlines() if len(ln.strip()) >= 8]
    b_lines = [ln.strip() for ln in b_str.splitlines() if len(ln.strip()) >= 8]
    a_set, b_set = set(a_lines), set(b_lines)
    a_only = [ln for ln in a_lines if ln not in b_set]
    b_only = [ln for ln in b_lines if ln not in a_set]
    ae = 1 if a_only else 0
    ah = 1 if (a_only and any(ln in prior_blob for ln in a_only[:4])) else 0
    be = 1 if b_only else 0
    bh = 1 if (b_only and any(ln in prior_blob for ln in b_only[:4])) else 0
    return ae, ah, be, bh


def _profile_role_ops(docs_txt_rk: list, turn_end: Optional[str]) -> dict:
    """Zero-hardcoding functional-role discovery (`shell_exec`, `file_view`, `file_edit`, `file_create`).

    Infers dispatched subcommands, semantic argument roles, exact modal JSON key order, `<tool_call>`
    wrapper whitespace, numbered `file_view` response headers/gutters/XML wrappers, and recurring
    edit boilerplate suffixes purely from turn-paired `(tool_call, tool_response, prior_responses)` data.
    """
    calls_by_tool: dict = collections.defaultdict(list)
    tc_wrap_ctr: collections.Counter = collections.Counter()
    json_sep_ctr: collections.Counter = collections.Counter()
    total_calls = 0

    for txt, _rk in docs_txt_rk:
        turns = txt.split(turn_end) if turn_end else [txt]
        prior_resps = []
        start_ti = 1 if len(turns) > 1 else 0
        for ti in range(start_ti, len(turns)):
            t_cur = turns[ti]
            t_clean = _RE_THINK.sub("", t_cur) if "<think>" in t_cur else t_cur
            tcs = []
            if "<tool_call>" in t_clean:
                pos_c = 0
                n_tc = len(t_clean)
                while pos_c < n_tc:
                    i_c = t_clean.find("<tool_call>", pos_c)
                    if i_c < 0:
                        break
                    j_c = t_clean.find("</tool_call>", i_c + 11)
                    if j_c < 0:
                        break
                    inner_c = t_clean[i_c + 11:j_c]
                    b0 = inner_c.find("{")
                    b1 = inner_c.rfind("}")
                    if b0 >= 0 and b1 > b0:
                        raw_js = inner_c[b0:b1 + 1]
                        try:
                            o = json.loads(raw_js)
                        except Exception:
                            o = None
                        if isinstance(o, dict) and isinstance(o.get("name"), str) and isinstance(o.get("arguments"), dict):
                            tc_wrap_ctr[(inner_c[:b0], inner_c[b1 + 1:])] += 1
                            json_sep_ctr[(", ", ": ") if '": ' in raw_js else (",", ":")] += 1
                            tcs.append((o["name"], o["arguments"]))
                    pos_c = j_c + 12
            if tcs:
                # Collect paired responses across either 1 multi-response turn OR K consecutive single-response tool turns
                trs = []
                look = ti + 1
                while look < len(turns) and len(trs) < len(tcs) and "<tool_response>" in turns[look]:
                    t_r = turns[look]
                    pos_r = 0
                    while len(trs) < len(tcs):
                        i_r = t_r.find("<tool_response>", pos_r)
                        if i_r < 0:
                            break
                        j_r = t_r.find("</tool_response>", i_r + 15)
                        if j_r < 0:
                            break
                        trs.append(t_r[i_r + 15:j_r])
                        pos_r = j_r + 16
                    look += 1
                paired = trs if len(trs) == len(tcs) else [None] * len(tcs)
                prior_blob = "\n".join(prior_resps[-20:])
                for (nm, args), resp in zip(tcs, paired):
                    total_calls += 1
                    calls_by_tool[nm].append((args, resp, prior_blob))
                for r in trs:
                    if r:
                        prior_resps.append(r[:16384])
            elif "<tool_response>" in t_cur:
                pos_r = 0
                while True:
                    i_r = t_cur.find("<tool_response>", pos_r)
                    if i_r < 0:
                        break
                    j_r = t_cur.find("</tool_response>", i_r + 15)
                    if j_r < 0:
                        break
                    r_txt = t_cur[i_r + 15:j_r]
                    if r_txt:
                        prior_resps.append(r_txt[:16384])
                    pos_r = j_r + 16

    # Expand dispatched multi-op tools (e.g. a single tool whose enum discriminator selects distinct arg schemas)
    atomic_calls: dict = {}
    for nm, clist in calls_by_tool.items():
        if len(clist) < 3:
            continue
        key_vals: dict = collections.defaultdict(list)
        for args, _, _ in clist:
            for k, v in args.items():
                key_vals[k].append(v)
        disc_key = None
        for k, vs in key_vals.items():
            if len(vs) < 0.85 * len(clist):
                continue
            str_ok = [v for v in vs if isinstance(v, str) and _RE_IDENT_DISC.match(v)]
            if len(str_ok) < 0.95 * len(vs):
                continue
            uniq = set(str_ok)
            if 2 <= len(uniq) <= 12:
                sigs_by_val: dict = {}
                for args, _, _ in clist:
                    dv = args.get(k)
                    if isinstance(dv, str):
                        rem = tuple(sorted(ak for ak in args.keys() if ak != k))
                        sigs_by_val.setdefault(dv, collections.Counter())[rem] += 1
                dom_sigs = {ctr.most_common(1)[0][0] for ctr in sigs_by_val.values() if ctr}
                if len(dom_sigs) >= 2:
                    disc_key = k
                    break
        if disc_key is not None:
            by_dv: dict = collections.defaultdict(list)
            for args, resp, pb in clist:
                dv = args.get(disc_key)
                if isinstance(dv, str):
                    by_dv[dv].append((args, resp, pb))
            for dv, dlist in by_dv.items():
                if len(dlist) >= 2:
                    atomic_calls[(nm, disc_key, dv)] = dlist
        else:
            atomic_calls[(nm, None, None)] = clist

    role_ops: dict = {}
    for op_id, clist in atomic_calls.items():
        nm, disc_key, disc_val = op_id
        n = len(clist)
        kstats: dict = collections.defaultdict(lambda: {
            "n": 0, "path": 0, "glob": 0, "range_pair": 0, "int": 0, "int_vals": [],
            "bool": 0, "str": 0, "lens": [], "multi": 0, "shell": 0,
            "ln0_elig": 0, "ln0_hit": 0,
        })
        key_order_ctr: collections.Counter = collections.Counter()
        num_resps = []
        resp_hdr_cands: collections.Counter = collections.Counter()
        resp_xml_cands: collections.Counter = collections.Counter()
        resp_suffix_cands: collections.Counter = collections.Counter()
        paren_footer_n = 0
        resp_total = 0

        for args, resp, _prior_blob in clist:
            key_order_ctr[tuple(args.keys())] += 1
            parsed_r = _parse_numbered_resp(resp) if resp else None
            if resp is not None:
                resp_total += 1
                if parsed_r:
                    num_resps.append(parsed_r)
                    body_check = resp
                    m_xc = _RE_XML_CLOSE.search(resp)
                    if m_xc and parsed_r["pre_lines"]:
                        tag = m_xc.group(1)
                        if any(f"<{tag}>" in pl for pl in parsed_r["pre_lines"]):
                            resp_xml_cands[tag] += 1
                            i0_x = resp.find(f"<{tag}>")
                            i1_x = resp.rfind(f"</{tag}>")
                            if i0_x >= 0 and i1_x > i0_x:
                                body_check = resp[i0_x + len(tag) + 2:i1_x]
                    bc_s = body_check.rstrip()
                    if bc_s:
                        last_ln = bc_s.rsplit("\n", 1)[-1].strip()
                        if _RE_PAREN_FOOTER.match(last_ln) and not _RE_NUM_LINE.match(last_ln):
                            paren_footer_n += 1
                rs = resp.rstrip()
                if rs.endswith(")"):
                    lp = rs.rfind(" (")
                    if lp > 0 and 15 <= len(rs) - lp <= 120:
                        resp_suffix_cands[rs[lp:]] += 1

            call_paths = [v for k, v in args.items() if k != disc_key and _is_path_val(v)]
            if parsed_r and call_paths and parsed_r["pre_lines"]:
                p0 = call_paths[0]
                pre_txt = "\n".join(parsed_r["pre_lines"]) + "\n"
                idx_p = pre_txt.find(p0)
                if idx_p >= 0 and "<" not in pre_txt[:idx_p]:
                    resp_hdr_cands[(pre_txt[:idx_p], pre_txt[idx_p + len(p0):])] += 1

            for k, v in args.items():
                if k == disc_key:
                    continue
                st = kstats[k]
                st["n"] += 1
                if isinstance(v, bool):
                    st["bool"] += 1
                elif isinstance(v, int):
                    st["int"] += 1
                    st["int_vals"].append(v)
                    if parsed_r:
                        st["ln0_elig"] += 1
                        if v == parsed_r["first_ln"]:
                            st["ln0_hit"] += 1
                elif _is_range_pair(v):
                    st["range_pair"] += 1
                elif isinstance(v, str):
                    st["str"] += 1
                    st["lens"].append(len(v))
                    if "\n" in v:
                        st["multi"] += 1
                    if _is_glob_val(v):
                        st["glob"] += 1
                    if _is_path_val(v):
                        st["path"] += 1
                    elif _is_shell_cmd(v):
                        st["shell"] += 1

        keys_info = {}
        for k, st in kstats.items():
            kn = max(1, st["n"])
            keys_info[k] = {
                "pres": st["n"] / n,
                "path_r": st["path"] / kn,
                "glob_r": st["glob"] / kn,
                "range_r": st["range_pair"] / kn,
                "int_r": st["int"] / kn,
                "int_med": float(statistics.median(st["int_vals"])) if st["int_vals"] else 0.0,
                "bool_r": st["bool"] / kn,
                "str_r": st["str"] / kn,
                "med_len": float(statistics.median(st["lens"])) if st["lens"] else 0.0,
                "multi_r": st["multi"] / kn,
                "shell_r": st["shell"] / kn,
                "ln0_r": st["ln0_hit"] / max(1, st["ln0_elig"]),
            }

        path_ks = [k for k, ki in keys_info.items() if ki["pres"] >= 0.70 and ki["path_r"] >= 0.70]
        range_ks = [k for k, ki in keys_info.items() if ki["range_r"] >= 0.70]
        int_ks = [k for k, ki in keys_info.items() if ki["int_r"] >= 0.70]
        code_ks = [k for k, ki in keys_info.items() if ki["pres"] >= 0.70 and ki["str_r"] >= 0.80 and ki["path_r"] < 0.30]
        shell_ks = sorted(
            [k for k, ki in keys_info.items() if ki["pres"] >= 0.70 and ki["shell_r"] >= 0.55 and ki["path_r"] < 0.30],
            key=lambda k: -keys_info[k]["shell_r"],
        )

        num_resp_rate = len(num_resps) / max(1, resp_total)
        role = None
        role_meta = {}

        if len(path_ks) == 1 and len(code_ks) == 2:
            k1, k2 = code_ks[0], code_ks[1]
            e1 = h1 = e2 = h2 = 0
            for args, _, pb in clist:
                v1, v2 = args.get(k1), args.get(k2)
                if isinstance(v1, str) and isinstance(v2, str) and pb:
                    ae, ah, be, bh = _diff_lines_hit_prior(v1, v2, pb)
                    e1 += ae; h1 += ah; e2 += be; h2 += bh
            r1 = h1 / max(1, e1)
            r2 = h2 / max(1, e2)
            if abs(r1 - r2) >= 0.15 and max(r1, r2) >= 0.30:
                role = "file_edit"
                old_k, new_k = (k1, k2) if r1 > r2 else (k2, k1)
                role_meta = {"path_k": path_ks[0], "old_k": old_k, "new_k": new_k}
        elif len(path_ks) == 1 and len(code_ks) == 0:
            if range_ks or int_ks or num_resp_rate >= 0.30:
                role = "file_view"
                off_k, lim_k = None, None
                if len(int_ks) >= 2:
                    ranked = sorted(int_ks, key=lambda k: (-keys_info[k]["ln0_r"], -keys_info[k]["int_med"]))
                    off_k, lim_k = ranked[0], ranked[1]
                elif len(int_ks) == 1:
                    if keys_info[int_ks[0]]["ln0_r"] >= 0.40:
                        off_k = int_ks[0]
                    else:
                        lim_k = int_ks[0]
                role_meta = {
                    "path_k": path_ks[0],
                    "range_k": range_ks[0] if range_ks else None,
                    "offset_k": off_k,
                    "limit_k": lim_k,
                }
        elif len(path_ks) == 1 and len(code_ks) == 1:
            ck = code_ks[0]
            if keys_info[ck]["multi_r"] >= 0.30 or keys_info[ck]["med_len"] >= 40:
                role = "file_create"
                role_meta = {"path_k": path_ks[0], "text_k": ck}
        elif disc_key is None and len(shell_ks) >= 1 and len(path_ks) == 0:
            if len(shell_ks) == 1 or (keys_info[shell_ks[0]]["shell_r"] - keys_info[shell_ks[1]]["shell_r"] >= 0.25):
                ck = shell_ks[0]
                wd_ks = [k for k, ki in keys_info.items() if k != ck and ki["path_r"] >= 0.70]
                role = "shell_exec"
                role_meta = {
                    "cmd_k": ck,
                    "timeout_k": int_ks[0] if int_ks else None,
                    "timeout_med": keys_info[int_ks[0]]["int_med"] if int_ks else 0.0,
                    "workdir_k": wd_ks[0] if wd_ks else None,
                }

        # Auxiliary shell-lowerable roles (file_glob, file_search) inferred strictly from value shapes
        if not role and disc_key is None:
            glob_ks = [
                k for k, ki in keys_info.items()
                if ki["pres"] >= 0.70 and ki["str_r"] >= 0.85 and ki["glob_r"] >= 0.60 and ki["multi_r"] < 0.05
            ]
            if len(glob_ks) == 1:
                gk = glob_ks[0]
                opt_pks = [k for k, ki in keys_info.items() if k != gk and ki["path_r"] >= 0.70]
                other_req = [k for k, ki in keys_info.items() if k != gk and k not in opt_pks and ki["pres"] >= 0.70]
                if not other_req:
                    role = "file_glob"
                    role_meta = {"pat_k": gk, "path_k": opt_pks[0] if opt_pks else None}
            if not role:
                pat_ks = [
                    k for k, ki in keys_info.items()
                    if ki["pres"] >= 0.80 and ki["str_r"] >= 0.85 and ki["path_r"] < 0.30
                    and ki["multi_r"] < 0.10 and 1.0 <= ki["med_len"] <= 120.0
                ]
                opt_pks = [
                    k for k, ki in keys_info.items()
                    if k not in pat_ks and ki["path_r"] >= 0.70 and ki["pres"] >= 0.20
                ]
                if len(pat_ks) == 1 and len(opt_pks) >= 1:
                    pk = pat_ks[0]
                    opt_inc = [
                        k for k, ki in keys_info.items()
                        if k != pk and k not in opt_pks and ki["glob_r"] >= 0.50
                    ]
                    other_req = [
                        k for k, ki in keys_info.items()
                        if k != pk and k not in opt_pks and k not in opt_inc and ki["pres"] >= 0.70
                    ]
                    if not other_req:
                        role = "file_search"
                        role_meta = {
                            "pat_k": pk,
                            "path_k": opt_pks[0],
                            "inc_k": opt_inc[0] if opt_inc else None,
                        }

        if not role:
            continue

        # Learn modal key order covering all role keys (plus discriminator if present)
        # Prefer the most frequent key tuple that contains the richest set of keys
        all_role_keys = [k for k in (disc_key, *role_meta.values()) if isinstance(k, str) and k in kstats or k == disc_key]
        best_order = list(key_order_ctr.most_common(1)[0][0]) if key_order_ctr else list(all_role_keys)
        for tup, _cnt in key_order_ctr.most_common(8):
            if all(rk_i in tup for rk_i in all_role_keys):
                best_order = list(tup)
                break
        for rk_i in all_role_keys:
            if rk_i not in best_order:
                best_order.append(rk_i)

        hdr_tpl = None
        if resp_hdr_cands:
            ht, hc = resp_hdr_cands.most_common(1)[0]
            if hc >= 0.50 * max(1, len(num_resps)):
                hdr_tpl = [ht[0], ht[1]]
        gutter_sep = collections.Counter(r["sep"] for r in num_resps).most_common(1)[0][0] if num_resps else None
        gutter_w = int(statistics.median(r["pad_w"] for r in num_resps)) if num_resps else 0
        xml_tag = None
        if resp_xml_cands:
            xt, xc = resp_xml_cands.most_common(1)[0]
            if xc >= 0.50 * max(1, len(num_resps)):
                xml_tag = xt
        strip_suf = None
        if resp_suffix_cands:
            sf, sc = resp_suffix_cands.most_common(1)[0]
            if sc >= 0.40 * max(1, resp_total):
                strip_suf = sf
        strip_paren_footer = bool(num_resps and paren_footer_n >= 0.30 * len(num_resps))

        prof = {
            "op_id": [nm, disc_key, disc_val],
            "n_calls": int(n),
            "role": role,
            "role_meta": role_meta,
            "key_order": best_order,
            "hdr_tpl": hdr_tpl,
            "gutter_sep": gutter_sep,
            "gutter_w": int(gutter_w),
            "xml_tag": xml_tag,
            "strip_suf": strip_suf,
            "strip_paren_footer": strip_paren_footer,
        }
        if role not in role_ops or n > role_ops[role]["n_calls"]:
            role_ops[role] = prof

    tc_wrap = list(tc_wrap_ctr.most_common(1)[0][0]) if tc_wrap_ctr else ["\n", "\n"]
    json_seps = list(json_sep_ctr.most_common(1)[0][0]) if json_sep_ctr else [", ", ": "]
    return {
        "total_calls": int(total_calls),
        "role_ops": role_ops,
        "tc_wrap": tc_wrap,
        "json_seps": json_seps,
    }


def _reformat_file_view_resp(resp: str, path_val: str, rule: dict) -> str:
    """Reformat a numbered file-view `<tool_response>` into target header + gutter format."""
    if not resp:
        return resp
    xml_tag = rule.get("src_xml_tag")
    body = resp
    is_numbered_body = True
    if xml_tag:
        o_tag = f"<{xml_tag}>"
        c_tag = f"</{xml_tag}>"
        i0 = resp.find(o_tag)
        if i0 < 0:
            # Generic fallback for alternate XML envelope (e.g. directory listing) when primary XML tag is absent
            m_alt = _RE_XML_CLOSE.search(resp)
            if m_alt:
                alt_tag = m_alt.group(1)
                a0 = resp.find(f"<{alt_tag}>")
                a1 = resp.rfind(f"</{alt_tag}>")
                if a0 >= 0 and a1 > a0:
                    body = resp[a0 + len(alt_tag) + 2:a1]
                    is_numbered_body = False
                else:
                    return resp
            else:
                return resp
        else:
            i1 = resp.rfind(c_tag)
            if i1 <= i0:
                return resp
            body = resp[i0 + len(o_tag):i1]
    elif rule.get("tgt_hdr_tpl") is not None or rule.get("src_gutter_rx") is not None:
        pr = _parse_numbered_resp(resp)
        if pr is None:
            return resp
        lines = resp.splitlines()
        body = "\n".join(lines[pr["first_idx"]:])

    g_rx = rule.get("_src_gutter_rx")
    tgt_sep = rule.get("tgt_gutter_sep")
    tgt_w = int(rule.get("tgt_gutter_w", 0))
    if g_rx is not None and tgt_sep is not None:
        if tgt_w > 0:
            def _sub_ln(m, _w=tgt_w, _s=tgt_sep):
                return f"{int(m.group(2)):>{_w}d}{_s}{m.group(3)}"
        else:
            def _sub_ln(m, _s=tgt_sep):
                return f"{m.group(2)}{_s}{m.group(3)}"
        body = g_rx.sub(_sub_ln, body)

    # Strip trailing structural parenthetical footer inside numbered views (e.g. EOF notice)
    if rule.get("src_strip_paren_footer"):
        bs = body.rstrip()
        if bs:
            nl_i = bs.rfind("\n")
            last_ln = (bs[nl_i + 1:] if nl_i >= 0 else bs).strip()
            if _RE_PAREN_FOOTER.match(last_ln) and not _RE_NUM_LINE.match(last_ln):
                body = (bs[:nl_i].rstrip("\n") + "\n") if nl_i >= 0 else ""

    # Trim single leading/trailing newline inside XML content wrapper so header joins cleanly
    if body.startswith("\n"):
        body = body[1:]
    hdr = rule.get("tgt_hdr_tpl")
    if is_numbered_body and hdr and path_val:
        return f"{hdr[0]}{path_val}{hdr[1]}{body}"
    return body


def _transduce_role_turns(body: str, turn_end: str, rt_role: dict) -> str:
    """Turn-paired C-speed zero-hardcoding `<tool_call>` + `<tool_response>` functional transduction."""
    if "<tool_call>" not in body:
        return body
    turns = body.split(turn_end) if turn_end else [body]
    by_name = rt_role["_by_name"]
    by_disc = rt_role["_by_disc"]
    pre_ws, post_ws = rt_role["tc_wrap"][0], rt_role["tc_wrap"][1]
    j_seps = (rt_role["json_seps"][0], rt_role["json_seps"][1])
    any_strip_sufs = rt_role["_strip_sufs"]
    n_turns = len(turns)
    pending_queue: collections.deque = collections.deque()

    for ti in range(n_turns):
        t_cur = turns[ti]
        # 1. Rewrite paired `<tool_response>` blocks across either 1 multi-response turn OR K consecutive tool turns
        if "<tool_response>" in t_cur:
            out_r = []
            pos_r = 0
            changed_r = False
            n_tr_len = len(t_cur)
            while pos_r < n_tr_len:
                i_r = t_cur.find("<tool_response>", pos_r)
                if i_r < 0:
                    break
                s_r = i_r + 15
                j_r = t_cur.find("</tool_response>", s_r)
                if j_r < 0:
                    break
                inner = t_cur[s_r:j_r]
                new_inner = inner
                if pending_queue:
                    rule_r, path_r = pending_queue.popleft()
                    if rule_r is not None:
                        if rule_r["role"] == "file_view" and rule_r.get("_do_view_resp"):
                            new_inner = _reformat_file_view_resp(new_inner, path_r, rule_r)
                        ssuf = rule_r.get("src_strip_suf")
                        if ssuf and new_inner.rstrip().endswith(ssuf):
                            rs = new_inner.rstrip()
                            new_inner = rs[:-len(ssuf)] + new_inner[len(rs):]
                elif any_strip_sufs:
                    rs = new_inner.rstrip()
                    for ssuf in any_strip_sufs:
                        if rs.endswith(ssuf):
                            new_inner = rs[:-len(ssuf)] + new_inner[len(rs):]
                            break
                if new_inner is not inner:
                    out_r.append(t_cur[pos_r:s_r])
                    out_r.append(new_inner)
                    pos_r = j_r
                    changed_r = True
                else:
                    pos_r = j_r + 16
            if changed_r:
                out_r.append(t_cur[pos_r:])
                t_cur = "".join(out_r)
                turns[ti] = t_cur
            continue

        # Any non-tool-response turn resets the pending FIFO response queue
        if pending_queue:
            pending_queue.clear()

        # 2. Rewrite `<tool_call>` JSON spans in assistant turns (skipping inside `<think>...</think>`)
        if "<tool_call>" not in t_cur:
            continue
        think_end = t_cur.rfind("</think>")
        search_from = think_end + 8 if think_end >= 0 else 0
        if t_cur.find("<tool_call>", search_from) < 0:
            continue

        out_c = []
        pos_c = 0
        scan_c = search_from
        n_c = len(t_cur)
        call_pairs = []
        changed_c = False
        while scan_c < n_c:
            i_c = t_cur.find("<tool_call>", scan_c)
            if i_c < 0:
                break
            j_c = t_cur.find("</tool_call>", i_c + 11)
            if j_c < 0:
                break
            scan_c = j_c + 12
            inner_c = t_cur[i_c + 11:j_c]
            b0 = inner_c.find("{")
            b1 = inner_c.rfind("}")
            if b0 < 0 or b1 <= b0:
                call_pairs.append((None, ""))
                continue
            try:
                obj = json.loads(inner_c[b0:b1 + 1])
            except Exception:
                call_pairs.append((None, ""))
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict):
                call_pairs.append((None, ""))
                continue
            nm = obj["name"]
            args = obj["arguments"]
            rule = None
            if nm in by_disc:
                dk, dv_map = by_disc[nm]
                dv = args.get(dk)
                if isinstance(dv, str):
                    rule = dv_map.get(dv)
            if rule is None:
                rule = by_name.get(nm)
            if rule is None:
                call_pairs.append((None, ""))
                continue

            role = rule["role"]
            sm = rule["src_meta"]
            tm = rule["tgt_meta"]
            new_args = {}
            path_val = ""
            if rule.get("tgt_disc_key") and rule.get("tgt_disc_val") is not None:
                new_args[rule["tgt_disc_key"]] = rule["tgt_disc_val"]

            ok_map = True
            if role == "shell_exec":
                cmd_v = args.get(sm["cmd_k"])
                if not isinstance(cmd_v, str):
                    ok_map = False
                else:
                    if sm.get("workdir_k") and isinstance(args.get(sm["workdir_k"]), str):
                        wd_v = args[sm["workdir_k"]].strip()
                        if wd_v:
                            if tm.get("workdir_k"):
                                new_args[tm["workdir_k"]] = wd_v
                            else:
                                cmd_v = f"cd {shlex.quote(wd_v)} && {cmd_v}"
                    new_args[tm["cmd_k"]] = cmd_v
                    if tm.get("timeout_k") and sm.get("timeout_k") and sm["timeout_k"] in args:
                        tv = args[sm["timeout_k"]]
                        if isinstance(tv, (int, float)) and not isinstance(tv, bool):
                            scale = float(rule.get("timeout_scale", 1.0))
                            new_args[tm["timeout_k"]] = max(1, int(round(tv * scale)))
            elif role == "file_search":
                pat_v = args.get(sm["pat_k"])
                if not isinstance(pat_v, str) or not pat_v:
                    ok_map = False
                else:
                    pv = args.get(sm["path_k"]) if sm.get("path_k") else None
                    inc_v = args.get(sm["inc_k"]) if sm.get("inc_k") else None
                    parts = ["grep", "-rn"]
                    if isinstance(inc_v, str) and inc_v.strip():
                        parts.append(f"--include={shlex.quote(inc_v.strip())}")
                    parts.append("--")
                    parts.append(shlex.quote(pat_v))
                    parts.append(shlex.quote(pv.strip() if (isinstance(pv, str) and pv.strip()) else "."))
                    new_args[tm["cmd_k"]] = " ".join(parts)
            elif role == "file_glob":
                pat_v = args.get(sm["pat_k"])
                if not isinstance(pat_v, str) or not pat_v:
                    ok_map = False
                else:
                    pv = args.get(sm["path_k"]) if sm.get("path_k") else None
                    root_arg = shlex.quote(pv.strip() if (isinstance(pv, str) and pv.strip()) else ".")
                    flag = "-path" if "/" in pat_v else "-name"
                    p_arg = pat_v if (flag == "-name" or pat_v.startswith("*")) else f"*{pat_v}"
                    new_args[tm["cmd_k"]] = f"find {root_arg} {flag} {shlex.quote(p_arg)}"
            elif role == "file_view":
                pv = args.get(sm["path_k"])
                if not isinstance(pv, str):
                    ok_map = False
                else:
                    path_val = pv
                    new_args[tm["path_k"]] = pv
                    if tm.get("range_k"):
                        if sm.get("range_k") and _is_range_pair(args.get(sm["range_k"])):
                            new_args[tm["range_k"]] = args[sm["range_k"]]
                        else:
                            off_v = args.get(sm["offset_k"]) if sm.get("offset_k") else None
                            lim_v = args.get(sm["limit_k"]) if sm.get("limit_k") else None
                            has_off = isinstance(off_v, int) and not isinstance(off_v, bool) and off_v >= 1
                            has_lim = isinstance(lim_v, int) and not isinstance(lim_v, bool) and lim_v >= 1
                            if has_off and has_lim:
                                new_args[tm["range_k"]] = [off_v, off_v + lim_v - 1]
                            elif has_off and off_v > 1:
                                new_args[tm["range_k"]] = [off_v, -1]
                            elif has_lim:
                                new_args[tm["range_k"]] = [1, lim_v]
                    elif sm.get("range_k") and _is_range_pair(args.get(sm["range_k"])):
                        r0, r1 = args[sm["range_k"]]
                        if tm.get("offset_k"):
                            new_args[tm["offset_k"]] = r0
                        if tm.get("limit_k") and r1 >= r0:
                            new_args[tm["limit_k"]] = r1 - r0 + 1
            elif role == "file_edit":
                pv = args.get(sm["path_k"])
                ov = args.get(sm["old_k"])
                nv = args.get(sm["new_k"])
                if not (isinstance(pv, str) and isinstance(ov, str) and isinstance(nv, str)):
                    ok_map = False
                else:
                    path_val = pv
                    new_args[tm["path_k"]] = pv
                    new_args[tm["old_k"]] = ov
                    new_args[tm["new_k"]] = nv
            elif role == "file_create":
                pv = args.get(sm["path_k"])
                tv = args.get(sm["text_k"])
                if not (isinstance(pv, str) and isinstance(tv, str)):
                    ok_map = False
                else:
                    path_val = pv
                    new_args[tm["path_k"]] = pv
                    new_args[tm["text_k"]] = tv
            else:
                ok_map = False

            if not ok_map:
                call_pairs.append((None, ""))
                continue

            # Reorder arguments to match target's learned modal JSON key order
            ord_args = {}
            for k_ord in rule["tgt_key_order"]:
                if k_ord in new_args:
                    ord_args[k_ord] = new_args[k_ord]
            for k_rem, v_rem in new_args.items():
                if k_rem not in ord_args:
                    ord_args[k_rem] = v_rem

            new_js = json.dumps(
                {"name": rule["tgt_name"], "arguments": ord_args},
                ensure_ascii=False,
                separators=j_seps,
            )
            out_c.append(t_cur[pos_c:i_c])
            out_c.append(f"<tool_call>{pre_ws}{new_js}{post_ws}</tool_call>")
            pos_c = j_c + 12
            changed_c = True
            call_pairs.append((rule, path_val))

        if changed_c:
            out_c.append(t_cur[pos_c:])
            turns[ti] = "".join(out_c)
        if call_pairs:
            pending_queue = collections.deque(call_pairs)

    return turn_end.join(turns) if turn_end else turns[0]


def _unwrap_json_tool_responses(body: str, key: str, pair_keys: Optional[tuple] = None) -> str:
    """Zero-hardcoding C-speed unwrapper for JSON-dict `<tool_response>{...}</tool_response>` payloads.

    Supports both primary single-key unwrapping (`obj[key]`) and runtime-discovered truncated
    head/tail pair unwrapping (`obj[kh] + "\\n...\\n" + obj[kt]`) with zero hardcoded key names.
    """
    if (not key and not pair_keys) or "<tool_response>" not in body:
        return body
    out = []
    pos = 0
    n = len(body)
    open_tag = "<tool_response>"
    close_tag = "</tool_response>"
    kh, kt = (pair_keys[0], pair_keys[1]) if (pair_keys and len(pair_keys) == 2) else (None, None)
    while pos < n:
        i = body.find(open_tag, pos)
        if i < 0:
            out.append(body[pos:])
            break
        out.append(body[pos:i + 15])
        s = i + 15
        j = body.find(close_tag, s)
        if j < 0:
            out.append(body[s:])
            break
        inner = body[s:j]
        inner_s = inner.strip()
        if inner_s.startswith("{") and inner_s.endswith("}"):
            try:
                obj = json.loads(inner_s)
                if isinstance(obj, dict):
                    val = obj.get(key) if key else None
                    if isinstance(val, str):
                        inner = val
                    elif kh and kt:
                        vh, vt = obj.get(kh), obj.get(kt)
                        if isinstance(vh, str) and isinstance(vt, str):
                            inner = vh + "\n...\n" + vt
            except Exception:
                pass
        out.append(inner)
        out.append(close_tag)
        pos = j + 16
    return "".join(out)


def _analyze_schema_sample(docs_txt_rk: list, turn_end_tok: Optional[str] = None) -> dict:
    """Purely structural, zero-hardcoding profile of chat framing, tool signatures, responses, and path roots."""
    n_docs = len(docs_txt_rk)
    if turn_end_tok is None and n_docs > 0:
        for cand in ("<|eot_id|>", "<|im_end|>"):
            if sum(1 for t, _ in docs_txt_rk if cand in t[:65536]) >= 0.85 * n_docs:
                turn_end_tok = cand
                break

    sys_ctr: collections.Counter = collections.Counter()
    tools: dict = collections.defaultdict(collections.Counter)
    term_ctr: collections.Counter = collections.Counter()
    final_sentinel_ctr: collections.Counter = collections.Counter()
    nonfinal_sentinel_ctr: collections.Counter = collections.Counter()
    ends_term = 0
    term_multi_docs = 0
    n_tc_docs = 0
    resp_tot = 0
    resp_lbl_ctr: collections.Counter = collections.Counter()
    resp_json_sampled = 0
    resp_json_n = 0
    resp_json_str_keys: collections.Counter = collections.Counter()
    resp_json_str_chars: collections.Counter = collections.Counter()
    resp_json_pair_ctr: collections.Counter = collections.Counter()
    path_samples = []

    for txt, rk in docs_txt_rk:
        body = txt
        if turn_end_tok:
            p = txt.find(turn_end_tok)
            if p >= 0:
                sys_ctr[txt[:p + len(turn_end_tok)]] += 1
                body = txt[p + len(turn_end_tok):]
        # Skip initial user prompt turn and <think>...</think> deliberation before counting executed tool calls
        tc_body = body
        if turn_end_tok:
            u_end = body.find(turn_end_tok)
            if u_end >= 0 and (u_end + len(turn_end_tok) < len(body)):
                tc_body = body[u_end + len(turn_end_tok):]
        if "<think>" in tc_body:
            tc_body = re.sub(r"<think>.*?</think>", "", tc_body, flags=re.DOTALL)
        parsed_tcs = []
        for raw_tc in _RE_TC_FULL.findall(tc_body):
            try:
                obj = json.loads(raw_tc)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            nm = obj.get("name")
            args = obj.get("arguments")
            if isinstance(nm, str) and nm and isinstance(args, dict):
                ks = tuple(sorted(str(k) for k in args.keys()))
                tools[nm][ks] += 1
                parsed_tcs.append((nm, args))
                for v in args.values():
                    if isinstance(v, str) and "/" in v and len(v) > 2:
                        if v.startswith("/"):
                            path_samples.append((rk, v))
                        else:
                            for pm in _RE_ABS_PATH.finditer(v[:1024]):
                                pcand = pm.group(1)
                                if len(pcand) > 2:
                                    path_samples.append((rk, pcand))
        if parsed_tcs:
            n_tc_docs += 1
            last_nm, last_args = parsed_tcs[-1]
            term_ctr[last_nm] += 1
            if sum(1 for nm_i, _ in parsed_tcs if nm_i == last_nm) >= 2:
                term_multi_docs += 1
            if turn_end_tok and body.rstrip().endswith("</tool_call>" + turn_end_tok):
                ends_term += 1
            fin_toks = set()
            for v in last_args.values():
                if isinstance(v, str):
                    fin_toks.update(_RE_UPPER_SENTINEL.findall(v))
            for tok in fin_toks:
                final_sentinel_ctr[tok] += 1
            nonfin_toks = set()
            for _, nf_args in parsed_tcs[:-1]:
                for v in nf_args.values():
                    if isinstance(v, str):
                        nonfin_toks.update(_RE_UPPER_SENTINEL.findall(v))
            for tok in nonfin_toks:
                nonfinal_sentinel_ctr[tok] += 1

        resp_tot += body.count("<tool_response>")
        for m in _RE_RESP_LBL.finditer(body):
            resp_lbl_ctr[m.group(1)] += 1

        r_pos = 0
        r_seen_doc = 0
        while r_seen_doc < 24:
            ri = body.find("<tool_response>", r_pos)
            if ri < 0:
                break
            rs = ri + 15
            rj = body.find("</tool_response>", rs)
            if rj < 0:
                break
            r_seen_doc += 1
            resp_json_sampled += 1
            inner_s = body[rs:rj].strip()
            if inner_s.startswith("{") and inner_s.endswith("}"):
                try:
                    robj = json.loads(inner_s)
                    if isinstance(robj, dict):
                        resp_json_n += 1
                        str_ks_ord = []
                        for rk_j, rv_j in robj.items():
                            if isinstance(rv_j, str):
                                sk = str(rk_j)
                                resp_json_str_keys[sk] += 1
                                resp_json_str_chars[sk] += len(rv_j)
                                str_ks_ord.append((sk, len(rv_j)))
                        if len(str_ks_ord) >= 2:
                            # Record ordered pair of the two largest string fields (captures head/tail split payloads)
                            top2 = sorted(range(len(str_ks_ord)), key=lambda idx: -str_ks_ord[idx][1])[:2]
                            top2.sort()
                            resp_json_pair_ctr[(str_ks_ord[top2[0]][0], str_ks_ord[top2[1]][0])] += 1
                except Exception:
                    pass
            r_pos = rj + 16

    top_sys, top_sys_n = sys_ctr.most_common(1)[0] if sys_ctr else (None, 0)
    sys_turn = top_sys if (n_docs >= 8 and top_sys_n >= 0.85 * n_docs) else None
    # Also detect dynamic-prefix system turns (e.g. git status/commits embedded per repo) via shared header prefix
    sys_hdr_ctr: collections.Counter = collections.Counter()
    for st_k, st_c in sys_ctr.items():
        if len(st_k) >= 32:
            sys_hdr_ctr[st_k[:32]] += st_c
    top_shdr, top_shdr_n = sys_hdr_ctr.most_common(1)[0] if sys_hdr_ctr else (None, 0)
    sys_hdr_prefix = top_shdr if (n_docs >= 8 and top_shdr_n >= 0.85 * n_docs) else None
    valid_tools = {k: dict(v) for k, v in tools.items() if sum(v.values()) >= 3}
    top_term, top_term_n = term_ctr.most_common(1)[0] if term_ctr else (None, 0)
    top_term_tot_calls = sum(tools[top_term].values()) if top_term else 0
    # Dedicated terminal tool requires >=2 distinct tools, ends >=80% of sessions, and <=3.0 calls/doc (handles 2-phase review harnesses)
    term_tool = (
        top_term
        if (
            len(valid_tools) >= 2
            and n_tc_docs >= 8
            and top_term_n >= 0.80 * n_tc_docs
            and top_term_tot_calls > 0
            and top_term_tot_calls <= 3.0 * n_tc_docs
        )
        else None
    )

    return {
        "turn_end": turn_end_tok,
        "sys_turn": sys_turn,
        "sys_hdr_prefix": sys_hdr_prefix,
        "tools": valid_tools,
        "n_tc_docs": int(n_tc_docs),
        "term_tool": term_tool,
        "ends_on_term": bool(n_tc_docs >= 8 and ends_term >= 0.85 * n_tc_docs),
        "term_multi_docs": int(term_multi_docs),
        "final_sentinel_ctr": dict(final_sentinel_ctr),
        "nonfinal_sentinel_ctr": dict(nonfinal_sentinel_ctr),
        "resp_tot": int(resp_tot),
        "resp_lbl_ctr": dict(resp_lbl_ctr),
        "resp_json_sampled": int(resp_json_sampled),
        "resp_json_n": int(resp_json_n),
        "resp_json_str_keys": dict(resp_json_str_keys),
        "resp_json_str_chars": dict(resp_json_str_chars),
        "resp_json_pair_ctr": dict(resp_json_pair_ctr),
        "path_samples": path_samples,
    }


def build_target_schema_profile(docs_txt_rk: list) -> dict:
    """Learn target dataset's structural schema directly from `/data/train` at runtime (zero hardcoding)."""
    prof = _analyze_schema_sample(docs_txt_rk, turn_end_tok=None)
    fmt_ctr: collections.Counter = collections.Counter()
    shape_ctr: collections.Counter = collections.Counter()
    n_rk_paths = 0
    n_non_sys_paths = 0
    for rk, val in prof["path_samples"]:
        sp = val.split("/")
        if len(sp) >= 3 and sp[1] and sp[1] not in _SYS_IGNORE_DIRS:
            n_non_sys_paths += 1
            if rk and "_" in rk:
                org, repo = rk.split("_", 1)
                n_rk_paths += 1
                pref = f"{org}__{repo}"
                if sp[2].lower().startswith(pref.lower()):
                    fmt_ctr[(sp[1], sp[2][len(pref):])] += 1
            # Metadata-free shape fallback: detect `/<root>/<org>__<repo>[__<ver>]/...` even if repo_key metadata is pending
            m_ver = _RE_VER_SUFFIX.search(sp[2])
            suf = m_ver.group(0) if m_ver else ""
            stem = sp[2][:m_ver.start()] if m_ver else sp[2]
            if "__" in stem:
                shape_ctr[(sp[1], suf)] += 1
    top_fmt, top_fmt_n = fmt_ctr.most_common(1)[0] if fmt_ctr else (None, 0)
    if n_rk_paths >= 20 and top_fmt_n >= 0.75 * n_rk_paths:
        root_fmt = top_fmt
    else:
        top_sh, top_sh_n = shape_ctr.most_common(1)[0] if shape_ctr else (None, 0)
        root_fmt = top_sh if (n_non_sys_paths >= 20 and top_sh_n >= 0.75 * n_non_sys_paths) else None
    has_resp_lbl = (sum(prof["resp_lbl_ctr"].values()) >= 0.05 * max(1, prof["resp_tot"]))
    has_json_resp = (prof["resp_json_n"] >= 0.05 * max(1, prof["resp_json_sampled"]))
    uses_think = (sum(1 for t, _ in docs_txt_rk if "<think>" in t) >= 0.80 * max(1, len(docs_txt_rk)))
    # Learn assistant turn header directly from `/data/train` (zero hardcoding):
    # first line after `turn_end` in turns that emit `<tool_call>`.
    asst_hdr_ctr: collections.Counter = collections.Counter()
    te_tok = prof["turn_end"]
    if te_tok:
        for t, _ in docs_txt_rk[:64]:
            for seg in t.split(te_tok)[1:]:
                if "<tool_call>" not in seg:
                    continue
                nl = seg.find("\n")
                if 0 < nl <= 80:
                    asst_hdr_ctr[seg[:nl + 1]] += 1
    asst_hdr = None
    if asst_hdr_ctr:
        top_hdr, top_hdr_n = asst_hdr_ctr.most_common(1)[0]
        if top_hdr_n >= 0.70 * sum(asst_hdr_ctr.values()):
            asst_hdr = top_hdr
    role_prof = _profile_role_ops(docs_txt_rk, turn_end=prof["turn_end"])
    tot_t_calls = sum(sum(v.values()) for v in prof["tools"].values())
    emp_t_calls = sum(int(v.get((), 0)) for v in prof["tools"].values())
    empty_args_rate = (float(emp_t_calls) / float(tot_t_calls)) if tot_t_calls >= 10 else 1.0
    return {
        "turn_end": prof["turn_end"],
        "asst_hdr": asst_hdr,
        "sys_turn": prof["sys_turn"],
        "tools": prof["tools"],
        "empty_args_rate": empty_args_rate,
        "term_tool": prof["term_tool"],
        "ends_on_term": prof["ends_on_term"],
        "term_multi_frac": float(prof["term_multi_docs"]) / float(max(1, prof["n_tc_docs"])),
        "root_fmt": root_fmt,
        "has_resp_lbl": bool(has_resp_lbl),
        "has_json_resp": bool(has_json_resp),
        "uses_think": bool(uses_think),
        "role_ops": role_prof["role_ops"],
        "tc_wrap": role_prof["tc_wrap"],
        "json_seps": role_prof["json_seps"],
    }


def fit_subset_alignment_spec(target_prof: Optional[dict], sub_docs_txt_rk: list) -> Optional[dict]:
    """Test injective structural tool isomorphism between an extra subset and `/data/train`.

    Supports both multi-tool twins and single-tool shell twins (`len(sp["tools"]) >= 1`) whose
    argument-key signature maps uniquely (1-to-1) to a non-terminal target tool, while automatically
    discovering JSON-wrapped `<tool_response>` unwrapping and synthetic session-final sentinel stripping.
    """
    if not target_prof or not target_prof.get("sys_turn") or not target_prof.get("turn_end"):
        return None
    turn_end = target_prof["turn_end"]
    sp = _analyze_schema_sample(sub_docs_txt_rk, turn_end_tok=turn_end)
    tgt_hdr = target_prof["sys_turn"][:32]
    has_compat_sys = bool(sp["sys_turn"] or (sp.get("sys_hdr_prefix") == tgt_hdr))
    if not has_compat_sys or len(sp["tools"]) < 1:
        return None

    t_tools = target_prof["tools"]
    s_tools = sp["tools"]
    tmap = {}
    used_t = set()

    # 1. Exact tool-name + overlapping argument-signature matches
    for u, u_ctr in s_tools.items():
        if u in t_tools:
            u_ks = {k for k in u_ctr.keys() if k}
            t_ks = {k for k in t_tools[u].keys() if k}
            if (not u_ks and () in t_tools[u]) or (u_ks & t_ks) or (u == target_prof["term_tool"]):
                tmap[u] = u
                used_t.add(u)

    # 2. Unique session-final terminal tool bijection
    u_rem = [u for u in s_tools if u not in tmap]
    if sp["term_tool"] in u_rem and target_prof["term_tool"] and (target_prof["term_tool"] not in used_t):
        tmap[sp["term_tool"]] = target_prof["term_tool"]
        used_t.add(target_prof["term_tool"])
        u_rem.remove(sp["term_tool"])

    # 3. Unique non-terminal argument-key signature inclusion bijection
    iso_failed = False
    for u in list(u_rem):
        u_tot = sum(s_tools[u].values())
        u_freq_ks = {k for k, c in s_tools[u].items() if k and c >= 0.10 * u_tot}
        if not u_freq_ks:
            iso_failed = True
            break
        cands = [
            v for v in t_tools
            if (v not in used_t)
            and (v != target_prof["term_tool"])
            and u_freq_ks.issubset({k for k in t_tools[v].keys() if k})
        ]
        if len(cands) != 1:
            iso_failed = True
            break
        tmap[u] = cands[0]
        used_t.add(cands[0])
        u_rem.remove(u)

    # 4. Zero-hardcoding Universal Schema Transduction (UST) fallback when key-signature isomorphism fails
    role_trans = None
    if iso_failed or u_rem:
        t_ops = target_prof.get("role_ops") or {}
        if not t_ops:
            return None
        s_rprof = _profile_role_ops(sub_docs_txt_rk, turn_end=turn_end)
        s_ops = s_rprof.get("role_ops") or {}
        tot_c = int(s_rprof.get("total_calls", 0))
        matched_pairs = [(r, r) for r in sorted(s_ops.keys()) if r in t_ops]
        if "shell_exec" in t_ops:
            for aux_r in ("file_search", "file_glob"):
                if aux_r in s_ops and aux_r not in t_ops:
                    matched_pairs.append((aux_r, "shell_exec"))
        mapped_calls = sum(int(s_ops[sr]["n_calls"]) for sr, _tr in matched_pairs)
        if tot_c < 20 or len(matched_pairs) < 2 or mapped_calls < 0.95 * tot_c:
            return None
        rules = []
        for sr, tr in matched_pairs:
            sp_r = s_ops[sr]
            tp_r = t_ops[tr]
            t_scale = 1.0
            if sr == "shell_exec":
                s_tm = float(sp_r["role_meta"].get("timeout_med", 0.0))
                t_tm = float(tp_r["role_meta"].get("timeout_med", 0.0))
                if s_tm > 0.0 and t_tm > 0.0:
                    ratio = s_tm / t_tm
                    if ratio >= 500.0:
                        t_scale = 0.001
                    elif ratio <= 0.002:
                        t_scale = 1000.0
            s_suf = sp_r.get("strip_suf")
            if s_suf and s_suf == tp_r.get("strip_suf"):
                s_suf = None
            rules.append({
                "role": sr,
                "src_op": sp_r["op_id"],
                "tgt_name": tp_r["op_id"][0],
                "tgt_disc_key": tp_r["op_id"][1],
                "tgt_disc_val": tp_r["op_id"][2],
                "tgt_key_order": tp_r["key_order"],
                "src_meta": sp_r["role_meta"],
                "tgt_meta": tp_r["role_meta"],
                "timeout_scale": t_scale,
                "src_xml_tag": sp_r.get("xml_tag"),
                "src_gutter_sep": sp_r.get("gutter_sep"),
                "tgt_hdr_tpl": tp_r.get("hdr_tpl"),
                "tgt_gutter_sep": tp_r.get("gutter_sep"),
                "tgt_gutter_w": int(tp_r.get("gutter_w", 0)),
                "src_strip_suf": s_suf,
                "src_strip_paren_footer": bool(
                    sp_r.get("strip_paren_footer", False) and not tp_r.get("strip_paren_footer", False)
                ),
            })
        role_trans = {
            "tc_wrap": target_prof.get("tc_wrap") or ["\n", "\n"],
            "json_seps": target_prof.get("json_seps") or [", ", ": "],
            "mapped_share": round(mapped_calls / max(1, tot_c), 4),
            "rules": rules,
        }
        tmap = {}

    path_mode = None
    sub_root_dir = None
    root_fmt = target_prof.get("root_fmt")
    if root_fmt and sp["path_samples"]:
        t_dir, t_suf = root_fmt
        n_p = 0
        n_exact = 0
        n_short = 0
        dir_ctr: collections.Counter = collections.Counter()
        for rk, val in sp["path_samples"]:
            sp_v = val.split("/")
            if len(sp_v) < 2 or not sp_v[1] or sp_v[1] in _SYS_IGNORE_DIRS:
                continue
            n_p += 1
            dir_ctr[sp_v[1]] += 1
            if rk and "_" in rk and len(sp_v) >= 3:
                org, repo = rk.split("_", 1)
                if sp_v[1] == t_dir and sp_v[2] == f"{org}__{repo}{t_suf}":
                    n_exact += 1
                elif sp_v[1] == t_dir and sp_v[2] == repo:
                    n_short += 1
        if n_p >= 10:
            if n_short >= 0.50 * n_p:
                path_mode = "short_repo"
            elif n_exact < 0.70 * n_p:
                top_d, top_dn = dir_ctr.most_common(1)[0]
                if top_d != t_dir and len(top_d) >= 4 and top_dn >= 0.70 * n_p:
                    path_mode = "const_root"
                    sub_root_dir = top_d
                elif n_short > 0:
                    path_mode = "short_repo"
            elif n_short > 0:
                path_mode = "short_repo"

    resp_lbl = None
    if (not target_prof.get("has_resp_lbl")) and sp["resp_lbl_ctr"]:
        lbl, ln_c = max(sp["resp_lbl_ctr"].items(), key=lambda kv: kv[1])
        if ln_c >= 0.50 * max(1, sp["resp_tot"]):
            resp_lbl = lbl

    # Zero-hardcoding JSON `<tool_response>` wrapper key (+ truncated head/tail pair) discovery
    resp_json_key = None
    resp_json_pair_keys = None
    if (
        (not target_prof.get("has_json_resp"))
        and sp["resp_json_sampled"] >= 8
        and sp["resp_json_n"] >= 0.50 * sp["resp_json_sampled"]
    ):
        cand_keys = [
            k for k, cnt in sp["resp_json_str_keys"].items()
            if cnt >= 0.40 * sp["resp_json_n"]
        ]
        if cand_keys:
            resp_json_key = max(cand_keys, key=lambda k: sp["resp_json_str_chars"].get(k, 0))
        pair_cands = [
            (pair, cnt)
            for pair, cnt in (sp.get("resp_json_pair_ctr") or {}).items()
            if cnt >= 2
            and (resp_json_key is None or (pair[0] != resp_json_key and pair[1] != resp_json_key))
        ]
        if pair_cands:
            best_pair = max(
                pair_cands,
                key=lambda kv: (kv[1], sp["resp_json_str_chars"].get(kv[0][0], 0) + sp["resp_json_str_chars"].get(kv[0][1], 0)),
            )[0]
            resp_json_pair_keys = [best_pair[0], best_pair[1]]

    # Zero-hardcoding session-final synthetic sentinel turn discovery (when subset lacks dedicated term_tool)
    term_sentinel_tok = None
    n_tc_docs = sp["n_tc_docs"]
    if target_prof.get("term_tool") and (sp["term_tool"] is None) and n_tc_docs >= 8:
        nf_ctr = sp["nonfinal_sentinel_ctr"]
        cand_sents = [
            (tok, cnt)
            for tok, cnt in sp["final_sentinel_ctr"].items()
            if cnt >= 0.50 * n_tc_docs and nf_ctr.get(tok, 0) <= 0.05 * n_tc_docs
        ]
        if cand_sents:
            term_sentinel_tok = max(cand_sents, key=lambda kv: (kv[1], len(kv[0])))[0]

    swap_sys = bool(sp["sys_turn"] != target_prof["sys_turn"])
    renames = {u: v for u, v in tmap.items() if u != v}
    strip_post_term = bool(target_prof.get("ends_on_term") and (not sp["ends_on_term"]) and sp["term_tool"])
    # Keep post-first-term review loops (sr-37 #cc2e9cd 3/3-seed OOS win: keep_rev 2.98734 vs strip_rev 3.00364,
    # -0.01630 BPB — review loops hold high-density real tool_args; empty `{}` terminal calls are masked by mask_empty_args).
    strip_after_first_term = False
    raw_term_tool = None

    # Falsified 2/2 seeds (+0.04225 OOS BPB worse on 32 unseen Primary repos; consistent with sr-37 Round-12 C1/C2):
    # wrapping raw non-thinking prose in synthetic `<think>` tags hurts OOS generalization vs genuine `<think>` subsets.
    wrap_think = False
    asst_hdr = target_prof.get("asst_hdr")

    if not (swap_sys or renames or role_trans or path_mode or resp_lbl or resp_json_key or resp_json_pair_keys or term_sentinel_tok or strip_post_term or strip_after_first_term or wrap_think):
        return None

    return {
        "turn_end": turn_end,
        "asst_hdr": asst_hdr,
        "wrap_think": wrap_think,
        "target_sys_turn": target_prof["sys_turn"] if swap_sys else None,
        "swap_sys": swap_sys,
        "renames": renames,
        "role_trans": role_trans,
        "target_root_fmt": list(root_fmt) if (root_fmt and path_mode) else None,
        "path_mode": path_mode,
        "sub_root_dir": sub_root_dir,
        "resp_lbl": resp_lbl,
        "resp_json_key": resp_json_key,
        "resp_json_pair_keys": resp_json_pair_keys,
        "term_sentinel_tok": term_sentinel_tok,
        "strip_post_term": strip_post_term,
        "strip_after_first_term": strip_after_first_term,
        "raw_term_tool": raw_term_tool,
    }


def compile_align_runtime(spec: Optional[dict]) -> Optional[dict]:
    """Precompile regexes once per cursor/probe for <0.5ms/doc C-speed normalization."""
    if not spec:
        return None
    rt = dict(spec)
    rt["_rename_rxs"] = [
        (re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*")' + re.escape(u) + r'(")'), v)
        for u, v in (spec.get("renames") or {}).items()
    ]
    rtr = spec.get("role_trans")
    if rtr and rtr.get("rules"):
        by_name = {}
        by_disc = {}
        strip_sufs = []
        for raw_rule in rtr["rules"]:
            rule = dict(raw_rule)
            s_nm, s_dk, s_dv = rule["src_op"]
            if rule["role"] == "file_view":
                s_sep = rule.get("src_gutter_sep")
                t_sep = rule.get("tgt_gutter_sep")
                t_w = int(rule.get("tgt_gutter_w", 0))
                if s_sep and t_sep and (s_sep != t_sep or t_w > 0):
                    rule["_src_gutter_rx"] = re.compile(
                        r"^([ \t]*)(\d+)" + re.escape(s_sep) + r"(.*)$",
                        re.MULTILINE,
                    )
                else:
                    rule["_src_gutter_rx"] = None
                rule["_do_view_resp"] = bool(
                    rule.get("src_xml_tag") or rule.get("tgt_hdr_tpl") or rule.get("_src_gutter_rx")
                )
            else:
                rule["_src_gutter_rx"] = None
                rule["_do_view_resp"] = False
            if rule.get("src_strip_suf"):
                strip_sufs.append(rule["src_strip_suf"])
            if s_dk is not None and s_dv is not None:
                if s_nm not in by_disc:
                    by_disc[s_nm] = (s_dk, {})
                by_disc[s_nm][1][s_dv] = rule
            else:
                by_name[s_nm] = rule
        rt["_role_rt"] = {
            "tc_wrap": rtr.get("tc_wrap") or ["\n", "\n"],
            "json_seps": rtr.get("json_seps") or [", ", ": "],
            "_by_name": by_name,
            "_by_disc": by_disc,
            "_strip_sufs": strip_sufs,
        }
    else:
        rt["_role_rt"] = None
    if spec.get("strip_after_first_term") and spec.get("raw_term_tool"):
        rt["_first_term_rx"] = re.compile(
            r'<tool_call>\s*\{\s*"name"\s*:\s*"' + re.escape(str(spec["raw_term_tool"])) + r'"[\s\S]*?</tool_call>'
        )
    else:
        rt["_first_term_rx"] = None
    if spec.get("path_mode") == "const_root" and spec.get("sub_root_dir"):
        sub_pref = "/" + str(spec["sub_root_dir"])
        rt["_const_root_pref"] = sub_pref
        rt["_const_root_rx"] = re.compile(re.escape(sub_pref) + _PATH_BOUND_TAIL)
    else:
        rt["_const_root_pref"] = None
        rt["_const_root_rx"] = None
    rt["_short_rx_cache"] = {}
    return rt

def align_extra_session(text: str, rk: str, rt_spec: Optional[dict]) -> str:
    """Deterministic zero-hardcoding target-schema normalization (<0.5ms/session)."""
    if not rt_spec:
        return text
    turn_end = rt_spec["turn_end"]
    p = text.find(turn_end, 0, 65536) if turn_end else -1
    if p >= 0:
        sys_part = rt_spec["target_sys_turn"] if rt_spec.get("swap_sys") else text[:p + len(turn_end)]
        body = text[p + len(turn_end):]
    else:
        sys_part = ""
        body = text

    # Strip off-policy multi-submit review loop at the first terminal tool call (before tool rename)
    ft_rx = rt_spec.get("_first_term_rx")
    if ft_rx is not None and turn_end:
        m_ft = ft_rx.search(body)
        if m_ft is not None:
            e_ft = m_ft.end()
            te_pos = body.find(turn_end, e_ft, min(len(body), e_ft + 32))
            if te_pos >= 0:
                body = body[:te_pos + len(turn_end)]
            else:
                body = body[:e_ft] + turn_end

    sentinel_tok = rt_spec.get("term_sentinel_tok")
    if sentinel_tok and turn_end and (sentinel_tok in body[-4096:]):
        last_tc_s = body.rfind("<tool_call>")
        if last_tc_s >= 0 and (sentinel_tok in body[last_tc_s:]):
            prev_end = body.rfind(turn_end, 0, last_tc_s)
            if prev_end >= 0:
                body = body[:prev_end + len(turn_end)]

    if rt_spec.get("strip_post_term") and turn_end:
        tc_end_mk = "</tool_call>" + turn_end
        last_tc = body.rfind(tc_end_mk)
        if last_tc >= 0:
            after_tc = body[last_tc + len(tc_end_mk):]
            if after_tc and len(after_tc) < 600 and ("<tool_response>" in after_tc) and ("<tool_call>" not in after_tc):
                body = body[:last_tc + len(tc_end_mk)]

    resp_json_key = rt_spec.get("resp_json_key")
    resp_json_pair_keys = rt_spec.get("resp_json_pair_keys")
    if resp_json_key or resp_json_pair_keys:
        body = _unwrap_json_tool_responses(body, resp_json_key or "", pair_keys=resp_json_pair_keys)

    resp_lbl = rt_spec.get("resp_lbl")
    if resp_lbl:
        body = body.replace("<tool_response>" + resp_lbl, "<tool_response>")

    for rx_u, tgt_v in rt_spec.get("_rename_rxs", ()):
        body = rx_u.sub(lambda m, _v=tgt_v: m.group(1) + _v + m.group(2), body)

    role_rt = rt_spec.get("_role_rt")
    if role_rt is not None:
        body = _transduce_role_turns(body, turn_end, role_rt)

    rfmt = rt_spec.get("target_root_fmt")
    if rfmt and rk and "_" in rk:
        t_dir, t_suf = rfmt[0], rfmt[1]
        org, repo = rk.split("_", 1)
        tgt_root = f"/{t_dir}/{org}__{repo}{t_suf}"
        pmode = rt_spec.get("path_mode")
        if pmode == "const_root":
            cpref = rt_spec.get("_const_root_pref")
            crx = rt_spec.get("_const_root_rx")
            if cpref and crx and (cpref in body) and (tgt_root not in body):
                body = crx.sub(lambda _: tgt_root, body)
        elif pmode == "short_repo" and len(repo) >= 2 and (repo not in _SYS_IGNORE_DIRS) and repo != t_dir:
            src_short = f"/{t_dir}/{repo}"
            if (src_short in body) and (tgt_root not in body):
                cache = rt_spec["_short_rx_cache"]
                srx = cache.get(src_short)
                if srx is None:
                    if len(cache) > 512:
                        cache.clear()
                    srx = re.compile(re.escape(src_short) + _PATH_BOUND_TAIL)
                    cache[src_short] = srx
                body = srx.sub(lambda _: tgt_root, body)

    return sys_part + body


def _sample_ust_docs_from_gz(gz_path: str, max_docs: int = 96) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    for raw_ln in _sample_gz_lines(gz_path, max_lines=max_docs):
        try:
            rec = json.loads(raw_ln)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        txt = strip_bos_eos_text(rec.get("text") or "")
        if not txt:
            continue
        rk = canon_repo_key(rec.get("repo_key") or rec.get("repo") or "")
        docs.append((txt, rk))
    return docs


def _fit_all_ust_specs(
    train_dir: str,
    sources: list[dict],
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    is_cpu_only: bool = False,
) -> dict[str, dict]:
    prim_docs: list[tuple[str, str]] = []
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_docs = _sample_ust_docs_from_gz(p, max_docs=(32 if is_cpu_only else 128))
            break
    if not prim_docs and len(src_offs) > 0:
        n_take = min(len(src_offs), 32 if is_cpu_only else 128)
        step = max(1, len(src_offs) // n_take)
        for idx in range(0, len(src_offs), step):
            if len(prim_docs) >= n_take:
                break
            body, _, _ = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
            if body:
                prim_docs.append((strip_bos_eos_text(body), ""))

    target_prof = build_target_schema_profile(prim_docs)
    if not target_prof:
        return {}

    specs: dict[str, dict] = {
        "_meta": {
            "mask_empty_args": bool(float(target_prof.get("empty_args_rate", 1.0)) < 0.02),
            "target_empty_args_rate": round(float(target_prof.get("empty_args_rate", 1.0)), 6),
        }
    }
    for s in sources:
        if s.get("kind") != "gz":
            continue
        gz_p = str(s.get("gz_path") or "")
        if not gz_p or not os.path.isfile(gz_p):
            continue
        sub_docs = _sample_ust_docs_from_gz(gz_p, max_docs=(32 if is_cpu_only else 96))
        if not sub_docs:
            continue
        spec = fit_subset_alignment_spec(target_prof, sub_docs)
        if spec is not None:
            specs[str(int(s["sk"]))] = spec
    return specs


def _encode_one_source_task(task: dict) -> dict:
    """Spawn-safe pure-CPU worker: applies runtime UST alignment to foreign-schema extra subsets while tracking exact baseline token budget."""
    from concurrent.futures import ThreadPoolExecutor

    os.environ["RAYON_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    sk = int(task["sk"])
    tid = int(task.get("tid", sk))
    name = str(task["name"])
    kind = str(task["kind"])
    k_sess_base = int(task["k_sess_base"])
    ctok_path = str(task["ctok_path"])
    tok_json = str(task["tok_json"])
    tmp_dir = str(task["tmp_dir"])
    ust_specs_path = str(task.get("ust_specs_path") or "")
    sorted_lines = np.load(task["lines_npy"])
    perm_pos_sorted = np.load(task["ppos_npy"])
    n_want = int(len(sorted_lines))

    u16_path = os.path.join(tmp_dir, f"src_{tid:03d}.u16")
    u8_path = os.path.join(tmp_dir, f"src_{tid:03d}.u8")
    offs_out_path = os.path.join(tmp_dir, f"src_{tid:03d}.offs.npy")
    ppos_out_path = os.path.join(tmp_dir, f"src_{tid:03d}.ppos.npy")

    if n_want == 0:
        open(u16_path, "wb").close()
        open(u8_path, "wb").close()
        np.save(offs_out_path, np.zeros((0, 2), dtype=np.int64))
        np.save(ppos_out_path, np.zeros(0, dtype=np.int64))
        return {"tid": tid, "sk": sk, "name": name, "docs": 0, "tokens": 0, "base_tokens": 0, "ust_active": False, "elapsed_s": 0.0}

    ust_spec = None
    mask_empty_args = False
    if ust_specs_path and os.path.isfile(ust_specs_path):
        with open(ust_specs_path, "r", encoding="utf-8") as f_sp:
            all_sp = json.load(f_sp)
        mask_empty_args = bool((all_sp.get("_meta") or {}).get("mask_empty_args", False))
        if kind == "gz":
            ust_spec = all_sp.get(str(sk))

    ctok = M.CopyTikTok.load(ctok_path)
    tagger = ToolArgsTokenTagger(ctok, mask_empty_args=mask_empty_args)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")
    enc_fn = ctok.encode_to_numpy if use_enc_np else (lambda s: np.asarray(ctok.encode(s), dtype=np.uint16))
    tls = threading.local()

    def _enc_ust_item(item: tuple[str, str, bool, bool, bool, int]):
        raw_body, rk, hb, he, in_base, ppos = item
        if ust_spec is not None:
            rt = getattr(tls, "rt", None)
            if rt is None:
                rt = compile_align_runtime(ust_spec)
                tls.rt = rt
            aln_body = align_extra_session(raw_body, rk, rt)
            ids = enc_fn(aln_body)
            if in_base:
                raw_n = int(len(ids)) if (aln_body == raw_body) else int(len(enc_fn(raw_body)))
            else:
                raw_n = 0
        else:
            ids = enc_fn(raw_body)
            raw_n = int(len(ids)) if in_base else 0
        return ids, raw_n, hb, he, in_base, ppos

    kept_lens: list[int] = []
    kept_ppos: list[int] = []
    base_tokens = 0
    tok_parts: list[np.ndarray] = []
    cat_parts: list[np.ndarray] = []
    buf_toks = 0
    batch_items: list[tuple[str, str, bool, bool, bool, int]] = []
    pool = ThreadPoolExecutor(max_workers=3) if (use_enc_np and n_want >= 16) else None

    def _flush_batch(ft, fc):
        nonlocal buf_toks, base_tokens
        if not batch_items:
            return
        if pool is not None:
            res_list = list(pool.map(_enc_ust_item, batch_items))
        else:
            res_list = [_enc_ust_item(it) for it in batch_items]
        for ids, raw_n, hb, he, in_base, ppos in res_list:
            if in_base:
                base_tokens += raw_n + int(hb) + int(he)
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
            kept_lens.append(L)
            kept_ppos.append(ppos)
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
                for idx, ppos in zip(sorted_lines, perm_pos_sorted):
                    ii = int(idx)
                    pp = int(ppos)
                    in_base = pp < k_sess_base
                    body, hb, he = src_dec.decode_body(src_toks, int(src_offs[ii, 0]), int(src_offs[ii, 1]))
                    batch_items.append((body, "", hb, he, in_base, pp))
                    if len(batch_items) >= 32:
                        _flush_batch(ft, fc)
                _flush_batch(ft, fc)
            else:
                gz_path = str(task["gz_path"])
                pigz = shutil.which("pigz")
                proc = None
                raw_in = None
                ptr = 0
                next_want = int(sorted_lines[0])
                bos_len = len(BOS_LITERAL)
                need_rk = bool(ust_spec is not None and ust_spec.get("path_mode"))
                try:
                    if pigz is not None:
                        proc = subprocess.Popen([pigz, "-dc", gz_path], stdout=subprocess.PIPE, bufsize=1 << 23)
                        assert proc.stdout is not None
                        line_iter = enumerate(proc.stdout)
                    elif _HAS_PA:
                        raw_in = _pa.input_stream(gz_path, compression="gzip")
                        line_iter = enumerate(io.BufferedReader(raw_in, buffer_size=8 << 20))
                    else:
                        gzip_bin = shutil.which("gzip")
                        if gzip_bin is not None:
                            proc = subprocess.Popen([gzip_bin, "-dc", gz_path], stdout=subprocess.PIPE, bufsize=1 << 23)
                            assert proc.stdout is not None
                            line_iter = enumerate(proc.stdout)
                        else:
                            line_iter = enumerate(gzip.open(gz_path, "rb"))

                    for line_no, raw_ln in line_iter:
                        if line_no < next_want:
                            continue
                        pp = int(perm_pos_sorted[ptr])
                        in_base = pp < k_sess_base
                        rec = json.loads(raw_ln)
                        t = rec["text"]
                        body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
                        rk = canon_repo_key(rec.get("repo_key") or rec.get("repo") or "") if need_rk else ""
                        batch_items.append((body, rk, True, True, in_base, pp))
                        if len(batch_items) >= 32:
                            _flush_batch(ft, fc)
                        ptr += 1
                        if ptr >= n_want:
                            break
                        next_want = int(sorted_lines[ptr])
                    _flush_batch(ft, fc)
                finally:
                    if raw_in is not None:
                        try:
                            raw_in.close()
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
                if ptr != n_want:
                    raise RuntimeError(f"Source {name}: expected {n_want} selected lines, decoded {ptr}")

            if tok_parts:
                ft.write(np.concatenate(tok_parts).tobytes())
                fc.write(np.concatenate(cat_parts).tobytes())
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    n_kept = len(kept_lens)
    if n_kept == 0:
        np.save(offs_out_path, np.zeros((0, 2), dtype=np.int64))
        np.save(ppos_out_path, np.zeros(0, dtype=np.int64))
        tok_sum = 0
    else:
        lens_arr = np.asarray(kept_lens, dtype=np.int64)
        ends = np.cumsum(lens_arr, dtype=np.int64)
        starts = np.empty_like(ends)
        starts[0] = 0
        if n_kept > 1:
            starts[1:] = ends[:-1]
        np.save(offs_out_path, np.stack([starts, ends], axis=1))
        np.save(ppos_out_path, np.asarray(kept_ppos, dtype=np.int64))
        tok_sum = int(ends[-1])

    return {
        "tid": tid,
        "sk": sk,
        "name": name,
        "docs": n_kept,
        "tokens": tok_sum,
        "base_tokens": int(base_tokens),
        "ust_active": bool(ust_spec is not None),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


class FracInklingStream:
    """Exact `InklingStream` over pre-tokenized per-source memmaps ordered by `perm` and matched to `target_tokens`."""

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
    use_ust: bool = True,
):
    """Fits `CopyTikTok` (`seed=0`), profiles runtime UST specs from `/data/train`, and builds equal-token `FRAC` mmap store."""
    import torch.distributed as dist

    if not (0.0 < frac <= 1.0):
        raise ValueError(f"FRAC must satisfy 0 < FRAC <= 1.0, got {frac}")

    t0 = time.perf_counter()
    train_dir = os.path.join(data_dir, "train")
    tok_json = resolve_tokenizer_json(data_dir)
    ctok_out_path = os.path.join(out_dir, "custom_tok.json")
    sources = discover_all_sources(train_dir, include_extra=(not is_cpu_only))

    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        t_fit = time.perf_counter()
        src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
        n_tr_toks = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
        src_toks = (
            np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r", shape=(n_tr_toks,))
            if n_tr_toks > 0
            else np.zeros(0, dtype=np.uint32)
        )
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

        tmp_dir = tempfile.mkdtemp(prefix="nanotb_v2_store_")
        t_ust = time.perf_counter()
        ust_specs = (
            _fit_all_ust_specs(
                train_dir=train_dir,
                sources=sources,
                src_toks=src_toks,
                src_offs=src_offs,
                src_dec=src_dec,
                is_cpu_only=is_cpu_only,
            )
            if use_ust
            else {}
        )
        ust_specs_path = os.path.join(tmp_dir, "ust_specs.json")
        with open(ust_specs_path, "w", encoding="utf-8") as f_ust:
            json.dump(ust_specs, f_ust)
        ust_fit_s = round(time.perf_counter() - t_ust, 2)
        n_ust_aligned = sum(1 for k in ust_specs if not str(k).startswith("_"))
        meta_bcast = [tmp_dir, fit_s, ust_fit_s, n_ust_aligned]
    else:
        meta_bcast = [None, 0.0, 0.0, 0]

    if use_ddp:
        dist.broadcast_object_list(meta_bcast, src=0)
    tmp_dir = str(meta_bcast[0])
    fit_s = float(meta_bcast[1])
    ust_fit_s = float(meta_bcast[2])
    ust_aligned_sources = int(meta_bcast[3])
    ust_specs_path = os.path.join(tmp_dir, "ust_specs.json")
    ctok = M.CopyTikTok.load(ctok_out_path)

    is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
    eff_frac = min(frac, 0.02) if (is_smoke_lane and frac > 0.02) else frac
    src_counts = [int(s["sessions"]) for s in sources]
    N_sess = int(sum(src_counts))
    perm = np.random.default_rng(int(seed)).permutation(N_sess)
    if is_cpu_only:
        k_sess = min(N_sess, max(64, int(B) * 8))
        k_cand = k_sess
    else:
        k_sess = max(1, min(N_sess, int(round(eff_frac * N_sess))))
        k_cand = (
            max(k_sess, min(N_sess, int(round(1.08 * k_sess)) + 64))
            if (use_ust and ust_aligned_sources > 0)
            else k_sess
        )
    sel_cand = perm[:k_cand]

    g_bounds = np.concatenate([[0], np.cumsum(src_counts, dtype=np.int64)])
    tasks_all: list[dict] = []
    for s in sources:
        sk = int(s["sk"])
        g0, g1 = int(g_bounds[sk]), int(g_bounds[sk + 1])
        mask = (sel_cand >= g0) & (sel_cand < g1)
        perm_pos = np.flatnonzero(mask)
        local_idx = sel_cand[perm_pos] - g0
        order = np.argsort(local_idx, kind="mergesort")
        sorted_lines = local_idx[order].astype(np.int64)
        perm_pos_sorted = perm_pos[order].astype(np.int64)

        sz_b = int(s["size_bytes"])
        n_s_tot = max(1, int(s["sessions"]))
        if s["kind"] == "gz" and len(sorted_lines) >= 512:
            if sz_b >= (4 << 30):
                n_parts = 4
            elif sz_b >= (2 << 30):
                n_parts = 3
            elif sz_b >= (1 << 30):
                n_parts = 2
            else:
                n_parts = 1
        else:
            n_parts = 1

        sl_parts = np.array_split(sorted_lines, n_parts) if n_parts > 1 else [sorted_lines]
        pp_parts = np.array_split(perm_pos_sorted, n_parts) if n_parts > 1 else [perm_pos_sorted]

        for p_idx, (sl_p, pp_p) in enumerate(zip(sl_parts, pp_parts)):
            tid = len(tasks_all)
            lines_npy = os.path.join(tmp_dir, f"want_{tid:03d}.npy")
            ppos_npy = os.path.join(tmp_dir, f"ppos_{tid:03d}.npy")
            if rank == 0:
                np.save(lines_npy, sl_p)
                np.save(ppos_npy, pp_p)
            if len(sl_p) > 0:
                reach_frac = min(1.0, float(int(sl_p[-1]) + 1) / float(n_s_tot))
                est_load = max(1, int(sz_b * (0.55 * reach_frac + 0.45 / float(n_parts))))
            else:
                est_load = 1
            tasks_all.append({
                **s,
                "tid": tid,
                "name": f"{s['name']}[{p_idx}/{n_parts}]" if n_parts > 1 else str(s["name"]),
                "est_load": est_load,
                "k_sess_base": int(k_sess),
                "ctok_path": ctok_out_path,
                "tok_json": tok_json,
                "tmp_dir": tmp_dir,
                "ust_specs_path": ust_specs_path,
                "lines_npy": lines_npy,
                "ppos_npy": ppos_npy,
                "n_want": int(len(sl_p)),
            })

    if use_ddp:
        dist.barrier()

    rank_loads = [0] * world
    rank_tasks: list[list[dict]] = [[] for _ in range(world)]
    for t in sorted(tasks_all, key=lambda x: int(x["est_load"]), reverse=True):
        best_r = min(range(world), key=lambda r: rank_loads[r])
        rank_tasks[best_r].append(t)
        rank_loads[best_r] += int(t["est_load"]) if t["n_want"] > 0 else 1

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

    all_stats.sort(key=lambda x: int(x["tid"]))
    target_tokens = sum(int(x["base_tokens"]) for x in all_stats)
    tok_mmaps: list[np.ndarray] = []
    cat_mmaps: list[np.ndarray] = []
    pool_ppos_parts: list[np.ndarray] = []
    pool_src_parts: list[np.ndarray] = []
    pool_start_parts: list[np.ndarray] = []
    pool_len_parts: list[np.ndarray] = []

    for tid in range(len(tasks_all)):
        offs_sk = np.load(os.path.join(tmp_dir, f"src_{tid:03d}.offs.npy"))
        ppos_sk = np.load(os.path.join(tmp_dir, f"src_{tid:03d}.ppos.npy"))
        u16_p = os.path.join(tmp_dir, f"src_{tid:03d}.u16")
        u8_p = os.path.join(tmp_dir, f"src_{tid:03d}.u8")
        if len(offs_sk) == 0:
            tok_mmaps.append(np.zeros(0, dtype=np.uint16))
            cat_mmaps.append(np.zeros(0, dtype=np.uint8))
            continue
        n_t = int(offs_sk[-1, 1])
        tok_mmaps.append(np.memmap(u16_p, dtype=np.uint16, mode="r", shape=(n_t,)))
        cat_mmaps.append(np.memmap(u8_p, dtype=np.uint8, mode="r", shape=(n_t,)))
        n_d = len(offs_sk)
        pool_ppos_parts.append(ppos_sk)
        pool_src_parts.append(np.full(n_d, tid, dtype=np.int16))
        pool_start_parts.append(offs_sk[:, 0])
        pool_len_parts.append(offs_sk[:, 1] - offs_sk[:, 0])

    if not pool_ppos_parts:
        raise RuntimeError("UST store produced zero sessions across all sources")

    pool_ppos = np.concatenate(pool_ppos_parts)
    ord_pool = np.argsort(pool_ppos, kind="mergesort")
    pool_src = np.concatenate(pool_src_parts)[ord_pool]
    pool_start = np.concatenate(pool_start_parts)[ord_pool]
    pool_len = np.concatenate(pool_len_parts)[ord_pool]
    pool_tokens = int(pool_len.sum())
    if pool_tokens <= 0:
        raise RuntimeError("UST store produced zero tokens")

    src_epochs = [pool_src]
    start_epochs = [pool_start]
    len_epochs = [pool_len]
    acc_tokens = pool_tokens
    ep = 1
    n_pool = len(pool_len)
    while acc_tokens < target_tokens:
        ep_ord = np.random.default_rng(int(seed) + 10007 * ep).permutation(n_pool)
        src_epochs.append(pool_src[ep_ord])
        start_epochs.append(pool_start[ep_ord])
        len_epochs.append(pool_len[ep_ord])
        acc_tokens += pool_tokens
        ep += 1

    seq_src = np.concatenate(src_epochs) if len(src_epochs) > 1 else pool_src
    seq_start = np.concatenate(start_epochs) if len(start_epochs) > 1 else pool_start
    seq_len = np.concatenate(len_epochs) if len(len_epochs) > 1 else pool_len

    if target_tokens > 0:
        cum_seq = np.cumsum(seq_len, dtype=np.int64)
        n_need = int(np.searchsorted(cum_seq, target_tokens, side="left")) + 1
        stream_src = seq_src[:n_need].copy()
        stream_start = seq_start[:n_need].copy()
        stream_len = seq_len[:n_need].copy()
        overshoot = int(cum_seq[n_need - 1]) - target_tokens
        if overshoot > 0:
            stream_len[-1] -= overshoot
    else:
        stream_src = seq_src
        stream_start = seq_start
        stream_len = seq_len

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
        "ust_aligned_sources": int(ust_aligned_sources),
        "ust_fit_s": float(ust_fit_s),
        "universe_sessions": N_sess,
        "baseline_selected_sessions": int(k_sess),
        "baseline_target_tokens": int(target_tokens),
        "ust_candidate_sessions": int(k_cand),
        "ust_pool_sessions": int(n_pool),
        "ust_pool_tokens": int(pool_tokens),
        "ust_epochs_used": int(ep),
        "selected_sessions": stream.sessions,
        "selected_tokens": stream.tokens,
        "windows": stream.n,
        "fit_tok_s": fit_s,
        "prep_total_s": round(time.perf_counter() - t0, 2),
        "slowest_source_s": max((float(x["elapsed_s"]) for x in all_stats), default=0.0),
        "tmp_dir": tmp_dir,
    }
    return ctok, ctok_out_path, stream, tmp_dir, prep_info
