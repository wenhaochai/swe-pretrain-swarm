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
import math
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

# Single-factor LOO toggle (`README.md §5`): Turn-Aligned Head+Tail Session Cap (`2*T`)
# with Per-Source Equal-Token Distinct-Session Refill (`ENABLE_HEADTAIL_CAP = False` restores exact `v1_130m`).
ENABLE_HEADTAIL_CAP: bool = True
HEADTAIL_CAP_MULT: float = 2.0
HEADTAIL_CAND_MULT: float = 2.15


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


def _build_full_u16(ids: np.ndarray, hb: bool, he: bool, bos_id: int, eos_id: int) -> np.ndarray:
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
    return arr


def _split_headtail_u16(
    arr: np.ndarray,
    he: bool,
    cap_ht: int,
    min_head: int,
    eos_id: int,
    sh_id: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Splits `arr` (`L > cap_ht`) at turn boundaries into `<eos>`-isolated `(arr_head, arr_tail)` of total len `<= cap_ht`."""
    L = int(len(arr))
    if cap_ht <= 0 or L <= cap_ht:
        return arr, None
    half = cap_ht // 2
    body_scan = arr[:-1] if (he and L > 0) else arr
    sh_pos = np.flatnonzero(body_scan == sh_id) if sh_id >= 0 else np.zeros(0, dtype=np.int64)
    head_turns = sh_pos[(sh_pos >= min_head) & (sh_pos <= half - 1)]
    h_end = int(head_turns[-1]) if len(head_turns) > 0 else max(1, half - 1)
    rem_tail = max(1, cap_ht - h_end - 1)
    lo_tail = max(h_end + 1, L - rem_tail)
    tail_turns = sh_pos[sh_pos >= lo_tail]
    t_start = int(tail_turns[0]) if len(tail_turns) > 0 else lo_tail

    arr_head = np.empty(h_end + 1, dtype=np.uint16)
    arr_head[:h_end] = arr[:h_end]
    arr_head[h_end] = eos_id
    arr_tail = arr[t_start:].copy()
    return arr_head, arr_tail


def _tag_headtail_pair(
    arr_head: np.ndarray,
    arr_tail: np.ndarray | None,
    he: bool,
    tagger: ToolArgsTokenTagger,
) -> tuple[np.ndarray, np.ndarray]:
    if arr_tail is None:
        L = int(len(arr_head))
        ids_no_eos = arr_head[:-1].astype(np.int64) if (he and L > 0) else arr_head.astype(np.int64)
        return arr_head, tagger.tag_session_slice(ids_no_eos, 0, L)
    lh = int(len(arr_head))
    ch = tagger.tag_session_slice(arr_head[:-1].astype(np.int64), 0, lh)
    lt = int(len(arr_tail))
    tail_no_eos = arr_tail[:-1].astype(np.int64) if (he and lt > 0) else arr_tail.astype(np.int64)
    ct = tagger.tag_session_slice(tail_no_eos, 0, lt)
    return np.concatenate([arr_head, arr_tail]), np.concatenate([ch, ct])


def _encode_one_source_task_headtail(task: dict) -> dict:
    """Single-pass per-source equal-token head+tail cap + distinct-session refill worker."""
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
    cap_ht = int(task["cap_ht"])
    min_head = int(task["min_head"])
    n_univ = int(task["n_univ"])

    sorted_lines = np.load(task["lines_npy"])
    meta_z = np.load(task["meta_npz"])
    is_base_arr = meta_z["is_base"]
    res_order_arr = meta_z["res_order"]
    perm_key_arr = meta_z["perm_key"]
    n_cand = int(len(sorted_lines))
    n_base = int(np.sum(is_base_arr))
    n_res = n_cand - n_base

    u16_path = os.path.join(tmp_dir, f"src_{sk:02d}.u16")
    u8_path = os.path.join(tmp_dir, f"src_{sk:02d}.u8")
    offs_out_path = os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy")
    pkeys_out_path = os.path.join(tmp_dir, f"src_{sk:02d}.pkeys.npy")

    if n_base == 0:
        open(u16_path, "wb").close()
        open(u8_path, "wb").close()
        np.save(offs_out_path, np.zeros((0, 2), dtype=np.int64))
        np.save(pkeys_out_path, np.zeros(0, dtype=np.int64))
        return {"sk": sk, "name": name, "docs": 0, "tokens": 0, "elapsed_s": 0.0}

    ctok = M.CopyTikTok.load(ctok_path)
    tagger = ToolArgsTokenTagger(ctok)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    sh_id = int(tagger.sh_id)
    use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")
    pool = ThreadPoolExecutor(max_workers=3) if (use_enc_np and n_cand >= 16) else None

    def _enc_many(bodies: list[str]) -> list[np.ndarray]:
        if pool is not None and len(bodies) >= 2:
            return list(pool.map(ctok.encode_to_numpy, bodies))
        if use_enc_np:
            return [ctok.encode_to_numpy(s) for s in bodies]
        return [np.asarray(ctok.encode(s), dtype=np.uint16) for s in bodies]

    out_lens: list[int] = []
    out_pkeys: list[int] = []
    tok_parts: list[np.ndarray] = []
    cat_parts: list[np.ndarray] = []
    buf_toks = 0
    target_tokens_sk = 0
    capped_base_tokens = 0
    base_batch: list[tuple[str, bool, bool, int]] = []
    res_slots: list = [None] * n_res

    def _append_out(ft, fc, arr_c: np.ndarray, cats_c: np.ndarray, pkey: int):
        nonlocal buf_toks
        lc = int(len(arr_c))
        out_lens.append(lc)
        out_pkeys.append(int(pkey))
        tok_parts.append(arr_c)
        cat_parts.append(cats_c)
        buf_toks += lc
        if buf_toks >= (4 << 20):
            ft.write(np.concatenate(tok_parts).tobytes())
            fc.write(np.concatenate(cat_parts).tobytes())
            tok_parts.clear()
            cat_parts.clear()
            buf_toks = 0

    def _flush_base(ft, fc):
        nonlocal target_tokens_sk, capped_base_tokens
        if not base_batch:
            return
        enc_list = _enc_many([b[0] for b in base_batch])
        for ids, (_, hb, he, pkey) in zip(enc_list, base_batch):
            arr = _build_full_u16(ids, hb, he, bos_id, eos_id)
            target_tokens_sk += int(len(arr))
            ah, at = _split_headtail_u16(arr, he, cap_ht, min_head, eos_id, sh_id)
            arr_c, cats_c = _tag_headtail_pair(ah, at, he, tagger)
            capped_base_tokens += int(len(arr_c))
            _append_out(ft, fc, arr_c, cats_c, pkey)
        base_batch.clear()

    src_dec = None
    src_offs = None
    src_toks = None
    bos_len = len(BOS_LITERAL)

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
                for k in range(n_cand):
                    ii = int(sorted_lines[k])
                    pk = int(perm_key_arr[k])
                    if bool(is_base_arr[k]):
                        body, hb, he = src_dec.decode_body(src_toks, int(src_offs[ii, 0]), int(src_offs[ii, 1]))
                        base_batch.append((body, hb, he, pk))
                        if len(base_batch) >= 32:
                            _flush_base(ft, fc)
                    else:
                        res_slots[int(res_order_arr[k])] = ("bin", ii, pk)
                _flush_base(ft, fc)
            else:
                gz_path = str(task["gz_path"])
                decomp = shutil.which("pigz") or shutil.which("gzip")
                proc = None
                ptr = 0
                next_want = int(sorted_lines[0])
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
                        pk = int(perm_key_arr[ptr])
                        if bool(is_base_arr[ptr]):
                            rec = json.loads(raw_ln)
                            t = rec["text"]
                            body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
                            base_batch.append((body, True, True, pk))
                            if len(base_batch) >= 32:
                                _flush_base(ft, fc)
                        else:
                            r_slot = int(res_order_arr[ptr])
                            if len(raw_ln) <= 98304:
                                res_slots[r_slot] = ("raw", bytes(raw_ln), pk)
                            else:
                                rec = json.loads(raw_ln)
                                t = rec["text"]
                                body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
                                ids_one = _enc_many([body])[0]
                                arr_one = _build_full_u16(ids_one, True, True, bos_id, eos_id)
                                ah, at = _split_headtail_u16(arr_one, True, cap_ht, min_head, eos_id, sh_id)
                                res_slots[r_slot] = ("pair", (ah, at, True), pk)
                        ptr += 1
                        if ptr >= n_cand:
                            break
                        next_want = int(sorted_lines[ptr])
                    _flush_base(ft, fc)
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
                if ptr != n_cand:
                    raise RuntimeError(f"Source {name}: expected {n_cand} candidate lines, decoded {ptr}")

            deficit = target_tokens_sk - capped_base_tokens
            r_ptr = 0
            while deficit > 0 and r_ptr < n_res:
                chunk_end = min(n_res, r_ptr + 16)
                sub_slots = res_slots[r_ptr:chunk_end]
                need_enc_idx: list[int] = []
                need_enc_bodies: list[str] = []
                need_enc_flags: list[tuple[bool, bool]] = []
                ready_pairs: list[tuple[np.ndarray, np.ndarray | None, bool, int] | None] = [None] * len(sub_slots)

                for j, sl in enumerate(sub_slots):
                    assert sl is not None
                    stag, payload, pk = sl
                    if stag == "pair":
                        ah, at, he_f = payload
                        ready_pairs[j] = (ah, at, he_f, pk)
                    elif stag == "bin":
                        assert src_dec is not None and src_offs is not None and src_toks is not None
                        ii = int(payload)
                        body, hb, he_f = src_dec.decode_body(src_toks, int(src_offs[ii, 0]), int(src_offs[ii, 1]))
                        need_enc_idx.append(j)
                        need_enc_bodies.append(body)
                        need_enc_flags.append((hb, he_f))
                    else:
                        rec = json.loads(payload)
                        t = rec["text"]
                        body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
                        need_enc_idx.append(j)
                        need_enc_bodies.append(body)
                        need_enc_flags.append((True, True))

                if need_enc_bodies:
                    enc_sub = _enc_many(need_enc_bodies)
                    for j_loc, ids_s, (hb_f, he_f) in zip(need_enc_idx, enc_sub, need_enc_flags):
                        pk = int(sub_slots[j_loc][2])
                        arr_s = _build_full_u16(ids_s, hb_f, he_f, bos_id, eos_id)
                        ah, at = _split_headtail_u16(arr_s, he_f, cap_ht, min_head, eos_id, sh_id)
                        ready_pairs[j_loc] = (ah, at, he_f, pk)

                for j, rp in enumerate(ready_pairs):
                    res_slots[r_ptr + j] = None
                    assert rp is not None
                    ah, at, he_f, pk = rp
                    arr_c, cats_c = _tag_headtail_pair(ah, at, he_f, tagger)
                    if len(arr_c) > deficit:
                        need = int(deficit)
                        if need >= 2:
                            arr_c = arr_c[:need].copy()
                            arr_c[-1] = eos_id
                            cats_c = tagger.tag_session_slice(arr_c[:-1].astype(np.int64), 0, need)
                        else:
                            arr_c = np.full(1, eos_id, dtype=np.uint16)
                            cats_c = np.zeros(1, dtype=np.uint8)
                    _append_out(ft, fc, arr_c, cats_c, pk)
                    deficit -= int(len(arr_c))
                    if deficit <= 0:
                        break
                r_ptr = chunk_end

            if tok_parts:
                ft.write(np.concatenate(tok_parts).tobytes())
                fc.write(np.concatenate(cat_parts).tobytes())
                tok_parts.clear()
                cat_parts.clear()
                buf_toks = 0

            # Deterministic wrap fallback only if reserve exhausted (never triggered at FRAC=0.1; guards extreme synthetic edge cases)
            if deficit > 0:
                ft.flush()
                fc.flush()
                cur_tot = int(sum(out_lens))
                mm_t = np.memmap(u16_path, dtype=np.uint16, mode="r", shape=(cur_tot,))
                mm_c = np.memmap(u8_path, dtype=np.uint8, mode="r", shape=(cur_tot,))
                prev_ends = np.cumsum(np.asarray(out_lens, dtype=np.int64))
                prev_starts = np.concatenate([[0], prev_ends[:-1]])
                n_prev = len(out_lens)
                wrap_step = 0
                while deficit > 0:
                    idx_p = wrap_step % n_prev
                    s0, s1 = int(prev_starts[idx_p]), int(prev_ends[idx_p])
                    arr_w = np.asarray(mm_t[s0:s1], dtype=np.uint16).copy()
                    cats_w = np.asarray(mm_c[s0:s1], dtype=np.uint8).copy()
                    if len(arr_w) > deficit:
                        need = int(deficit)
                        if need >= 2:
                            arr_w = arr_w[:need]
                            arr_w[-1] = eos_id
                            cats_w = tagger.tag_session_slice(arr_w[:-1].astype(np.int64), 0, need)
                        else:
                            arr_w = np.full(1, eos_id, dtype=np.uint16)
                            cats_w = np.zeros(1, dtype=np.uint8)
                    ft.write(arr_w.tobytes())
                    fc.write(cats_w.tobytes())
                    out_lens.append(int(len(arr_w)))
                    out_pkeys.append(n_univ + sk * 10000000 + wrap_step)
                    deficit -= int(len(arr_w))
                    wrap_step += 1
                del mm_t, mm_c
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    lens_arr = np.asarray(out_lens, dtype=np.int64)
    ends = np.cumsum(lens_arr, dtype=np.int64)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    np.save(offs_out_path, np.stack([starts, ends], axis=1))
    np.save(pkeys_out_path, np.asarray(out_pkeys, dtype=np.int64))
    return {
        "sk": sk,
        "name": name,
        "docs": int(len(lens_arr)),
        "base_docs": n_base,
        "tokens": int(ends[-1]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _encode_one_source_task(task: dict) -> dict:
    """Spawn-safe pure-CPU worker: encodes & tags sorted local indices of one source into `src_{sk}.{u16,u8,offs.npy}`."""
    if task.get("use_ht", False):
        return _encode_one_source_task_headtail(task)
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
):
    """Fits `CopyTikTok` (`seed=0`) and builds the `FRAC` mmap store across all DDP ranks."""
    import torch.distributed as dist

    if not (0.0 < frac <= 1.0):
        raise ValueError(f"FRAC must satisfy 0 < FRAC <= 1.0, got {frac}")

    t0 = time.perf_counter()
    train_dir = os.path.join(data_dir, "train")
    tok_json = resolve_tokenizer_json(data_dir)
    ctok_out_path = os.path.join(out_dir, "custom_tok.json")

    if rank == 0:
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
        tmp_dir = tempfile.mkdtemp(prefix="nanotb_v2_store_")
        meta_bcast = [tmp_dir, fit_s]
    else:
        meta_bcast = [None, 0.0]

    if use_ddp:
        dist.broadcast_object_list(meta_bcast, src=0)
    tmp_dir = str(meta_bcast[0])
    fit_s = float(meta_bcast[1])
    ctok = M.CopyTikTok.load(ctok_out_path)

    is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
    eff_frac = min(frac, 0.02) if (is_smoke_lane and frac > 0.02) else frac
    sources = discover_all_sources(train_dir, include_extra=(not is_cpu_only))
    src_counts = [int(s["sessions"]) for s in sources]
    N_sess = int(sum(src_counts))
    perm = np.random.default_rng(int(seed)).permutation(N_sess)
    if is_cpu_only:
        k_sess = min(N_sess, max(64, int(B) * 8))
    else:
        k_sess = max(1, min(N_sess, int(round(eff_frac * N_sess))))
    sel = perm[:k_sess]
    use_ht = bool(ENABLE_HEADTAIL_CAP) and (k_sess < N_sess)
    cap_ht = max(256, int(round(HEADTAIL_CAP_MULT * int(T))))
    min_head = min(cap_ht // 8, max(64, int(T) // 16))
    k_cand = min(N_sess, max(k_sess + 64, int(math.ceil(k_sess * HEADTAIL_CAND_MULT)))) if use_ht else k_sess
    cand_sel = perm[:k_cand]

    # Partition selected sessions by source while keeping exact `perm_pos` mapping
    g_bounds = np.concatenate([[0], np.cumsum(src_counts, dtype=np.int64)])
    per_source_plan: list[tuple[np.ndarray, np.ndarray]] = []
    tasks_all: list[dict] = []
    for s in sources:
        sk = int(s["sk"])
        g0, g1 = int(g_bounds[sk]), int(g_bounds[sk + 1])
        lines_npy = os.path.join(tmp_dir, f"want_{sk:02d}.npy")
        meta_npz = os.path.join(tmp_dir, f"meta_{sk:02d}.npz")
        if not use_ht:
            mask = (sel >= g0) & (sel < g1)
            perm_pos = np.flatnonzero(mask)
            local_idx = sel[perm_pos] - g0
            order = np.argsort(local_idx, kind="mergesort")
            sorted_lines = local_idx[order].astype(np.int64)
            perm_pos_sorted = perm_pos[order]
            per_source_plan.append((perm_pos_sorted, sorted_lines))
            if rank == 0:
                np.save(lines_npy, sorted_lines)
            n_want_sk = int(len(sorted_lines))
        else:
            cmask = (cand_sel >= g0) & (cand_sel < g1)
            c_ppos = np.flatnonzero(cmask)
            c_local = cand_sel[c_ppos] - g0
            c_is_base = c_ppos < k_sess
            c_res_ord = np.full(len(c_ppos), -1, dtype=np.int32)
            res_idx_in_c = np.flatnonzero(~c_is_base)
            if len(res_idx_in_c) > 0:
                c_res_ord[res_idx_in_c] = np.arange(len(res_idx_in_c), dtype=np.int32)
            order = np.argsort(c_local, kind="mergesort")
            sorted_lines = c_local[order].astype(np.int64)
            is_base_sorted = c_is_base[order]
            res_ord_sorted = c_res_ord[order]
            pkey_sorted = c_ppos[order].astype(np.int64)
            per_source_plan.append((pkey_sorted, sorted_lines))
            if rank == 0:
                np.save(lines_npy, sorted_lines)
                np.savez(meta_npz, is_base=is_base_sorted, res_order=res_ord_sorted, perm_key=pkey_sorted)
            n_want_sk = int(np.sum(is_base_sorted))

        tasks_all.append({
            **s,
            "ctok_path": ctok_out_path,
            "tok_json": tok_json,
            "tmp_dir": tmp_dir,
            "lines_npy": lines_npy,
            "meta_npz": meta_npz,
            "use_ht": use_ht,
            "cap_ht": cap_ht,
            "min_head": min_head,
            "n_univ": N_sess,
            "n_want": n_want_sk,
        })

    if use_ddp:
        dist.barrier()

    # LPT load-balance non-empty source tasks across DDP ranks by compressed source size
    rank_loads = [0] * world
    rank_tasks: list[list[dict]] = [[] for _ in range(world)]
    for t in sorted(tasks_all, key=lambda x: int(x["size_bytes"]), reverse=True):
        best_r = min(range(world), key=lambda r: rank_loads[r])
        rank_tasks[best_r].append(t)
        rank_loads[best_r] += int(t["size_bytes"]) if t["n_want"] > 0 else 1

    my_tasks = rank_tasks[rank]
    my_stats: list[dict] = []
    if my_tasks:
        if is_cpu_only or len(my_tasks) == 1:
            for t in my_tasks:
                my_stats.append(_encode_one_source_task(t))
        else:
            ctx = mp.get_context("spawn")
            n_workers = min(len(my_tasks), 4)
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

    all_stats.sort(key=lambda x: int(x["sk"]))
    tok_mmaps: list[np.ndarray] = []
    cat_mmaps: list[np.ndarray] = []
    if not use_ht:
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
    else:
        pkey_parts: list[np.ndarray] = []
        src_parts: list[np.ndarray] = []
        start_parts: list[np.ndarray] = []
        len_parts: list[np.ndarray] = []
        for sk in range(len(sources)):
            offs_sk = np.load(os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy"))
            pkeys_sk = np.load(os.path.join(tmp_dir, f"src_{sk:02d}.pkeys.npy"))
            u16_p = os.path.join(tmp_dir, f"src_{sk:02d}.u16")
            u8_p = os.path.join(tmp_dir, f"src_{sk:02d}.u8")
            if len(offs_sk) == 0:
                tok_mmaps.append(np.zeros(0, dtype=np.uint16))
                cat_mmaps.append(np.zeros(0, dtype=np.uint8))
                continue
            n_t = int(offs_sk[-1, 1])
            tok_mmaps.append(np.memmap(u16_p, dtype=np.uint16, mode="r", shape=(n_t,)))
            cat_mmaps.append(np.memmap(u8_p, dtype=np.uint8, mode="r", shape=(n_t,)))
            pkey_parts.append(pkeys_sk)
            src_parts.append(np.full(len(offs_sk), sk, dtype=np.int16))
            start_parts.append(offs_sk[:, 0])
            len_parts.append(offs_sk[:, 1] - offs_sk[:, 0])

        all_pkeys = np.concatenate(pkey_parts) if pkey_parts else np.zeros(0, dtype=np.int64)
        all_src = np.concatenate(src_parts) if src_parts else np.zeros(0, dtype=np.int16)
        all_start = np.concatenate(start_parts) if start_parts else np.zeros(0, dtype=np.int64)
        all_len = np.concatenate(len_parts) if len_parts else np.zeros(0, dtype=np.int64)
        ord_all = np.argsort(all_pkeys, kind="mergesort")
        stream_src = all_src[ord_all]
        stream_start = all_start[ord_all]
        stream_len = all_len[ord_all]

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
    }
    return ctok, ctok_out_path, stream, tmp_dir, prep_info
