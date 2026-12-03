"""Group B Data Efficiency, Selection, ArgDense Packing & OOS Calibration Pipeline for Inkling 2 Mini.

Pure-static training-time data pipeline (`0` test-time state updates, `0` external data, `0` dev access):
  1. Uniformly-stratified cross-(`--data` + `extra/`) `SystemBodyMacro` runtime discovery (covers both
     Python-head and MultiLang-tail trajectory regions without corpus-specific hardcoding).
  2. Lossless 32,768-vocab `CopyTikTok` BPE fitting + parallel pre-tokenization + 22-category `ToolArgsTokenTagger`
     (with `AtomicThinkMixin` fast path and empty-`{}` `<tool_args>` training demotion `cat=21`).
  3. Non-blocking `AsyncMetadataScanner` + `R1Safe` quality weighting (`q_r1_unsolved=0.65` on unsolved-only
     repos vs `res0_rel=0.16` on solved repos, `repo_alpha=0.35`, `dup_rel=0.25`) + repo-disjoint Split-A/Split-B
     holdout (`val_a_docs`, `val_b_docs`) and `hold_repos` exclusion for `ExtraShardPool`.
  4. `Best-of-K ArgDense` + `p_eof` multi-window sampling (`k=3, p_eof=0.10` in Stages 1-2 -> `k=1, p_eof=0.25`
     in Stage 3 cooldown) with `ctx_warmup <= T // 4` and exact canonical-2gram in-window antecedent retagging
     (`cat=7 -> cat=9` when no matching canonical 2-gram appears earlier in the window).
  5. Packed single-pass unseen-repo `<tool_args>` BPB evaluator & Split-B joint `(lm_head.weight, head_bias)`
     static `1/tau*` temperature calibrator.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import glob
import gzip
import json
import math
import multiprocessing as mp
import os
import queue
import re
import sys
import threading
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import atomic_tagger as AT
import bpe_buffer as BB
import lexical as LEX
import model as M
import source_bytes as SB
import work_split as WS

CANONICAL_SPECIALS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]

_REPO_PAT = re.compile(
    r"(?:git\s+clone\s+\S+/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
    r"|/workspace/([A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+|[A-Za-z0-9_.-]+)"
    r"|repo(?:sitory)?[\"'=:\s]+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))",
    re.IGNORECASE,
)


def fnv1a_u64(b: bytes) -> int:
    h = 0xCBF29CE484222325
    for x in b:
        h ^= x
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h if h != 0 else 1


def extract_repo_name_str(text: str) -> str:
    if not text:
        return ""
    m = _REPO_PAT.search(text[:16384])
    if not m:
        return ""
    raw = (m.group(1) or m.group(2) or m.group(3) or "").strip().strip("/.")
    if raw.endswith(".git"):
        raw = raw[:-4]
    return raw.lower()


# ==============================================================================
# 1. Source Pre-Tokenized Corpus Loader & Fast PyArrow Byte Decoder
# ==============================================================================
def load_source_tokens(data_dir: str):
    """Load pre-tokenized source `tokens.bin` (`uint32`) + `offsets.bin` (`int64[N, 2]`) if present."""
    tok_p = os.path.join(data_dir, "tokens.bin")
    off_p = os.path.join(data_dir, "offsets.bin")
    if os.path.isfile(tok_p) and os.path.isfile(off_p):
        toks = np.memmap(tok_p, dtype=np.uint32, mode="r")
        offs = np.memmap(off_p, dtype=np.int64, mode="r").reshape(-1, 2)
        return toks, offs
    idx_p = os.path.join(data_dir, "index.json")
    if os.path.isfile(idx_p):
        with open(idx_p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        tp = os.path.join(data_dir, meta.get("tokens_file", "tokens.bin"))
        op = os.path.join(data_dir, meta.get("offsets_file", "offsets.bin"))
        if os.path.isfile(tp) and os.path.isfile(op):
            tok_dt = np.uint16 if int(meta.get("vocab_size", 128256)) <= 65536 else np.uint32
            toks = np.memmap(tp, dtype=tok_dt, mode="r")
            offs = np.memmap(op, dtype=np.int64, mode="r").reshape(-1, 2)
            return toks, offs
    return None, None


class SourceDecoder:
    """Lossless fast byte decoder for 128K `tokenizer.json` `tokens.bin` shards using `PackedBytes`."""

    def __init__(self, tok_path: str):
        from tokenizers import Tokenizer
        resolved = M.resolve_tokenizer_path(tok_path)
        self.tok = Tokenizer.from_file(resolved)
        vsz = int(self.tok.get_vocab_size(with_added_tokens=True))
        pieces = [b""] * max(vsz, 128256)
        # Reconstruct exact byte pieces via GPT-2 byte-level unicode inverse map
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
        u2b = {chr(c): b for b, c in zip(bs, cs)}
        vocab = self.tok.get_vocab(with_added_tokens=True)
        added = set()
        try:
            added = set(self.tok.get_added_tokens_decoder().keys())
        except Exception:
            added = set()
        for tok_str, tid in vocab.items():
            if 0 <= tid < len(pieces):
                if tid in added or (tok_str.startswith("<") and tok_str.endswith(">")):
                    pieces[tid] = tok_str.encode("utf-8")
                else:
                    try:
                        pieces[tid] = bytes(u2b[ch] for ch in tok_str)
                    except KeyError:
                        pieces[tid] = tok_str.encode("utf-8")
        self.bos_id = vocab.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = vocab.get("<|end_of_text|>", M.EOS_ID)
        self.packed = SB.PackedBytes(pieces)

    def decode_body(self, src_toks: np.ndarray, lo: int, hi: int) -> tuple[str, bool, bool]:
        if hi <= lo:
            return "", False, False
        has_bos = int(src_toks[lo]) == self.bos_id
        has_eos = int(src_toks[hi - 1]) == self.eos_id
        b_lo = lo + (1 if has_bos else 0)
        b_hi = hi - (1 if has_eos else 0)
        if b_hi <= b_lo:
            return "", has_bos, has_eos
        return self.packed.text(src_toks[b_lo:b_hi]), has_bos, has_eos


def iter_jsonl_texts(data_dir: str, max_docs: int = 0):
    """Fallback iterator over `.jsonl` / `.jsonl.gz` files in `data_dir` (when `tokens.bin` is absent)."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.jsonl*")))
    cnt = 0
    for fp in files:
        opener = gzip.open if fp.endswith(".gz") else open
        with opener(fp, "rt", encoding="utf-8", errors="replace") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                tx = obj.get("text") if isinstance(obj, dict) else None
                if not tx and isinstance(obj, dict) and "messages" in obj:
                    parts = []
                    for m in obj["messages"]:
                        r = m.get("role", "user")
                        c = m.get("content", "")
                        parts.append(f"<|start_header_id|>{r}<|end_header_id|>\n{c}<|eot_id|>")
                    tx = "".join(parts)
                if tx:
                    if tx.startswith("<|begin_of_text|>"):
                        tx = tx[len("<|begin_of_text|>"):]
                    if tx.endswith("<|end_of_text|>"):
                        tx = tx[:-len("<|end_of_text|>")]
                    yield tx, obj
                    cnt += 1
                    if 0 < max_docs <= cnt:
                        return


# ==============================================================================
# 2. 22-Category `ToolArgsTokenTagger` (with `AtomicThinkMixin` Fast Path)
# ==============================================================================
CAT_MASKED = 31


class _BaseToolArgsTokenTagger:
    """Exact byte-offset role/span tagger for OpenHands agent trajectories (`cats` in `0..21`, `31` = masked).

    Categories (`AtomicThinkMixin` + `IT-AntecedentDamp`):
      0,10,11: uncopied tool/context dead (`k_intra == 1, 2, >=3`)
      1: system header/body (`w = w_sys`)
      2: user prompt (`w = w_user`)
      3: `<think>...</think>` reasoning body (`w = w_think`)
      4: assistant reply text (`w = w_reply`)
      5: `<tool_call>` wrapper & tool name (`w = w_call`)
      6: `<tool_args>` non-copied / structural JSON token (`w = w_args_struct`)
      7: `<tool_args>` canonical-2gram antecedent-backed token (`w = w_args_copy`)
      8,12,13: causal First+Nearest antecedent `copy_src` (`k_intra == 1, 2, >=3`)
      9: `<tool_args>` window-retagged novel token (`cat=7` whose antecedent fell outside window, `w = w_args_novel`)
     14..17: damped spurious hindsight `copy_src` from `tool_dead` / `think_dead`
     21: empty-`{}` `<tool_args>` token during training (`w = w_args_empty`; kept `6` in OOS eval)
     31: masked / warmup / pad / boundary token (`w = 0.0`)
    """

    def __init__(self, tok: M.CopyTikTok):
        self.tok = tok
        self.pb = tok.pb
        self.pb_lens = np.array([len(b) for b in tok.pb], dtype=np.int32)
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tuple(tok.encode("assistant"))
        self.user_ids = tuple(tok.encode("user"))
        self.sys_ids = tuple(tok.encode("system"))
        phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, len(tok.pb))
        self.phi_arr = phi_train
        self.bij_lut = bij_lut
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)
        self.canon_rep = self.canon_lut
        self.conj_stats = conj_stats
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) > 0
        )

    @staticmethod
    def _match_role(ids: np.ndarray, sh_pos: int, role_ids: tuple, eh_id: int) -> bool:
        rl = len(role_ids)
        end_r = sh_pos + 1 + rl
        if end_r >= len(ids) or int(ids[end_r]) != eh_id:
            return False
        for k, rid in enumerate(role_ids):
            if int(ids[sh_pos + 1 + k]) != rid:
                return False
        return True

    def _mark_antecedent_2grams_(self, ids_no_eos: np.ndarray, full_cat: np.ndarray) -> None:
        """Upgrade `cat == 6` `<tool_args>` tokens to `cat == 7` when canonical 2-gram appeared earlier in session."""
        arg_pos = np.flatnonzero(full_cat == 6)
        if len(arg_pos) == 0 or len(ids_no_eos) < 2:
            return
        cr = self.canon_rep
        c_ids = cr[np.clip(ids_no_eos, 0, len(cr) - 1)]
        bg = (c_ids[:-1] << 16) | c_ids[1:]
        seen = set()
        ap_idx = 0
        n_ap = len(arg_pos)
        cur_ap = int(arg_pos[0])
        for pos in range(1, len(ids_no_eos)):
            while ap_idx < n_ap and cur_ap < pos:
                ap_idx += 1
                if ap_idx < n_ap:
                    cur_ap = int(arg_pos[ap_idx])
            if ap_idx < n_ap and pos == cur_ap:
                if int(bg[pos - 1]) in seen:
                    full_cat[pos] = 7
            seen.add(int(bg[pos - 1]))

    def tag_session_slice(
        self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, demote_empty_args: bool = False
    ) -> np.ndarray:
        out = super_tag_fallback(self, ids_no_eos, c_lo, c_hi, demote_empty_args=demote_empty_args)
        return out


def super_tag_fallback(
    tagger: _BaseToolArgsTokenTagger,
    ids_no_eos: np.ndarray,
    c_lo: int,
    c_hi: int,
    demote_empty_args: bool = False,
) -> np.ndarray:
    out_len = max(0, c_hi - c_lo)
    if out_len == 0:
        return np.zeros(0, dtype=np.uint8)
    n_ids = len(ids_no_eos)
    if not tagger.enabled or n_ids == 0:
        return np.full(out_len, 4, dtype=np.uint8)
    full_cat = np.ones(max(n_ids, c_hi), dtype=np.uint8)
    sh_positions = np.flatnonzero(ids_no_eos == tagger.sh_id)
    eots = np.flatnonzero(ids_no_eos == tagger.eot_id)
    eot_ptr = 0
    pb = tagger.pb
    pb_lens = tagger.pb_lens
    for p in sh_positions:
        p = int(p)
        if tagger._match_role(ids_no_eos, p, tagger.asst_ids, tagger.eh_id):
            c_start = p + 2 + len(tagger.asst_ids)
            full_cat[p:min(c_start, len(full_cat))] = 2
            while eot_ptr < len(eots) and int(eots[eot_ptr]) < c_start:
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
            loc = np.full(q - c_start + 1, 4, dtype=np.uint8)
            if has_eot:
                loc[-1] = 8
            if body_end > c_start:
                seg_ids = ids_no_eos[c_start:body_end]
                raw_b = b"".join(pb[int(t)] for t in seg_ids)
                offs = np.zeros(len(seg_ids) + 1, dtype=np.int64)
                np.cumsum(pb_lens[seg_ids], out=offs[1:])
                starts, ends = offs[:-1], offs[1:]
                for m in AT.THINK_B.finditer(raw_b):
                    s_b, e_b = m.span()
                    loc[(ends > s_b) & (starts < e_b)] = 3
                for m in AT.TOOL_B.finditer(raw_b):
                    s_b, e_b = m.span()
                    loc[(ends > s_b) & (starts < e_b)] = 5
                for m in AT.ARGS_B.finditer(raw_b):
                    s_b, e_b = m.span(1)
                    inner = raw_b[s_b:e_b].strip()
                    is_empty = demote_empty_args and (inner == b"{}")
                    loc[(ends > s_b) & (starts < e_b)] = 21 if is_empty else 6
            full_cat[c_start:q + 1] = loc
    tagger._mark_antecedent_2grams_(ids_no_eos, full_cat)
    return full_cat[c_lo:c_hi]


class ToolArgsTokenTagger(AT.AtomicThinkMixin, _BaseToolArgsTokenTagger):
    """Fast `AtomicThinkMixin`-accelerated role/args tagger with exact 2-gram antecedent upgrade (`6 -> 7`)."""

    def tag_session_slice(
        self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, demote_empty_args: bool = False
    ) -> np.ndarray:
        n_ids = len(ids_no_eos)
        if c_hi <= c_lo or n_ids == 0:
            return np.zeros(max(0, c_hi - c_lo), dtype=np.uint8)
        # Run AtomicThinkMixin on full session `[0 : n_ids]` so antecedent 2-grams see all prior context
        base_full = super().tag_session_slice(ids_no_eos, 0, n_ids, demote_empty_args=demote_empty_args)
        # Ensure non-assistant context is `1` (AtomicThinkMixin initializes background to `0`)
        bg_mask = base_full == 0
        if bg_mask.any():
            base_full = base_full.copy()
            base_full[bg_mask] = 1
        self._mark_antecedent_2grams_(ids_no_eos, base_full)
        if c_hi <= len(base_full):
            return base_full[c_lo:c_hi]
        out = np.ones(c_hi - c_lo, dtype=np.uint8)
        valid = max(0, len(base_full) - c_lo)
        if valid > 0:
            out[:valid] = base_full[c_lo:c_lo + valid]
        return out


# ==============================================================================
# 3. Uniform Cross-(`train` + `extra`) `SystemBodyMacro` Discovery & BPE Fit
# ==============================================================================
def extract_system_body(text: str) -> str | None:
    sh = M.SYSTEM_HEADER
    idx = text.find(sh)
    if idx < 0 or idx > 64:
        return None
    b_lo = idx + len(sh)
    eot = text.find("<|eot_id|>", b_lo)
    if eot < 0:
        return None
    body = text[b_lo:eot]
    if len(body) < 256 or len(body) > 32768:
        return None
    for sp in CANONICAL_SPECIALS:
        if sp in body:
            return None
    return body


def discover_system_body_macros(
    data_dir: str,
    src_toks: np.ndarray | None,
    src_offs: np.ndarray | None,
    dec: SourceDecoder | None,
    extra_dir: str = "",
    max_macros: int = 8,
    min_hits: int = 4,
    probe_docs: int = 640,
) -> list[str]:
    """Uniformly probe full `--data` (covering both Python head and MultiLang tail) + `extra/` for recurring system bodies."""
    if max_macros <= 0:
        return []
    ctr: collections.Counter[str] = collections.Counter()
    if src_toks is not None and src_offs is not None and dec is not None and len(src_offs) > 0:
        n_docs = len(src_offs)
        step = max(1, n_docs // max(1, probe_docs))
        idxs = list(range(0, n_docs, step))[:probe_docs]
        for i in idxs:
            lo, hi = int(src_offs[i, 0]), int(src_offs[i, 1])
            if hi - lo < 64:
                continue
            head_hi = min(hi, lo + 4096)
            txt, _, _ = dec.decode_body(src_toks, lo, head_hi)
            sb = extract_system_body(txt)
            if sb is not None:
                ctr[sb] += 1
    else:
        all_tx = [tx for tx, _ in iter_jsonl_texts(data_dir, max_docs=max(probe_docs * 2, 512))]
        if all_tx:
            step = max(1, len(all_tx) // max(1, probe_docs))
            for tx in all_tx[::step][:probe_docs]:
                sb = extract_system_body(tx[:16384])
                if sb is not None:
                    ctr[sb] += 1

    if extra_dir and os.path.isdir(extra_dir):
        for gz_p in sorted(glob.glob(os.path.join(extra_dir, "*", "sessions.jsonl.gz"))):
            try:
                with gzip.open(gz_p, "rt", encoding="utf-8", errors="replace") as f:
                    for k_ln, ln in enumerate(f):
                        if k_ln >= 48:
                            break
                        obj = json.loads(ln)
                        tx = (obj.get("text") or "")[:16384]
                        if tx.startswith("<|begin_of_text|>"):
                            tx = tx[len("<|begin_of_text|>"):]
                        sb = extract_system_body(tx)
                        if sb is not None:
                            ctr[sb] += 1
            except Exception:
                continue

    macros = [sb for sb, cnt in ctr.most_common(max_macros) if cnt >= min_hits]
    return macros


def fit_copy_tiktok(
    data_dir: str,
    vocab_size: int,
    seed: int,
    src_toks: np.ndarray | None,
    src_offs: np.ndarray | None,
    dec: SourceDecoder | None,
    system_bodies: list[str],
    fit_docs: int = 2400,
    max_chars_per_doc: int = 24576,
    return_samples: bool = False,
    strip_sys_bodies_in_bpe: bool = False,
):
    """Fit lossless 32,768-vocab `CopyTikTok` BPE on uniformly sampled `--data` texts (`strip_sys_bodies_in_bpe=False` keeps full tool-schema stats)."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    rng = np.random.default_rng(seed + 17)
    samples: list[str] = []
    if src_toks is not None and src_offs is not None and dec is not None and len(src_offs) > 0:
        n_docs = len(src_offs)
        k_take = min(n_docs, fit_docs)
        chosen = np.sort(rng.choice(n_docs, size=k_take, replace=False))
        for idx in chosen:
            lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            if hi - lo < 16:
                continue
            if hi - lo <= 8192:
                tx, _, _ = dec.decode_body(src_toks, lo, hi)
            else:
                h_tx, _, _ = dec.decode_body(src_toks, lo, lo + 4096)
                t_tx, _, _ = dec.decode_body(src_toks, hi - 4096, hi)
                tx = h_tx + "\n" + t_tx
            if len(tx) > max_chars_per_doc:
                half_c = max_chars_per_doc // 2
                tx = tx[:half_c] + "\n" + tx[-half_c:]
            samples.append(tx)
    else:
        for tx, _ in iter_jsonl_texts(data_dir, max_docs=fit_docs):
            if len(tx) > max_chars_per_doc:
                half_c = max_chars_per_doc // 2
                tx = tx[:half_c] + "\n" + tx[-half_c:]
            samples.append(tx)

    raw_profile_samples = samples[:256]

    # Keep system bodies during BPE merge fitting by default (`strip_sys_bodies_in_bpe=False`) so tool-schema merges
    # stay natural, while still stripping special control markers and compressing `system_bodies` at encode time.
    chunks: list[str] = []
    for tx in samples:
        sc = tx
        if strip_sys_bodies_in_bpe:
            for sb in system_bodies:
                if sb in sc:
                    sc = sc.replace(sb, "\n")
        for st in CANONICAL_SPECIALS:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])

    n_specials = len(CANONICAL_SPECIALS) + len(system_bodies)
    bpe_target = max(256, int(vocab_size) - n_specials)

    tok_hf = Tokenizer(models.BPE())
    tok_hf.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(M.ISO_HOMO_COPY_BPE_PAT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok_hf.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=bpe_target,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok_hf.train_from_iterator(chunks if chunks else ["def f(x):\n    return x\n"], trainer=trainer)

    # Extract exact byte pieces in BPE merge order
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
    u2b = {chr(c): b for b, c in zip(bs, cs)}

    rt = json.loads(tok_hf.to_str())
    mergeable_ranks: dict[bytes, int] = {bytes([b_val]): b_val for b_val in range(256)}
    nxt_rank = 256
    for m_pair in rt["model"]["merges"]:
        if nxt_rank >= bpe_target:
            break
        a_s, b_s = m_pair if isinstance(m_pair, (list, tuple)) else m_pair.split(" ")
        ab = bytes(u2b[ch] for ch in a_s) + bytes(u2b[ch] for ch in b_s)
        if ab and ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt_rank
            nxt_rank += 1

    special_tokens: dict[str, int] = {}
    cur_sp = nxt_rank
    for sp in CANONICAL_SPECIALS:
        special_tokens[sp] = cur_sp
        cur_sp += 1
    sys_body_map: dict[str, int] = {}
    for sb in system_bodies:
        sys_body_map[sb] = cur_sp
        cur_sp += 1

    vocab_final = min(max(int(vocab_size), cur_sp), 65535)
    bos_id = special_tokens["<|begin_of_text|>"]
    eos_id = special_tokens["<|end_of_text|>"]

    ctok = M.CopyTikTok(
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
        vocab_size=vocab_final,
        bos_id=bos_id,
        eos_id=eos_id,
        system_bodies=sys_body_map,
    )
    # Self-check lossless roundtrip + offsets on tricky unicode/tool_call strings
    test_s = (
        f"{M.SYSTEM_HEADER}{system_bodies[0] if system_bodies else 'sys'}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n<think>ok</think>\n"
        '<tool_call>{"name": "bash", "arguments": {"cmd": "echo \\"hi\\n\\" 🚀"}}</tool_call><|eot_id|>'
    )
    ids_chk = ctok.encode(test_s)
    assert ctok.decode(ids_chk) == test_s, "CopyTikTok roundtrip self-check failed!"
    assert len(ctok.token_offsets(test_s)) == len(ids_chk), "CopyTikTok offsets self-check failed!"
    if return_samples:
        return ctok, raw_profile_samples
    return ctok


# ==============================================================================
# 4. Parallel Pre-Tokenization + Intrinsic Metadata + Async JSONL Scanner
# ==============================================================================
_MP_STATE: dict = {}


def _init_tok_worker(tok_json_path: str, src_tok_path: str, src_off_path: str, src_tok_dtype: str, hf_tok_path: str):
    ctok = M.CopyTikTok.load(tok_json_path)
    tagger = ToolArgsTokenTagger(ctok)
    enc_fn = BB.worker_encoder(ctok)
    dec = SourceDecoder(hf_tok_path) if src_tok_path else None
    src_toks = np.memmap(src_tok_path, dtype=np.dtype(src_tok_dtype), mode="r") if src_tok_path else None
    src_offs = np.memmap(src_off_path, dtype=np.int64, mode="r").reshape(-1, 2) if src_off_path else None
    _MP_STATE.update(ctok=ctok, tagger=tagger, enc_fn=enc_fn, dec=dec, src_toks=src_toks, src_offs=src_offs)


def _run_tok_shard(task):
    w_id, doc_indices, raw_texts, out_prefix = task
    ctok: M.CopyTikTok = _MP_STATE["ctok"]
    tagger: ToolArgsTokenTagger = _MP_STATE["tagger"]
    enc_fn = _MP_STATE["enc_fn"]
    dec: SourceDecoder = _MP_STATE["dec"]
    src_toks = _MP_STATE["src_toks"]
    src_offs = _MP_STATE["src_offs"]

    bos_id = ctok.bos_id
    eos_id = ctok.eos_id
    u16_ok = len(ctok.pb) <= 65536
    tok_dt = np.uint16 if u16_ok else np.uint32

    tok_file = f"{out_prefix}.w{w_id}.tok.bin"
    cat_file = f"{out_prefix}.w{w_id}.cat.bin"
    n_docs = len(doc_indices)
    offs_loc = np.zeros((n_docs, 2), dtype=np.int64)
    repo_hashes = np.zeros(n_docs, dtype=np.uint64)
    prompt_hashes = np.zeros(n_docs, dtype=np.uint64)
    arg_tok_cnts = np.zeros(n_docs, dtype=np.int32)

    cursor = 0
    with open(tok_file, "wb") as ft, open(cat_file, "wb") as fc:
        for k_i, d_idx in enumerate(doc_indices):
            if raw_texts is not None:
                txt = raw_texts[k_i]
            else:
                lo, hi = int(src_offs[d_idx, 0]), int(src_offs[d_idx, 1])
                txt, _, _ = dec.decode_body(src_toks, lo, hi)
            rp = extract_repo_name_str(txt)
            repo_hashes[k_i] = fnv1a_u64(rp.encode("utf-8")) if rp else (np.uint64(d_idx + 1) | np.uint64(1 << 62))
            # Hash user prompt (first non-system header turn) for duplicate-prompt guarding
            u_idx = txt.find("<|start_header_id|>user<|end_header_id|>")
            if u_idx >= 0:
                u_end = txt.find("<|eot_id|>", u_idx + 40)
                p_slice = txt[u_idx:u_end if u_end > u_idx else u_idx + 2048]
            else:
                p_slice = txt[:1024]
            prompt_hashes[k_i] = fnv1a_u64(p_slice.strip().encode("utf-8", errors="ignore"))

            body_ids = enc_fn(txt)
            n_b = len(body_ids)
            ids_no_eos = np.empty(n_b + 1, dtype=np.int64)
            ids_no_eos[0] = bos_id
            ids_no_eos[1:] = body_ids
            cats_no_eos = tagger.tag_session_slice(ids_no_eos, 0, len(ids_no_eos), demote_empty_args=True)

            doc_tok = np.empty(n_b + 2, dtype=tok_dt)
            doc_tok[:-1] = ids_no_eos
            doc_tok[-1] = eos_id
            doc_cat = np.full(n_b + 2, CAT_MASKED, dtype=np.uint8)
            doc_cat[:-1] = cats_no_eos

            ft.write(doc_tok.tobytes())
            fc.write(doc_cat.tobytes())
            offs_loc[k_i, 0] = cursor
            cursor += len(doc_tok)
            offs_loc[k_i, 1] = cursor
            arg_tok_cnts[k_i] = int(((doc_cat == 6) | (doc_cat == 7)).sum())

    return w_id, tok_file, cat_file, offs_loc, repo_hashes, prompt_hashes, arg_tok_cnts


def build_pretokenized_corpus(
    data_dir: str,
    tok_json_path: str,
    ctok: M.CopyTikTok,
    shm_prefix: str,
    hf_tok_path: str = "/data/tokenizer/tokenizer.json",
    max_docs: int = 0,
    num_workers: int = 0,
):
    """Encode `--data` in parallel with `CopyTikTok` + `ToolArgsTokenTagger` into flat memmap binaries."""
    src_toks, src_offs = load_source_tokens(data_dir)
    u16_ok = len(ctok.pb) <= 65536
    tok_dt = np.uint16 if u16_ok else np.uint32

    if src_toks is not None and src_offs is not None:
        n_total = len(src_offs) if max_docs <= 0 else min(len(src_offs), max_docs)
        indices = np.arange(n_total, dtype=np.int64)
        src_tok_path = os.path.join(data_dir, "tokens.bin")
        src_off_path = os.path.join(data_dir, "offsets.bin")
        if not os.path.isfile(src_tok_path):
            with open(os.path.join(data_dir, "index.json"), "r", encoding="utf-8") as f:
                im = json.load(f)
            src_tok_path = os.path.join(data_dir, im["tokens_file"])
            src_off_path = os.path.join(data_dir, im["offsets_file"])
        raw_all = None
    else:
        raw_all = []
        raw_meta = []
        for tx, obj in iter_jsonl_texts(data_dir, max_docs=max_docs):
            raw_all.append(tx)
            raw_meta.append(obj if isinstance(obj, dict) else {})
        n_total = len(raw_all)
        indices = np.arange(n_total, dtype=np.int64)
        src_tok_path = ""
        src_off_path = ""

    if n_total == 0:
        raise RuntimeError(f"No training documents found in {data_dir}")

    nw = num_workers if num_workers > 0 else min(24, max(1, (os.cpu_count() or 8) // 2), n_total)
    if raw_all is None and nw > 1:
        bounds = WS.token_bounds(src_offs, indices, nw)
    else:
        bounds = np.linspace(0, n_total, nw + 1, dtype=np.int64)

    tasks = []
    for w in range(nw):
        b0, b1 = int(bounds[w]), int(bounds[w + 1])
        if b1 <= b0:
            continue
        sub_idx = indices[b0:b1].tolist()
        sub_raw = raw_all[b0:b1] if raw_all is not None else None
        tasks.append((w, sub_idx, sub_raw, shm_prefix))

    if len(tasks) == 1:
        _init_tok_worker(
            tok_json_path,
            src_tok_path,
            src_off_path,
            str(src_toks.dtype) if src_toks is not None else "uint32",
            hf_tok_path,
        )
        results = [_run_tok_shard(tasks[0])]
    else:
        ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
        with cf.ProcessPoolExecutor(
            max_workers=len(tasks),
            mp_context=ctx,
            initializer=_init_tok_worker,
            initargs=(
                tok_json_path,
                src_tok_path,
                src_off_path,
                str(src_toks.dtype) if src_toks is not None else "uint32",
                hf_tok_path,
            ),
        ) as ex:
            results = list(ex.map(_run_tok_shard, tasks))
    results.sort(key=lambda r: r[0])

    tok_main = f"{shm_prefix}.tok.bin"
    cat_main = f"{shm_prefix}.cat.bin"
    off_main = f"{shm_prefix}.off.npy"
    all_offs = np.zeros((n_total, 2), dtype=np.int64)
    repo_hashes = np.zeros(n_total, dtype=np.uint64)
    prompt_hashes = np.zeros(n_total, dtype=np.uint64)
    arg_cnts = np.zeros(n_total, dtype=np.int32)

    doc_cur = 0
    tok_cur = 0
    with open(tok_main, "wb") as ft_out, open(cat_main, "wb") as fc_out:
        for _, tf, cf_p, o_loc, rh, ph, ac in results:
            nd = len(o_loc)
            all_offs[doc_cur:doc_cur + nd] = o_loc + tok_cur
            repo_hashes[doc_cur:doc_cur + nd] = rh
            prompt_hashes[doc_cur:doc_cur + nd] = ph
            arg_cnts[doc_cur:doc_cur + nd] = ac
            tok_cur += int(o_loc[-1, 1]) if nd > 0 else 0
            doc_cur += nd
            with open(tf, "rb") as f_in:
                while True:
                    buf = f_in.read(16 << 20)
                    if not buf:
                        break
                    ft_out.write(buf)
            with open(cf_p, "rb") as f_in:
                while True:
                    buf = f_in.read(16 << 20)
                    if not buf:
                        break
                    fc_out.write(buf)
            for p_rm in (tf, cf_p):
                try:
                    os.remove(p_rm)
                except OSError:
                    pass

    np.save(off_main, all_offs)
    intrinsic_meta = {
        "repo_hashes": repo_hashes,
        "prompt_hashes": prompt_hashes,
        "arg_cnts": arg_cnts,
        "resolved": np.full(n_total, -1, dtype=np.int8),
        "repo_keys": [""] * n_total,
    }
    return tok_main, cat_main, off_main, tok_dt, intrinsic_meta


def _scan_jsonl_meta_worker(gz_path: str, max_docs: int, out_q):
    """Background reader extracting `(resolved, repo_key)` from `sessions.jsonl.gz` without blocking step 1."""
    t0 = time.perf_counter()
    try:
        res_list = []
        repo_list = []
        # Fast regex extract avoids full JSON decoding of multi-hundred-KB `"text"` fields!
        res_pat = re.compile(r'"resolved"\s*:\s*(true|false|1|0|-1|null)', re.IGNORECASE)
        rk_pat = re.compile(r'"(?:repo_key|repo|instance_id)"\s*:\s*"([^"]{1,160})"')
        opener = gzip.open if gz_path.endswith(".gz") else open
        with opener(gz_path, "rt", encoding="utf-8", errors="replace") as f:
            for i, ln in enumerate(f):
                if 0 < max_docs <= i:
                    break
                head_s = ln[:512]
                tail_s = ln[-512:] if len(ln) > 512 else ""
                probe = head_s + " " + tail_s
                mr = res_pat.search(probe)
                if mr:
                    v = mr.group(1).lower()
                    rv = 1 if v in ("true", "1") else (0 if v in ("false", "0") else -1)
                else:
                    rv = -1
                mk = rk_pat.search(probe)
                rk = mk.group(1).strip().lower() if mk else ""
                if rk and "__" in rk and "/" not in rk:
                    # Normalize SWE-bench style `owner__repo-1234` -> `owner/repo`
                    parts = rk.split("__", 1)
                    repo_tail = re.sub(r"-\d+$", "", parts[1])
                    rk = f"{parts[0]}/{repo_tail}"
                res_list.append(rv)
                repo_list.append(rk)
        out_q.put(("ok", np.array(res_list, dtype=np.int8), repo_list, time.perf_counter() - t0))
    except BaseException as e:
        out_q.put(("err", None, repr(e), time.perf_counter() - t0))


class AsyncMetadataScanner:
    """Non-blocking background scanner for `sessions.jsonl.gz` (`resolved`, `repo_key`)."""

    def __init__(self, data_dir: str, max_docs: int = 0):
        self.proc = None
        self.q = None
        self.done = False
        self.cached = None
        gz_p = os.path.join(data_dir, "sessions.jsonl.gz")
        if not os.path.isfile(gz_p):
            cands = sorted(glob.glob(os.path.join(data_dir, "*.jsonl*")))
            gz_p = cands[0] if cands else ""
        if gz_p and os.path.isfile(gz_p):
            ctx = mp.get_context("spawn")
            self.q = ctx.Queue(maxsize=2)
            self.proc = ctx.Process(target=_scan_jsonl_meta_worker, args=(gz_p, max_docs, self.q), daemon=True)
            self.proc.start()
        else:
            self.done = True
            self.cached = (None, 0.0, "no_jsonl")

    def try_join(self, max_wait_s: float = 0.25, force_kill: bool = False):
        if self.done:
            return self.cached
        if self.q is not None:
            try:
                status, res_arr, repo_or_err, dt = self.q.get(timeout=max(0.0, float(max_wait_s)))
                self.done = True
                if self.proc is not None:
                    self.proc.join(timeout=0.2)
                if status == "ok":
                    self.cached = ({"resolved": res_arr, "repo_keys": repo_or_err}, float(dt), None)
                else:
                    self.cached = (None, float(dt), str(repo_or_err))
                return self.cached
            except queue.Empty:
                pass
        if self.proc is not None and not self.proc.is_alive():
            self.done = True
            self.cached = (None, 0.0, f"exit_{self.proc.exitcode}")
            return self.cached
        if force_kill and self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.join(timeout=0.5)
            except Exception:
                pass
            self.done = True
            self.cached = (None, 0.0, "killed")
            return self.cached
        return None, 0.0, "running"


# ==============================================================================
# 5. Repo-Disjoint Split-A / Split-B Holdout & `R1Safe` Quality Selection
# ==============================================================================
def merge_meta(intrinsic: dict, scanned: dict | None) -> dict:
    n = len(intrinsic["repo_hashes"])
    out = {
        "repo_hashes": intrinsic["repo_hashes"].copy(),
        "prompt_hashes": intrinsic["prompt_hashes"].copy(),
        "arg_cnts": intrinsic["arg_cnts"].copy(),
        "resolved": intrinsic["resolved"].copy(),
        "repo_keys": list(intrinsic["repo_keys"]),
    }
    if scanned is not None:
        sr = scanned["resolved"]
        sk = scanned["repo_keys"]
        m = min(n, len(sr))
        out["resolved"][:m] = sr[:m]
        for i in range(min(n, len(sk))):
            rk = sk[i]
            if rk:
                out["repo_keys"][i] = rk
                out["repo_hashes"][i] = np.uint64(fnv1a_u64(rk.encode("utf-8")))
    return out


def split_repo_disjoint_holdouts(
    offs: np.ndarray,
    meta: dict,
    k_val_a: int,
    k_val_b: int,
    seed: int,
    seq_len: int,
):
    """Select repo-disjoint AND prompt-disjoint `val_a_docs` (Split-A) and `val_b_docs` (Split-B) from `--data`.

    Every session sharing a `repo_hash` or `prompt_hash` with `val_a_docs` or `val_b_docs` is placed into
    `train_excl_set`, and all holdout repo strings (`owner/repo` and `owner__repo`) are returned in `hold_repos`
    so `ExtraShardPool` excludes them as well (`0` cross-split repo leakage).
    """
    n_docs = len(offs)
    if (k_val_a + k_val_b) <= 0 or n_docs < 16:
        return [], [], set(), set()

    r_hashes = meta["repo_hashes"]
    p_hashes = meta["prompt_hashes"]
    arg_cnts = meta["arg_cnts"]
    repo_keys = meta["repo_keys"]
    lengths = offs[:, 1] - offs[:, 0]

    by_repo: dict[int, list[int]] = collections.defaultdict(list)
    for idx in range(n_docs):
        if lengths[idx] >= 64 and arg_cnts[idx] >= 4:
            by_repo[int(r_hashes[idx])].append(idx)

    # Prefer small/medium repos (`<= 4` sessions) so excluding whole repos preserves >99% of training data
    cand_repos = [rh for rh, dlist in by_repo.items() if 1 <= len(dlist) <= 4]
    if len(cand_repos) < (k_val_a + k_val_b):
        cand_repos = list(by_repo.keys())
    rng = np.random.default_rng(seed + 9001)
    cand_repos.sort()
    rng.shuffle(cand_repos)

    val_a_docs: list[int] = []
    val_b_docs: list[int] = []
    hold_repo_hashes: set[int] = set()
    for rh in cand_repos:
        dlist = by_repo[rh]
        # Take 1 representative doc per holdout repo for maximum repo diversity per eval token
        rep_doc = sorted(dlist, key=lambda d: (abs(int(lengths[d]) - min(seq_len, 16384)), d))[0]
        if len(val_a_docs) < k_val_a:
            val_a_docs.append(int(rep_doc))
            hold_repo_hashes.add(rh)
        elif len(val_b_docs) < k_val_b:
            val_b_docs.append(int(rep_doc))
            hold_repo_hashes.add(rh)
        if len(val_a_docs) >= k_val_a and len(val_b_docs) >= k_val_b:
            break

    hold_prompt_hashes = {int(p_hashes[d]) for d in range(n_docs) if int(r_hashes[d]) in hold_repo_hashes}
    train_excl_set: set[int] = set()
    hold_repos_str: set[str] = set()
    for d in range(n_docs):
        if int(r_hashes[d]) in hold_repo_hashes or int(p_hashes[d]) in hold_prompt_hashes:
            train_excl_set.add(int(d))
            rk = repo_keys[d]
            if rk:
                hold_repos_str.add(rk.lower())
                hold_repos_str.add(rk.lower().replace("/", "__"))
                hold_repos_str.add(rk.lower().replace("__", "/"))

    val_a_docs.sort()
    val_b_docs.sort()
    return val_a_docs, val_b_docs, train_excl_set, hold_repos_str


def compute_r1safe_selection_plan(
    offs: np.ndarray,
    meta: dict,
    excl_set: set[int],
    repo_alpha: float = 0.50,
    res0_rel: float = 0.12,
    q_r1_unsolved: float = 0.65,
    dup_rel: float = 0.25,
    zero_arg_rel: float = 0.20,
):
    """Compute per-document inclusion probabilities `p_inc` (`R1Safe` quality + `repo^-alpha` diversity)."""
    n_docs = len(offs)
    r_hashes = meta["repo_hashes"]
    p_hashes = meta["prompt_hashes"]
    arg_cnts = meta["arg_cnts"]
    resolved = meta["resolved"]
    lengths = offs[:, 1] - offs[:, 0]

    repo_cnt = collections.Counter()
    repo_has_res1 = set()
    prompt_cnt = collections.Counter()
    for i in range(n_docs):
        if i in excl_set or lengths[i] < 16:
            continue
        rh = int(r_hashes[i])
        repo_cnt[rh] += 1
        if int(resolved[i]) == 1:
            repo_has_res1.add(rh)
        prompt_cnt[int(p_hashes[i])] += 1

    p_inc = np.zeros(n_docs, dtype=np.float64)
    repo_ids = np.zeros(n_docs, dtype=np.int64)
    for i in range(n_docs):
        rh = int(r_hashes[i])
        repo_ids[i] = rh & 0x7FFFFFFFFFFFFFFF
        if i in excl_set or lengths[i] < 16:
            p_inc[i] = 0.0
            continue
        w = 1.0
        rc = max(1, repo_cnt[rh])
        if repo_alpha > 0.0 and rc > 1:
            w *= rc ** (-float(repo_alpha))
        res_i = int(resolved[i])
        if res_i == 0:
            # R1Safe: only aggressively downweight unsolved trajectories if the same repo has solved trajectories!
            w *= float(res0_rel) if (rh in repo_has_res1) else float(q_r1_unsolved)
        pc = prompt_cnt[int(p_hashes[i])]
        if pc > 1:
            w *= max(float(dup_rel), 1.0 / math.sqrt(float(pc)))
        if int(arg_cnts[i]) == 0:
            w *= float(zero_arg_rel)
        p_inc[i] = min(1.0, max(0.02, w))

    # Normalize so mean inclusion probability of eligible docs is ~0.78 (preserving full diversity across golden epochs)
    elig = p_inc > 0.0
    if elig.any():
        scale = min(1.35, 0.78 / max(1e-6, float(p_inc[elig].mean())))
        p_inc[elig] = np.clip(p_inc[elig] * scale, 0.02, 1.0)

    stats = {
        "n_total": int(n_docs),
        "n_elig": int(elig.sum()),
        "n_excl": int(len(excl_set)),
        "n_repos": int(len(repo_cnt)),
        "n_repos_res1": int(len(repo_has_res1)),
        "mean_p_inc": round(float(p_inc[elig].mean()) if elig.any() else 0.0, 4),
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Quasi-random golden-ratio `(phi)` deterministic per-epoch document sampler with repo-interleaved ordering."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, excl_set: set[int], seed: int = 42):
        self.p_inc = np.asarray(p_inc, dtype=np.float64)
        self.repo_ids = np.asarray(repo_ids, dtype=np.int64)
        self.excl_set = set(excl_set)
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.u0 = rng.random(len(self.p_inc))

    def build_epoch(self, ep_idx: int) -> np.ndarray:
        u = (self.u0 + (ep_idx + 1) * self.PHI) % 1.0
        keep = np.flatnonzero((u < self.p_inc) & (self.p_inc > 0.0))
        if len(keep) == 0:
            keep = np.flatnonzero(self.p_inc > 0.0)
        if len(keep) == 0:
            keep = np.array([i for i in range(len(self.p_inc)) if i not in self.excl_set], dtype=np.int64)
        rng = np.random.default_rng(self.seed + 10007 * (ep_idx + 1))
        perm = rng.permutation(len(keep))
        return keep[perm].astype(np.int64)


# ==============================================================================
# 6. `Best-of-K ArgDense` + Exact Antecedent Retagging + Non-Blocking `StageLoader`
# ==============================================================================
def build_arg_block_prefix(cats_mmap: np.ndarray, block: int = 64) -> np.ndarray:
    """Build compact `int32` 64-token block prefix sum of `<tool_args>` tokens (`cats in {6, 7}`)."""
    n = len(cats_mmap)
    n_blk = (n + block - 1) // block
    ps = np.zeros(n_blk + 1, dtype=np.int32)
    chunk_blks = 65536  # 4M tokens per vectorized chunk -> `< 0.15 s` on 2B tokens
    for b0 in range(0, n_blk, chunk_blks):
        b1 = min(n_blk, b0 + chunk_blks)
        t0 = b0 * block
        t1 = min(n, b1 * block)
        seg = np.asarray(cats_mmap[t0:t1])
        is_arg = (seg == 6) | (seg == 7)
        rem = (b1 - b0) * block - len(is_arg)
        if rem > 0:
            is_arg = np.pad(is_arg, (0, rem), constant_values=False)
        blk_cnt = is_arg.reshape(b1 - b0, block).sum(axis=1, dtype=np.int32)
        ps[b0 + 1:b1 + 1] = ps[b0] + np.cumsum(blk_cnt, dtype=np.int32)
    return ps


def retag_window_antecedents_(
    tok_seg: np.ndarray,
    cat_seg: np.ndarray,
    canon_rep: np.ndarray,
    warm: int,
) -> None:
    """Retag `cat == 7` -> `cat == 9` in `[warm:]` if its canonical 2-gram has no antecedent inside this window."""
    L = len(tok_seg)
    if L < 2:
        return
    has_7 = np.flatnonzero(cat_seg[warm:] == 7)
    if len(has_7) == 0:
        return
    c_ids = canon_rep[np.clip(tok_seg, 0, len(canon_rep) - 1)]
    bg = (c_ids[:-1] << 16) | c_ids[1:]
    seen = set()
    # Seed seen 2-grams from `[0 : max(1, warm)]` inside the window
    seed_hi = max(1, int(warm))
    for p in range(1, min(L, seed_hi)):
        seen.add(int(bg[p - 1]))
    for p in range(max(1, seed_hi), L):
        if cat_seg[p] == 7 and (int(bg[p - 1]) not in seen):
            cat_seg[p] = 9
        seen.add(int(bg[p - 1]))


def make_argdense_pack_fn(
    offs: np.ndarray,
    arg_blk_ps: np.ndarray,
    canon_rep: np.ndarray,
    resampler_box: list,
    epoch_cache: dict,
    ctx_warmup: int = 8192,
    argdense_k: int = 3,
    p_eof_s12: float = 0.10,
    argdense_k_s3: int = 3,
    p_eof_s3: float = 0.25,
    prop_alpha: float = 0.15,
    prop_alpha_s3: float = 0.15,
    block: int = 64,
):
    """Return thread-safe rank-sharded `pack_fn` + `_get_epoch(ep_idx, rank, world)` with `prop15` ArgDense windowing."""
    cache_lock = threading.Lock()

    def _get_epoch(ep_idx: int, rank: int = 0, world: int = 1) -> np.ndarray:
        with cache_lock:
            arr = epoch_cache.get(ep_idx)
            if arr is None:
                arr = resampler_box[0].build_epoch(ep_idx)
                epoch_cache[ep_idx] = arr
                if len(epoch_cache) > 4:
                    oldest = min(k for k in epoch_cache if k != ep_idx)
                    epoch_cache.pop(oldest, None)
        w = max(1, int(world))
        r = int(rank) % w
        if w > 1 and len(arr) >= w:
            return arr[r::w]
        return arr

    def _arg_score(abs_lo: int, abs_hi: int) -> int:
        b_lo = min(len(arg_blk_ps) - 1, max(0, abs_lo // block))
        b_hi = min(len(arg_blk_ps) - 1, max(b_lo, (abs_hi + block - 1) // block))
        return int(arg_blk_ps[b_hi] - arg_blk_ps[b_lo])

    def pack_one_row(
        toks_mmap: np.ndarray,
        cats_mmap: np.ndarray,
        rng: np.random.Generator,
        ep_idx: int,
        doc_pos: int,
        cur_T: int,
        is_cooldown: bool,
        eos_id: int,
        rank: int = 0,
        world: int = 1,
    ):
        row_t = np.full(cur_T, eos_id, dtype=np.int64)
        row_c = np.full(cur_T, CAT_MASKED, dtype=np.uint8)
        k_try = int(argdense_k_s3 if is_cooldown else argdense_k)
        p_eof = float(p_eof_s3 if is_cooldown else p_eof_s12)
        p_alpha = float(prop_alpha_s3 if is_cooldown else prop_alpha)
        warm_cap = min(int(ctx_warmup), cur_T // 4)

        fill = 0
        cur_ep = ep_idx
        cur_idx = doc_pos
        while fill < cur_T:
            order = _get_epoch(cur_ep, rank, world)
            if cur_idx >= len(order):
                cur_ep += 1
                cur_idx = 0
                order = _get_epoch(cur_ep, rank, world)
            d_id = int(order[cur_idx])
            cur_idx += 1
            d_lo, d_hi = int(offs[d_id, 0]), int(offs[d_id, 1])
            d_len = d_hi - d_lo
            if d_len < 4:
                continue
            rem = cur_T - fill
            if d_len <= rem:
                row_t[fill:fill + d_len] = toks_mmap[d_lo:d_hi]
                row_c[fill:fill + d_len] = cats_mmap[d_lo:d_hi]
                fill += d_len
            elif fill == 0:
                # Single long session `d_len > cur_T`: proportional `prop15` `p(w) ∝ n_args(w) + 0.15*mean` + p_eof + antecedent retag
                hi_off = d_len - cur_T
                if rng.random() < p_eof or hi_off <= 0:
                    s_off = hi_off
                elif k_try <= 1:
                    s_off = int(rng.integers(0, hi_off + 1))
                elif p_alpha > 0.0:
                    n_grid = min(65, max(8, hi_off // max(64, cur_T // 8) + 2))
                    grid = np.unique(np.linspace(0, hi_off, num=n_grid, dtype=np.int64))
                    if len(grid) > 2:
                        jit = rng.integers(-32, 33, size=len(grid))
                        jit[0] = 0
                        jit[-1] = 0
                        grid = np.clip(grid + jit, 0, hi_off)
                    scores = np.empty(len(grid), dtype=np.float64)
                    for gi, sc_cand in enumerate(grid):
                        sc_i = int(sc_cand)
                        w_eff = warm_cap if sc_i > 0 else 0
                        scores[gi] = float(_arg_score(d_lo + sc_i + w_eff, d_lo + sc_i + cur_T))
                    mean_sc = max(1.0, float(scores.mean()))
                    weights = scores + p_alpha * mean_sc
                    w_sum = float(weights.sum())
                    if w_sum > 0.0:
                        pick = int(rng.choice(len(grid), p=weights / w_sum))
                        s_off = int(grid[pick])
                    else:
                        s_off = int(rng.integers(0, hi_off + 1))
                else:
                    cands = rng.integers(0, hi_off + 1, size=k_try)
                    best_s = int(cands[0])
                    best_sc = -1
                    for sc_cand in cands:
                        sc_i = int(sc_cand)
                        w_eff = warm_cap if sc_i > 0 else 0
                        val_sc = _arg_score(d_lo + sc_i + w_eff, d_lo + sc_i + cur_T)
                        if val_sc > best_sc:
                            best_sc = val_sc
                            best_s = sc_i
                    s_off = best_s
                seg_t = np.asarray(toks_mmap[d_lo + s_off:d_lo + s_off + cur_T], dtype=np.int64)
                seg_c = np.asarray(cats_mmap[d_lo + s_off:d_lo + s_off + cur_T], dtype=np.uint8).copy()
                if s_off > 0 and warm_cap > 0:
                    seg_c[:warm_cap] = CAT_MASKED
                    retag_window_antecedents_(seg_t, seg_c, canon_rep, warm_cap)
                row_t[:] = seg_t
                row_c[:] = seg_c
                fill = cur_T
            else:
                # Non-destructive: if `d_len > rem` at `fill > 0`, defer this long doc to start at `fill == 0` on next row!
                if rem < 128:
                    cur_idx -= 1
                    break
                # Take prefix `[0 : rem]` (no warmup needed at `s_off == 0`, ends cleanly at row boundary)
                row_t[fill:cur_T] = toks_mmap[d_lo:d_lo + rem]
                row_c[fill:cur_T] = cats_mmap[d_lo:d_lo + rem]
                fill = cur_T
        return row_t, row_c, cur_ep, cur_idx

    return pack_one_row, _get_epoch


class StageLoader:
    """Daemon background prefetcher producing `(x_gpu_ready, y_tgt, cat_tgt, cu_seqlens, max_seq)` with 0 host sync."""

    def __init__(
        self,
        toks_mmap: np.ndarray,
        cats_mmap: np.ndarray,
        cur_T: int,
        cur_B: int,
        rank: int,
        world: int,
        seed: int,
        eos_id: int,
        pack_one_row,
        get_epoch_fn,
        is_cooldown: bool = False,
        start_ep: int = 0,
        start_frac: float = 0.0,
        extra_pool=None,
        extra_prob_fn=None,
        pin_memory: bool = False,
        prefetch: int = 4,
    ):
        self.toks_mmap = toks_mmap
        self.cats_mmap = cats_mmap
        self.cur_T = int(cur_T)
        self.cur_B = int(cur_B)
        self.bl = max(1, self.cur_B // max(1, int(world)))
        self.rank = int(rank)
        self.world = int(world)
        self.eos_id = int(eos_id)
        self.pack_one_row = pack_one_row
        self.get_epoch_fn = get_epoch_fn
        self.is_cooldown = bool(is_cooldown)
        self.extra_pool = extra_pool
        self.extra_prob_fn = extra_prob_fn
        self.pin_memory = bool(pin_memory)

        ep0 = self.get_epoch_fn(int(start_ep), self.rank, self.world)
        n_ep = max(1, len(ep0))
        # Rank-sharded epoch `order[rank::world]` guarantees 0 cross-rank duplicate windows within an epoch
        self._ep = int(start_ep)
        self._pos = int(round(float(start_frac) * n_ep)) % n_ep
        self._n_ep = n_ep
        self._step_emitted = 0

        self._stop_ev = threading.Event()
        self._q: queue.Queue = queue.Queue(maxsize=max(2, int(prefetch)))
        self._rng = np.random.default_rng(int(seed) + 7919 * self.rank + 104729 * (int(start_ep) + 1))
        self._thr = threading.Thread(target=self._worker, name=f"StageLoader-r{self.rank}", daemon=True)
        self._thr.start()

    def _worker(self):
        T = self.cur_T
        bl = self.bl
        eos_id = self.eos_id
        pos_grid = np.arange(1, bl * T, dtype=np.int32)
        row_split_mask = (pos_grid % T) == 0

        while not self._stop_ev.is_set():
            x_np = np.empty((bl, T), dtype=np.int64)
            c_np = np.empty((bl, T), dtype=np.uint8)
            p_t0, p_t1 = (0.0, 0.0)
            if self.extra_pool is not None and self.extra_prob_fn is not None:
                p_t0, p_t1 = self.extra_prob_fn(self._step_emitted)
            p_ex = p_t0 + p_t1

            for r in range(bl):
                used_extra = False
                if p_ex > 0.0 and self.extra_pool is not None and self._rng.random() < p_ex:
                    tier = "t0" if (p_t1 <= 0.0 or self._rng.random() < (p_t0 / p_ex)) else "t1"
                    ex_res = self.extra_pool.sample_bin(tier, T)
                    if ex_res is not None:
                        ex_tok, ex_cat, ex_elig = ex_res
                        row_c_ex = np.where(ex_elig, ex_cat, CAT_MASKED).astype(np.uint8)
                        x_np[r] = ex_tok
                        c_np[r] = row_c_ex
                        used_extra = True
                if not used_extra:
                    rt, rc, self._ep, self._pos = self.pack_one_row(
                        self.toks_mmap,
                        self.cats_mmap,
                        self._rng,
                        self._ep,
                        self._pos,
                        T,
                        self.is_cooldown,
                        eos_id,
                        self.rank,
                        self.world,
                    )
                    x_np[r] = rt
                    c_np[r] = rc

            # Mask cross-document targets where input or target token is `eos_id`
            c_tgt = c_np[:, 1:].copy()
            y_tgt = x_np[:, 1:].copy()
            c_tgt[(x_np[:, :-1] == eos_id) | (y_tgt == eos_id)] = CAT_MASKED

            flat = x_np.reshape(-1)
            N = flat.shape[0]
            splits = pos_grid[(flat[:-1] == eos_id) | row_split_mask]
            cu_np = np.empty(len(splits) + 2, dtype=np.int32)
            cu_np[0] = 0
            cu_np[1:-1] = splits
            cu_np[-1] = N
            max_seq = int(np.max(cu_np[1:] - cu_np[:-1])) if N > 0 else 0

            x_t = torch.from_numpy(x_np)
            y_t = torch.from_numpy(y_tgt)
            c_t = torch.from_numpy(c_tgt)
            cu_t = torch.from_numpy(cu_np)
            if self.pin_memory:
                x_t = x_t.pin_memory()
                y_t = y_t.pin_memory()
                c_t = c_t.pin_memory()
                cu_t = cu_t.pin_memory()

            self._step_emitted += 1
            while not self._stop_ev.is_set():
                try:
                    self._q.put((x_t, y_t, c_t, cu_t, max_seq), timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch(self):
        return self._q.get()

    def cursor_state(self, consumed_steps: int) -> tuple[int, float]:
        ep_len = max(1, self._n_ep)
        return int(self._ep), float(self._pos % ep_len) / float(ep_len)

    def stop(self):
        self._stop_ev.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thr.is_alive():
            self._thr.join(timeout=1.0)


# ==============================================================================
# 7. Exact Unseen-Repo `<tool_args>` BPB Evaluator & Split-B `1/tau*` Calibrator
# ==============================================================================
INV_TEMP_GRID = (0.90, 0.94, 0.97, 0.99, 1.00, 1.02, 1.05, 1.08)
DELTA_ALPHA_GRID = (-0.12, -0.06, -0.03, 0.00, 0.03, 0.06, 0.12)


@torch.no_grad()
def eval_docs_tool_args_bpb_grid2d(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks_mmap: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_indices: list[int],
    rank: int,
    world: int,
    seq_len: int = 32768,
    inv_temps: tuple[float, ...] = (1.0,),
    delta_alphas: tuple[float, ...] = (0.0,),
    prior_vec: torch.Tensor | None = None,
) -> tuple[dict[tuple[float, float], float], int]:
    """Distributed exact Judge-aligned (`S = T // 2` stride) `<tool_args>` BPB across `(inv_tau, delta_alpha)` in ONE pass."""
    dev = model.embed.weight.device
    pairs = [(float(it), float(da)) for it in inv_temps for da in delta_alphas]
    if len(doc_indices) == 0:
        return {p: 0.0 for p in pairs}, 0

    model.eval()
    W = model.composed_head_weight()
    compute_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    W_t = W.detach().to(device=dev, dtype=compute_dt).t().contiguous()
    hb = model.head_bias.detach().float().to(device=dev) if (model.use_head_bias and model.head_bias is not None) else None
    pv = prior_vec.detach().float().to(device=dev) if prior_vec is not None else hb
    pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int32)
    eos_id = int(ctok.eos_id)
    T = int(seq_len)
    S = max(1, T // 2)

    all_wins = []
    for d_idx in doc_indices:
        lo, hi = int(offs[d_idx, 0]), int(offs[d_idx, 1])
        L = hi - lo
        if L <= 2:
            continue
        pos = 0
        prev_end = 0
        while pos < L:
            w_hi = min(L, pos + T)
            w_lo = max(0, w_hi - T) if (w_hi == L and L > T) else pos
            score_from = 1 if w_lo == 0 else max(1, prev_end - w_lo)
            all_wins.append((lo + w_lo, lo + w_hi, score_from))
            if w_hi == L:
                break
            prev_end = w_hi
            pos += S

    my_wins = all_wins[rank::max(1, world)]
    n_pairs = len(pairs)
    nll_sums = np.zeros(n_pairs, dtype=np.float64)
    byte_sum = 0

    for a_lo, a_hi, sf in my_wins:
        seg_ids = np.asarray(toks_mmap[a_lo:a_hi], dtype=np.int64)
        seg_cats = np.asarray(cats_mmap[a_lo:a_hi], dtype=np.uint8)
        tgt_cats = seg_cats[sf:]
        arg_mask = (tgt_cats == 6) | (tgt_cats == 7) | (tgt_cats == 9) | (tgt_cats == 21)
        if not arg_mask.any():
            continue

        ids_t = torch.from_numpy(seg_ids).to(device=dev, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
        h_all = model.hidden(ids_t, cu, mx)

        rel_pos = np.flatnonzero(arg_mask)
        h_idx = torch.from_numpy((sf - 1) + rel_pos).to(device=dev, dtype=torch.long)
        tgt_ids_np = seg_ids[sf + rel_pos]
        tgt_ids = torch.from_numpy(tgt_ids_np).to(device=dev, dtype=torch.long)
        byte_sum += int(pb_lens[np.clip(tgt_ids_np, 0, len(pb_lens) - 1)].sum())

        h_sel = h_all.index_select(0, h_idx).to(compute_dt)
        for c0 in range(0, h_sel.shape[0], 2048):
            c1 = min(h_sel.shape[0], c0 + 2048)
            logits_base = (h_sel[c0:c1] @ W_t).float()
            if hb is not None:
                logits_base = logits_base + hb
            t_chunk = tgt_ids[c0:c1]
            p_idx = 0
            for da_val in delta_alphas:
                if pv is not None and abs(da_val) > 1e-8:
                    shifted = logits_base + float(da_val) * pv
                else:
                    shifted = logits_base
                for it_val in inv_temps:
                    scaled = shifted if abs(it_val - 1.0) < 1e-8 else (shifted * float(it_val))
                    nll = F.cross_entropy(scaled, t_chunk, reduction="sum")
                    # Map `(it_val, da_val)` index cleanly
                    idx_pair = pairs.index((float(it_val), float(da_val)))
                    nll_sums[idx_pair] += float(nll.item())
                    p_idx += 1

    pack = torch.zeros(n_pairs + 1, dtype=torch.float64, device=dev)
    for pi in range(n_pairs):
        pack[pi] = nll_sums[pi]
    pack[n_pairs] = float(byte_sum)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(pack, op=dist.ReduceOp.SUM)

    tot_bytes = int(round(float(pack[n_pairs].item())))
    denom = max(1.0, float(tot_bytes) * math.log(2.0))
    out_bpb = {pairs[pi]: (float(pack[pi].item()) / denom if tot_bytes > 0 else 0.0) for pi in range(n_pairs)}
    return out_bpb, tot_bytes


@torch.no_grad()
def calibrate_map2d_temp_and_prior(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks_mmap: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    val_b_docs: list[int],
    val_a_docs: list[int],
    rank: int,
    world: int,
    seq_len: int = 32768,
    prior_vec: torch.Tensor | None = None,
) -> tuple[float, float, float, dict]:
    """2-fold repo-disjoint CV `MAP2D` `(inv_tau, delta_alpha)` static calibration with Split-A OOS gate."""
    da_grid = DELTA_ALPHA_GRID if (model.use_head_bias and model.head_bias is not None) else (0.0,)
    it_grid = INV_TEMP_GRID

    b1_docs = val_b_docs[0::2]
    b2_docs = val_b_docs[1::2]
    if len(b1_docs) >= 2 and len(b2_docs) >= 2:
        sc_b1, bytes_b1 = eval_docs_tool_args_bpb_grid2d(
            model, ctok, toks_mmap, cats_mmap, offs, b1_docs, rank, world,
            seq_len=seq_len, inv_temps=it_grid, delta_alphas=da_grid, prior_vec=prior_vec,
        )
        sc_b2, bytes_b2 = eval_docs_tool_args_bpb_grid2d(
            model, ctok, toks_mmap, cats_mmap, offs, b2_docs, rank, world,
            seq_len=seq_len, inv_temps=it_grid, delta_alphas=da_grid, prior_vec=prior_vec,
        )
        bytes_b = bytes_b1 + bytes_b2
        w1 = float(bytes_b1) / max(1.0, float(bytes_b))
        w2 = float(bytes_b2) / max(1.0, float(bytes_b))
        scores_b = {p: (w1 * sc_b1[p] + w2 * sc_b2[p]) for p in sc_b1}
        has_2fold = bytes_b1 > 0 and bytes_b2 > 0
    else:
        scores_b, bytes_b = eval_docs_tool_args_bpb_grid2d(
            model, ctok, toks_mmap, cats_mmap, offs, val_b_docs, rank, world,
            seq_len=seq_len, inv_temps=it_grid, delta_alphas=da_grid, prior_vec=prior_vec,
        )
        sc_b1 = sc_b2 = scores_b
        has_2fold = False

    base_b = scores_b[(1.0, 0.0)]
    best_it, best_da = 1.0, 0.0
    best_obj = base_b
    for (it_v, da_v), bpb_v in scores_b.items():
        # Gaussian MAP shrinkage around `(inv_tau=1.0, delta_alpha=0.0)`
        map_pen = 5e-5 * (((it_v - 1.0) / 0.08) ** 2 + (da_v / 0.08) ** 2)
        obj_v = bpb_v + map_pen
        if obj_v < best_obj - 5e-5:
            if (not has_2fold) or (sc_b1[(it_v, da_v)] <= sc_b1[(1.0, 0.0)] and sc_b2[(it_v, da_v)] <= sc_b2[(1.0, 0.0)]):
                best_obj = obj_v
                best_it = float(it_v)
                best_da = float(da_v)

    best_b = scores_b[(best_it, best_da)]
    accepted = False
    scores_a = {}
    if (abs(best_it - 1.0) > 1e-6 or abs(best_da) > 1e-6) and bytes_b > 0:
        if len(val_a_docs) > 0:
            cands_it = tuple(sorted({1.0, best_it}))
            cands_da = tuple(sorted({0.0, best_da}))
            sc_a_2d, bytes_a = eval_docs_tool_args_bpb_grid2d(
                model, ctok, toks_mmap, cats_mmap, offs, val_a_docs, rank, world,
                seq_len=seq_len, inv_temps=cands_it, delta_alphas=cands_da, prior_vec=prior_vec,
            )
            scores_a = {f"{k[0]:.2f}_{k[1]:+.2f}": round(v, 6) for k, v in sc_a_2d.items()}
            if bytes_a > 0 and sc_a_2d[(best_it, best_da)] <= sc_a_2d[(1.0, 0.0)] + 5e-5:
                accepted = True
        else:
            accepted = True

    if not accepted:
        best_it, best_da = 1.0, 0.0
        best_b = base_b

    info = {
        "accepted": bool(accepted),
        "selected_inv_tau": round(best_it, 4),
        "selected_delta_alpha": round(best_da, 4),
        "selected_tau": round(1.0 / best_it, 5),
        "split_b_base_bpb": round(base_b, 6),
        "split_b_cal_bpb": round(best_b, 6),
        "split_b_bytes": int(bytes_b),
        "two_fold_cv": bool(has_2fold),
        "check_a": scores_a,
    }
    return best_it, best_da, best_b, info


@torch.no_grad()
def eval_docs_tool_args_bpb_multi(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks_mmap: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_indices: list[int],
    rank: int,
    world: int,
    seq_len: int = 32768,
    inv_temps: tuple[float, ...] = (1.0,),
) -> tuple[dict[float, float], int]:
    """Distributed exact Judge-aligned (`S = T // 2` stride) `<tool_args>` BPB across `inv_temps` in ONE trunk pass."""
    dev = model.embed.weight.device
    if len(doc_indices) == 0:
        return {float(it): 0.0 for it in inv_temps}, 0

    model.eval()
    W = model.composed_head_weight()
    compute_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    W_t = W.detach().to(device=dev, dtype=compute_dt).t().contiguous()
    hb = model.head_bias.detach().float().to(device=dev) if (model.use_head_bias and model.head_bias is not None) else None
    pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int32)
    eos_id = int(ctok.eos_id)
    T = int(seq_len)
    S = max(1, T // 2)

    # Shard evaluation windows evenly across ranks
    all_wins = []
    for d_idx in doc_indices:
        lo, hi = int(offs[d_idx, 0]), int(offs[d_idx, 1])
        L = hi - lo
        if L <= 2:
            continue
        pos = 0
        prev_end = 0
        while pos < L:
            w_hi = min(L, pos + T)
            w_lo = max(0, w_hi - T) if (w_hi == L and L > T) else pos
            score_from = 1 if w_lo == 0 else max(1, prev_end - w_lo)
            all_wins.append((lo + w_lo, lo + w_hi, score_from))
            if w_hi == L:
                break
            prev_end = w_hi
            pos += S

    my_wins = all_wins[rank::max(1, world)]
    n_temps = len(inv_temps)
    nll_sums = np.zeros(n_temps, dtype=np.float64)
    byte_sum = 0

    for a_lo, a_hi, sf in my_wins:
        seg_ids = np.asarray(toks_mmap[a_lo:a_hi], dtype=np.int64)
        seg_cats = np.asarray(cats_mmap[a_lo:a_hi], dtype=np.uint8)
        tgt_cats = seg_cats[sf:]
        # Judge scores ALL `<tool_args>` spans (`cats in {6, 7, 9, 21}` — including empty `{}` args!)
        arg_mask = (tgt_cats == 6) | (tgt_cats == 7) | (tgt_cats == 9) | (tgt_cats == 21)
        if not arg_mask.any():
            continue

        ids_t = torch.from_numpy(seg_ids).to(device=dev, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
        h_all = model.hidden(ids_t, cu, mx)  # [L_w, D]

        rel_pos = np.flatnonzero(arg_mask)
        h_idx = torch.from_numpy((sf - 1) + rel_pos).to(device=dev, dtype=torch.long)
        tgt_ids_np = seg_ids[sf + rel_pos]
        tgt_ids = torch.from_numpy(tgt_ids_np).to(device=dev, dtype=torch.long)
        byte_sum += int(pb_lens[np.clip(tgt_ids_np, 0, len(pb_lens) - 1)].sum())

        h_sel = h_all.index_select(0, h_idx).to(compute_dt)
        for c0 in range(0, h_sel.shape[0], 2048):
            c1 = min(h_sel.shape[0], c0 + 2048)
            logits = (h_sel[c0:c1] @ W_t).float()
            if hb is not None:
                logits = logits + hb
            t_chunk = tgt_ids[c0:c1]
            for ti, it_val in enumerate(inv_temps):
                scaled = logits if abs(it_val - 1.0) < 1e-8 else (logits * float(it_val))
                nll = F.cross_entropy(scaled, t_chunk, reduction="sum")
                nll_sums[ti] += float(nll.item())

    pack = torch.zeros(n_temps + 1, dtype=torch.float64, device=dev)
    for ti in range(n_temps):
        pack[ti] = nll_sums[ti]
    pack[n_temps] = float(byte_sum)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(pack, op=dist.ReduceOp.SUM)

    tot_bytes = int(round(float(pack[n_temps].item())))
    denom = max(1.0, float(tot_bytes) * math.log(2.0))
    out_bpb = {float(it): (float(pack[ti].item()) / denom if tot_bytes > 0 else 0.0) for ti, it in enumerate(inv_temps)}
    return out_bpb, tot_bytes


@torch.no_grad()
def eval_docs_tool_args_bpb(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks_mmap: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_indices: list[int],
    rank: int,
    world: int,
    seq_len: int = 32768,
) -> tuple[float, int]:
    res, n_b = eval_docs_tool_args_bpb_multi(
        model, ctok, toks_mmap, cats_mmap, offs, doc_indices, rank, world, seq_len=seq_len, inv_temps=(1.0,)
    )
    return res[1.0], n_b


@torch.no_grad()
def calibrate_static_inv_temp_split_b(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks_mmap: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    val_b_docs: list[int],
    val_a_docs: list[int],
    rank: int,
    world: int,
    seq_len: int = 32768,
) -> tuple[float, float, dict]:
    """Fit `inv_tau = 1 / tau*` on repo-disjoint `val_b_docs` and accept ONLY if non-regressive on `val_a_docs`."""
    scores_b, bytes_b = eval_docs_tool_args_bpb_multi(
        model, ctok, toks_mmap, cats_mmap, offs, val_b_docs, rank, world, seq_len=seq_len, inv_temps=INV_TEMP_GRID
    )
    base_b = scores_b[1.0]
    best_it = 1.0
    best_b = base_b
    for it_val, bpb_val in scores_b.items():
        if bpb_val < best_b - 1e-4:
            best_b = bpb_val
            best_it = float(it_val)

    accepted = False
    scores_a = {}
    if abs(best_it - 1.0) > 1e-6 and bytes_b > 0:
        if len(val_a_docs) > 0:
            scores_a, bytes_a = eval_docs_tool_args_bpb_multi(
                model,
                ctok,
                toks_mmap,
                cats_mmap,
                offs,
                val_a_docs,
                rank,
                world,
                seq_len=seq_len,
                inv_temps=(1.0, best_it),
            )
            if bytes_a > 0 and scores_a[best_it] <= scores_a[1.0] + 5e-5:
                accepted = True
        else:
            accepted = True

    if not accepted:
        best_it = 1.0
        best_b = base_b

    info = {
        "accepted": bool(accepted),
        "selected_inv_tau": round(best_it, 4),
        "selected_tau": round(1.0 / best_it, 5),
        "split_b_base_bpb": round(base_b, 6),
        "split_b_cal_bpb": round(best_b, 6),
        "split_b_bytes": int(bytes_b),
        "grid_b": {str(k): round(v, 6) for k, v in scores_b.items()},
        "check_a": {str(k): round(v, 6) for k, v in scores_a.items()},
    }
    return best_it, best_b, info
