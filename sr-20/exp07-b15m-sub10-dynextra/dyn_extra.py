"""Runtime-discovered, zero-leak, zero-stall `/data/train/extra/` streamer (`README.md` §1.2 compliant).

Discovers compatible `<data>/train/extra/*/sessions.jsonl.gz` subsets purely as a runtime function of
`<data>/train` (empirical tool-call schema, `<think>` structure, `resolved` status, and canonicalized
`repo_key` novelty vs primary `res=1` / `res=0` / `holdout` sets — zero hardcoded shard or tool names).
Each DDP rank spawns 1 lightweight zero-PyTorch subprocess (`numpy` + `tiktoken` only) that streams
line-strided (`line_idx % world == rank`), anti-clumped, reservoir-shuffled CopyTikTok segments over a
binary pipe; `StageLoader` assembles `T`-token windows non-blockingly and shifts category IDs `+10`
(`0..9 -> 10..19`) for zero-overhead 20-category `ExtraRoleGate` loss weighting.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
import os
import queue
import re
import struct
import subprocess
import sys
import threading
import time
import numpy as np
import tiktoken

BOS_STR = "<|begin_of_text|>"
EOS_STR = "<|end_of_text|>"

_RE_VER_SUFFIX = re.compile(r"__\d+(?:\.\d+)*$")
_RE_MULTI_US = re.compile(r"_+")
_RE_TC_JSON = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_RE_TC_XML = re.compile(r"<function=([A-Za-z0-9_.\-]+)>")

_RE_HDR_RES_B = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
_RE_HDR_REPO_B = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_RE_HDR_REPO2_B = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
_RE_HDR_LANG_B = re.compile(rb'"language"\s*:\s*"([^"]*)"')

_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_ARGS_STR = re.compile(
    r'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = s.strip().lower()
    s = _RE_VER_SUFFIX.sub("", s)
    s = s.replace("/", "_")
    s = _RE_MULTI_US.sub("_", s).strip("_")
    return s


def extract_tool_calls_list(txt: str) -> list:
    if not txt:
        return []
    out = [f"json:{m}" for m in _RE_TC_JSON.findall(txt)]
    out.extend(f"xml:{m}" for m in _RE_TC_XML.findall(txt))
    return out


def extract_tools_from_text(txt: str) -> set:
    return set(extract_tool_calls_list(txt))


def _probe_one_extra_file(args):
    sub_name, gz_path, req_think, target_tools, prim_res1_set, prim_res0_set, probe_n = args
    n_tot = 0
    n_has_res_field = 0
    n_res1 = 0
    n_compat_res1 = 0
    n_compat_any = 0
    n_r0 = 0
    n_r1 = 0
    tc_hit_res1 = 0
    tc_tot_res1 = 0
    tc_hit_any = 0
    tc_tot_any = 0
    try:
        with gzip.open(gz_path, "rb") as f:
            for raw_line in f:
                if n_res1 >= 6 or n_tot >= 16:
                    break
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                n_tot += 1
                hdr = raw_line[:320]
                m_res = _RE_HDR_RES_B.search(hdr)
                if m_res is not None:
                    n_has_res_field += 1
                    rv_b = m_res.group(1)
                    is_res1 = rv_b in (b"true", b"1")
                    if not is_res1 and n_has_res_field >= 2:
                        continue
                else:
                    rec_tmp = json.loads(raw_line)
                    has_res = ("resolved" in rec_tmp) and (rec_tmp.get("resolved") is not None)
                    if has_res:
                        n_has_res_field += 1
                    is_res1 = rec_tmp.get("resolved") in (True, 1, "1", "true")
                    if not is_res1 and n_has_res_field >= 2:
                        continue
                rec = json.loads(raw_line)
                txt = rec.get("text") or ""
                if not txt:
                    continue
                if is_res1:
                    n_res1 += 1

                th_ok = (("<think>" in txt and "</think>" in txt) if req_think else True)
                if target_tools:
                    a_pos = txt.find("<|start_header_id|>assistant")
                    scan_txt = txt[a_pos:] if a_pos >= 0 else txt
                    tlist = extract_tool_calls_list(scan_txt)
                    tools = set(tlist)
                    n_hit = sum(1 for t in tlist if t in target_tools)
                    tc_hit_any += n_hit
                    tc_tot_any += len(tlist)
                    if is_res1:
                        tc_hit_res1 += n_hit
                        tc_tot_res1 += len(tlist)
                    tool_ok = (len(tlist) > 0) and ((n_hit / float(len(tlist))) >= 0.70) and ((len(tools & target_tools) / float(len(tools))) >= 0.60)
                else:
                    tool_ok = True
                schema_ok = bool(th_ok and tool_ok)
                if schema_ok:
                    n_compat_any += 1
                if is_res1 and schema_ok:
                    n_compat_res1 += 1
                    rk = canon_repo_key(rec.get("repo_key") or rec.get("repo") or "")
                    if rk and rk not in prim_res1_set:
                        if rk in prim_res0_set:
                            n_r1 += 1
                        else:
                            n_r0 += 1
    except Exception:
        return None

    if n_tot == 0:
        return None
    require_res1 = (n_has_res_field >= max(1, n_tot // 2)) and (n_res1 >= 1)
    if require_res1:
        compat_rate = n_compat_res1 / float(max(1, n_res1))
        tc_match_rate = (tc_hit_res1 / float(max(1, tc_tot_res1))) if target_tools else 1.0
        elig_count = n_compat_res1
    else:
        if n_has_res_field >= max(1, n_tot // 2) and n_res1 == 0:
            return None
        compat_rate = n_compat_any / float(max(1, n_tot))
        tc_match_rate = (tc_hit_any / float(max(1, tc_tot_any))) if target_tools else 1.0
        elig_count = n_compat_any

    if compat_rate < 0.50 or tc_match_rate < 0.75 or elig_count < 1:
        return None

    novel_rate = (n_r0 + n_r1) / float(max(1, elig_count))
    # Prioritize R0 (brand-new repos) + R1 (rescued res=0 repos) while retaining R2 overflow capacity
    weight = 0.25 + 0.75 * novel_rate
    return {
        "name": sub_name,
        "path": gz_path,
        "compat_rate": round(compat_rate, 4),
        "res1_rate": round(n_res1 / float(max(1, n_tot)), 4),
        "novel_rate": round(novel_rate, 4),
        "require_res1": bool(require_res1),
        "weight": round(weight, 4),
    }


def discover_extra_sources(
    train_dir: str,
    src_toks: np.ndarray,
    src_offs: np.ndarray,
    src_dec,
    prim_res1_repos: set,
    prim_res0_repos: set,
    probe_n: int = 12,
):
    """Runtime-only schema discovery over `<train_dir>/extra/*/sessions.jsonl.gz` (`README.md` §1.2)."""
    t0 = time.perf_counter()
    extra_root = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_root):
        return [], {"enabled": False, "reason": "no_extra_dir", "discover_s": 0.0}

    n_prim = len(src_offs)
    sample_k = min(24, n_prim)
    n_th = 0
    n_prim_args = 0
    n_prim_empty_args = 0
    target_tools = set()
    if sample_k > 0:
        idxs = np.linspace(0, n_prim - 1, sample_k, dtype=np.int64)
        for i in idxs:
            slo, shi = int(src_offs[int(i), 0]), int(src_offs[int(i), 1])
            if shi <= slo:
                continue
            txt = src_dec.decode_body(src_toks, slo, min(shi, slo + 65536))[0]
            if "<think>" in txt and "</think>" in txt:
                n_th += 1
            target_tools.update(extract_tools_from_text(txt))
            for m_arg in _ARGS_STR.finditer(txt):
                n_prim_args += 1
                if m_arg.group(1).strip() == "{}":
                    n_prim_empty_args += 1
    req_think = (sample_k > 0) and ((n_th / float(max(1, sample_k))) >= 0.50)
    mask_empty_args = (n_prim_args >= 4) and ((n_prim_empty_args / float(max(1, n_prim_args))) < 0.05)

    cand_tasks = []
    for entry in sorted(os.listdir(extra_root)):
        sub_dir = os.path.join(extra_root, entry)
        if not os.path.isdir(sub_dir):
            continue
        gz_path = os.path.join(sub_dir, "sessions.jsonl.gz")
        if os.path.isfile(gz_path):
            cand_tasks.append((
                entry, gz_path, req_think, target_tools,
                prim_res1_repos, prim_res0_repos, int(probe_n),
            ))

    if not cand_tasks:
        return [], {"enabled": False, "reason": "no_gz_files", "discover_s": round(time.perf_counter() - t0, 3)}

    with ThreadPoolExecutor(max_workers=min(16, len(cand_tasks))) as ex:
        results = list(ex.map(_probe_one_extra_file, cand_tasks))

    sources = [r for r in results if r is not None]
    sources.sort(key=lambda r: (-r["weight"], r["name"]))
    stats = {
        "enabled": len(sources) > 0,
        "n_probed": len(cand_tasks),
        "n_compatible": len(sources),
        "req_think": bool(req_think),
        "mask_empty_args": bool(mask_empty_args),
        "n_target_tools": len(target_tools),
        "sources": [
            {"name": s["name"], "w": s["weight"], "nov": s["novel_rate"], "res1": s["res1_rate"]}
            for s in sources
        ],
        "discover_s": round(time.perf_counter() - t0, 3),
    }
    return sources, stats


def compute_p_extra(t_frac: float, prim_passes: float, est_raw_passes: float, args) -> float:
    """Unified Pass-Adaptive WSD mixture law across `sub10`, `15m`, `60m`, and `6h` budgets."""
    if not getattr(args, "extra_enable", 0) or t_frac >= float(args.extra_cool_end) or est_raw_passes < 1.30:
        return 0.0
    cool_start = float(args.extra_cool_start)
    cool_end = float(args.extra_cool_end)
    cool_prim_frac = max(0.0, 1.0 - cool_end) + 0.5 * max(0.0, cool_end - cool_start)
    active_frac = max(0.10, cool_start)
    rem_target_passes = max(0.35, float(args.extra_pass_cap) - cool_prim_frac * est_raw_passes)
    p_steady = 1.0 - (rem_target_passes / max(1e-3, active_frac * max(0.2, est_raw_passes)))
    p_steady = min(float(args.extra_p_max), max(float(args.extra_p_min), p_steady))
    # Protect Pass 1 of primary `/data/train` when raw passes <= 3.5; mix immediately in high-repeat regimes
    if est_raw_passes <= 3.5 and prim_passes < 0.85:
        p_base = min(p_steady, float(args.extra_p_pass1))
    else:
        p_base = p_steady
    if t_frac <= cool_start:
        return p_base
    prog = (t_frac - cool_start) / max(1e-6, cool_end - cool_start)
    return p_base * max(0.0, 1.0 - prog)


# ------------------------------------ Zero-PyTorch Subprocess Codec & Exact 9-Class Tagger
class _LiteCopyTikTok:
    """Minimal zero-PyTorch loader for `custom_tok.json` matching `M.CopyTikTok` encoding bit-for-bit."""

    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        tokens_b64 = d["tokens_b64"]
        mergeable_ranks = {base64.b64decode(b64): i for i, b64 in enumerate(tokens_b64)}
        special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.pat_str = d["pat_str"]
        self.vocab_size = int(d["vocab_size"])
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.special_tokens = special_tokens
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_lite",
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        self.pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            if 0 <= idx < self.vocab_size:
                self.pb[idx] = b_seq
        for s, idx in special_tokens.items():
            if 0 <= idx < self.vocab_size:
                self.pb[idx] = s.encode("utf-8")
        self.pb_lens = np.array([len(b) for b in self.pb], dtype=np.int32)
        self._str_to_id = dict(special_tokens)
        for b_seq, idx in mergeable_ranks.items():
            try:
                self._str_to_id[b_seq.decode("utf-8")] = idx
            except UnicodeDecodeError:
                pass

    def token_to_id(self, s: str):
        return self._str_to_id.get(s)

    def encode_list(self, s: str) -> list:
        try:
            return self._enc.encode(s, allowed_special="all")
        except UnicodeEncodeError:
            s_clean = s.encode("utf-8", "surrogatepass").decode("utf-8", "replace")
            return self._enc.encode(s_clean, allowed_special="all")

    def encode_np(self, s: str):
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                return enc_np(s, allowed_special="all")
            except UnicodeEncodeError:
                pass
        return np.asarray(self.encode_list(s), dtype=np.uint32)


class _LiteTagger:
    """Zero-PyTorch exact port of `AtomicThinkMixin + _BaseToolArgsTokenTagger`."""

    def __init__(self, tok: _LiteCopyTikTok, canon_lut: np.ndarray, mask_empty_args: bool = False):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)
        self.mask_empty_args = bool(mask_empty_args)
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode_list("assistant")
        self.user_ids = tok.encode_list("user")
        self.sys_ids = tok.encode_list("system")
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf = tok.token_to_id("\n")
        self.slow = np.array([not p or b"<" in p for p in tok.pb], dtype=bool)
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
        for k in range(1, rl):
            if ids[p + 1 + k] != role_ids[k]:
                return False
        return True

    def _think_prefix(self, body):
        if self.think_open is None or self.think_close is None or not len(body):
            return 0
        i = int(body[0] == self.lf)
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1:] == self.think_close)
        end = i + 1 + int(close[0]) if len(close) else len(body)
        if self.slow[body[i + 1:end]].any():
            return 0
        return end + (end < len(body))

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
                    skip = self._think_prefix(body_ids)
                    if skip:
                        loc_cat[:skip] = 3
                        body_ids = body_ids[skip:]
                    b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)

                    pos = 0
                    if not skip and b_raw.startswith(b"\n"):
                        pos = 1
                    if not skip and b_raw.startswith(b"<think>", pos):
                        mt = _THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[skip:skip + len(body_ids)]
                    if pos:
                        body_cat[:ends.searchsorted(pos, side="right")] = 3
                    for pattern, group, cat in ((_TOOL_B, 0, 5), (_ARGS_B, 1, 6)):
                        for match in pattern.finditer(b_raw, pos):
                            a, b = match.span(group)
                            i, j = ends.searchsorted((a, b), side="right")
                            if cat == 6 and self.mask_empty_args and b_raw[a:b].strip() == b"{}":
                                body_cat[i:j] = 0
                                continue
                            body_cat[i:j] = cat
                    body_cat[lens == 0] = 4

                full_cat[c_start:q + 1] = loc_cat

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 1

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


def encode_and_tag_extra_text(txt: str, tok: _LiteCopyTikTok, tagger: _LiteTagger):
    if txt.startswith(BOS_STR):
        txt = txt[len(BOS_STR):]
    if txt.endswith(EOS_STR):
        txt = txt[:-len(EOS_STR)]
    body_ids = tok.encode_np(txt) if txt else np.zeros(0, dtype=np.uint32)
    n_b = int(len(body_ids))
    n_i = n_b + 2
    arr = np.empty(n_i, dtype=np.uint16)
    arr[0] = tok.bos_id
    if n_b > 0:
        arr[1:1 + n_b] = body_ids
    arr[1 + n_b] = tok.eos_id
    ids_no_eos = arr[:-1].astype(np.int64, copy=False)
    cats = tagger.tag_session_slice(ids_no_eos, 0, n_i)
    return arr, cats


def _iter_rank_gz_lines(gz_path: str, rank: int, world: int, start_skip: int = 0):
    line_idx = 0
    with gzip.open(gz_path, "rb") as gz_raw:
        reader = io.BufferedReader(gz_raw, buffer_size=4 << 20)
        for raw_line in reader:
            if line_idx < start_skip:
                line_idx += 1
                continue
            my_turn = (line_idx % world) == rank
            line_idx += 1
            if my_turn and raw_line:
                yield line_idx - 1, raw_line


def _worker_entry(cfg_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    seed = int(cfg["seed"])
    max_seq_len = int(cfg["max_seq_len"])
    ctx_warmup = int(cfg.get("ctx_warmup", 128))
    req_think = bool(cfg.get("req_think", True))
    mask_empty_args = bool(cfg.get("mask_empty_args", False))
    sources = cfg["sources"]
    holdout_repos = set(cfg.get("holdout_repos", []))
    prim_res1_repos = set(cfg.get("prim_res1_repos", []))
    holdout_update_path = cfg.get("holdout_update_path", "")

    if not sources:
        return

    tok = _LiteCopyTikTok(cfg["tok_path"])
    canon_lut = np.load(cfg["canon_lut_path"])
    tagger = _LiteTagger(tok, canon_lut, mask_empty_args=mask_empty_args)
    rng = np.random.default_rng((seed, 71717, rank))

    # Stagger initial rank offset by `rank * 200` lines so language-sorted files mix across ranks immediately
    weights = np.array([max(0.05, float(s.get("weight", 1.0))) for s in sources], dtype=np.float64)
    probs = weights / weights.sum()
    iters = [_iter_rank_gz_lines(s["path"], rank, world, start_skip=rank * 200) for s in sources]
    sweeps = [0] * len(sources)
    repo_counts = {}
    large_prim = len(prim_res1_repos) >= 500
    reservoir = []
    res_min_emit = 10
    res_max = 48
    out_buf = sys.stdout.buffer
    emitted = 0
    last_upd_mtime = 0.0

    try:
        while True:
            if holdout_update_path and (emitted % 32 == 0) and os.path.isfile(holdout_update_path):
                try:
                    mt = os.path.getmtime(holdout_update_path)
                    if mt > last_upd_mtime:
                        with open(holdout_update_path, "r", encoding="utf-8") as fu:
                            upd = json.load(fu)
                        holdout_repos.update(upd.get("holdout_repos", []))
                        last_upd_mtime = mt
                except Exception:
                    pass

            s_idx = int(rng.choice(len(sources), p=probs))
            src_info = sources[s_idx]
            try:
                l_no, raw_line = next(iters[s_idx])
            except StopIteration:
                sweeps[s_idx] += 1
                iters[s_idx] = _iter_rank_gz_lines(src_info["path"], rank, world)
                try:
                    l_no, raw_line = next(iters[s_idx])
                except StopIteration:
                    continue

            # Fast 320-byte header gate BEFORE `json.loads`
            hdr = raw_line[:320]
            if src_info.get("require_res1", True):
                m_res = _RE_HDR_RES_B.search(hdr)
                if m_res is not None and m_res.group(1) not in (b"true", b"1"):
                    continue

            m_rk = _RE_HDR_REPO_B.search(hdr) or _RE_HDR_REPO2_B.search(hdr)
            rk_hdr = ""
            if m_rk is not None:
                try:
                    rk_hdr = canon_repo_key(m_rk.group(1).decode("utf-8", "replace"))
                except Exception:
                    rk_hdr = ""
                if rk_hdr and rk_hdr in holdout_repos:
                    continue
                if rk_hdr:
                    sw = sweeps[s_idx]
                    is_r2 = rk_hdr in prim_res1_repos
                    cap = (2 if is_r2 else 4) * (1 << min(4, sw))
                    if repo_counts.get(rk_hdr, 0) >= cap:
                        continue
                    if large_prim and is_r2:
                        m_lg = _RE_HDR_LANG_B.search(hdr)
                        if m_lg is not None and m_lg.group(1).lower() == b"python":
                            if ((l_no // world) % 3) != 0:
                                continue

            try:
                rec = json.loads(raw_line.decode("utf-8"))
            except Exception:
                continue

            if src_info.get("require_res1", True):
                if rec.get("resolved") not in (True, 1, "1", "true"):
                    continue
            rk = canon_repo_key(rec.get("repo_key") or rec.get("repo") or rk_hdr)
            if rk and rk in holdout_repos:
                continue

            txt = rec.get("text") or ""
            if len(txt) < 64:
                continue
            if req_think and ("<think>" not in txt or "</think>" not in txt):
                continue

            arr, cats = encode_and_tag_extra_text(txt, tok, tagger)
            if len(arr) < 16:
                continue
            if rk:
                repo_counts[rk] = repo_counts.get(rk, 0) + 1

            sf = 0
            if len(arr) > max_seq_len:
                stride = max(1, max_seq_len // 2)
                n_wins = (len(arr) - max_seq_len + stride - 1) // stride + 1
                w_sel = int(rng.integers(0, n_wins))
                off = min(w_sel * stride, len(arr) - max_seq_len)
                arr = np.ascontiguousarray(arr[off:off + max_seq_len])
                cats = np.ascontiguousarray(cats[off:off + max_seq_len])
                if off > 0:
                    sf = min(ctx_warmup, max_seq_len // 4)

            item = (arr, cats, int(sf))
            if len(reservoir) < res_max:
                reservoir.append(item)
                if len(reservoir) < res_min_emit:
                    continue
                pick = int(rng.integers(0, len(reservoir)))
                emit_item = reservoir.pop(pick)
            else:
                pick = int(rng.integers(0, len(reservoir)))
                emit_item = reservoir[pick]
                reservoir[pick] = item

            e_arr, e_cats, e_sf = emit_item
            hdr_bin = struct.pack("<II", int(len(e_arr)), int(e_sf))
            out_buf.write(hdr_bin)
            out_buf.write(memoryview(e_arr))
            out_buf.write(memoryview(e_cats))
            out_buf.flush()
            emitted += 1
    except (BrokenPipeError, EOFError, KeyboardInterrupt):
        return


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = stream.read(rem)
        if not b:
            return b""
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def _pad_tail_2048_local(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


class DynExtraClient:
    """Non-blocking per-rank extra window client (`0.000 ms` GPU wait, `cats` shifted `+10` -> `10..19`)."""

    def __init__(self, cfg: dict, cfg_path: str):
        self.cfg_path = cfg_path
        self.holdout_update_path = cfg.get("holdout_update_path", "")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        self.q = queue.Queue(maxsize=48)
        self._carry = None
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._rng = np.random.default_rng((int(cfg["seed"]), 91919, int(cfg["rank"])))
        self.windows_served = 0
        self.tokens_served = 0
        self._proc = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), "--worker", cfg_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self._thr = threading.Thread(target=self._reader_loop, daemon=True)
        self._thr.start()

    def _reader_loop(self):
        stream = self._proc.stdout
        try:
            while not self._stop_evt.is_set():
                hdr = _read_exact(stream, 8)
                if len(hdr) < 8:
                    break
                n_toks, sf = struct.unpack("<II", hdr)
                if n_toks == 0 or n_toks > (1 << 20):
                    break
                b_ids = _read_exact(stream, n_toks * 2)
                if len(b_ids) < n_toks * 2:
                    break
                b_cats = _read_exact(stream, n_toks)
                if len(b_cats) < n_toks:
                    break
                arr = np.frombuffer(b_ids, dtype=np.uint16).copy()
                cats = np.frombuffer(b_cats, dtype=np.uint8).copy()
                seg = (arr, cats, int(sf))
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(seg, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except Exception:
            pass

    def update_holdout_repos(self, holdout_repos):
        if not self.holdout_update_path:
            return
        tmp = self.holdout_update_path + f".tmp.{os.getpid()}"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"holdout_repos": sorted(holdout_repos)}, f)
            os.replace(tmp, self.holdout_update_path)
        except Exception:
            pass

    def try_assemble_window(
        self,
        T: int,
        bos_id: int,
        eos_id: int,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        ctx_warmup: int = 128,
    ):
        """Non-blocking assembly of a `T`-token extra window with `cats` shifted `+10` (`10..19`)."""
        if self._stop_evt.is_set():
            return None
        with self._lock:
            if self._carry is not None:
                first = self._carry
                self._carry = None
            else:
                try:
                    first = self.q.get_nowait()
                except queue.Empty:
                    return None

            segs = [first]
            used = len(first[0])
            while used < T and len(segs) < 6:
                try:
                    nxt = self.q.get_nowait()
                except queue.Empty:
                    break
                if used + len(nxt[0]) <= T:
                    segs.append(nxt)
                    used += len(nxt[0])
                else:
                    self._carry = nxt
                    break

            ids = np.full(T, bos_id, dtype=np.int64)
            cats = np.zeros(T, dtype=np.uint8)
            elig_tgt = np.zeros(T, dtype=bool)
            pos = 0
            warm = min(max(0, int(ctx_warmup)), T // 4)

            for s_arr, s_cats, s_sf in segs:
                L_raw = len(s_arr)
                if L_raw > T and pos == 0:
                    stride = max(1, T // 2)
                    n_wins = (L_raw - T + stride - 1) // stride + 1
                    w_sel = int(self._rng.integers(0, n_wins))
                    off = min(w_sel * stride, L_raw - T)
                    s_arr = s_arr[off:off + T]
                    s_cats = s_cats[off:off + T]
                    if off > 0:
                        s_sf = max(int(s_sf), warm)
                    L_raw = T
                L = min(L_raw, T - pos)
                if L <= 0:
                    break
                ids[pos:pos + L] = s_arr[:L]
                sf_eff = min(int(s_sf), L)
                if sf_eff < L:
                    elig_tgt[pos + sf_eff:pos + L] = True
                    c_seg = np.array(s_cats[sf_eff:L], dtype=np.uint8, copy=True)
                    if orphan_damp and sf_eff > 0 and orphan_prefix > sf_eff:
                        damp_end = min(len(c_seg), orphan_prefix - sf_eff)
                        if damp_end > 0:
                            pre = c_seg[:damp_end]
                            pre[pre == 7] = 9
                    # Shift extra categories `0..9 -> 10..19` for 20-category `ExtraRoleGate`!
                    c_seg = c_seg + np.uint8(10)
                    cats[pos + sf_eff:pos + L] = c_seg
                pos += L

            _pad_tail_2048_local(ids, pos, T, eos_id)
            self.windows_served += 1
            self.tokens_served += int(elig_tgt.sum())
            return ids, cats, elig_tgt

    def stop(self):
        if self._stop_evt.is_set():
            return
        self._stop_evt.set()
        if self._proc is not None:
            try:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
            except Exception:
                pass
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=1.0)
            except Exception:
                pass
            self._proc = None
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=1.0)
            self._thr = None
        for p in (self.cfg_path, self.holdout_update_path):
            if p and os.path.isfile(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        _worker_entry(sys.argv[2])
