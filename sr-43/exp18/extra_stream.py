"""Zero-idle parallel multi-rank streaming, OpenHandsNorm & tiered curriculum mixing for `/data/train/extra/`."""

import gzip
import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import zlib

import numpy as np
import pyarrow as pa
import torch
import torch.distributed as dist

_WS_REPO_RE = re.compile(r"/workspace/([A-Za-z0-9_.\-]+)")
_USER_HDR = "<|start_header_id|>user<|end_header_id|>"
_EOT_TAG = "<|eot_id|>"
_TC_SPAN_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def extract_first_user_prompt_crc32(txt: str) -> int:
    """Compute a whitespace-normalized CRC32 of the first user turn (for dynamic train-vs-extra prompt dedup)."""
    p0 = txt.find(_USER_HDR)
    if p0 < 0:
        return 0
    s = p0 + len(_USER_HDR)
    p1 = txt.find(_EOT_TAG, s)
    seg = txt[s:p1] if p1 > s else txt[s:s + 2048]
    norm = " ".join(seg[:1024].split())
    if len(norm) < 40:
        return 0
    return zlib.crc32(norm.encode("utf-8", errors="ignore")) & 0xFFFFFFFF


def has_consecutive_tc_loop(txt: str, min_repeat: int = 3) -> bool:
    """Return True if a trajectory emits `min_repeat` consecutive identical `<tool_call>` payloads."""
    if min_repeat < 2 or txt.count("<tool_call>") < min_repeat:
        return False
    prev = None
    run = 0
    for m in _TC_SPAN_RE.finditer(txt):
        cur = m.group(1).strip()
        if cur == prev:
            run += 1
            if run >= min_repeat:
                return True
        else:
            prev = cur
            run = 1
    return False


def extract_repo_key_from_text(txt: str) -> str:
    m = _WS_REPO_RE.search(txt)
    if not m:
        return ""
    slug = m.group(1).strip().rstrip("/\"'`,;:)]}")
    parts = slug.split("__")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}".lower()
    return slug.lower()


def extract_repo_keys_parallel(src_toks, src_offs, src_dec, rank: int, world: int, use_ddp: bool, max_head_toks: int = 3500):
    """Extracts lowercase `repo_key` for every doc in `src_offs` in parallel across ranks (`~1-2s` on 8 ranks)."""
    n = len(src_offs)
    local_pairs = []
    for i in range(rank, n, world):
        lo = int(src_offs[i, 0])
        hi = min(int(src_offs[i, 1]), lo + max_head_toks)
        txt, _, _ = src_dec.decode_body(src_toks, lo, hi)
        local_pairs.append((i, extract_repo_key_from_text(txt)))
    if use_ddp and world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_pairs)
        repos = [""] * n
        for part in gathered:
            if part:
                for idx, rk in part:
                    repos[idx] = rk
        return repos
    repos = [""] * n
    for idx, rk in local_pairs:
        repos[idx] = rk
    return repos


def extract_openhands_sys_header(src_toks, src_offs, src_dec, max_scan_docs: int = 32) -> str:
    """Extracts the exact `/data/train` OpenHands system prompt header (up to `<|eot_id|>`) for deterministic `OpenHandsNorm`."""
    n = min(len(src_offs), max_scan_docs)
    for i in range(n):
        lo = int(src_offs[i, 0])
        hi = min(int(src_offs[i, 1]), lo + 4096)
        txt, _, _ = src_dec.decode_body(src_toks, lo, hi)
        if txt.startswith("<|begin_of_text|>"):
            txt = txt[len("<|begin_of_text|>"):]
        eot = txt.find("<|eot_id|>")
        if eot > 2000 and "OpenHands" in txt[:eot]:
            return txt[:eot]
    return ""


def make_extra_cache_dir(out_dir: str, rank: int, use_ddp: bool, world: int) -> str:
    """Creates a disk-backed `/tmp` (never `/dev/shm` — avoids Cause N8 cgroup tmpfs RAM OOM) directory for extra token/category memmaps (cleaned up in `finally:`)."""
    cache_dir = None
    if rank == 0:
        try:
            tag = f"nanotb_extra_{os.getpid()}_{int(time.time())}"
            chosen_root = None
            for cand in (tempfile.gettempdir(), "/tmp", out_dir):
                if cand and os.path.isdir(cand) and os.access(cand, os.W_OK):
                    try:
                        free_gb = shutil.disk_usage(cand).free / (1024 ** 3)
                        if free_gb >= 20.0 or cand == out_dir:
                            chosen_root = cand
                            break
                    except Exception:
                        pass
            if chosen_root is None:
                chosen_root = out_dir
            cache_dir = os.path.join(chosen_root, tag)
            os.makedirs(cache_dir, exist_ok=True)
        except Exception:
            traceback.print_exc()
            cache_dir = os.path.join(out_dir, "_extra_cache")
            os.makedirs(cache_dir, exist_ok=True)
    if use_ddp and world > 1:
        box = [cache_dir]
        dist.broadcast_object_list(box, src=0)
        cache_dir = box[0]
    return cache_dir


def parse_kv_spec(spec: str, cast_fn=float) -> dict:
    out = {}
    for item in (spec or "").split(","):
        item = item.strip()
        if not item or ":" not in item:
            continue
        k, v = item.split(":", 1)
        k = k.strip()
        try:
            out[k] = cast_fn(v.strip())
        except Exception:
            pass
    return out


_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_EMPTY_TERM_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"(?:submit|finish)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_EMPTY_FINISH_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"finish"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>\s*<\|eot_id\|>'
    r'(?:\s*<\|start_header_id\|>tool<\|end_header_id\|>\s*<tool_response>.*?</tool_response>\s*<\|eot_id\|>)?',
    re.DOTALL,
)
_BASH_SUBMIT_RE = re.compile(
    r'<tool_call>(?:(?!</tool_call>).)*?COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT(?:(?!</tool_call>).)*?</tool_call>\s*<\|eot_id\|>'
    r'(?:\s*<\|start_header_id\|>tool<\|end_header_id\|>\s*<tool_response>.*?</tool_response>\s*<\|eot_id\|>)?',
    re.DOTALL,
)
_JSON_TOOL_RESP_RE = re.compile(
    r"<tool_response>(\s*\{(?:(?!</tool_response>).)*?\}\s*)</tool_response>",
    re.DOTALL,
)


def _truncate_empty_term_turn(txt: str) -> str:
    """Truncates ONLY trailing post-system empty-dict submit{}/finish{} assistant turns (no subsequent `<tool_call>`), preserving c8..c12 post-submit review-and-fix loops while Cat-10 masks mid-trajectory empty `{}` args."""
    if '"submit"' not in txt and '"finish"' not in txt:
        return txt
    sys_end = txt.find("<|eot_id|>", 0, 24576)
    search_lo = (sys_end + 10) if sys_end > 0 else 0
    while True:
        last_m = None
        for m in _EMPTY_TERM_TC_RE.finditer(txt, search_lo):
            last_m = m
        if last_m is None or "<tool_call>" in txt[last_m.end():]:
            break
        asst_start = txt.rfind(_ASST_HDR, search_lo, last_m.start())
        if asst_start < search_lo:
            break
        txt = txt[:asst_start]
    return txt


def _ws_slug_from_repo_key(repo_key: str) -> str:
    rk = (repo_key or "").strip()
    return rk.replace("_", "__", 1) if "_" in rk else (rk or "repo")


def apply_openhands_norm(txt: str, repo_key: str, oh_sys_header: str) -> str:
    """Deterministic OpenHands schema normalization for `extra/c8`, `extra/c11`, `extra/c12` (`str_replace_editor` + `<think>`)."""
    if oh_sys_header:
        eot = txt.find("<|eot_id|>")
        if eot > 0:
            txt = oh_sys_header + txt[eot:]
    txt = txt.replace('{"name": "bash", ', '{"name": "execute_bash", ')
    txt = txt.replace('{"name": "submit", ', '{"name": "finish", ')
    txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    txt = txt.replace("<tool_response>OBSERVATION:", "<tool_response>")
    if "/testbed" in txt:
        ws_slug = _ws_slug_from_repo_key(repo_key)
        txt = txt.replace("/testbed", f"/workspace/{ws_slug}__1.0")
    txt = _truncate_empty_term_turn(txt)
    return txt


def apply_extra_a_norm(txt: str, repo_key: str, oh_sys_header: str) -> str:
    """Deterministic `ExtraANorm` (`#a41f302`): canonicalize `extra/a`'s `9,546 B` system header, `/workspace/<repo>` path, and strip the empty `finish{}` tool-call trap."""
    if oh_sys_header:
        eot = txt.find("<|eot_id|>")
        if eot > 0:
            txt = oh_sys_header + txt[eot:]
    rk = (repo_key or "").strip()
    if "_" in rk:
        short_repo = rk.split("_", 1)[1]
        ws_slug = rk.replace("_", "__", 1)
        if short_repo and f"/workspace/{short_repo}" in txt and f"/workspace/{ws_slug}" not in txt:
            txt = re.sub(
                rf"/workspace/{re.escape(short_repo)}(?![A-Za-z0-9_\-])",
                f"/workspace/{ws_slug}__1.0",
                txt,
            )
    txt = _truncate_empty_term_turn(txt)
    return txt


def _unwrap_json_tool_resp(m: re.Match) -> str:
    raw = m.group(1)
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and "returncode" in obj:
            out_s = obj.get("output")
            if isinstance(out_s, str):
                return f"<tool_response>{out_s}</tool_response>"
            h_s = obj.get("output_head")
            if isinstance(h_s, str):
                t_s = obj.get("output_tail")
                t_s = t_s if isinstance(t_s, str) else ""
                elided = obj.get("elided_chars", 0)
                mid = f"\n[... {elided} characters omitted ...]\n" if elided else "\n...\n"
                return f"<tool_response>{h_s}{mid}{t_s}</tool_response>"
    except Exception:
        pass
    return m.group(0)


def apply_openhands_bash_norm(txt: str, repo_key: str, oh_sys_header: str) -> str:
    """Deterministic `OpenHandsBashNorm` (`#04556b5`) for `extra/c4` & `extra/c5`: system prompt, `bash->execute_bash`, `/testbed->/workspace/<org>__<repo>__1.0`, unwrap JSON `<tool_response>`, strip `COMPLETE_TASK_AND_SUBMIT`."""
    if oh_sys_header:
        eot = txt.find("<|eot_id|>")
        if eot > 0:
            txt = oh_sys_header + txt[eot:]
    txt = txt.replace('{"name": "bash", ', '{"name": "execute_bash", ')
    if "/testbed" in txt:
        ws_slug = _ws_slug_from_repo_key(repo_key)
        txt = txt.replace("/testbed", f"/workspace/{ws_slug}__1.0")
    if '"returncode"' in txt:
        txt = _JSON_TOOL_RESP_RE.sub(_unwrap_json_tool_resp, txt)
    if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in txt:
        txt = _BASH_SUBMIT_RE.sub("<|eot_id|>", txt)
    return txt


_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{"name"\s*:\s*"([^"]+)"')
_KNOWN_OH_TOOLS = frozenset({"execute_bash", "bash", "str_replace_editor", "finish", "submit", "think"})


def _probe_extra_subset(gz_path: str, probe_lines: int = 32):
    """Inspect a single `<extra_dir>/<sub>/sessions.jsonl.gz` without hardcoding subset names."""
    if not gz_path or not os.path.isfile(gz_path):
        return None
    gz_mb = os.path.getsize(gz_path) / (1024.0 * 1024.0)
    n = n_res = n_think = n_tc = 0
    tools = set()
    try:
        with gzip.open(gz_path, "rt", errors="ignore") as fh:
            for line in fh:
                if n >= probe_lines:
                    break
                n += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                txt = obj.get("text", "")
                if obj.get("resolved") in (1, True, "1", "true"):
                    n_res += 1
                if "<think>" in txt:
                    n_think += 1
                if "<tool_call>" in txt:
                    n_tc += 1
                for tn in _TOOL_NAME_RE.findall(txt):
                    tools.add(tn)
    except Exception:
        return None
    if n <= 0:
        return None
    res_rate = n_res / float(n)
    think_rate = n_think / float(n)
    tc_rate = n_tc / float(n)
    foreign = tools - _KNOWN_OH_TOOLS
    if think_rate < 0.50 or tc_rate < 0.50 or res_rate < 0.15 or foreign:
        return None
    has_exec_bash = "execute_bash" in tools
    has_str_edit = "str_replace_editor" in tools
    has_bash = "bash" in tools
    if has_exec_bash and has_str_edit:
        mode = "native"
        base_w = 2.2
    elif has_str_edit:
        mode = "oh_norm"
        base_w = 1.4
    elif has_bash:
        mode = "oh_bash_norm"
        base_w = 1.25
    else:
        return None
    w = round(base_w * (0.55 + 0.45 * res_rate), 2)
    stride = max(1, min(12, int(round(gz_mb / 550.0))))
    prio = w * (max(gz_mb, 100.0) ** 0.35)
    is_all_res = (res_rate >= 0.95) and (mode == "native")
    mode_cfg = {
        "mode": mode,
        "require_res1": not is_all_res,
        "require_think": not is_all_res,
        "do_oh_norm": (mode == "oh_norm"),
        "do_bash_norm": (mode == "oh_bash_norm"),
        "do_extra_a_norm": is_all_res,
    }
    return prio, w, stride, mode_cfg, round(gz_mb, 1), round(res_rate, 2)


def discover_extra_subsets(extra_dir: str, max_subsets: int = 8, probe_lines: int = 16):
    """Dynamically probe `<extra_dir>/*/sessions.jsonl.gz` (zero hardcoded subset names, §1.2 compliant).

    Returns `(subsets, tier_weights, sub_strides, sub_modes, report)` where `sub_modes[sub]` is a dict:
    `{"mode": "native"|"oh_norm"|"oh_bash_norm", "require_res1": bool, "require_think": bool, "do_extra_a_norm": bool}`.
    """
    if not extra_dir or not os.path.isdir(extra_dir):
        return [], {}, {}, {}, []
    from concurrent.futures import ThreadPoolExecutor
    entries = []
    for name in sorted(os.listdir(extra_dir)):
        gz_path = os.path.join(extra_dir, name, "sessions.jsonl.gz")
        if os.path.isfile(gz_path):
            entries.append((name, gz_path))
    if not entries:
        return [], {}, {}, {}, []
    with ThreadPoolExecutor(max_workers=min(8, len(entries))) as ex:
        probed_list = list(ex.map(lambda item: (item[0], _probe_extra_subset(item[1], probe_lines=probe_lines)), entries))
    candidates = []
    for name, probed in probed_list:
        if probed is None:
            continue
        prio, w, stride, mode_cfg, gz_mb, res_rate = probed
        candidates.append((prio, name, w, stride, mode_cfg, gz_mb, res_rate))
    candidates.sort(key=lambda x: (-x[0], x[1]))
    chosen = candidates[:max(1, int(max_subsets))]
    subsets = [c[1] for c in chosen]
    tier_weights = {c[1]: c[2] for c in chosen}
    sub_strides = {c[1]: c[3] for c in chosen}
    sub_modes = {c[1]: c[4] for c in chosen}
    report = [{"sub": c[1], "mode": c[4]["mode"], "w": c[2], "stride": c[3], "mb": c[5], "res": c[6]} for c in chosen]
    return subsets, tier_weights, sub_strides, sub_modes, report


class AsyncExtraCorpusBuilder:
    """Streams, fast-prefilters (`resolved==1`, `<think>`), optionally `OpenHandsNorm`-normalizes, tokenizes, and pre-tags one `/data/train/extra/<sub>` per rank."""

    def __init__(
        self,
        extra_dir: str,
        subsets: list,
        ctok,
        tagger_cls,
        tmp_dir: str,
        rank: int,
        world: int,
        max_toks_per_sub: int = 0,
        flush_every_toks: int = 40_000_000,
        encode_threads: int = 4,
        batch_docs: int = 32,
        oh_norm: bool = True,
        oh_sys_header: str = "",
        sub_strides: dict = None,
        holdout_repos: set = None,
        train_all_repos: set = None,
        train_res1_repos: set = None,
        mask_empty_args: bool = True,
        smoke_mode: bool = False,
        sub_modes: dict = None,
        train_prompt_hashes: set = None,
        drop_tc_loops: bool = True,
    ):
        self.extra_dir = extra_dir
        self.subsets = [s.strip() for s in subsets if s and s.strip()]
        self.ctok = ctok
        self.tagger_cls = tagger_cls
        self.tmp_dir = tmp_dir
        self.rank = int(rank)
        self.world = int(world)
        self.max_toks_per_sub = int(max_toks_per_sub)
        self.flush_every_toks = int(max(1_000_000, flush_every_toks))
        self.encode_threads = int(max(1, encode_threads))
        self.batch_docs = int(max(4, batch_docs))
        self.oh_norm = bool(oh_norm)
        self.oh_sys_header = str(oh_sys_header or "")
        self.sub_strides = dict(sub_strides or {})
        self.holdout_repos = set(holdout_repos or ())
        self.train_all_repos = set(train_all_repos or ())
        self.train_res1_repos = set(train_res1_repos or ())
        self.mask_empty_args = bool(mask_empty_args)
        self.smoke_mode = bool(smoke_mode)
        self.sub_modes = dict(sub_modes or {})
        self.train_prompt_hashes = set(train_prompt_hashes or ())
        self.drop_tc_loops = bool(drop_tc_loops)

        if not self.subsets:
            self.sub = None
            self.sub_shard_id = 0
            self.sub_num_shards = 1
        elif self.rank < len(self.subsets):
            self.sub = self.subsets[self.rank]
            if (not self.smoke_mode) and self.world > len(self.subsets):
                assigned = [self.subsets[r % len(self.subsets)] for r in range(self.world)]
                same_ranks = [r for r, s in enumerate(assigned) if s == self.sub]
                self.sub_shard_id = same_ranks.index(self.rank)
                self.sub_num_shards = len(same_ranks)
            else:
                self.sub_shard_id = 0
                self.sub_num_shards = 1
        elif (not self.smoke_mode) and self.world > len(self.subsets):
            assigned = [self.subsets[r % len(self.subsets)] for r in range(self.world)]
            self.sub = assigned[self.rank]
            same_ranks = [r for r, s in enumerate(assigned) if s == self.sub]
            self.sub_shard_id = same_ranks.index(self.rank)
            self.sub_num_shards = len(same_ranks)
        else:
            self.sub = None
            self.sub_shard_id = 0
            self.sub_num_shards = 1
        self.gz_path = os.path.join(self.extra_dir, self.sub, "sessions.jsonl.gz") if self.sub else None
        if self.gz_path and not os.path.isfile(self.gz_path):
            self.sub = None
            self.gz_path = None

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._snapshot = None
        self._err = None
        self._thr = None
        if self.sub is not None:
            self._thr = threading.Thread(target=self._run, daemon=True, name=f"extra_{self.sub}_r{self.rank}")
            self._thr.start()

    def get_snapshot(self):
        with self._lock:
            return self._snapshot

    def stop(self):
        self._stop_evt.set()
        if self._thr is not None:
            self._thr.join(timeout=2.0)

    def _run(self):
        t0 = time.perf_counter()
        sub = self.sub
        prefix = os.path.join(self.tmp_dir, f"extra_{sub}_r{self.rank}")
        toks_path = f"{prefix}.toks.bin"
        cats_path = f"{prefix}.cats.bin"
        ver = 0
        offs_list = []
        tiers_list = []
        cur_off = 0
        next_flush = 200_000 if self.smoke_mode else self.flush_every_toks
        max_toks = 400_000 if self.smoke_mode else self.max_toks_per_sub
        n_seen = 0
        n_r2_pass = 0
        n_kept = 0
        n_prompt_dup = 0
        n_tc_loop = 0
        bos_id = int(self.ctok.bos_id)
        eos_id = int(self.ctok.eos_id)
        train_prompt_hashes = self.train_prompt_hashes
        drop_tc_loops = self.drop_tc_loops
        mcfg = self.sub_modes.get(sub)
        if mcfg is None:
            probed = _probe_extra_subset(self.gz_path)
            mcfg = probed[3] if probed is not None else {}
        require_res1 = bool(mcfg.get("require_res1", True))
        require_think = bool(mcfg.get("require_think", True))
        do_oh_norm = self.oh_norm and bool(mcfg.get("do_oh_norm", False))
        do_bash_norm = self.oh_norm and bool(mcfg.get("do_bash_norm", False))
        do_extra_a_norm = self.oh_norm and bool(mcfg.get("do_extra_a_norm", False))
        stride = 1 if self.smoke_mode else max(1, int(self.sub_strides.get(sub, 1)))
        holdout_repos = self.holdout_repos
        train_all_repos = self.train_all_repos
        train_res1_repos = self.train_res1_repos
        has_repo_tiers = bool(train_all_repos)
        stride_tier0 = has_repo_tiers and (len(train_all_repos) < 1000)
        sub_shard_id = int(self.sub_shard_id)
        sub_num_shards = int(self.sub_num_shards)

        def _publish(f_tok, f_cat, done: bool):
            nonlocal ver
            if cur_off <= 0 or not offs_list:
                return
            f_tok.flush()
            f_cat.flush()
            ver += 1
            offs_path = f"{prefix}.offs.v{ver}.npy"
            tiers_path = f"{prefix}.tiers.v{ver}.npy"
            offs_arr = np.asarray(offs_list, dtype=np.int64)
            tiers_arr = np.asarray(tiers_list, dtype=np.uint8)
            np.save(offs_path, offs_arr)
            np.save(tiers_path, tiers_arr)
            n_r0 = int(np.sum(tiers_arr == 0))
            n_r1 = int(np.sum(tiers_arr == 1))
            snap = {
                "sub": sub,
                "rank": self.rank,
                "toks_path": toks_path,
                "cats_path": cats_path,
                "offs_path": offs_path,
                "tiers_path": tiers_path,
                "n_docs": int(len(offs_list)),
                "n_r0": n_r0,
                "n_r1": n_r1,
                "n_toks": int(cur_off),
                "n_seen": int(n_seen),
                "n_prompt_dup": int(n_prompt_dup),
                "n_tc_loop": int(n_tc_loop),
                "done": bool(done),
                "wall_s": round(time.perf_counter() - t0, 1),
            }
            with self._lock:
                self._snapshot = snap

        try:
            tagger = self.tagger_cls(self.ctok)
            batch_texts = []
            batch_tiers = []

            def _flush_batch(f_tok, f_cat):
                nonlocal cur_off, n_kept, next_flush
                if not batch_texts:
                    return
                enc_list = self.ctok.encode_batch(batch_texts, num_threads=self.encode_threads)
                t_list = list(batch_tiers)
                batch_texts.clear()
                batch_tiers.clear()
                for ids_body, doc_tier in zip(enc_list, t_list):
                    if not ids_body:
                        continue
                    L = len(ids_body) + 2
                    arr = np.empty(L, dtype=np.int32)
                    arr[0] = bos_id
                    arr[1:-1] = ids_body
                    arr[-1] = eos_id
                    cats = tagger.tag_session_slice(arr, 0, L, mask_empty_args=self.mask_empty_args)
                    f_tok.write(arr.tobytes())
                    f_cat.write(cats.tobytes())
                    offs_list.append((cur_off, cur_off + L))
                    tiers_list.append(doc_tier)
                    cur_off += L
                    n_kept += 1
                if cur_off >= next_flush:
                    _publish(f_tok, f_cat, done=False)
                    next_flush = cur_off + self.flush_every_toks

            with open(toks_path, "wb") as f_tok, open(cats_path, "wb") as f_cat:
                with pa.input_stream(self.gz_path, compression="gzip") as f_in:
                    buf = b""
                    while not self._stop_evt.is_set():
                        if max_toks > 0 and cur_off >= max_toks:
                            break
                        chunk = f_in.read(2 << 20)
                        if not chunk:
                            break
                        buf += chunk
                        lines = buf.split(b"\n")
                        buf = lines.pop()
                        for ln in lines:
                            if not ln:
                                continue
                            n_seen += 1
                            if sub_num_shards > 1 and ((n_seen - 1) % sub_num_shards) != sub_shard_id:
                                continue
                            # Fast bytes pre-filter BEFORE json.loads (skips ~55% unresolved lines in <1us)
                            if require_res1:
                                head = ln[:512]
                                if (b'"resolved": 1' not in head) and (b'"resolved":1' not in head):
                                    continue
                            if require_think and (b"<think>" not in ln):
                                continue
                            if bool(mcfg.get("do_oh_norm", False)) and (b"str_replace_editor" not in ln):
                                continue
                            # Fast header repo_key classification BEFORE json.loads so Tier R0/R1 are NEVER strided!
                            doc_tier = 2
                            if has_repo_tiers or holdout_repos:
                                head_s = ln[:512]
                                rk_idx = head_s.find(b'"repo_key"')
                                if rk_idx >= 0:
                                    q1 = head_s.find(b'"', rk_idx + 10)
                                    q2 = head_s.find(b'"', q1 + 1) if q1 >= 0 else -1
                                    if q1 >= 0 and q2 > q1:
                                        rk_fast = head_s[q1 + 1:q2].decode("utf-8", errors="ignore").lower()
                                        if holdout_repos and rk_fast in holdout_repos:
                                            continue
                                        if has_repo_tiers and rk_fast:
                                            if rk_fast not in train_all_repos:
                                                doc_tier = 0  # Tier R0: brand-new repo!
                                            elif rk_fast not in train_res1_repos:
                                                doc_tier = 1  # Tier R1: rescued res0-only repo!
                                            else:
                                                doc_tier = 2  # Tier R2: already res=1 repo
                            # Stride Tier R2 and R0 so language-sorted subsets (b4/b1/c11/c12) sweep 0..100% of languages; ALWAYS keep 100% of Tier R1 rescued repos!
                            if stride > 1 and doc_tier != 1:
                                n_r2_pass += 1
                                if (n_r2_pass - 1) % stride != 0:
                                    continue
                            try:
                                obj = json.loads(ln)
                            except Exception:
                                continue
                            if require_res1 and int(obj.get("resolved", 0) or 0) != 1:
                                continue
                            rk = str(obj.get("repo_key", "") or "").lower()
                            if holdout_repos and rk and rk in holdout_repos:
                                continue
                            if has_repo_tiers and rk:
                                if rk not in train_all_repos:
                                    doc_tier = 0
                                elif rk not in train_res1_repos:
                                    doc_tier = 1
                                else:
                                    doc_tier = 2
                            txt = obj.get("text", "")
                            if not txt or len(txt) < 256:
                                continue
                            if train_prompt_hashes:
                                h_u = extract_first_user_prompt_crc32(txt)
                                if h_u and h_u in train_prompt_hashes:
                                    n_prompt_dup += 1
                                    continue
                            if drop_tc_loops and has_consecutive_tc_loop(txt, min_repeat=3):
                                n_tc_loop += 1
                                continue
                            if txt.startswith("<|begin_of_text|>"):
                                txt = txt[len("<|begin_of_text|>"):]
                            if txt.endswith("<|end_of_text|>"):
                                txt = txt[:-len("<|end_of_text|>")]
                            if do_oh_norm:
                                txt = apply_openhands_norm(txt, rk, self.oh_sys_header)
                            elif do_bash_norm:
                                txt = apply_openhands_bash_norm(txt, rk, self.oh_sys_header)
                            elif do_extra_a_norm:
                                txt = apply_extra_a_norm(txt, rk, self.oh_sys_header)
                            batch_texts.append(txt)
                            batch_tiers.append(doc_tier)
                            if len(batch_texts) >= self.batch_docs:
                                _flush_batch(f_tok, f_cat)
                                if self._stop_evt.is_set() or (max_toks > 0 and cur_off >= max_toks):
                                    break
                    if batch_texts and not self._stop_evt.is_set():
                        _flush_batch(f_tok, f_cat)
                _publish(f_tok, f_cat, done=True)
        except Exception as e:
            self._err = f"{type(e).__name__}: {e}"
            traceback.print_exc()


_ARG_BLK_PSUM_CACHE = {}


def _build_extra_arg_blk_psum(cats_path: str, c_mm):
    """Cached O(1)-query block-256 prefix sum of `<tool_args>` tokens (`cats in {6,7}`) for Data-v2.6 `prop_argdense` on `extra/`."""
    n_toks = int(len(c_mm))
    key = (str(cats_path), n_toks)
    cached = _ARG_BLK_PSUM_CACHE.get(key)
    if cached is not None:
        return cached
    n_blk = (n_toks + 255) // 256
    psum = np.zeros(n_blk + 1, dtype=np.int64)
    if n_toks > 0:
        chunk_blks = 65536
        blk_off = 0
        while blk_off < n_blk:
            b_hi = min(n_blk, blk_off + chunk_blks)
            t_lo = blk_off * 256
            t_hi = min(n_toks, b_hi * 256)
            sl = np.asarray(c_mm[t_lo:t_hi], dtype=np.uint8)
            is_arg = ((sl == 6) | (sl == 7)).astype(np.int64)
            pad = (b_hi - blk_off) * 256 - len(is_arg)
            if pad > 0:
                is_arg = np.pad(is_arg, (0, pad))
            psum[blk_off + 1 : b_hi + 1] = is_arg.reshape(-1, 256).sum(axis=1)
            blk_off = b_hi
        np.cumsum(psum, out=psum)
    if len(_ARG_BLK_PSUM_CACHE) > 64:
        _ARG_BLK_PSUM_CACHE.clear()
    _ARG_BLK_PSUM_CACHE[key] = psum
    return psum


def poll_extra_sources(extra_builder, core_toks, core_cats, use_ddp: bool, world: int, rank: int):
    """Deadlock-free DDP sync (`00:45 UTC` rule): gathers ready extra snapshots across all ranks and returns `(toks_sources, cats_sources, extra_entries)`."""
    try:
        local_snap = extra_builder.get_snapshot() if extra_builder is not None else None
    except Exception:
        traceback.print_exc()
        local_snap = None

    if use_ddp and world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_snap)
    else:
        gathered = [local_snap]

    valid_snaps = []
    for s in gathered:
        if isinstance(s, dict) and s.get("n_docs", 0) > 0 and s.get("n_toks", 0) > 0:
            if (
                os.path.isfile(s["toks_path"])
                and os.path.isfile(s["cats_path"])
                and os.path.isfile(s["offs_path"])
            ):
                valid_snaps.append(s)
    valid_snaps.sort(key=lambda d: (str(d["sub"]), int(d["rank"])))

    toks_sources = [core_toks]
    cats_sources = [core_cats]
    extra_entries = []
    for s in valid_snaps:
        try:
            n_toks = int(s["n_toks"])
            n_docs = int(s["n_docs"])
            t_mm = np.memmap(s["toks_path"], dtype=np.int32, mode="r", shape=(n_toks,))
            c_mm = np.memmap(s["cats_path"], dtype=np.uint8, mode="r", shape=(n_toks,))
            offs_arr = np.load(s["offs_path"])[:n_docs]
            tiers_path = s.get("tiers_path")
            tiers_arr = np.load(tiers_path)[:n_docs] if (tiers_path and os.path.isfile(tiers_path)) else np.full(n_docs, 2, dtype=np.uint8)
            src_id = len(toks_sources)
            toks_sources.append(t_mm)
            cats_sources.append(c_mm)
            extra_entries.append({
                "src_id": src_id,
                "sub": str(s["sub"]),
                "offs": offs_arr,
                "tiers": tiers_arr,
                "arg_blk_psum": _build_extra_arg_blk_psum(s["cats_path"], c_mm),
                "n_docs": int(len(offs_arr)),
                "n_r0": int(s.get("n_r0", 0)),
                "n_r1": int(s.get("n_r1", 0)),
                "n_toks": n_toks,
                "done": bool(s.get("done", False)),
                "wall_s": s.get("wall_s", 0.0),
            })
        except Exception:
            traceback.print_exc()
    return toks_sources, cats_sources, extra_entries


def _doc_segments_extra(
    s_idx: int,
    lo: int,
    hi: int,
    src_id: int,
    T: int,
    ctx_warmup: int,
    win_mode: str,
    one_win_per_sess: bool,
    rng,
    arg_blk_psum=None,
    ep: int = 0,
    arg_prop_gamma: float = 2.0,
    arg_prop_alpha: float = 0.02,
):
    """Generates length-`<=T` 5-tuple segments `(s_idx, a_lo, a_hi, sf, src_id)` for one extra document."""
    n = hi - lo
    if n <= 1:
        return []
    if n <= T:
        return [(s_idx, lo, hi, 0, src_id)]
    if win_mode == "prop_argdense":
        max_start = n - T
        warm_ad = min(max(0, int(ctx_warmup)), T // 4)
        n_psum = (len(arg_blk_psum) - 1) if arg_blk_psum is not None else 0
        if arg_blk_psum is not None and n_psum > 0 and max_start > 0:
            cands = np.arange(0, max_start + 1, 256, dtype=np.int64)
            if int(cands[-1]) < max_start:
                cands = np.append(cands, max_start)
            sf_arr = np.where(cands == 0, 0, np.minimum(cands, warm_ad))
            b_a = np.minimum(n_psum, (lo + cands + sf_arr) >> 8)
            b_b = np.minimum(n_psum, (lo + cands + T) >> 8)
            n_args = (arg_blk_psum[b_b] - arg_blk_psum[b_a]).astype(np.float64)
            gamma_p = max(0.0, float(arg_prop_gamma))
            alpha_p = max(0.0, float(arg_prop_alpha))
            if gamma_p == 1.0:
                w_raw = n_args
            elif gamma_p == 2.0:
                w_raw = n_args * n_args
            else:
                w_raw = np.power(np.maximum(0.0, n_args), gamma_p)
            mean_w = float(w_raw.mean())
            if mean_w > 0.0:
                w = w_raw + alpha_p * mean_w
                cdf = np.cumsum(w)
                hb = ((((int(s_idx) + 1) * 2654435761) ^ ((int(src_id) + 1) * 2246822519)) & 0xFFFFFFFF)
                hb = ((hb ^ (hb >> 16)) * 2246822519) & 0xFFFFFFFF
                u0 = float(hb) / 4294967296.0
                u_qmc = (u0 + float(int(ep)) * 0.6180339887498949) % 1.0
                u = u_qmc * float(cdf[-1])
                pick_i = min(len(cands) - 1, int(np.searchsorted(cdf, u, side="right")))
            else:
                pick_i = int(rng.integers(0, len(cands)))
            base_lo = int(cands[pick_i])
            jit_hi = min(255, max_start - base_lo)
            pos = base_lo + (int(rng.integers(0, jit_hi + 1)) if jit_hi > 0 else 0)
        else:
            pos = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        sf = 0 if pos == 0 else min(pos, warm_ad)
        return [(s_idx, lo + pos, lo + pos + T, sf, src_id)]
    if win_mode == "argdense":
        max_start = n - T
        warm_ad = min(max(0, int(ctx_warmup)), T // 4)
        n_psum = (len(arg_blk_psum) - 1) if arg_blk_psum is not None else 0
        best_pos = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        if arg_blk_psum is not None and n_psum > 0 and max_start > 0:
            best_cnt = -1
            for _ in range(3):
                cand = int(rng.integers(0, max_start + 1))
                sf_c = 0 if cand == 0 else min(cand, warm_ad)
                ba = min(n_psum, (lo + cand + sf_c) >> 8)
                bb = min(n_psum, (lo + cand + T) >> 8)
                cnt = int(arg_blk_psum[bb] - arg_blk_psum[ba])
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_pos = cand
        sf = 0 if best_pos == 0 else min(best_pos, warm_ad)
        return [(s_idx, lo + best_pos, lo + best_pos + T, sf, src_id)]
    if win_mode == "golden_part":
        S = max(1, T // 2)
        warm_p = min(max(128, int(ctx_warmup), T // 8), T // 4)
        max_shift = min(max(0, S - warm_p), max(0, n - T - warm_p))
        shift = int(rng.integers(0, max_shift + 1)) if max_shift > 0 else 0
        if one_win_per_sess:
            max_start = n - T
            pos = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
            sf = 0 if pos == 0 else warm_p
            return [(s_idx, lo + pos, lo + pos + T, sf, src_id)]
        out = [(s_idx, lo, lo + T, 0, src_id)]
        cur = T
        first_cont = True
        while cur < n:
            if first_cont:
                w_lo = T - warm_p - shift
                sf = T - w_lo
                first_cont = False
            else:
                w_lo = cur - warm_p
                sf = warm_p
            w_hi = min(n, w_lo + T)
            out.append((s_idx, lo + w_lo, lo + w_hi, sf, src_id))
            cur = w_hi
        return out
    if win_mode == "adaptive_jitter":
        warm_eff = min(max(0, int(ctx_warmup)), max(1, T // 8))
        stride_eff = max(1, T - warm_eff)
        max_start = n - T
        if max_start <= 0:
            return [(s_idx, lo, lo + T, 0, src_id)]
        k_win = 1 + max(0, (n - T + stride_eff // 2) // stride_eff)
        if one_win_per_sess:
            pos = int(rng.integers(0, max_start + 1))
            sf = 0 if pos == 0 else min(warm_eff, T // 4)
            return [(s_idx, lo + pos, lo + pos + T, sf, src_id)]
        out = []
        jitter = int(rng.integers(0, max(1, stride_eff)))
        starts = [0]
        cur = stride_eff + (jitter // 2)
        while cur < max_start and len(starts) < k_win:
            starts.append(cur)
            cur += stride_eff
        if starts[-1] < max_start:
            starts.append(max_start)
        for p_i, pos in enumerate(starts):
            sf = 0 if p_i == 0 else min(warm_eff, T // 4)
            out.append((s_idx, lo + pos, lo + pos + T, sf, src_id))
        return out
    max_start = n - T
    pos = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
    sf = 0 if pos == 0 else min(max(0, int(ctx_warmup)), T // 4)
    return [(s_idx, lo + pos, lo + pos + T, sf, src_id)]


def _pack_from_single_entry(
    ent: dict,
    target_bins: int,
    T: int,
    ep: int,
    seed: int,
    win_mode: str,
    ctx_warmup: int,
    one_win_per_sess: bool,
    arg_prop_gamma: float = 2.0,
    arg_prop_alpha: float = 0.02,
):
    """Packs `target_bins` bins from a single extra subset, prioritizing Tier R0 (new repos) & Tier R1 (rescued res0-only repos) before Tier R2."""
    nd = ent["n_docs"]
    if nd <= 0 or target_bins <= 0:
        return []
    rng = np.random.default_rng((int(seed), int(ep), int(ent["src_id"]), 618033))
    tiers = ent.get("tiers")
    if tiers is not None and len(tiers) == nd:
        r01_idx = np.flatnonzero(tiers <= 1)
        r2_idx = np.flatnonzero(tiers > 1)
    else:
        r01_idx = np.zeros(0, dtype=np.int64)
        r2_idx = np.arange(nd, dtype=np.int64)

    def _rot(arr, mult: int):
        if len(arr) <= 1:
            return arr
        p = arr[rng.permutation(len(arr))]
        sh = int((ep * max(1, int(len(p) * 0.381966011 * mult))) % len(p))
        return np.roll(p, -sh) if sh else p

    if len(r01_idx) > 0 and len(r2_idx) > 0:
        # Interleave Tier R0/R1 with ~2.5x priority over Tier R2 so brand-new & rescued multilingual repos lead every epoch
        p01 = _rot(r01_idx, 1)
        p2 = _rot(r2_idx, 2)
        # Build prioritized sequence: 2x coverage of R01 interleaved ahead of R2 tail
        order_list = []
        i01, i2 = 0, 0
        n01, n2 = len(p01), len(p2)
        while i01 < n01 or i2 < n2:
            for _ in range(3):
                if i01 < n01:
                    order_list.append(int(p01[i01]))
                    i01 += 1
            if i2 < n2:
                order_list.append(int(p2[i2]))
                i2 += 1
        perm = np.asarray(order_list, dtype=np.int64)
    else:
        perm = _rot(np.arange(nd, dtype=np.int64), 1)

    bins = []
    cur_bin = []
    cur_len = 0
    cursor = 0
    max_visits = max(nd * 2, target_bins * 8)
    visits = 0
    offs = ent["offs"]
    src_id = ent["src_id"]
    arg_blk_psum = ent.get("arg_blk_psum")
    while len(bins) < target_bins and visits < max_visits:
        d_idx = int(perm[cursor % nd])
        cursor += 1
        visits += 1
        lo = int(offs[d_idx, 0])
        hi = int(offs[d_idx, 1])
        segs = _doc_segments_extra(
            d_idx, lo, hi, src_id, T, ctx_warmup, win_mode, one_win_per_sess, rng,
            arg_blk_psum=arg_blk_psum, ep=ep,
            arg_prop_gamma=arg_prop_gamma, arg_prop_alpha=arg_prop_alpha,
        )
        for seg in segs:
            L = seg[2] - seg[1]
            if L <= 0:
                continue
            if cur_len + L > T and cur_bin:
                bins.append(cur_bin)
                cur_bin = []
                cur_len = 0
                if len(bins) >= target_bins:
                    break
            cur_bin.append(seg)
            cur_len += L
            if cur_len >= T:
                bins.append(cur_bin)
                cur_bin = []
                cur_len = 0
                if len(bins) >= target_bins:
                    break
    if cur_bin and len(bins) < target_bins:
        bins.append(cur_bin)
    return bins


def pack_extra_bins_for_phase(
    extra_entries: list,
    allowed_subs,
    T: int,
    ep: int,
    target_bins: int,
    seed: int,
    layer_windows,
    win_mode: str,
    ctx_warmup: int,
    one_win_per_sess: bool,
    cost_fn,
    tier_weights: dict = None,
    arg_prop_gamma: float = 2.0,
    arg_prop_alpha: float = 0.02,
):
    """Packs `target_bins` fresh bins from ready `extra_entries` matching `allowed_subs`, weighted by `tier_weights`."""
    if not extra_entries or target_bins <= 0:
        return [], np.zeros(0, dtype=np.float32)

    if allowed_subs:
        allow_set = set(allowed_subs)
        chosen = [e for e in extra_entries if e["sub"] in allow_set]
        if not chosen:
            chosen = list(extra_entries)
    else:
        chosen = list(extra_entries)

    tw = tier_weights or {}
    sub_counts = {}
    for e in chosen:
        sub_counts[e["sub"]] = sub_counts.get(e["sub"], 0) + 1
    weights = np.array(
        [max(0.05, float(tw.get(e["sub"], 1.0))) / float(max(1, sub_counts.get(e["sub"], 1))) for e in chosen],
        dtype=np.float64,
    )
    # Soft-damp subsets still tiny (<20M toks) relative to fully streamed subsets so early snapshots don't over-repeat
    toks_arr = np.array([max(1.0, float(e["n_toks"])) for e in chosen], dtype=np.float64)
    size_cap = np.minimum(1.0, toks_arr / max(1.0, min(50_000_000.0, float(np.max(toks_arr)))))
    eff_w = weights * np.maximum(0.15, size_cap)
    eff_w = eff_w / np.sum(eff_w)

    raw_q = eff_w * float(target_bins)
    quotas = np.floor(raw_q).astype(np.int64)
    rem = int(target_bins - int(quotas.sum()))
    if rem > 0:
        order = np.argsort(-(raw_q - quotas))
        for idx in order[:rem]:
            quotas[int(idx)] += 1

    all_bins = []
    for ent, q in zip(chosen, quotas):
        if int(q) > 0:
            all_bins.extend(
                _pack_from_single_entry(
                    ent, int(q), T, ep, seed, win_mode, ctx_warmup, one_win_per_sess,
                    arg_prop_gamma=arg_prop_gamma, arg_prop_alpha=arg_prop_alpha,
                )
            )
    if not all_bins:
        return [], np.zeros(0, dtype=np.float32)

    rng = np.random.default_rng((int(seed), int(ep), 99173))
    perm = rng.permutation(len(all_bins))
    all_bins = [all_bins[int(i)] for i in perm]
    costs = cost_fn(all_bins, T, layer_windows)
    return all_bins, costs


def mix_core_and_extra_bins(core_bins, core_shard_bounds, core_costs, extra_bins, extra_costs, seed: int, ep: int):
    """Distributes `extra_bins` proportionally across core shards so serpentine work-matching mixes core+extra uniformly."""
    if not extra_bins:
        return core_bins, core_shard_bounds, core_costs
    n_shards = max(1, len(core_shard_bounds) - 1)
    n_ex = len(extra_bins)
    rng = np.random.default_rng((int(seed), int(ep), 2718281))
    ex_order = rng.permutation(n_ex)

    out_bins = []
    out_costs = []
    out_bounds = [0]
    ex_cursor = 0
    for s_i in range(n_shards):
        lo = int(core_shard_bounds[s_i])
        hi = int(core_shard_bounds[s_i + 1])
        for bi in range(lo, hi):
            out_bins.append(core_bins[bi])
            out_costs.append(float(core_costs[bi]))
        rem_shards = n_shards - s_i
        take = (n_ex - ex_cursor + rem_shards - 1) // rem_shards
        for k in range(take):
            ei = int(ex_order[ex_cursor + k])
            out_bins.append(extra_bins[ei])
            out_costs.append(float(extra_costs[ei]))
        ex_cursor += take
        out_bounds.append(len(out_bins))
    return out_bins, out_bounds, np.asarray(out_costs, dtype=np.float32)
