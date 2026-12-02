"""Dataset-Agnostic Curated Extra-Corpus Async Builder & WSD Window Mixer.

Discovers optional `/data/train/extra/*/sessions.jsonl.gz` subsets purely from runtime
structural similarity to primary `/data/train/sessions.jsonl.gz` (harness schema, tool-call
rate, `<think>` rate, system-prompt / tool-name overlap, and resolution rate) with ZERO
hard-coded subset names, repo lists, or dataset assumptions. Gracefully becomes a zero-cost
no-op when `extra/` is absent (e.g., hidden final eval).

Runs a Rank-0 background thread pool that streams, repo-disjoint-filters (excluding internal
`holdout_docs` repos), retokenizes with the run's freshly fitted `CopyTikTok`, 9-category-tags
with `ToolArgsTokenTagger`, and atomically commits compact memmap shards (`uint16` tokens +
`uint8` categories + `int64` offsets) while Member 0 is already training on GPU (`0.0s` idle!).
All DDP ranks hot-mount newly committed shards via lightweight version broadcasts and apply a
WSD cooldown curriculum (decaying Tier-1 mixed-quality trajectories to 0% during cooldown while
retaining Tier-0 100%-resolved identical-harness trajectories alongside Primary `/data/train`).
"""

import concurrent.futures
import gzip
import json
import os
import re
import shutil
import tempfile
import threading
import time
import numpy as np

_RE_TOOL_NAME = re.compile(r'"name"\s*:\s*"([^"]{1,64})"')
_RE_FUNC_NAME = re.compile(r'<function=([A-Za-z0-9_.-]{1,64})>')
_RE_TC_BLOCK = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_RE_B_RES = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|"true"|"false"|"1"|"0"|null)')
_RE_B_REPO1 = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_RE_B_REPO2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
_SYS_HDR_LLAMA = "<|start_header_id|>system<|end_header_id|>"
_SYS_HDR_CHATML = "<|im_start|>system\n"


def _extract_sys_body(body: str) -> str:
    if body.startswith(_SYS_HDR_LLAMA):
        s0 = len(_SYS_HDR_LLAMA)
        s1 = body.find("<|eot_id|>", s0, s0 + 32780)
        if s1 > s0:
            return body[s0:s1]
    elif body.startswith(_SYS_HDR_CHATML):
        s0 = len(_SYS_HDR_CHATML)
        s1 = body.find("<|im_end|>", s0, s0 + 32780)
        if s1 > s0:
            return body[s0:s1]
    return ""


def _swap_sys_body(body: str, canon_sys_body: str) -> str:
    if not canon_sys_body:
        return body
    if body.startswith(_SYS_HDR_LLAMA):
        s0 = len(_SYS_HDR_LLAMA)
        s1 = body.find("<|eot_id|>", s0, s0 + 32780)
        if s1 > s0 and body[s0:s1] != canon_sys_body:
            return body[:s0] + canon_sys_body + body[s1:]
    elif body.startswith(_SYS_HDR_CHATML):
        s0 = len(_SYS_HDR_CHATML)
        s1 = body.find("<|im_end|>", s0, s0 + 32780)
        if s1 > s0 and body[s0:s1] != canon_sys_body:
            return body[:s0] + canon_sys_body + body[s1:]
    return body


def _canon_repo_key(rk: str) -> str:
    if not isinstance(rk, str):
        return ""
    s = rk.strip().lower()
    if "__" in s:
        parts = [p for p in s.split("__") if p]
        if len(parts) >= 2:
            s = f"{parts[0]}_{parts[1]}"
    return s.replace("/", "_")


def _iter_gz_lines(path: str):
    """Fast C++ gzip line iterator via PyArrow (~160 MB/s), falling back to stdlib `gzip.open`."""
    try:
        import pyarrow as pa
        buf = b""
        with pa.CompressedInputStream(pa.OSFile(path, "r"), "gzip") as stream:
            while True:
                chunk = stream.read(4 * 1024 * 1024)
                if not chunk:
                    break
                buf += chunk
                parts = buf.split(b"\n")
                buf = parts.pop()
                for line in parts:
                    if line:
                        yield line
        if buf:
            yield buf
        return
    except Exception:
        pass
    with gzip.open(path, "rb") as f:
        for line in f:
            line = line.rstrip(b"\r\n")
            if line:
                yield line


def _strip_special_wrappers(text: str) -> str:
    if text.startswith("<|begin_of_text|>"):
        text = text[len("<|begin_of_text|>"):]
    if text.endswith("<|end_of_text|>"):
        text = text[:-len("<|end_of_text|>")]
    return text


def _extract_repo_key(obj: dict) -> str:
    rk = obj.get("repo_key")
    if isinstance(rk, str) and rk:
        return _canon_repo_key(rk)
    rk = obj.get("repo")
    if isinstance(rk, str) and rk:
        return _canon_repo_key(rk)
    return ""


def _fast_header_peek(line_b: bytes):
    """Inspects JSON fields strictly BEFORE `"text"` so unresolved/holdout/R2 skips avoid 200KB `json.loads`.

    Returns `(res_val_or_None, canon_repo_or_None)`. Either element is `None` when not conclusively present
    in the pre-`"text"` header, signaling caller to fall back cleanly to full `json.loads`.
    """
    txt_pos = line_b.find(b'"text"')
    if txt_pos <= 0:
        return None, None
    head = line_b[:txt_pos]
    res_val = None
    m_res = _RE_B_RES.search(head)
    if m_res is not None:
        tok = m_res.group(1)
        if tok in (b"true", b"1", b'"true"', b'"1"'):
            res_val = 1
        elif tok in (b"false", b"0", b'"false"', b'"0"'):
            res_val = 0
        else:
            res_val = -1
    repo_val = None
    m_rk = _RE_B_REPO1.search(head) or _RE_B_REPO2.search(head)
    if m_rk is not None:
        try:
            repo_val = _canon_repo_key(m_rk.group(1).decode("utf-8", errors="ignore"))
        except Exception:
            repo_val = None
    return res_val, repo_val


def _parse_resolved(obj: dict) -> int:
    val = obj.get("resolved", None)
    if val is True or val == 1 or val == "true" or val == "1":
        return 1
    if val is False or val == 0 or val == "false" or val == "0":
        return 0
    return -1


def _probe_jsonl_gz(path: str, max_docs: int = 64) -> dict:
    n = 0
    n_think = 0
    n_tcall = 0
    n_repo = 0
    n_res_known = 0
    n_res1 = 0
    sys_prefixes = set()
    sys_bodies = {}
    sys_bodies_res1 = {}
    tool_names = {}
    arg_pairs = {}
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if n >= max_docs:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                text = obj.get("text")
                if not isinstance(text, str) or len(text) < 64:
                    continue
                body = _strip_special_wrappers(text)
                n += 1
                if "<think>" in body:
                    n_think += 1
                has_tc = ("<tool_call>" in body) or ("<function=" in body)
                if has_tc:
                    n_tcall += 1
                if _extract_repo_key(obj):
                    n_repo += 1
                rv = _parse_resolved(obj)
                if rv >= 0:
                    n_res_known += 1
                    if rv == 1:
                        n_res1 += 1
                sb = _extract_sys_body(body)
                if sb:
                    sys_bodies[sb] = sys_bodies.get(sb, 0) + 1
                    if rv != 0:
                        sys_bodies_res1[sb] = sys_bodies_res1.get(sb, 0) + 1
                # System-prompt prefix fingerprint (first 160 chars after any header tag)
                head = body[:320]
                if "system\n" in head:
                    head = head.split("system\n", 1)[1]
                elif "<|end_header_id|>\n\n" in head:
                    head = head.split("<|end_header_id|>\n\n", 1)[1]
                pref = " ".join(head[:160].split())
                if len(pref) >= 24:
                    sys_prefixes.add(pref[:120])
                # Tool names & (tool, arg_key) schema observed in tool-call markup
                head_tc = body[:65536]
                for m in _RE_TOOL_NAME.finditer(head_tc):
                    tn = m.group(1)
                    tool_names[tn] = tool_names.get(tn, 0) + 1
                for m in _RE_FUNC_NAME.finditer(head_tc):
                    tn = m.group(1)
                    tool_names[tn] = tool_names.get(tn, 0) + 1
                for m_tc in _RE_TC_BLOCK.finditer(head_tc):
                    try:
                        tc_obj = json.loads(m_tc.group(1))
                    except Exception:
                        continue
                    if not isinstance(tc_obj, dict):
                        continue
                    t_nm = tc_obj.get("name")
                    t_ar = tc_obj.get("arguments")
                    if isinstance(t_nm, str) and t_nm and isinstance(t_ar, dict):
                        if len(t_ar) == 0:
                            pk = (t_nm, "__empty__")
                            arg_pairs[pk] = arg_pairs.get(pk, 0) + 1
                        else:
                            for ak in t_ar.keys():
                                if isinstance(ak, str):
                                    pk = (t_nm, ak)
                                    arg_pairs[pk] = arg_pairs.get(pk, 0) + 1
    except Exception:
        pass

    denom = max(1, n)
    top_tools = set(k for k, _ in sorted(tool_names.items(), key=lambda kv: kv[1], reverse=True)[:12])
    return {
        "n": n,
        "think": n_think / denom,
        "tcall": n_tcall / denom,
        "has_repo": n_repo / denom,
        "res_known": n_res_known / denom,
        "res1": (n_res1 / n_res_known) if n_res_known > 0 else -1.0,
        "sys_prefixes": sys_prefixes,
        "sys_bodies": sys_bodies,
        "sys_bodies_res1": sys_bodies_res1,
        "top_tools": top_tools,
        "arg_pairs": arg_pairs,
    }


def discover_curated_extra(train_dir: str, probe_n: int = 64):
    """Dataset-agnostic auto-classifier for `/data/train/extra/*/sessions.jsonl.gz`.

    Returns `(selected_subsets, report)` where `selected_subsets` is a sorted list of dicts:
        `{"name", "path", "tier" (0 or 1), "require_resolved" (bool), "probe": ...}`
    with Tier-0 first, then Tier-1 ordered by descending resolution rate.
    """
    t0 = time.perf_counter()
    extra_root = os.path.join(train_dir, "extra")
    prim_jsonl = os.path.join(train_dir, "sessions.jsonl.gz")
    if (not os.path.isdir(extra_root)) or (not os.path.isfile(prim_jsonl)):
        return [], {"status": "absent", "probe_s": 0.0}

    pm = _probe_jsonl_gz(prim_jsonl, max_docs=probe_n)
    if pm["n"] < 4:
        return [], {"status": "primary_empty", "probe_s": round(time.perf_counter() - t0, 2)}

    selected = []
    rejected = []
    try:
        entries = sorted(os.listdir(extra_root))
    except Exception:
        entries = []

    sub_paths = []
    for sub in entries:
        sub_dir = os.path.join(extra_root, sub)
        if not os.path.isdir(sub_dir):
            continue
        p_gz = os.path.join(sub_dir, "sessions.jsonl.gz")
        if os.path.isfile(p_gz):
            sub_paths.append((sub, p_gz))

    probed = {}
    if sub_paths:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(sub_paths))) as pool:
            futs = {pool.submit(_probe_jsonl_gz, p_gz, probe_n): (sub, p_gz) for (sub, p_gz) in sub_paths}
            for fut in concurrent.futures.as_completed(futs):
                sub, p_gz = futs[fut]
                try:
                    probed[sub] = (p_gz, fut.result())
                except Exception:
                    pass

    pm_sys_cnt = pm["sys_bodies_res1"] or pm["sys_bodies"]
    pm_sys_tot = sum(pm_sys_cnt.values())
    pm_dom_body = ""
    pm_dom_frac = 0.0
    if pm_sys_tot > 0:
        pm_dom_body, dom_c = max(pm_sys_cnt.items(), key=lambda kv: kv[1])
        pm_dom_frac = dom_c / float(pm_sys_tot)
    pm_exact_bodies = {b for b, c in pm_sys_cnt.items() if c >= 2 or len(pm_sys_cnt) == 1}
    pm_arg_set = set(pm["arg_pairs"].keys())

    for sub, p_gz in sub_paths:
        if sub not in probed:
            rejected.append((sub, "probe_err"))
            continue
        _, st = probed[sub]
        if st["n"] < 4:
            rejected.append((sub, "too_few_docs"))
            continue
        if st["res_known"] >= 0.50 and st["res1"] < 0.05:
            rejected.append((sub, f"low_res1={st['res1']:.2f}"))
            continue

        sys_overlap = bool(pm["sys_prefixes"] & st["sys_prefixes"])
        if len(pm["top_tools"]) > 0:
            tool_cov = len(pm["top_tools"] & st["top_tools"]) / float(len(pm["top_tools"]))
        else:
            tool_cov = 1.0
        repo_ok = (st["has_repo"] >= 0.80) if (pm["has_repo"] >= 0.80) else True
        tcall_ok = abs(st["tcall"] - pm["tcall"]) <= 0.20
        harness_ok = repo_ok and tcall_ok and (sys_overlap or tool_cov >= 0.50)
        think_ok = abs(st["think"] - pm["think"]) <= 0.25

        if not (harness_ok and think_ok):
            reasons = []
            if not repo_ok:
                reasons.append(f"repo={st['has_repo']:.2f}")
            if not tcall_ok:
                reasons.append(f"tcall={st['tcall']:.2f}")
            if not (sys_overlap or tool_cov >= 0.50):
                reasons.append(f"tcov={tool_cov:.2f}")
            if not think_ok:
                reasons.append(f"think={st['think']:.2f}")
            rejected.append((sub, ",".join(reasons)))
            continue

        st_sys_cnt = st["sys_bodies_res1"] or st["sys_bodies"]
        st_sys_tot = sum(st_sys_cnt.values())
        if pm_exact_bodies and st_sys_tot > 0:
            exact_sys_frac = sum(c for b, c in st_sys_cnt.items() if b in pm_exact_bodies) / float(st_sys_tot)
        else:
            exact_sys_frac = 1.0 if (not pm_exact_bodies and sys_overlap) else 0.0

        st_arg_tot = sum(st["arg_pairs"].values())
        if pm_arg_set and st_arg_tot > 0:
            arg_cov = sum(c for pk, c in st["arg_pairs"].items() if pk in pm_arg_set) / float(st_arg_tot)
        else:
            arg_cov = 1.0

        exact_twin = (exact_sys_frac >= 0.80) and (arg_cov >= 0.85)
        req_res = (st["res_known"] >= 0.50) and (st["res1"] < 0.90)
        if exact_twin:
            tier = 0
            canon_sys = ""
        else:
            tier = 1
            canon_sys = pm_dom_body if (sys_overlap and pm_dom_frac >= 0.80 and len(pm_dom_body) >= 128) else ""

        selected.append({
            "name": sub,
            "path": p_gz,
            "tier": tier,
            "require_resolved": req_res,
            "res1": float(st["res1"]),
            "think": float(st["think"]),
            "tcall": float(st["tcall"]),
            "tool_cov": round(tool_cov, 3),
            "arg_cov": round(arg_cov, 3),
            "exact_sys": round(exact_sys_frac, 3),
            "sys_overlap": bool(sys_overlap),
            "canon_sys_body": canon_sys,
        })

    # Tier-0 exact twins first (ordered by descending resolution rate), then Tier-1 near twins
    selected.sort(key=lambda d: (d["tier"], -d["res1"], d["name"]))
    report = {
        "status": "ok" if selected else "none_matched",
        "probe_s": round(time.perf_counter() - t0, 2),
        "primary": {
            "n": pm["n"],
            "think": round(pm["think"], 3),
            "tcall": round(pm["tcall"], 3),
            "has_repo": round(pm["has_repo"], 3),
            "res1": round(pm["res1"], 3),
            "n_tools": len(pm["top_tools"]),
            "dom_sys_frac": round(pm_dom_frac, 3),
            "dom_sys_bytes": len(pm_dom_body.encode("utf-8")) if pm_dom_body else 0,
        },
        "tier0": [
            f"{d['name']}(res1={d['res1']:.2f},req_res={int(d['require_resolved'])},acov={d['arg_cov']:.2f})"
            for d in selected if d["tier"] == 0
        ],
        "tier1": [
            f"{d['name']}(res1={d['res1']:.2f},req_res={int(d['require_resolved'])},acov={d['arg_cov']:.2f},csys={int(bool(d['canon_sys_body']))})"
            for d in selected if d["tier"] == 1
        ],
        "n_rejected": len(rejected),
        "rejected_sample": rejected[:8],
    }
    return selected, report


def pick_extra_shard_dir(retok_tmp_dir: str, min_free_gb: float = 32.0):
    """Choose directory for temporary extra shards. Returns `(shard_dir, owns_root_dir)`."""
    if retok_tmp_dir and os.path.isdir(retok_tmp_dir):
        try:
            free_gb = shutil.disk_usage(retok_tmp_dir).free / float(1 << 30)
            if free_gb >= min_free_gb:
                d = os.path.join(retok_tmp_dir, "extra_shards")
                os.makedirs(d, exist_ok=True)
                return d, False
        except Exception:
            pass
    for base in ("/tmp", "/dev/shm"):
        if os.path.isdir(base):
            try:
                free_gb = shutil.disk_usage(base).free / float(1 << 30)
                if free_gb >= min_free_gb:
                    d = tempfile.mkdtemp(prefix="nanotb_extra_", dir=base)
                    return d, True
            except Exception:
                pass
    d = os.path.join(retok_tmp_dir, "extra_shards") if retok_tmp_dir else tempfile.mkdtemp(prefix="nanotb_extra_")
    os.makedirs(d, exist_ok=True)
    return d, (not bool(retok_tmp_dir))


class AsyncExtraBuilder:
    """Rank-0 background streaming encoder & 9-category tagger for curated `extra/` subsets."""

    def __init__(
        self,
        selected_subsets: list,
        ctok,
        tagger,
        shard_dir: str,
        excl_repo_keys: set,
        prim_res1_repos: set = None,
        t0_max_toks: int = 1_200_000_000,
        t1_max_toks: int = 2_200_000_000,
        t0_r2_keep: float = 0.60,
        t1_r2_keep: float = 0.30,
        extra_role_gate: bool = True,
        shard_toks: int = 32_000_000,
        n_workers: int = 6,
        min_doc_toks: int = 128,
        min_free_gb: float = 16.0,
        seed: int = 0,
    ):
        self.selected_subsets = list(selected_subsets)
        self.ctok = ctok
        self.tagger = tagger
        self.eos_id = int(ctok.eos_id)
        self.vocab_size = int(ctok.vocab_size)
        self.shard_dir = shard_dir
        self.excl_repo_keys = {_canon_repo_key(k) for k in (excl_repo_keys or ()) if _canon_repo_key(k)}
        self.prim_res1_repos = {_canon_repo_key(k) for k in (prim_res1_repos or ()) if _canon_repo_key(k)}
        self.t0_max_toks = int(t0_max_toks)
        self.t1_max_toks = int(t1_max_toks)
        self.t0_r2_keep = max(0.0, min(1.0, float(t0_r2_keep)))
        self.t1_r2_keep = max(0.0, min(1.0, float(t1_r2_keep)))
        self.extra_role_gate = bool(extra_role_gate)
        self.shard_toks = max(65536, int(shard_toks))
        self.n_workers = max(1, int(n_workers))
        self.min_doc_toks = max(16, int(min_doc_toks))
        self.min_free_gb = float(min_free_gb)
        self._rng = np.random.default_rng(int(seed) + 49201)

        self._lock = threading.Lock()
        self._manifest = []  # list of dicts: {id, tier, prefix, n_docs, n_toks, subset}
        self._version = 0
        self._done = False
        self._error = None
        self._stats = {
            "t0_docs": 0, "t0_toks": 0, "t1_docs": 0, "t1_toks": 0,
            "skipped_holdout_repo": 0, "skipped_unresolved": 0, "skipped_short": 0,
            "kept_novel_repo": 0, "kept_r2_repo": 0, "skipped_r2_repo": 0,
            "role_gated_shards": 0,
            "elapsed_s": 0.0,
        }
        self._stop_evt = threading.Event()
        self._thr = None

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def done(self) -> bool:
        with self._lock:
            return self._done

    def snapshot_manifest(self):
        with self._lock:
            return self._version, list(self._manifest)

    def stats_copy(self) -> dict:
        with self._lock:
            out = dict(self._stats)
            out["version"] = self._version
            out["n_shards"] = len(self._manifest)
            out["done"] = self._done
            out["error"] = self._error
            return out

    def start(self):
        if not self.selected_subsets or self._thr is not None:
            with self._lock:
                self._done = True
            return
        os.makedirs(self.shard_dir, exist_ok=True)
        self._thr = threading.Thread(target=self._run, name="AsyncExtraBuilder", daemon=True)
        self._thr.start()

    def stop(self, timeout: float = 10.0):
        self._stop_evt.set()
        if self._thr is not None:
            self._thr.join(timeout=timeout)
            self._thr = None

    def _encode_and_tag_one(self, body: str, canon_sys_body: str = ""):
        if canon_sys_body:
            body = _swap_sys_body(body, canon_sys_body)
        ids_list = self.ctok.encode(body)
        if len(ids_list) + 1 < self.min_doc_toks:
            return None
        ids_no_eos = np.asarray(ids_list, dtype=np.int64)
        L = len(ids_no_eos) + 1
        cats = self.tagger.tag_session_slice(ids_no_eos, 0, L)
        ids_u16 = np.empty(L, dtype=np.uint16)
        ids_u16[:-1] = ids_no_eos
        ids_u16[-1] = self.eos_id
        return ids_u16, cats

    def _commit_shard(
        self, shard_id: int, tier: int, subset_name: str, tok_parts: list, cat_parts: list,
        shift_foreign_roles: bool = False,
    ):
        if not tok_parts:
            return 0, 0
        try:
            free_gb = shutil.disk_usage(self.shard_dir).free / float(1 << 30)
            if free_gb < self.min_free_gb:
                self._stop_evt.set()
                return 0, 0
        except Exception:
            pass

        n_docs = len(tok_parts)
        offs = np.empty((n_docs, 2), dtype=np.int64)
        cur = 0
        for i, arr in enumerate(tok_parts):
            L = len(arr)
            offs[i, 0] = cur
            cur += L
            offs[i, 1] = cur
        total_toks = cur
        if total_toks <= 0:
            return 0, 0

        toks_cat = np.concatenate(tok_parts)
        cats_cat = np.concatenate(cat_parts)
        if shift_foreign_roles:
            cats_cat = cats_cat + np.uint8(10)
        prefix = os.path.join(self.shard_dir, f"t{tier}_s{shard_id:04d}")
        tok_path = prefix + ".toks.u16"
        cat_path = prefix + ".cats.u8"
        off_path = prefix + ".offs.npy"
        with open(tok_path, "wb") as ft:
            ft.write(toks_cat.tobytes())
        with open(cat_path, "wb") as fc:
            fc.write(cats_cat.tobytes())
        np.save(off_path, offs)

        entry = {
            "id": int(shard_id),
            "tier": int(tier),
            "prefix": prefix,
            "n_docs": int(n_docs),
            "n_toks": int(total_toks),
            "subset": subset_name,
            "role_gated": bool(shift_foreign_roles),
        }
        with self._lock:
            self._manifest.append(entry)
            self._version += 1
            if tier == 0:
                self._stats["t0_docs"] += n_docs
                self._stats["t0_toks"] += total_toks
            else:
                self._stats["t1_docs"] += n_docs
                self._stats["t1_toks"] += total_toks
            if shift_foreign_roles:
                self._stats["role_gated_shards"] += 1
        return n_docs, total_toks

    def _run(self):
        t0 = time.perf_counter()
        shard_id = 0
        tier_toks_written = {0: 0, 1: 0}
        tier_caps = {0: self.t0_max_toks, 1: self.t1_max_toks}
        batch_sz = max(16, self.n_workers * 8)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.n_workers) as pool:
                for sub in self.selected_subsets:
                    if self._stop_evt.is_set():
                        break
                    tier = int(sub["tier"])
                    cap = tier_caps.get(tier, 0)
                    if cap <= 0 or tier_toks_written[tier] >= cap:
                        continue
                    req_res = bool(sub.get("require_resolved", False))
                    sub_name = str(sub["name"])
                    canon_sys_body = str(sub.get("canon_sys_body", ""))
                    shift_roles = self.extra_role_gate and ((tier == 1) or (not bool(sub.get("sys_overlap", True))))
                    r2_keep = self.t0_r2_keep if tier == 0 else self.t1_r2_keep
                    tok_parts = []
                    cat_parts = []
                    buf_toks = 0
                    pending_bodies = []

                    def _flush_pending():
                        nonlocal shard_id, buf_toks
                        if not pending_bodies or self._stop_evt.is_set():
                            pending_bodies.clear()
                            return
                        futs = [pool.submit(self._encode_and_tag_one, b, canon_sys_body) for b in pending_bodies]
                        pending_bodies.clear()
                        for fut in futs:
                            if self._stop_evt.is_set():
                                break
                            res = fut.result()
                            if res is None:
                                with self._lock:
                                    self._stats["skipped_short"] += 1
                                continue
                            ids_u16, cats_u8 = res
                            tok_parts.append(ids_u16)
                            cat_parts.append(cats_u8)
                            buf_toks += len(ids_u16)
                            if buf_toks >= self.shard_toks or (tier_toks_written[tier] + buf_toks >= cap):
                                _, n_t = self._commit_shard(
                                    shard_id, tier, sub_name, tok_parts, cat_parts,
                                    shift_foreign_roles=shift_roles,
                                )
                                tok_parts.clear()
                                cat_parts.clear()
                                buf_toks = 0
                                if n_t > 0:
                                    shard_id += 1
                                    tier_toks_written[tier] += n_t
                                if tier_toks_written[tier] >= cap or self._stop_evt.is_set():
                                    break

                    try:
                        for line_b in _iter_gz_lines(sub["path"]):
                            if self._stop_evt.is_set() or tier_toks_written[tier] >= cap:
                                break
                            if len(line_b) < 128:
                                continue
                            res_fast, rk_fast = _fast_header_peek(line_b)
                            if req_res and (res_fast is not None) and res_fast != 1:
                                with self._lock:
                                    self._stats["skipped_unresolved"] += 1
                                continue
                            if self.excl_repo_keys and rk_fast and (rk_fast in self.excl_repo_keys):
                                with self._lock:
                                    self._stats["skipped_holdout_repo"] += 1
                                continue
                            if self.prim_res1_repos and rk_fast and (rk_fast in self.prim_res1_repos) and r2_keep < 0.999:
                                if float(self._rng.random()) >= r2_keep:
                                    with self._lock:
                                        self._stats["skipped_r2_repo"] += 1
                                    continue
                                r2_checked_fast = True
                            else:
                                r2_checked_fast = False

                            try:
                                obj = json.loads(line_b)
                            except Exception:
                                continue
                            if req_res and (res_fast is None) and _parse_resolved(obj) != 1:
                                with self._lock:
                                    self._stats["skipped_unresolved"] += 1
                                continue
                            rk = rk_fast if rk_fast is not None else _extract_repo_key(obj)
                            if self.excl_repo_keys and rk and (rk in self.excl_repo_keys):
                                with self._lock:
                                    self._stats["skipped_holdout_repo"] += 1
                                continue
                            if self.prim_res1_repos and rk:
                                if rk in self.prim_res1_repos:
                                    if (not r2_checked_fast) and r2_keep < 0.999 and float(self._rng.random()) >= r2_keep:
                                        with self._lock:
                                            self._stats["skipped_r2_repo"] += 1
                                        continue
                                    with self._lock:
                                        self._stats["kept_r2_repo"] += 1
                                else:
                                    with self._lock:
                                        self._stats["kept_novel_repo"] += 1
                            text = obj.get("text")
                            if not isinstance(text, str) or len(text) < 128:
                                with self._lock:
                                    self._stats["skipped_short"] += 1
                                continue
                            pending_bodies.append(_strip_special_wrappers(text))
                            if len(pending_bodies) >= batch_sz:
                                _flush_pending()
                    except Exception as exc_sub:
                        with self._lock:
                            self._error = f"{sub_name}:{type(exc_sub).__name__}:{exc_sub}"

                    if pending_bodies and not self._stop_evt.is_set() and tier_toks_written[tier] < cap:
                        _flush_pending()
                    if tok_parts and not self._stop_evt.is_set() and tier_toks_written[tier] < cap:
                        _, n_t = self._commit_shard(
                            shard_id, tier, sub_name, tok_parts, cat_parts,
                            shift_foreign_roles=shift_roles,
                        )
                        tok_parts.clear()
                        cat_parts.clear()
                        if n_t > 0:
                            shard_id += 1
                            tier_toks_written[tier] += n_t
        except BaseException as exc:
            with self._lock:
                self._error = f"{type(exc).__name__}:{exc}"
        finally:
            with self._lock:
                self._stats["elapsed_s"] = round(time.perf_counter() - t0, 2)
                self._done = True


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


class ExtraWindowMixer:
    """Thread-safe DDP-synchronized extra-shard window sampler with WSD cooldown annealing.

    Called inside `StageLoader._run` to draw exact length-`T` packed `(ids, cats, elig_tgt)`
    windows matching `assemble_and_tag_bin_fast`.
    """

    def __init__(
        self,
        rank: int,
        seed: int,
        ctx_warmup: int = 128,
        p_t0_base: float = 0.25,
        p_t1_base: float = 0.45,
        p_t0_cool: float = 0.35,
        wsd_start: float = 0.68,
        wsd_end: float = 0.76,
    ):
        self.rank = int(rank)
        self.ctx_warmup = int(ctx_warmup)
        self.p_t0_base = float(p_t0_base)
        self.p_t1_base = float(p_t1_base)
        self.p_t0_cool = float(p_t0_cool)
        self.wsd_start = float(wsd_start)
        self.wsd_end = max(self.wsd_start + 1e-4, float(wsd_end))

        self._lock = threading.Lock()
        self._version = 0
        self._progress = 0.0
        self._shards = {}  # id -> dict(tier, toks, cats, offs, n_docs, n_toks)
        self._tier_shards = {0: [], 1: []}
        self._tier_probs = {0: None, 1: None}
        self._tier_toks = {0: 0, 1: 0}
        self._rng = np.random.default_rng((int(seed), int(rank) + 7719))
        # Per-shard shuffled doc-order cursors (walk without replacement before reshuffling)
        self._cursors = {}  # shard_id -> (perm_np, idx_int)
        self._sampled_counts = {-1: 0, 0: 0, 1: 0}

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def set_progress(self, prog: float):
        self._progress = max(0.0, min(1.0, float(prog)))

    def update_manifest(self, version: int, manifest: list):
        """Mount any newly committed read-only memmap shards from `manifest`."""
        new_entries = []
        with self._lock:
            if version <= self._version:
                return
            known = set(self._shards.keys())
            for entry in manifest:
                sid = int(entry["id"])
                if sid not in known:
                    new_entries.append(entry)

        loaded = []
        for entry in new_entries:
            prefix = entry["prefix"]
            n_toks = int(entry["n_toks"])
            if n_toks <= 0:
                continue
            toks_mm = np.memmap(prefix + ".toks.u16", dtype=np.uint16, mode="r", shape=(n_toks,))
            cats_mm = np.memmap(prefix + ".cats.u8", dtype=np.uint8, mode="r", shape=(n_toks,))
            offs_np = np.load(prefix + ".offs.npy")
            loaded.append({
                "id": int(entry["id"]),
                "tier": int(entry["tier"]),
                "toks": toks_mm,
                "cats": cats_mm,
                "offs": offs_np,
                "n_docs": int(len(offs_np)),
                "n_toks": n_toks,
            })

        with self._lock:
            for item in loaded:
                sid = item["id"]
                if sid not in self._shards:
                    self._shards[sid] = item
                    t = item["tier"]
                    self._tier_shards[t].append(item)
                    self._tier_toks[t] += item["n_toks"]
            for t in (0, 1):
                if self._tier_shards[t]:
                    w = np.array([float(s["n_toks"]) for s in self._tier_shards[t]], dtype=np.float64)
                    self._tier_probs[t] = w / max(1.0, float(w.sum()))
                else:
                    self._tier_probs[t] = None
            self._version = max(self._version, int(version))

    def current_mix_probs(self):
        """Returns `(p_primary, p_t0, p_t1)` given current WSD progress and mounted shard tiers."""
        prog = self._progress
        if prog <= self.wsd_start:
            p0 = self.p_t0_base
            p1 = self.p_t1_base
        elif prog >= self.wsd_end:
            p0 = self.p_t0_cool
            p1 = 0.0
        else:
            u = (prog - self.wsd_start) / (self.wsd_end - self.wsd_start)
            p0 = self.p_t0_base + (self.p_t0_cool - self.p_t0_base) * u
            p1 = self.p_t1_base * (1.0 - u)

        with self._lock:
            has0 = len(self._tier_shards[0]) > 0
            has1 = len(self._tier_shards[1]) > 0

        if not has1 and p1 > 0.0:
            if has0:
                boost = min(p1, max(0.0, 0.45 - p0))
                p0 += boost
            p1 = 0.0
        if not has0:
            p0 = 0.0
        p_prim = max(0.0, 1.0 - p0 - p1)
        return p_prim, p0, p1

    def status_summary(self) -> dict:
        p_prim, p0, p1 = self.current_mix_probs()
        with self._lock:
            return {
                "ver": self._version,
                "s0": len(self._tier_shards[0]),
                "s1": len(self._tier_shards[1]),
                "t0_B": round(self._tier_toks[0] / 1e9, 3),
                "t1_B": round(self._tier_toks[1] / 1e9, 3),
                "mix": (round(p_prim, 2), round(p0, 2), round(p1, 2)),
                "wins": dict(self._sampled_counts),
            }

    def _next_doc_from_tier(self, tier: int, shards_list: list, probs: np.ndarray):
        s_idx = int(self._rng.choice(len(shards_list), p=probs))
        sh = shards_list[s_idx]
        sid = sh["id"]
        cur = self._cursors.get(sid)
        n_d = sh["n_docs"]
        if cur is None or cur[1] >= n_d:
            perm = self._rng.permutation(n_d).astype(np.int64)
            idx = 0
        else:
            perm, idx = cur
        d_i = int(perm[idx])
        self._cursors[sid] = (perm, idx + 1)
        return sh, d_i

    def maybe_sample_window(self, T: int, bos_id: int, eos_id: int):
        """Either returns `None` (use primary `/data/train` bin) or `(ids_1d, cats_1d, elig_1d)`."""
        p_prim, p0, p1 = self.current_mix_probs()
        if p0 <= 0.0 and p1 <= 0.0:
            self._sampled_counts[-1] += 1
            return None

        u = float(self._rng.random())
        if u < p_prim:
            self._sampled_counts[-1] += 1
            return None
        tier = 0 if u < (p_prim + p0) else 1

        with self._lock:
            shards_list = list(self._tier_shards[tier])
            probs = self._tier_probs[tier]
        if not shards_list or probs is None:
            self._sampled_counts[-1] += 1
            return None

        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        n_packed = 0
        while pos < T and n_packed < 64:
            sh, d_i = self._next_doc_from_tier(tier, shards_list, probs)
            slo, shi = int(sh["offs"][d_i, 0]), int(sh["offs"][d_i, 1])
            L = shi - slo
            if L <= 0:
                continue
            rem = T - pos
            if pos == 0 and L > T:
                # Random window inside long session with `ctx_warmup` context prefix
                max_off = L - T
                off = int(self._rng.integers(0, max_off + 1))
                a_lo = slo + off
                a_hi = a_lo + T
                sf = min(self.ctx_warmup, off)
                ids[:] = sh["toks"][a_lo:a_hi]
                if sf < T:
                    elig[sf:] = True
                    cats[sf:] = sh["cats"][a_lo + sf:a_hi]
                pos = T
                n_packed += 1
                break
            elif L <= rem:
                ids[pos:pos + L] = sh["toks"][slo:shi]
                elig[pos:pos + L] = True
                cats[pos:pos + L] = sh["cats"][slo:shi]
                pos += L
                n_packed += 1
                if T - pos < 128:
                    break
            else:
                # Remaining space `rem >= 128` and doc `L > rem`: take clean prefix of doc
                ids[pos:pos + rem] = sh["toks"][slo:slo + rem]
                elig[pos:pos + rem] = True
                cats[pos:pos + rem] = sh["cats"][slo:slo + rem]
                pos = T
                n_packed += 1
                break

        _pad_tail_2048(ids, pos, T, eos_id)
        self._sampled_counts[tier] += 1
        return ids, cats, elig
