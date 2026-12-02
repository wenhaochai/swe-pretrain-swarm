"""Zero-idle-GPU §1.2-compliant dynamic 3-tier async streamer for `<data>/train/extra/`.

Zero hardcoded subset names, prompt sizes/hashes, tool names, or filesystem paths:
  1. `discover_extra_subsets(...)` runs once on rank 0 (<2 s) inside the `try/except`-guarded
     `plan_pkg` block: fits a lightweight target profile from `/data/train` (system bodies, `<think>`
     rate, tool-call name histogram, leading path root, `<tool_response>` header prefix), probes each
     runtime subdirectory under `<train_dir>/extra/`, dynamically rejects incompatible regimes
     (non-thinking or disjoint tool schema), and classifies compatible subsets into 3 tiers:
       - `tier_native` (`oh`): exact tool schema match + native system prompt match.
       - `tier_novel`  (`a`):  exact tool schema match + different system prompt (auto-normalizes
                               system prompt to `canonical_sys_body` for 1-token `SysBodyMacro`
                               compression; prioritizes unseen/rescued repos over `train_res1_repos`).
       - `tier_adapt`  (`c`):  shared core tool(s) + runtime-derived tool-alias / path-root /
                               observation-prefix normalization to align with target harness schema.
  2. Spawns lightweight per-rank background subprocesses (no GIL contention, no `/tmp` disk bloat,
     automatic pipe backpressure, rank-disjoint `line_idx % world == rank`, rank-rotated file order
     for byte-0 language balance, hard `val_holdout_repos` exclusion).
  3. Smooth cosine WSD pure in-distribution cooldown (`a, c -> 0` over `[cd_start, cd_ac_end]`,
     `oh -> 0` over `[cd_start, cd_oh_end]`, `100.0%` pure `/data/train` for `t >= cd_oh_end`).
"""
import collections
import gzip
import json
import math
import os
import queue
import re
import struct
import subprocess
import sys
import tempfile
import threading

import numpy as np


_RE_TOOL_NAME = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_RE_PATH_ROOT = re.compile(r'"path"\s*:\s*"(/[^/"\s]+)')
_RE_OBS_PFX = re.compile(r'<tool_response>([A-Z][A-Z0-9_]{2,24}:\n)')
_TERMINAL_TOOL_HINTS = frozenset({"finish", "submit", "done", "complete", "final_answer", "end"})


def discover_extra_subsets(
    train_dir: str,
    src_toks: np.ndarray,
    src_offs: np.ndarray,
    src_dec,
    system_bodies: dict,
    seed: int = 0,
    target_sample_n: int = 64,
    probe_per_sub: int = 40,
) -> dict:
    """Runtime §1.2-compliant auto-discovery & schema alignment for `<train_dir>/extra/`."""
    extra_root = os.path.join(train_dir, "extra")
    empty_plan = {
        "enabled": False,
        "require_think": True,
        "target_think_rate": 0.0,
        "target_tools": [],
        "target_root": "",
        "tier_native": [],
        "tier_novel": [],
        "tier_adapt": [],
        "rejected": [],
    }
    if not os.path.isdir(extra_root):
        return empty_plan

    sub_names = sorted(
        d for d in os.listdir(extra_root)
        if os.path.isfile(os.path.join(extra_root, d, "sessions.jsonl.gz"))
    )
    if not sub_names or len(src_offs) == 0:
        return empty_plan

    import model as M
    sys_hdr = M.SYSTEM_HEADER

    # 1. Fit target fingerprint strictly from runtime `/data/train` sessions
    rng = np.random.default_rng((int(seed), 314159))
    k_samp = min(int(target_sample_n), len(src_offs))
    samp_idx = rng.choice(len(src_offs), size=k_samp, replace=False)
    target_sys = set(system_bodies.keys()) if system_bodies else set()
    target_sys_counts = collections.Counter()
    target_tools = collections.Counter()
    target_roots = collections.Counter()
    target_obs = collections.Counter()
    target_think = 0
    for idx in samp_idx:
        i = int(idx)
        txt, _, _ = src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))
        if not txt:
            continue
        if "<think>" in txt:
            target_think += 1
        if txt.startswith(sys_hdr):
            sb = len(sys_hdr)
            se = txt.find("<|eot_id|>", sb, sb + 32780)
            if se > sb:
                target_sys_counts[txt[sb:se]] += 1
        for m in _RE_TOOL_NAME.finditer(txt):
            target_tools[m.group(1)] += 1
        for m in _RE_PATH_ROOT.finditer(txt):
            target_roots[m.group(1)] += 1
        for m in _RE_OBS_PFX.finditer(txt):
            target_obs[m.group(1)] += 1

    if not target_sys and target_sys_counts:
        target_sys = {k for k, _ in target_sys_counts.most_common(8)}
    t_think_rate = float(target_think) / float(max(1, k_samp))
    require_think = bool(t_think_rate >= 0.50)
    t_tool_tot = max(1, sum(target_tools.values()))
    t_tool_set = {k for k, c in target_tools.items() if (c / float(t_tool_tot)) >= 0.02}
    t_top_root = target_roots.most_common(1)[0][0] if target_roots else ""
    t_obs_set = {k for k, c in target_obs.items() if c >= max(3, k_samp // 8)}
    t_terminal = [t for t in t_tool_set if t.lower() in _TERMINAL_TOOL_HINTS]

    # 2. Probe every runtime subdirectory under `<train_dir>/extra/`
    tier_native = []
    tier_novel = []
    tier_adapt = []
    rejected = []

    for sub in sub_names:
        gz_path = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        n = n_think = n_sys = n_res1 = 0
        s_tools = collections.Counter()
        s_roots = collections.Counter()
        s_obs = collections.Counter()
        s_langs = collections.Counter()
        try:
            with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fp:
                for line in fp:
                    if n >= int(probe_per_sub):
                        break
                    obj = json.loads(line)
                    txt = obj.get("text", "")
                    if not txt:
                        continue
                    n += 1
                    res = obj.get("resolved")
                    if (res is True) or (res == 1):
                        n_res1 += 1
                    if "<think>" in txt:
                        n_think += 1
                    if txt.startswith("<|begin_of_text|>"):
                        txt = txt[17:]
                    if txt.startswith(sys_hdr):
                        sb = len(sys_hdr)
                        se = txt.find("<|eot_id|>", sb, sb + 32780)
                        if se > sb and txt[sb:se] in target_sys:
                            n_sys += 1
                    for m in _RE_TOOL_NAME.finditer(txt):
                        s_tools[m.group(1)] += 1
                    for m in _RE_PATH_ROOT.finditer(txt):
                        s_roots[m.group(1)] += 1
                    for m in _RE_OBS_PFX.finditer(txt):
                        s_obs[m.group(1)] += 1
                    lang = str(obj.get("language") or "")
                    if lang:
                        s_langs[lang] += 1
        except Exception as exc:
            rejected.append({"sub": sub, "reason": f"probe_err:{type(exc).__name__}"})
            continue

        if n == 0:
            rejected.append({"sub": sub, "reason": "empty"})
            continue

        think_r = n_think / float(n)
        sys_r = n_sys / float(n)
        res1_r = n_res1 / float(n)
        n_langs = len(s_langs)
        tot_t = max(1, sum(s_tools.values()))
        exact_ov = sum(c for k, c in s_tools.items() if k in t_tool_set) / float(tot_t)

        # Runtime tool-alias matching (zero hardcoded target/source tool names)
        alias_map = {}
        for sk, sc in s_tools.items():
            if sk in t_tool_set or (sc / float(tot_t)) < 0.02:
                continue
            sk_l = sk.lower()
            matches = [tk for tk in t_tool_set if len(sk_l) >= 3 and (sk_l in tk.lower() or tk.lower() in sk_l)]
            if len(matches) == 1:
                alias_map[sk] = matches[0]
            elif len(t_terminal) == 1 and sk_l in _TERMINAL_TOOL_HINTS:
                alias_map[sk] = t_terminal[0]
        norm_ov = sum(c for k, c in s_tools.items() if (k in t_tool_set or k in alias_map)) / float(tot_t)

        # Runtime path-root mapping (e.g. different sandbox mount root -> target workspace root)
        root_map = None
        if s_roots and t_top_root:
            sub_root, sub_root_c = s_roots.most_common(1)[0]
            if sub_root != t_top_root and sub_root_c >= max(5, n // 4):
                root_map = [sub_root, t_top_root]

        # Runtime repeated observation-header stripping (only prefixes absent in target)
        strip_obs = []
        for pfx, cnt in s_obs.most_common(2):
            if pfx not in t_obs_set and cnt >= max(4, n // 3):
                strip_obs.append(pfx)

        entry = {
            "sub": sub,
            "path": gz_path,
            "res1_rate": round(res1_r, 3),
            "think_rate": round(think_r, 3),
            "sys_match_rate": round(sys_r, 3),
            "exact_tool_ov": round(exact_ov, 3),
            "norm_tool_ov": round(norm_ov, 3),
            "n_langs": int(n_langs),
            "only_resolved": bool(res1_r >= 0.05),
            "alias_map": alias_map,
            "root_map": root_map,
            "strip_obs": strip_obs,
        }

        if require_think and think_r < 0.50 * t_think_rate:
            rejected.append({"sub": sub, "reason": f"low_think({think_r:.2f})"})
        elif exact_ov >= 0.80 and sys_r >= 0.50:
            tier_native.append(entry)
        elif exact_ov >= 0.80:
            tier_novel.append(entry)
        elif exact_ov >= 0.15 and norm_ov >= 0.80:
            tier_adapt.append(entry)
        else:
            rejected.append({"sub": sub, "reason": f"tool_ov({exact_ov:.2f}/{norm_ov:.2f})"})

    # Order multi-file tiers so multilingual-diverse and high-res1 files lead and interleave across ranks
    tier_native.sort(key=lambda e: (-e["n_langs"], -e["res1_rate"], e["sub"]))
    tier_novel.sort(key=lambda e: (-e["n_langs"], -e["res1_rate"], e["sub"]))
    tier_adapt.sort(key=lambda e: (-e["n_langs"], -e["res1_rate"], e["sub"]))

    return {
        "enabled": bool(tier_native or tier_novel or tier_adapt),
        "require_think": require_think,
        "target_think_rate": round(t_think_rate, 3),
        "target_tools": sorted(t_tool_set),
        "target_root": t_top_root,
        "tier_native": tier_native,
        "tier_novel": tier_novel,
        "tier_adapt": tier_adapt,
        "rejected": rejected,
    }


_REPO_VER_RE = re.compile(r"__\d+(?:\.\d+)*$")


def _canon_repo(s: str) -> str:
    s = str(s or "").strip().lower()
    if not s:
        return ""
    s = _REPO_VER_RE.sub("", s)
    return s.replace("/", "_").replace("__", "_")


_WORKER_CODE = r"""
import gzip
import json
import os
import random
import re
import struct
import subprocess
import sys

import numpy as np

here = sys.argv[1]
tok_path = sys.argv[2]
cfg_path = sys.argv[3]
if here not in sys.path:
    sys.path.insert(0, here)

import atomic_tagger as AT
import model as M
import train as TR

with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

_REPO_VER_RE = re.compile(r"__\d+(?:\.\d+)*$")
_HDR_REPO_RE = re.compile(rb'"(?:repo_key|repo)"\s*:\s*"([^"]+)"')

def _canon_repo(s):
    s = str(s or "").strip().lower()
    if not s:
        return ""
    s = _REPO_VER_RE.sub("", s)
    return s.replace("/", "_").replace("__", "_")

specs = list(cfg["specs"])
rank = int(cfg["rank"])
world = max(1, int(cfg["world"]))
seed = int(cfg["seed"])
require_think = bool(cfg.get("require_think", True))
normalize_sys_prompt = bool(cfg.get("normalize_sys_prompt", True))
adapt_schema = bool(cfg.get("adapt_schema", False))
use_atomic = bool(cfg.get("use_atomic_tagger", True))
excluded_repos = {_canon_repo(r) for r in cfg.get("excluded_repos", []) if r}
train_res1_repos = {_canon_repo(r) for r in cfg.get("train_res1_repos", []) if r}
overlap_keep_prob = float(cfg.get("overlap_keep_prob", 1.0))
max_sessions = int(cfg.get("max_sessions", 0))

ctok = M.CopyTikTok.load(tok_path)
tagger = TR.FastToolArgsTokenTagger(ctok) if use_atomic else TR.ToolArgsTokenTagger(ctok)
bos_id = int(ctok.bos_id)
eos_id = int(ctok.eos_id)
sys_hdr = M.SYSTEM_HEADER
sys_bodies = getattr(ctok, "system_bodies", {}) or {}
canonical_sys_body = next(iter(sys_bodies.keys()), "")
out_fp = sys.stdout.buffer

def iter_raw_lines(gz_path):
    try:
        proc = subprocess.Popen(
            ["gzip", "-dc", gz_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 20,
        )
        try:
            for line in proc.stdout:
                yield line
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    proc.kill()
        return
    except Exception:
        pass
    with gzip.open(gz_path, "rb") as fp:
        for line in fp:
            yield line

rng = random.Random(seed + 10007 * rank)
emitted = 0
epoch = 0
try:
    while True:
        order = list(specs)
        if len(order) > 1:
            rot = (rank + epoch) % len(order)
            order = order[rot:] + order[:rot]
        for sp in order:
            gz_path = sp["path"]
            if not os.path.exists(gz_path):
                continue
            only_resolved = bool(sp.get("only_resolved", False))
            alias_pairs = []
            if adapt_schema:
                for src_t, dst_t in (sp.get("alias_map") or {}).items():
                    alias_pairs.append((
                        '<tool_call>\n{"name": "' + src_t + '", ',
                        '<tool_call>\n{"name": "' + dst_t + '", ',
                    ))
            root_map = sp.get("root_map") if adapt_schema else None
            strip_obs = list(sp.get("strip_obs") or []) if adapt_schema else []

            for line_idx, raw_line in enumerate(iter_raw_lines(gz_path)):
                if (line_idx % world) != rank:
                    continue
                head = raw_line[:512]
                if only_resolved:
                    if b'"resolved": 0' in head or b'"resolved": false' in head or b'"resolved": null' in head:
                        continue
                if require_think and b"<think>" not in raw_line:
                    continue
                hdr_rk = ""
                if excluded_repos or overlap_keep_prob < 0.999:
                    mh = _HDR_REPO_RE.search(head)
                    if mh is not None:
                        hdr_rk = _canon_repo(mh.group(1).decode("utf-8", errors="ignore"))
                        if hdr_rk in excluded_repos:
                            continue
                        if overlap_keep_prob < 0.999 and hdr_rk in train_res1_repos:
                            if rng.random() >= overlap_keep_prob:
                                continue
                try:
                    obj = json.loads(raw_line)
                except Exception:
                    continue
                rk = hdr_rk or _canon_repo(obj.get("repo_key") or obj.get("repo") or "")
                if rk and rk in excluded_repos:
                    continue
                res = obj.get("resolved")
                is_res = (res is True) or (res == 1)
                if only_resolved and not is_res:
                    continue
                if not hdr_rk and overlap_keep_prob < 0.999 and rk and (rk in train_res1_repos):
                    if rng.random() >= overlap_keep_prob:
                        continue
                text = obj.get("text")
                if not text:
                    continue
                if require_think and "<think>" not in text:
                    continue
                if text.startswith("<|begin_of_text|>"):
                    text = text[17:]
                if text.endswith("<|end_of_text|>"):
                    text = text[:-15]
                if normalize_sys_prompt and canonical_sys_body:
                    if text.startswith(sys_hdr):
                        sb = len(sys_hdr)
                        se = text.find("<|eot_id|>", sb, sb + 32780)
                        if se >= 0 and text[sb:se] not in sys_bodies:
                            text = sys_hdr + canonical_sys_body + text[se:]
                if adapt_schema:
                    for old_s, new_s in alias_pairs:
                        if old_s in text:
                            text = text.replace(old_s, new_s)
                    for obs_p in strip_obs:
                        needle = "<tool_response>" + obs_p
                        if needle in text:
                            text = text.replace(needle, "<tool_response>")
                    if root_map and rk and root_map[0] in text:
                        src_r, dst_r = root_map[0], root_map[1]
                        text = text.replace(src_r, dst_r + "/" + rk.replace("_", "__", 1) + "__1.0")
                ids_body = ctok.encode(text)
                if not ids_body:
                    continue
                n = len(ids_body) + 2
                arr = np.empty(n, dtype=np.uint16)
                arr[0] = bos_id
                arr[1:-1] = ids_body
                arr[-1] = eos_id
                ids_no_eos = np.asarray(arr[:-1], dtype=np.int64)
                cats = tagger.tag_session_slice(ids_no_eos, 0, n)
                if cats.dtype != np.uint8:
                    cats = cats.astype(np.uint8, copy=False)
                out_fp.write(struct.pack("<I", n))
                out_fp.write(arr.tobytes())
                out_fp.write(cats.tobytes())
                out_fp.flush()
                emitted += 1
                if max_sessions > 0 and emitted >= max_sessions:
                    sys.exit(0)
        epoch += 1
        if epoch >= 1 and overlap_keep_prob < 0.999:
            overlap_keep_prob = min(1.0, overlap_keep_prob + 0.35)
except (BrokenPipeError, KeyboardInterrupt, SystemExit):
    pass
"""


def _read_exact(fp, n: int):
    buf = bytearray()
    while len(buf) < n:
        chunk = fp.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and int(ids[pos - 1]) != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


def _cosine_decay(t: float, t0: float, t1: float) -> float:
    if t <= t0:
        return 1.0
    if t >= t1 or t1 <= t0:
        return 0.0
    u = (t - t0) / (t1 - t0)
    return 0.5 * (1.0 + math.cos(math.pi * u))


class _SingleExtraStream:
    """Single bounded async session stream backed by 1 subprocess + 1 tiny reader thread."""

    def __init__(
        self,
        name: str,
        here: str,
        tok_path: str,
        specs: list,
        rank: int,
        world: int,
        seed: int,
        excluded_repos: set,
        require_think: bool = True,
        normalize_sys_prompt: bool = True,
        adapt_schema: bool = False,
        train_res1_repos: set = None,
        overlap_keep_prob: float = 1.0,
        use_atomic_tagger: bool = True,
        queue_size: int = 20,
        max_sessions: int = 0,
    ):
        self.name = str(name)
        self.specs = [sp for sp in (specs or []) if os.path.exists(sp["path"])]
        self.subsets = [sp["sub"] for sp in self.specs]
        self.enabled = len(self.specs) > 0
        self._stop_evt = threading.Event()
        self._q = queue.Queue(maxsize=max(4, int(queue_size)))
        self._pending = collections.deque()  # (ids_u16, cats_u8, lo, hi, sf)
        self._proc = None
        self._thr = None
        self._cfg_path = None
        self.sessions_read = 0
        self.bins_served = 0
        self.fallbacks = 0

        if not self.enabled:
            return

        fd, cfg_path = tempfile.mkstemp(prefix=f"nanotb_extra_{name}_r{rank}_", suffix=".json", dir="/tmp")
        self._cfg_path = cfg_path
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "specs": self.specs,
                    "rank": int(rank),
                    "world": int(world),
                    "seed": int(seed),
                    "require_think": bool(require_think),
                    "normalize_sys_prompt": bool(normalize_sys_prompt),
                    "adapt_schema": bool(adapt_schema),
                    "use_atomic_tagger": bool(use_atomic_tagger),
                    "excluded_repos": sorted({_canon_repo(r) for r in (excluded_repos or ()) if r} - {""}),
                    "train_res1_repos": sorted({_canon_repo(r) for r in (train_res1_repos or ()) if r} - {""}),
                    "overlap_keep_prob": float(overlap_keep_prob),
                    "max_sessions": int(max_sessions),
                },
                f,
            )

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        self._proc = subprocess.Popen(
            [sys.executable, "-c", _WORKER_CODE, here, tok_path, cfg_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 18,
            env=env,
        )
        self._thr = threading.Thread(target=self._reader, daemon=True)
        self._thr.start()

    def _reader(self):
        fp = self._proc.stdout
        try:
            while not self._stop_evt.is_set():
                hdr = _read_exact(fp, 4)
                if hdr is None:
                    break
                n = struct.unpack("<I", hdr)[0]
                if n <= 0 or n > 4_000_000:
                    break
                raw_ids = _read_exact(fp, n * 2)
                if raw_ids is None:
                    break
                raw_cats = _read_exact(fp, n)
                if raw_cats is None:
                    break
                arr_ids = np.frombuffer(raw_ids, dtype=np.uint16).copy()
                arr_cats = np.frombuffer(raw_cats, dtype=np.uint8).copy()
                self.sessions_read += 1
                while not self._stop_evt.is_set():
                    try:
                        self._q.put((arr_ids, arr_cats), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except Exception:
            pass

    def _enqueue_session_as_segments(self, arr_ids: np.ndarray, arr_cats: np.ndarray, T: int):
        n = int(len(arr_ids))
        if n <= 0:
            return
        if n <= T:
            self._pending.append((arr_ids, arr_cats, 0, n, 0))
            return
        S = max(1, T // 2)
        lo, prev = 0, 0
        while True:
            hi = min(n, lo + T)
            sf = prev - lo
            self._pending.append((arr_ids, arr_cats, lo, hi, sf))
            if hi >= n:
                break
            prev = hi
            lo += S

    def _refill_pending(self, T: int, max_pull: int = 4) -> bool:
        pulled = False
        for _ in range(max_pull):
            try:
                arr_ids, arr_cats = self._q.get_nowait()
            except queue.Empty:
                break
            self._enqueue_session_as_segments(arr_ids, arr_cats, T)
            pulled = True
            if len(self._pending) >= 4:
                break
        return pulled

    def try_pop_bin(self, T: int, bos_id: int, eos_id: int):
        """Non-blocking `T`-token First-Fit bin assembly (`0.000 ms` stall if worker is still warming up)."""
        if not self.enabled:
            self.fallbacks += 1
            return None

        if len(self._pending) < 6:
            self._refill_pending(T, max_pull=6)
        if not self._pending:
            self.fallbacks += 1
            return None

        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0

        while pos < T:
            if not self._pending:
                if not self._refill_pending(T, max_pull=6):
                    break
            rem = T - pos
            pick_idx = -1
            reslice_idx = -1
            for k, (_, _, lo_k, hi_k, _) in enumerate(self._pending):
                sl_k = hi_k - lo_k
                if sl_k > T:
                    reslice_idx = k
                    break
                if sl_k <= rem:
                    pick_idx = k
                    break
            if reslice_idx >= 0:
                arr_ids, arr_cats, lo, hi, _ = self._pending[reslice_idx]
                del self._pending[reslice_idx]
                self._enqueue_session_as_segments(arr_ids[lo:hi], arr_cats[lo:hi], T)
                continue
            if pick_idx < 0:
                if len(self._pending) < 16 and self._refill_pending(T, max_pull=4):
                    continue
                break

            arr_ids, arr_cats, lo, hi, sf = self._pending[pick_idx]
            del self._pending[pick_idx]
            seg_len = hi - lo
            ids[pos:pos + seg_len] = arr_ids[lo:hi]
            if sf < seg_len:
                elig[pos + sf:pos + seg_len] = True
                cats[pos + sf:pos + seg_len] = arr_cats[lo + sf:hi]
            pos += seg_len

        if pos == 0:
            self.fallbacks += 1
            return None

        _pad_tail_2048(ids, pos, T, eos_id)
        self.bins_served += 1
        return ids, cats, elig

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._proc is not None:
            try:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
            except Exception:
                pass
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except Exception:
                    self._proc.kill()
                    try:
                        self._proc.wait(timeout=1.0)
                    except Exception:
                        pass
            self._proc = None
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None
        if self._cfg_path and os.path.exists(self._cfg_path):
            try:
                os.unlink(self._cfg_path)
            except OSError:
                pass
            self._cfg_path = None


class ExtraCorpusStreamer:
    """§1.2-Compliant Dynamic 3-Tier (`native`, `novel`, `adapt`) Smooth-Cosine WSD Streamer."""

    def __init__(
        self,
        discovery_plan: dict,
        here: str,
        tok_path: str,
        rank: int,
        world: int,
        seed: int,
        excluded_repos: set,
        train_res1_repos: set = None,
        use_atomic_tagger: bool = True,
        novel_overlap_keep_prob: float = 0.35,
        p1_oh: float = 0.35,
        p1_a: float = 0.20,
        p1_c: float = 0.20,
        cooldown_start: float = 0.62,
        cooldown_ac_end: float = 0.72,
        cooldown_oh_end: float = 0.78,
        queue_size: int = 20,
        max_sessions: int = 0,
    ):
        self.discovery_plan = discovery_plan or {}
        self.p1_oh = float(p1_oh)
        self.p1_a = float(p1_a)
        self.p1_c = float(p1_c)
        self.cooldown_start = float(cooldown_start)
        self.cooldown_ac_end = float(cooldown_ac_end)
        self.cooldown_oh_end = float(cooldown_oh_end)
        self._tok_path = tok_path

        req_think = bool(self.discovery_plan.get("require_think", True))
        native_specs = list(self.discovery_plan.get("tier_native") or []) if self.p1_oh > 0.0 else []
        novel_specs = list(self.discovery_plan.get("tier_novel") or []) if self.p1_a > 0.0 else []
        adapt_specs = list(self.discovery_plan.get("tier_adapt") or []) if self.p1_c > 0.0 else []

        self.stream_oh = _SingleExtraStream(
            name="native",
            here=here,
            tok_path=tok_path,
            specs=native_specs,
            rank=rank,
            world=world,
            seed=seed + 277,
            excluded_repos=excluded_repos,
            require_think=req_think,
            normalize_sys_prompt=True,
            adapt_schema=False,
            train_res1_repos=train_res1_repos,
            overlap_keep_prob=0.50,
            use_atomic_tagger=use_atomic_tagger,
            queue_size=queue_size,
            max_sessions=max_sessions,
        )
        self.stream_a = _SingleExtraStream(
            name="novel",
            here=here,
            tok_path=tok_path,
            specs=novel_specs,
            rank=rank,
            world=world,
            seed=seed + 131,
            excluded_repos=excluded_repos,
            require_think=req_think,
            normalize_sys_prompt=True,
            adapt_schema=False,
            train_res1_repos=train_res1_repos,
            overlap_keep_prob=novel_overlap_keep_prob,
            use_atomic_tagger=use_atomic_tagger,
            queue_size=queue_size,
            max_sessions=max_sessions,
        )
        self.stream_c = _SingleExtraStream(
            name="adapt",
            here=here,
            tok_path=tok_path,
            specs=adapt_specs,
            rank=rank,
            world=world,
            seed=seed + 419,
            excluded_repos=excluded_repos,
            require_think=req_think,
            normalize_sys_prompt=True,
            adapt_schema=True,
            train_res1_repos=train_res1_repos,
            overlap_keep_prob=0.50,
            use_atomic_tagger=use_atomic_tagger,
            queue_size=queue_size,
            max_sessions=max_sessions,
        )
        self.oh_subsets = tuple(self.stream_oh.subsets)
        self.a_subsets = tuple(self.stream_a.subsets)
        self.c_subsets = tuple(self.stream_c.subsets)
        self.enabled = self.stream_oh.enabled or self.stream_a.enabled or self.stream_c.enabled
        self.train_bins_served = 0

    def probs_at(self, t_frac: float):
        tf = float(t_frac)
        dec_oh = _cosine_decay(tf, self.cooldown_start, self.cooldown_oh_end)
        dec_ac = _cosine_decay(tf, self.cooldown_start, self.cooldown_ac_end)
        p_oh = (self.p1_oh * dec_oh) if self.stream_oh.enabled else 0.0
        p_a = (self.p1_a * dec_ac) if self.stream_a.enabled else 0.0
        p_c = (self.p1_c * dec_ac) if self.stream_c.enabled else 0.0
        return p_oh, p_a, p_c

    def try_pop_bin(self, source: str, T: int, bos_id: int, eos_id: int):
        if source == "oh":
            return self.stream_oh.try_pop_bin(T, bos_id, eos_id)
        if source == "a":
            return self.stream_a.try_pop_bin(T, bos_id, eos_id)
        if source == "c":
            return self.stream_c.try_pop_bin(T, bos_id, eos_id)
        return None

    def stats(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "native_subsets": list(self.oh_subsets),
            "novel_subsets": list(self.a_subsets),
            "adapt_subsets": list(self.c_subsets),
            "rejected_subsets": list(self.discovery_plan.get("rejected") or []),
            "oh_enabled": bool(self.stream_oh.enabled),
            "a_enabled": bool(self.stream_a.enabled),
            "c_enabled": bool(self.stream_c.enabled),
            "oh_sessions_read": int(self.stream_oh.sessions_read),
            "a_sessions_read": int(self.stream_a.sessions_read),
            "c_sessions_read": int(self.stream_c.sessions_read),
            "oh_bins_served": int(self.stream_oh.bins_served),
            "a_bins_served": int(self.stream_a.bins_served),
            "c_bins_served": int(self.stream_c.bins_served),
            "train_bins_served": int(self.train_bins_served),
            "oh_fallbacks": int(self.stream_oh.fallbacks),
            "a_fallbacks": int(self.stream_a.fallbacks),
            "c_fallbacks": int(self.stream_c.fallbacks),
            "p1": {
                "oh": self.p1_oh,
                "a": self.p1_a,
                "c": self.p1_c,
                "train": round(1.0 - self.p1_oh - self.p1_a - self.p1_c, 4),
            },
            "cooldown": {
                "start": self.cooldown_start,
                "ac_end": self.cooldown_ac_end,
                "oh_end": self.cooldown_oh_end,
            },
        }

    def stop(self):
        self.stream_oh.stop()
        self.stream_a.stop()
        self.stream_c.stop()
        if self._tok_path and os.path.exists(self._tok_path) and self._tok_path.startswith("/tmp/nanotb_extra_tok_"):
            try:
                os.unlink(self._tok_path)
            except OSError:
                pass
