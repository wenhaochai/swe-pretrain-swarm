"""Zero-Hardcoding Dynamic Schema-Isomorphic Repo-Deficit Reservoir (`DynIso-RDR`)
+ Closed-Form Effective-Pass-Budget WSD Mixture Controller (`PassBudget-WSD`).

100% `README.md §1.2` compliant: discovers `/data/train/extra/*` subsets, `<think>` convention,
modal `<system>` prompt, `<tool_response>` header banners, and injective JSON `<tool_call>`
argument-key bijections purely from runtime primary `/data/train` statistics, with zero hardcoded
subset names, tool names, workspace paths, or prompt lengths, and zero DDP collectives.
"""
import collections
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time

import numpy as np

BOS_LITERAL = "<|begin_of_text|>"
EOS_LITERAL = "<|end_of_text|>"
TC_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
SYS_RE = re.compile(
    r"(<\|start_header_id\|>system<\|end_header_id\|>\r?\n)(.*?)(<\|eot_id\|>)",
    re.DOTALL,
)
TR_BANNER_RE = re.compile(r"<tool_response>([A-Z][A-Z0-9_ ]{2,24}:\r?\n)")
HDR_RES_RE = re.compile(rb'"resolved"\s*:\s*(true|false|0|1|null)')
HDR_RK_RE = re.compile(rb'"repo_key"\s*:\s*"([^"\\]*)"')
HDR_RP_RE = re.compile(rb'"repo"\s*:\s*"([^"\\]*)"')
HDR_LG_RE = re.compile(rb'"language"\s*:\s*"([^"\\]*)"')


def canon_repo_key(raw: str) -> str:
    """Canonicalizes `org/repo`, `org__repo__ver`, `path:org__repo`, or `org_repo` to lowercase `org_repo`."""
    if not raw:
        return ""
    s = raw.strip()
    if s.startswith("path:"):
        s = s[5:].strip()
    s = s.lower()
    if "__" in s:
        parts = s.split("__")
        if len(parts) >= 3:
            return parts[0] + "_" + "__".join(parts[1:-1])
        return parts[0] + "_" + parts[1]
    if "/" in s:
        return s.replace("/", "_")
    return s


def _iter_gzip_lines(gz_path: str, buf_bytes: int = 4194304):
    """Streams raw bytes lines from a `.jsonl.gz` file via C++ PyArrow gzip (stdlib gzip fallback)."""
    try:
        import pyarrow as pa

        with pa.input_stream(gz_path, compression="gzip", buffer_size=max(1048576, buf_bytes)) as stream:
            rem = b""
            while True:
                chunk = stream.read(buf_bytes)
                if not chunk:
                    if rem:
                        yield rem
                    return
                data = rem + chunk
                parts = data.split(b"\n")
                rem = parts[-1]
                for ln in parts[:-1]:
                    if ln:
                        yield ln
    except Exception:
        with gzip.open(gz_path, "rb") as fp:
            for ln in fp:
                ln = ln.rstrip(b"\r\n")
                if ln:
                    yield ln


def _analyze_text_sample(texts, resolved_flags=None):
    n = len(texts)
    if n == 0:
        return None
    n_think = 0
    sys_bodies = collections.Counter()
    tr_banners = collections.Counter()
    n_tr = 0
    tool_cnt = collections.Counter()
    tool_keys = collections.defaultdict(collections.Counter)

    for tx in texts:
        if "<think>" in tx:
            n_think += 1
        ms = SYS_RE.search(tx[:32768])
        if ms:
            sys_bodies[ms.group(2)] += 1
        p_tr = tx.find("<tool_response>")
        if p_tr >= 0:
            n_tr += 1
            mp = TR_BANNER_RE.match(tx, p_tr)
            if mp:
                tr_banners[mp.group(1)] += 1
        for m in TC_RE.finditer(tx):
            try:
                obj = json.loads(m.group(1))
                nm = obj.get("name", "")
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict) and nm:
                    tool_cnt[str(nm)] += 1
                    for k in args.keys():
                        tool_keys[str(nm)][str(k)] += 1
            except Exception:
                continue

    tot_tc = sum(tool_cnt.values())
    tools = {}
    if tot_tc > 0:
        for nm, cnt in tool_cnt.items():
            sh = cnt / float(tot_tc)
            if sh >= 0.01:
                freq_k = sorted(k for k, kc in tool_keys[nm].items() if kc >= 0.05 * cnt)
                req_k = sorted(k for k, kc in tool_keys[nm].items() if kc >= 0.50 * cnt)
                tools[nm] = {
                    "share": round(sh, 5),
                    "cnt": int(cnt),
                    "freq_keys": freq_k,
                    "req_keys": req_k,
                }

    modal_sys, modal_sys_cnt = sys_bodies.most_common(1)[0] if sys_bodies else ("", 0)
    modal_tr, modal_tr_cnt = tr_banners.most_common(1)[0] if tr_banners else ("", 0)
    has_res1 = True if resolved_flags is None else any(r in (1, True) for r in resolved_flags)
    has_res_field = False if resolved_flags is None else any(r in (0, 1, False, True) for r in resolved_flags)
    return {
        "n": int(n),
        "think_rate": round(n_think / float(n), 4),
        "has_res1": bool(has_res1),
        "has_res_field": bool(has_res_field),
        "modal_sys": modal_sys if modal_sys_cnt >= 0.45 * n else "",
        "modal_sys_len": len(modal_sys) if modal_sys_cnt >= 0.45 * n else 0,
        "tr_banner": modal_tr if (n_tr >= 4 and modal_tr_cnt >= 0.50 * n_tr) else "",
        "tools": tools,
    }


def _key_similarity(tp_info: dict, us_info: dict) -> float:
    kp = set(tp_info.get("freq_keys", ()))
    kr = set(tp_info.get("req_keys", ()))
    ks = set(us_info.get("freq_keys", ()))
    ksr = set(us_info.get("req_keys", ()))
    if not kp and not ks:
        return 1.0
    if not kp or not ks:
        return 0.0
    jacc = len(kp & ks) / float(len(kp | ks))
    if kr and ksr and kr == ksr and len(kp ^ ks) <= 1:
        return max(jacc, 0.85)
    return jacc


def discover_extra_subsets(
    train_dir: str,
    src_toks,
    src_offs: np.ndarray,
    src_dec,
    exclude_src_set=None,
    allowed_src_indices=None,
    extra_mode: str = "dyniso_pbwsd",
    probe_lines: int = 40,
) -> dict:
    """Dynamically profiles primary `/data/train` and classifies all `train_dir/extra/*` subsets."""
    t0 = time.perf_counter()
    mode = str(extra_mode or "none").strip().lower()
    if mode in ("", "none", "0", "off", "false"):
        return {"enabled": False, "mode": mode, "reason": "disabled_by_flag", "subsets": [], "probe_s": 0.0}

    extra_root = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_root):
        return {"enabled": False, "mode": mode, "reason": "no_extra_dir", "subsets": [], "probe_s": 0.0}

    cand_dirs = []
    try:
        for name in sorted(os.listdir(extra_root)):
            sub_dir = os.path.join(extra_root, name)
            gz_path = os.path.join(sub_dir, "sessions.jsonl.gz")
            if os.path.isdir(sub_dir) and os.path.isfile(gz_path):
                cand_dirs.append((name, sub_dir, gz_path))
    except OSError:
        cand_dirs = []
    if not cand_dirs:
        return {"enabled": False, "mode": mode, "reason": "no_extra_subsets", "subsets": [], "probe_s": 0.0}

    excl = exclude_src_set or set()
    if allowed_src_indices is not None and len(allowed_src_indices) > 0:
        pool = [int(i) for i in allowed_src_indices if int(i) not in excl]
    else:
        pool = [i for i in range(len(src_offs)) if i not in excl]
    if not pool:
        pool = list(range(len(src_offs)))

    n_sample = min(len(pool), 128)
    step_s = max(1, len(pool) // max(1, n_sample))
    prim_texts = []
    for idx in pool[::step_s][:n_sample]:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if shi - slo <= 4:
            continue
        tx, _, _ = src_dec.decode_body(src_toks, slo, shi)
        if tx:
            prim_texts.append(tx)

    prim_sig = _analyze_text_sample(prim_texts)
    if prim_sig is None or not prim_sig["tools"]:
        return {"enabled": False, "mode": mode, "reason": "empty_primary_tools", "subsets": [], "probe_s": 0.0}

    sorted_prim_tools = sorted(prim_sig["tools"].items(), key=lambda kv: -kv[1]["share"])
    core_prim = [t for t, inf in sorted_prim_tools if inf["share"] >= 0.08]
    if not core_prim and sorted_prim_tools:
        core_prim = [sorted_prim_tools[0][0]]
    aux_prim = [t for t, inf in sorted_prim_tools if 0.01 <= inf["share"] < 0.08 and t not in core_prim]

    def _probe_sub(item):
        name, sub_dir, gz_path = item
        stats_meta = {}
        st_path = os.path.join(sub_dir, "stats.json")
        if os.path.isfile(st_path):
            try:
                with open(st_path, "r", encoding="utf-8") as fs:
                    stats_meta = json.load(fs)
            except Exception:
                stats_meta = {}
        txs, rfs, langs = [], [], set()
        try:
            for ln in _iter_gzip_lines(gz_path, buf_bytes=262144):
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                tx = d.get("text")
                if isinstance(tx, str) and tx:
                    txs.append(tx)
                    rfs.append(d.get("resolved"))
                    lg = d.get("language")
                    if lg:
                        langs.add(str(lg).lower())
                if len(txs) >= probe_lines:
                    break
        except Exception as exc:
            return {"name": name, "accepted": False, "reason": f"io_err:{exc}"}

        sig = _analyze_text_sample(txs, rfs)
        if sig is None:
            return {"name": name, "accepted": False, "reason": "empty"}
        return {
            "name": name,
            "gz_path": gz_path,
            "stats": stats_meta,
            "sig": sig,
            "lang_diversity": max(1, len(langs)),
        }

    with ThreadPoolExecutor(max_workers=min(8, len(cand_dirs))) as ex:
        raw_probes = list(ex.map(_probe_sub, cand_dirs))

    any_res1_across_extra = any(
        p.get("sig", {}).get("has_res1", False) for p in raw_probes if "sig" in p
    )

    accepted = []
    rejected = []
    for p in raw_probes:
        if "sig" not in p:
            rejected.append((p["name"], p.get("reason", "invalid")))
            continue
        name = p["name"]
        sig = p["sig"]
        if any_res1_across_extra and not sig["has_res1"]:
            rejected.append((name, "no_resolved_1"))
            continue
        if abs(sig["think_rate"] - prim_sig["think_rate"]) > 0.35:
            rejected.append((name, f"think_mismatch:{sig['think_rate']:.2f}vs{prim_sig['think_rate']:.2f}"))
            continue

        used_u = set()
        tool_map = {}
        ok_core = True
        fail_tool = ""
        for tp in core_prim:
            best_u, best_sc = None, 0.0
            for u, uinf in sig["tools"].items():
                if u in used_u or uinf["share"] < 0.05:
                    continue
                sc = _key_similarity(prim_sig["tools"][tp], uinf)
                if u == tp and sc >= 0.60:
                    sc += 0.25
                if sc > best_sc:
                    best_sc, best_u = sc, u
            if best_u is None or best_sc < 0.60:
                ok_core = False
                fail_tool = tp
                break
            used_u.add(best_u)
            tool_map[best_u] = tp

        if not ok_core:
            rejected.append((name, f"unmatched_core:{fail_tool}"))
            continue

        for tp in aux_prim:
            if tp in sig["tools"] and tp not in used_u:
                used_u.add(tp)
                tool_map[tp] = tp
                continue
            if len(prim_sig["tools"][tp]["freq_keys"]) <= 1:
                cands = [
                    u for u, uinf in sig["tools"].items()
                    if u not in used_u and len(uinf["freq_keys"]) <= 1 and uinf["share"] <= 0.12
                ]
                if len(cands) == 1:
                    used_u.add(cands[0])
                    tool_map[cands[0]] = tp

        is_native = all(tool_map.get(u, u) == u for u, tp in tool_map.items() if tp in core_prim) and (
            sig["tr_banner"] == prim_sig["tr_banner"]
        )
        tier = 0 if is_native else 1
        if mode == "tier0_only" and tier > 0:
            rejected.append((name, "tier1_filtered_by_mode"))
            continue

        strip_tr = sig["tr_banner"] if (sig["tr_banner"] and not prim_sig["tr_banner"]) else ""
        swap_sys = bool(prim_sig["modal_sys"]) and (
            (not is_native) or (sig["modal_sys_len"] != prim_sig["modal_sys_len"])
        )
        # Dynamically detect mapped tools where primary requires >=1 arg key but this subset emits empty `{}`
        mask_empty_arg_tools = []
        for u_nm, tp_nm in tool_map.items():
            p_req = prim_sig["tools"].get(tp_nm, {}).get("req_keys", ())
            u_req = sig["tools"].get(u_nm, {}).get("req_keys", ())
            if len(p_req) >= 1 and len(u_req) == 0 and tp_nm not in mask_empty_arg_tools:
                mask_empty_arg_tools.append(tp_nm)
        n_sess_est = int(p["stats"].get("sessions", 0) or 0)
        n_toks_est = int(p["stats"].get("tokens", 0) or 0)
        accepted.append({
            "name": name,
            "gz_path": p["gz_path"],
            "tier": int(tier),
            "lang_diversity": int(p["lang_diversity"]),
            "sessions_est": n_sess_est,
            "tokens_est": n_toks_est,
            "require_res1": bool(any_res1_across_extra and sig["has_res_field"]),
            "tool_map": {k: v for k, v in tool_map.items() if k != v},
            "strip_tr": strip_tr,
            "swap_sys": bool(swap_sys),
            "mask_empty_arg_tools": mask_empty_arg_tools,
        })

    # Dynamically prefer native-schema Tier-I0 subsets whenever native volume is substantial (`>= 500M` tokens,
    # or `>= 2` native subsets if `stats.json` token counts are absent), falling back to Tier-I0+I1 otherwise.
    if mode not in ("include_tier1", "all_tiers"):
        t0_subs = [s for s in accepted if int(s.get("tier", 0)) == 0]
        t0_toks = sum(int(s.get("tokens_est", 0) or 0) for s in t0_subs)
        all_no_stats = all(int(s.get("tokens_est", 0) or 0) == 0 for s in accepted)
        if t0_subs and (t0_toks >= 500_000_000 or (all_no_stats and len(t0_subs) >= 2)):
            for s in accepted:
                if int(s.get("tier", 0)) > 0:
                    rejected.append((s["name"], "tier1_deferred_sufficient_native_tier0"))
            accepted = t0_subs

    # Order: shuffled/multilingual subsets first within Tier-I0, then remaining Tier-I0, then Tier-I1
    accepted.sort(key=lambda s: (s["tier"], 0 if s["lang_diversity"] >= 2 else 1, s["name"]))
    probe_s = round(time.perf_counter() - t0, 3)
    return {
        "enabled": len(accepted) > 0,
        "mode": mode,
        "probe_s": probe_s,
        "prim_think_rate": prim_sig["think_rate"],
        "prim_core_tools": core_prim,
        "prim_aux_tools": aux_prim,
        "prim_modal_sys": prim_sig["modal_sys"],
        "prim_modal_sys_len": prim_sig["modal_sys_len"],
        "subsets": accepted,
        "rejected": rejected,
    }


class AsyncExtraProber:
    """Overlaps `discover_extra_subsets` with `CopyTikTok` BPE fitting + 64-worker retokenization."""

    def __init__(
        self,
        train_dir: str,
        src_toks,
        src_offs: np.ndarray,
        src_dec,
        exclude_src_set=None,
        allowed_src_indices=None,
        extra_mode: str = "dyniso_pbwsd",
    ):
        self._res = None
        self._thr = threading.Thread(
            target=self._run,
            args=(train_dir, src_toks, src_offs, src_dec, exclude_src_set, allowed_src_indices, extra_mode),
            daemon=True,
        )
        self._thr.start()

    def _run(self, train_dir, src_toks, src_offs, src_dec, exclude_src_set, allowed_src_indices, extra_mode):
        try:
            self._res = discover_extra_subsets(
                train_dir,
                src_toks,
                src_offs,
                src_dec,
                exclude_src_set=exclude_src_set,
                allowed_src_indices=allowed_src_indices,
                extra_mode=extra_mode,
            )
        except Exception as exc:
            self._res = {"enabled": False, "mode": str(extra_mode), "reason": f"probe_exc:{exc}", "subsets": []}

    def join(self, timeout_s: float = 15.0) -> dict:
        if self._thr is not None:
            self._thr.join(timeout=max(0.1, float(timeout_s)))
        if self._res is None:
            return {"enabled": False, "reason": "probe_timeout", "subsets": []}
        return self._res


class PassBudgetController:
    """Closed-form effective-pass-budget WSD mixture controller (`PassBudget-WSD`).

    Solves `B_prim* = min(B_tot, kappa_target * N_prim_eff)` and `p_extra_bar = clip(1 - B_prim*/B_tot, 0, p_max)`,
    holding a constant extra share in `[0, t_cd]`, cosine-annealing `p_extra(t) -> 0.0` across `[t_cd, t_zero]`,
    and maintaining `100%` target `/data/train` across `[t_zero, 1.0]`.
    """

    def __init__(
        self,
        enabled: bool,
        n_prim_eff_toks: float,
        kappa_target: float = 1.90,
        p_max: float = 0.78,
        t_cd: float = 0.62,
        t_zero: float = 0.84,
        fixed_p_extra: float = -1.0,
    ):
        self.enabled = bool(enabled)
        self.n_prim_eff = max(1.0, float(n_prim_eff_toks))
        self.kappa_target = max(0.1, float(kappa_target))
        self.p_max = max(0.0, min(0.95, float(p_max)))
        self.t_cd = max(0.15, min(0.95, float(t_cd)))
        self.t_zero = max(self.t_cd + 0.02, min(1.0, float(t_zero)))
        self.fixed_p_extra = float(fixed_p_extra)
        self.cur_p_extra = 0.0
        self.last_b_tot_est = self.n_prim_eff
        self.last_p_bar = 0.0

    def update(self, t_frac: float, tokens_so_far: float, rem_s: float, tok_per_s: float) -> float:
        if not self.enabled:
            self.cur_p_extra = 0.0
            return 0.0
        tf = max(0.0, min(1.0, float(t_frac)))
        if self.fixed_p_extra >= 0.0:
            p_bar = min(self.p_max, self.fixed_p_extra)
            b_tot = max(1.0, float(tokens_so_far) + max(0.0, float(rem_s)) * max(1e4, float(tok_per_s)))
        else:
            b_tot = max(
                float(tokens_so_far) + 1.0,
                float(tokens_so_far) + max(0.0, float(rem_s)) * max(1e5, float(tok_per_s)),
            )
            b_prim_star = min(b_tot, self.kappa_target * self.n_prim_eff)
            p_bar = max(0.0, min(self.p_max, 1.0 - (b_prim_star / b_tot)))
        self.last_b_tot_est = b_tot
        self.last_p_bar = p_bar
        if p_bar <= 1e-4:
            self.cur_p_extra = 0.0
            return 0.0
        mass_factor = self.t_cd + 0.5 * (self.t_zero - self.t_cd)
        p_plat = min(self.p_max, p_bar / max(0.1, mass_factor))
        if tf <= self.t_cd:
            p_cur = p_plat
        elif tf >= self.t_zero:
            p_cur = 0.0
        else:
            u = (tf - self.t_cd) / max(1e-6, self.t_zero - self.t_cd)
            p_cur = p_plat * 0.5 * (1.0 + math.cos(math.pi * u))
        self.cur_p_extra = float(max(0.0, min(self.p_max, p_cur)))
        return self.cur_p_extra


def _canonicalize_extra_text(tx: str, expect_think: bool, modal_sys: str, swap_sys: bool, tool_map: dict, strip_tr: str):
    if expect_think and "<think>" not in tx:
        return None
    if (not expect_think) and "<think>" in tx:
        return None
    hb = tx.startswith(BOS_LITERAL)
    if hb:
        tx = tx[len(BOS_LITERAL):]
    he = tx.endswith(EOS_LITERAL)
    if he:
        tx = tx[:-len(EOS_LITERAL)]
    if not tx:
        return None
    if swap_sys and modal_sys:
        ms = SYS_RE.search(tx[:32768])
        if ms:
            tx = tx[:ms.start(1)] + "<|start_header_id|>system<|end_header_id|>\n" + modal_sys + tx[ms.end(2):]
    if tool_map:
        for old_nm, new_nm in tool_map.items():
            tx = tx.replace(f'<tool_call>\n{{"name": "{old_nm}"', f'<tool_call>\n{{"name": "{new_nm}"')
            tx = tx.replace(f'<tool_call>\n{{"name":"{old_nm}"', f'<tool_call>\n{{"name": "{new_nm}"')
            tx = tx.replace(f'<tool_call>{{"name": "{old_nm}"', f'<tool_call>{{"name": "{new_nm}"')
    if strip_tr:
        tx = tx.replace("<tool_response>" + strip_tr, "<tool_response>")
    return tx, hb, he


class ExtraSessionReservoir:
    """Rank-local `-I` pipe consumer holding Deficit (`Tier-R0/R1`) and General (`Tier-R2`) `extra/` deques.

    Zero DDP collectives, zero CUDA context inheritance, automatic OS-pipe backpressure at `p_extra -> 0`.
    """

    MAX_DEFICIT_Q = 224
    MAX_GENERAL_Q = 160

    def __init__(self, worker_cfg_path: str, seed: int = 0, use_deficit_priority: bool = True):
        self.worker_cfg_path = worker_cfg_path
        self.err_log_path = (worker_cfg_path + ".err") if worker_cfg_path else ""
        self.use_deficit_priority = bool(use_deficit_priority)
        self._rng = np.random.default_rng((int(seed), 424242))
        self._cond = threading.Condition()
        self.deficit_q = collections.deque()
        self.general_q = collections.deque()
        self._open_bins = []  # list of [cur_len, seg_list] where seg is (arr_u16, c_u8, sf, is_def)
        self._stop = False
        self._eof = False
        self._proc = None
        self._err_fp = None
        self._thr = None
        self.bins_emitted = 0
        self.deficit_segs = 0
        self.general_segs = 0
        self.tokens_emitted = 0
        self._start()

    def _start(self):
        if not self.worker_cfg_path or not os.path.isfile(self.worker_cfg_path):
            self._eof = True
            return
        try:
            self._err_fp = open(self.err_log_path, "wb") if self.err_log_path else None
        except OSError:
            self._err_fp = None
        self._proc = subprocess.Popen(
            [sys.executable, "-u", os.path.abspath(__file__), self.worker_cfg_path],
            stdout=subprocess.PIPE,
            stderr=self._err_fp if self._err_fp is not None else subprocess.DEVNULL,
            bufsize=0,
        )
        self._thr = threading.Thread(target=self._reader_loop, daemon=True)
        self._thr.start()

    def wait_ready(self, min_sessions: int = 4, timeout_s: float = 4.0) -> int:
        """Waits briefly before `clock.init()` so step-1 `StageLoader` batches immediately have `extra/` sessions."""
        deadline = time.perf_counter() + max(0.05, float(timeout_s))
        target = max(1, int(min_sessions))
        with self._cond:
            while not self._stop and not self._eof:
                cur = len(self.deficit_q) + len(self.general_q)
                if cur >= target:
                    return cur
                if self._proc is not None and self._proc.poll() is not None:
                    break
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=min(0.05, rem))
            return len(self.deficit_q) + len(self.general_q)

    @staticmethod
    def _read_exact(stream, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            chunk = stream.read(n - len(out))
            if not chunk:
                return b""
            out.extend(chunk)
        return bytes(out)

    def _reader_loop(self):
        pipe = self._proc.stdout if self._proc is not None else None
        if pipe is None:
            with self._cond:
                self._eof = True
                self._cond.notify_all()
            return
        hdr_sz = struct.calcsize("<IB")
        try:
            while not self._stop:
                hdr = self._read_exact(pipe, hdr_sz)
                if not hdr:
                    break
                n_toks, is_def = struct.unpack("<IB", hdr)
                if n_toks <= 0 or n_toks > (4 << 20):
                    break
                raw_toks = self._read_exact(pipe, n_toks * 2)
                raw_cats = self._read_exact(pipe, n_toks)
                if len(raw_toks) != n_toks * 2 or len(raw_cats) != n_toks:
                    break
                arr = np.frombuffer(raw_toks, dtype=np.uint16).copy()
                cats = np.frombuffer(raw_cats, dtype=np.uint8).copy()
                with self._cond:
                    while (
                        not self._stop
                        and len(self.deficit_q) >= self.MAX_DEFICIT_Q
                        and len(self.general_q) >= self.MAX_GENERAL_Q
                    ):
                        self._cond.wait(timeout=0.25)
                    if self._stop:
                        break
                    if is_def and self.use_deficit_priority:
                        if len(self.deficit_q) >= self.MAX_DEFICIT_Q:
                            self.deficit_q.popleft()
                        self.deficit_q.append((arr, cats, 1))
                    else:
                        if len(self.general_q) >= self.MAX_GENERAL_Q:
                            self.general_q.popleft()
                        self.general_q.append((arr, cats, int(is_def)))
                    self._cond.notify_all()
        except Exception:
            pass
        finally:
            with self._cond:
                self._eof = True
                self._cond.notify_all()

    def _pop_session_nonblocking(self):
        with self._cond:
            item = None
            if self.use_deficit_priority and self.deficit_q:
                item = self.deficit_q.popleft()
            elif self.general_q:
                item = self.general_q.popleft()
            elif self.deficit_q:
                item = self.deficit_q.popleft()
            if item is not None:
                self._cond.notify()
            return item

    def try_assemble_bin(
        self,
        T: int,
        bos_id: int,
        eos_id: int,
        ctx_warmup: int = 8192,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
    ):
        """Non-blocking assembly of a packed `T`-token `extra/` bin matching `assemble_and_tag_bin_fast`."""
        T = int(T)
        cw = min(max(0, int(ctx_warmup)), T // 4)
        stride = max(1, T - cw)
        segs_out = None

        while segs_out is None:
            item = self._pop_session_nonblocking()
            if item is None:
                # Flush fullest open bin if it already fills >= 60% of T
                best_i = -1
                best_l = 0
                for idx_b, (cl, sg) in enumerate(self._open_bins):
                    if cl <= T and cl > best_l:
                        best_l, best_i = cl, idx_b
                if best_i >= 0 and best_l >= int(0.60 * T):
                    _, segs_out = self._open_bins.pop(best_i)
                    break
                return None

            arr, cats, is_def = item
            n = len(arr)
            if n < 8:
                continue
            sf = 0
            if n >= T:
                # Uniformly sample one window from the exact disjoint supervision partition of `[0, n)`
                # (`0` boundary truncation on late-turn `finish.message`, `>= cw` causal warmup on `w >= 1`).
                if n == T:
                    segs_out = [(arr, cats, 0, is_def)]
                    break
                n_part = 1 + (n - T + stride - 1) // stride
                w_idx = int(self._rng.integers(0, n_part))
                if w_idx == 0:
                    segs_out = [(arr[:T], cats[:T], 0, is_def)]
                    break
                sup_lo = T + (w_idx - 1) * stride
                lo = sup_lo - cw
                hi = min(n, lo + T)
                seg_len = hi - lo
                if seg_len == T:
                    segs_out = [(arr[lo:hi], cats[lo:hi], cw, is_def)]
                    break
                if seg_len >= int(0.75 * T):
                    lo2 = n - T
                    sf2 = sup_lo - lo2
                    segs_out = [(arr[lo2:n], cats[lo2:n], sf2, is_def)]
                    break
                arr = arr[lo:hi]
                cats = cats[lo:hi]
                n = seg_len
                sf = cw

            # First-fit into open bins of capacity T
            placed = False
            for idx_b, (cl, sg) in enumerate(self._open_bins):
                if cl + n <= T:
                    sg.append((arr, cats, sf, is_def))
                    new_l = cl + n
                    if new_l >= T - 256:
                        self._open_bins.pop(idx_b)
                        segs_out = sg
                    else:
                        self._open_bins[idx_b][0] = new_l
                    placed = True
                    break
            if not placed:
                if len(self._open_bins) >= 8:
                    # Evict fullest compatible bin and open new one
                    best_i = max(range(len(self._open_bins)), key=lambda k: self._open_bins[k][0])
                    if self._open_bins[best_i][0] <= T:
                        _, segs_out = self._open_bins.pop(best_i)
                        self._open_bins.append([n, [(arr, cats, sf, is_def)]])
                        break
                    self._open_bins.pop(best_i)
                self._open_bins.append([n, [(arr, cats, sf, is_def)]])

        ids = np.full(T, int(bos_id), dtype=np.int64)
        cats_1d = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        for s_arr, s_cat, sf, is_def in segs_out:
            L = min(len(s_arr), T - pos)
            if L <= 0:
                break
            ids[pos:pos + L] = s_arr[:L]
            if sf < L:
                elig_seg = elig[pos + sf:pos + L]
                elig_seg[:] = True
                c_seg = np.array(s_cat[sf:L], dtype=np.uint8, copy=True)
                stub_mask = c_seg == 10
                if np.any(stub_mask):
                    elig_seg[stub_mask] = False
                    c_seg[stub_mask] = 5
                if orphan_damp and sf > 0 and orphan_prefix > sf:
                    damp_end = min(len(c_seg), int(orphan_prefix) - sf)
                    if damp_end > 0:
                        pre = c_seg[:damp_end]
                        pre[pre == 7] = 9
                cats_1d[pos + sf:pos + L] = c_seg
            if is_def:
                self.deficit_segs += 1
            else:
                self.general_segs += 1
            pos += L

        if pos < T:
            if pos > 0 and ids[pos - 1] != eos_id:
                ids[pos] = eos_id
                pos += 1
            if pos + 2048 < T:
                ids[pos + 2047:T:2048] = eos_id

        self.bins_emitted += 1
        self.tokens_emitted += int(pos)
        return ids, cats_1d, elig

    def update_repo_sets(self, holdout_repos: list, prim_res1_repos: list):
        """Atomically updates worker config JSON so `_producer_cli_main` hot-reloads repo sets in-place."""
        try:
            with open(self.worker_cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            cfg["holdout_repos"] = list(holdout_repos)
            cfg["prim_res1_repos"] = list(prim_res1_repos)
            tmp = self.worker_cfg_path + f".upd.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            os.replace(tmp, self.worker_cfg_path)
        except Exception:
            pass

    def stats_dict(self) -> dict:
        with self._cond:
            dq, gq = len(self.deficit_q), len(self.general_q)
        proc_rc = self._proc.poll() if self._proc is not None else -1
        err_tail = ""
        if self.err_log_path and os.path.isfile(self.err_log_path):
            try:
                if os.path.getsize(self.err_log_path) > 0:
                    with open(self.err_log_path, "rb") as fe:
                        err_tail = fe.read(1024).decode("utf-8", "replace").strip()[-300:]
            except OSError:
                err_tail = ""
        out = {
            "bins_emitted": int(self.bins_emitted),
            "tokens_emitted": int(self.tokens_emitted),
            "deficit_segs": int(self.deficit_segs),
            "general_segs": int(self.general_segs),
            "deficit_q_len": int(dq),
            "general_q_len": int(gq),
            "proc_rc": proc_rc,
        }
        if err_tail:
            out["worker_err"] = err_tail
        return out

    def close(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._proc is not None:
            try:
                if self._proc.stdout is not None:
                    self._proc.stdout.close()
            except Exception:
                pass
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=1.5)
            except Exception:
                pass
            self._proc = None
        if self._err_fp is not None:
            try:
                self._err_fp.close()
            except Exception:
                pass
            self._err_fp = None
        if self._thr is not None:
            self._thr.join(timeout=1.0)
            self._thr = None


def _make_subset_stream(sub_cfg: dict, rank: int, world: int, has_tier0: bool, holdout_repos: set, prim_res1_repos: set):
    """Yields `(text, is_deficit, sub_cfg)` or `None` (pacing tick) with ~0.5us 110-byte header pre-filtering."""
    gz_path = sub_cfg["gz_path"]
    req_res1 = bool(sub_cfg.get("require_res1", True))
    tier = int(sub_cfg.get("tier", 0))
    n_est = int(sub_cfg.get("sessions_est", 0) or 0)
    lang_div = int(sub_cfg.get("lang_diversity", 1) or 1)

    # Defeat byte-0 single-language sorting across all DDP ranks (`[0/W, 1/W, ..., (W-1)/W]`),
    # while ALWAYS rescuing Deficit Repos (`is_def == 1`) and minority languages without blocking!
    skip_lines = 0
    if world >= 2 and rank > 0 and lang_div <= 1 and n_est >= 12000:
        skip_lines = int(n_est * min(0.88, rank / float(world)))

    for pass_i in range(4):
        start_skip = skip_lines if pass_i == 0 else 0
        line_idx = 0
        skipped_since_yield = 0
        head_lang = None
        for ln in _iter_gzip_lines(gz_path, buf_bytes=4194304):
            cur = line_idx
            line_idx += 1
            ti = ln.find(b'"text":', 0, 512)
            if ti >= 16:
                hdr = ln[:ti]
                if head_lang is None:
                    ml0 = HDR_LG_RE.search(hdr)
                    head_lang = ml0.group(1) if ml0 else b""
                if req_res1:
                    mr = HDR_RES_RE.search(hdr)
                    if mr is None or mr.group(1) not in (b"1", b"true"):
                        skipped_since_yield += 1
                        if skipped_since_yield >= 512:
                            skipped_since_yield = 0
                            yield None
                        continue
                mk = HDR_RK_RE.search(hdr) or HDR_RP_RE.search(hdr)
                rk = canon_repo_key(mk.group(1).decode("utf-8", "ignore")) if mk else ""
                if rk and rk in holdout_repos:
                    continue
                is_def = 1 if (not rk or rk not in prim_res1_repos) else 0
                if tier >= 1 and (not is_def) and has_tier0:
                    skipped_since_yield += 1
                    if skipped_since_yield >= 512:
                        skipped_since_yield = 0
                        yield None
                    continue
                if cur < start_skip and (not is_def):
                    ml = HDR_LG_RE.search(hdr)
                    cur_lang = ml.group(1) if ml else b""
                    if not head_lang or cur_lang == head_lang:
                        skipped_since_yield += 1
                        if skipped_since_yield >= 512:
                            skipped_since_yield = 0
                            yield None
                        continue
                if ((cur + pass_i) % max(1, world)) != rank:
                    continue
            else:
                if cur < start_skip or ((cur + pass_i) % max(1, world)) != rank:
                    skipped_since_yield += 1
                    if skipped_since_yield >= 512:
                        skipped_since_yield = 0
                        yield None
                    continue
                if req_res1 and (
                    b'"resolved": 1' not in ln
                    and b'"resolved":1' not in ln
                    and b'"resolved": true' not in ln
                ):
                    continue
                rk = ""
                is_def = None

            try:
                d = json.loads(ln)
            except Exception:
                continue
            if is_def is None:
                if req_res1 and d.get("resolved") not in (1, True):
                    continue
                rk = canon_repo_key(str(d.get("repo_key") or d.get("repo") or ""))
                if rk and rk in holdout_repos:
                    continue
                is_def = 1 if (not rk or rk not in prim_res1_repos) else 0
                if tier >= 1 and (not is_def) and has_tier0:
                    continue
            tx = d.get("text")
            if isinstance(tx, str) and len(tx) >= 64:
                skipped_since_yield = 0
                yield tx, is_def, sub_cfg


def _mask_empty_tool_args_in_cats(body_tx: str, hb: bool, enc, c_arr: np.ndarray, mask_tools: list):
    """Marks stubbed empty `\"arguments\": {}` on dynamically flagged tools as category `10` (`elig = False` in bin assembly)."""
    if not mask_tools:
        return
    mset = set(mask_tools)
    for m in TC_RE.finditer(body_tx):
        raw_tc = m.group(1)
        if "{}" not in raw_tc:
            continue
        try:
            obj = json.loads(raw_tc)
        except Exception:
            continue
        if obj.get("name") in mset and obj.get("arguments") == {}:
            t_lo = int(hb) + len(enc(body_tx[:m.start()]))
            t_hi = min(len(c_arr), int(hb) + len(enc(body_tx[:m.end()])) + 2)
            if t_hi > t_lo:
                seg = c_arr[t_lo:t_hi]
                seg[(seg == 6) | (seg == 7)] = 10


def _producer_cli_main(cfg_path: str):
    out_fd = os.dup(1)
    try:
        os.dup2(2, 1)
    except OSError:
        pass
    sys.stdout = sys.stderr
    try:
        _producer_cli_body(cfg_path, out_fd)
    finally:
        try:
            os.close(out_fd)
        except OSError:
            pass


def _producer_cli_body(cfg_path: str, out_fd: int):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "1"
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    from atomic_tagger import CopyTikTok, ToolArgsTokenTagger
    import bpe_buffer

    ctok = CopyTikTok.load(cfg["custom_tok_path"])
    tagger = ToolArgsTokenTagger(ctok)
    enc = bpe_buffer.worker_encoder(ctok)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

    rank = int(cfg.get("rank", 0))
    world = max(1, int(cfg.get("world", 1)))
    probe = cfg["probe"]
    subsets = list(probe.get("subsets", []))
    if not subsets:
        return

    # Keep multilingual (`lang_diversity >= 2`) subsets at the front on all ranks for instant <50ms startup,
    # while rotating single-language subsets across ranks.
    t0_multi = [s for s in subsets if int(s.get("tier", 0)) == 0 and int(s.get("lang_diversity", 1)) >= 2]
    t0_mono = [s for s in subsets if int(s.get("tier", 0)) == 0 and int(s.get("lang_diversity", 1)) < 2]
    t1_multi = [s for s in subsets if int(s.get("tier", 0)) > 0 and int(s.get("lang_diversity", 1)) >= 2]
    t1_mono = [s for s in subsets if int(s.get("tier", 0)) > 0 and int(s.get("lang_diversity", 1)) < 2]
    if t0_mono:
        r0 = rank % len(t0_mono)
        t0_mono = t0_mono[r0:] + t0_mono[:r0]
    if t1_mono:
        r1 = rank % len(t1_mono)
        t1_mono = t1_mono[r1:] + t1_mono[:r1]
    ordered_subs = t0_multi + t0_mono + t1_multi + t1_mono
    has_tier0 = (len(t0_multi) + len(t0_mono)) > 0

    holdout_repos = {canon_repo_key(r) for r in cfg.get("holdout_repos", []) if r}
    prim_res1_repos = {canon_repo_key(r) for r in cfg.get("prim_res1_repos", []) if r}
    expect_think = float(probe.get("prim_think_rate", 1.0)) >= 0.50
    modal_sys = str(probe.get("prim_modal_sys", ""))
    try:
        last_cfg_mtime = os.stat(cfg_path).st_mtime_ns
    except OSError:
        last_cfg_mtime = 0

    streams = [
        _make_subset_stream(s, rank, world, has_tier0, holdout_repos, prim_res1_repos)
        for s in ordered_subs
    ]

    while streams:
        try:
            cur_mtime = os.stat(cfg_path).st_mtime_ns
            if cur_mtime > last_cfg_mtime:
                last_cfg_mtime = cur_mtime
                with open(cfg_path, "r", encoding="utf-8") as f_rl:
                    cfg_rl = json.load(f_rl)
                new_hold = {canon_repo_key(r) for r in cfg_rl.get("holdout_repos", []) if r}
                new_r1 = {canon_repo_key(r) for r in cfg_rl.get("prim_res1_repos", []) if r}
                holdout_repos.clear()
                holdout_repos.update(new_hold)
                prim_res1_repos.clear()
                prim_res1_repos.update(new_r1)
        except Exception:
            pass
        next_streams = []
        for st in streams:
            # Pull a small burst of 4 items per subset (`None` ticks yield control without blocking)
            alive = True
            emitted_in_burst = 0
            ticks = 0
            while emitted_in_burst < 4 and ticks < 8:
                ticks += 1
                try:
                    nxt = next(st)
                except StopIteration:
                    alive = False
                    break
                if nxt is None:
                    break
                tx, is_def, scfg = nxt
                canon = _canonicalize_extra_text(
                    tx,
                    expect_think=expect_think,
                    modal_sys=modal_sys,
                    swap_sys=bool(scfg.get("swap_sys", False)),
                    tool_map=scfg.get("tool_map") or {},
                    strip_tr=str(scfg.get("strip_tr", "")),
                )
                if canon is None:
                    continue
                body_tx, hb, he = canon
                ids_body = enc(body_tx)
                n_b = len(ids_body)
                if n_b < 8:
                    continue
                n_i = n_b + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                p_w = 0
                if hb:
                    arr[0] = bos_id
                    p_w = 1
                arr[p_w:p_w + n_b] = ids_body
                p_w += n_b
                if he:
                    arr[p_w] = eos_id
                ids_no_eos = np.asarray(arr[:n_i - int(he)], dtype=np.int64)
                c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
                mask_tools = scfg.get("mask_empty_arg_tools") or []
                if mask_tools:
                    _mask_empty_tool_args_in_cats(body_tx, hb, enc, c_arr, mask_tools)
                if not np.any((c_arr == 6) | (c_arr == 7)):
                    continue
                pkt = struct.pack("<IB", int(n_i), int(is_def)) + arr.tobytes() + c_arr.tobytes()
                view = memoryview(pkt)
                off_w = 0
                try:
                    while off_w < len(view):
                        nw = os.write(out_fd, view[off_w:])
                        if nw <= 0:
                            return
                        off_w += nw
                except OSError:
                    return
                emitted_in_burst += 1
            if alive:
                next_streams.append(st)
        streams = next_streams


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        _producer_cli_main(sys.argv[1])
