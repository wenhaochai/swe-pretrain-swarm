"""Zero-Hardcoding Dynamic Schema-Isomorphic Repo-Deficit Reservoir v2 (`DynIso-RDR v2`)
+ Closed-Form Effective-Pass-Budget WSD Mixture Controller (`PassBudget-WSD`).

100% `README.md §1.2` compliant: discovers `/data/train/extra/*` subsets, `<think>` convention,
modal `<system>` prompt, `<tool_response>` header banners, injective JSON `<tool_call>` argument-key
bijections, empty-`{}` terminal turn / off-policy harness review-loop truncation rules, workspace mount
path conventions, and full `<user>` prompt CRC multi-rollout deduplication purely from runtime primary
`/data/train` statistics — with zero hardcoded subset names, tool names, workspace paths, version strings,
or prompt lengths, and zero DDP collectives.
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
import zlib

import numpy as np

BOS_LITERAL = "<|begin_of_text|>"
EOS_LITERAL = "<|end_of_text|>"
USER_HDR_LITERAL = "<|start_header_id|>user<|end_header_id|>"
ASST_HDR_LITERAL = "<|start_header_id|>assistant<|end_header_id|>"
EOT_LITERAL = "<|eot_id|>"

TC_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
SYS_RE = re.compile(
    r"(<\|start_header_id\|>system<\|end_header_id\|>\r?\n)(.*?)(<\|eot_id\|>)",
    re.DOTALL,
)
USER_BLOCK_RE = re.compile(
    r"<\|start_header_id\|>user<\|end_header_id\|>\r?\n(.*?)<\|eot_id\|>",
    re.DOTALL,
)
WS_COLLAPSE_RE = re.compile(r"\s+")
TR_BANNER_RE = re.compile(r"<tool_response>([A-Z][A-Z0-9_ ]{2,24}:\r?\n)")
# Generic structural detectors for `<root>/<seg1>__<seg2><opt_ver_suf>` and top-level `/<mount>` paths
GENERIC_DUNDER_WS_RE = re.compile(
    r"(/(?:[A-Za-z0-9_.-]+/)?[A-Za-z][A-Za-z0-9_.-]{1,31})/((?:[A-Za-z0-9.-]|_(?!_))+__(?:[A-Za-z0-9.-]|_(?!_))+)(__[A-Za-z0-9_.-]+)?(?=/|[\s`'\".,:;)\]}]|$)"
)
GENERIC_TOP_MOUNT_RE = re.compile(
    r"(?<![A-Za-z0-9_.:/-])(/[A-Za-z][A-Za-z0-9_.-]{2,31})(?=/|[\s`'\".,:;)\]}]|$)"
)
_STD_UNIX_ROOTS = frozenset({
    "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib64", "/media",
    "/mnt", "/opt", "/proc", "/root", "/run", "/sbin", "/srv", "/sys",
    "/tmp", "/usr", "/var",
})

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


def split_org_repo(repo_raw: str, repo_key: str) -> tuple[str, str]:
    """Extracts `(org, repo_name)` preserving raw case when available, falling back to `repo_key`."""
    rp = (repo_raw or "").strip()
    if rp.startswith("path:"):
        rp = rp[5:].strip()
    if "/" in rp:
        org, rname = rp.split("/", 1)
        if org and rname:
            return org, rname
    if "__" in rp:
        parts = rp.split("__")
        if len(parts) >= 3 and parts[0]:
            return parts[0], "__".join(parts[1:-1])
        if len(parts) == 2 and parts[0] and parts[1]:
            return parts[0], parts[1]
    rk = (repo_key or "").strip()
    if "_" in rk:
        org, rname = rk.split("_", 1)
        if org and rname:
            return org, rname
    return "", ""


def compute_user_crc(tx: str) -> int:
    """Computes whitespace-normalized `uint32` CRC32 of the first `<user>` turn (`0` if absent)."""
    if not tx:
        return 0
    p0 = tx.find(USER_HDR_LITERAL)
    if p0 < 0:
        return 0
    c0 = p0 + len(USER_HDR_LITERAL)
    p1 = tx.find(EOT_LITERAL, c0)
    u_body = tx[c0:p1] if p1 >= c0 else tx[c0 : c0 + 32768]
    norm = WS_COLLAPSE_RE.sub(" ", u_body).strip()
    if not norm:
        return 0
    return int(zlib.crc32(norm.encode("utf-8", "ignore")) & 0xFFFFFFFF)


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
    tool_empty_cnt = collections.Counter()
    term_tool_cnt = collections.Counter()
    n_with_tc = 0
    tool_keys = collections.defaultdict(collections.Counter)
    dunder_ws_roots = collections.Counter()
    dunder_ws_sufs = collections.Counter()
    co_mounts = collections.Counter()
    tc_only_mounts = collections.Counter()
    n_user = 0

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

        seen_dw_roots = set()
        seen_dw_sufs = set()
        for mdw in GENERIC_DUNDER_WS_RE.finditer(tx[:49152]):
            r_cand = mdw.group(1)
            if r_cand not in _STD_UNIX_ROOTS:
                seen_dw_roots.add(r_cand)
                seen_dw_sufs.add((r_cand, mdw.group(3) or ""))
        for r_c in seen_dw_roots:
            dunder_ws_roots[r_c] += 1
        for pair in seen_dw_sufs:
            dunder_ws_sufs[pair] += 1

        mu = USER_BLOCK_RE.search(tx[:65536])
        user_mounts = set()
        if mu:
            n_user += 1
            ub = mu.group(1)
            for mm in GENERIC_TOP_MOUNT_RE.finditer(ub):
                if mm.group(1) not in _STD_UNIX_ROOTS:
                    user_mounts.add(mm.group(1))

        last_nm = ""
        tc_mounts = set()
        all_tc_mnts = set()
        for m in TC_RE.finditer(tx):
            raw_tc = m.group(1)
            for mm in GENERIC_TOP_MOUNT_RE.finditer(raw_tc):
                m1 = mm.group(1)
                if m1 not in _STD_UNIX_ROOTS:
                    all_tc_mnts.add(m1)
                    if m1 in user_mounts:
                        tc_mounts.add(m1)
            try:
                obj = json.loads(raw_tc)
                nm = obj.get("name", "")
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict) and nm:
                    snm = str(nm)
                    tool_cnt[snm] += 1
                    last_nm = snm
                    if len(args) == 0:
                        tool_empty_cnt[snm] += 1
                    for k in args.keys():
                        tool_keys[snm][str(k)] += 1
            except Exception:
                continue
        if last_nm:
            n_with_tc += 1
            term_tool_cnt[last_nm] += 1
        for mnt in tc_mounts:
            co_mounts[mnt] += 1
        for mnt in all_tc_mnts:
            tc_only_mounts[mnt] += 1

    tot_tc = sum(tool_cnt.values())
    tools = {}
    min_term = max(2, int(0.10 * max(1, n_with_tc)))
    if tot_tc > 0:
        for nm, cnt in tool_cnt.items():
            sh = cnt / float(tot_tc)
            t_cnt = int(term_tool_cnt.get(nm, 0))
            if sh >= 0.005 or t_cnt >= min_term:
                freq_k = sorted(k for k, kc in tool_keys[nm].items() if kc >= 0.05 * cnt)
                req_k = sorted(k for k, kc in tool_keys[nm].items() if kc >= 0.50 * cnt)
                emp_rate = tool_empty_cnt.get(nm, 0) / float(max(1, cnt))
                t_share = t_cnt / float(max(1, n_with_tc))
                tools[nm] = {
                    "share": round(sh, 5),
                    "cnt": int(cnt),
                    "freq_keys": freq_k,
                    "req_keys": req_k,
                    "empty_rate": round(emp_rate, 4),
                    "term_share": round(t_share, 4),
                }

    term_tools = [
        nm for nm, inf in sorted(tools.items(), key=lambda kv: -kv[1]["term_share"])
        if inf["term_share"] >= 0.20
    ]
    term_req_args_tools = [
        nm for nm in term_tools
        if len(tools[nm]["req_keys"]) >= 1 and tools[nm]["empty_rate"] <= 0.05
    ]

    ws_root, ws_suf = "", ""
    denom_dw = max(4, n_with_tc if n_with_tc > 0 else n_user)
    if dunder_ws_roots and denom_dw >= 4:
        cand_root, rt_cnt = dunder_ws_roots.most_common(1)[0]
        if rt_cnt >= 0.40 * denom_dw:
            ws_root = cand_root
            suf_cands = [(s, c) for (r, s), c in dunder_ws_sufs.items() if r == cand_root]
            if suf_cands:
                suf_cands.sort(key=lambda kv: -kv[1])
                best_suf, best_sc = suf_cands[0]
                if best_suf and best_sc >= 0.50 * rt_cnt:
                    ws_suf = best_suf

    co_mount = ""
    if co_mounts and n_user >= 4:
        cand_mnt, cm_cnt = co_mounts.most_common(1)[0]
        if cm_cnt >= 0.50 * n_user:
            co_mount = cand_mnt
    if not co_mount and tc_only_mounts and denom_dw >= 4:
        cand_mnt2, cm_cnt2 = tc_only_mounts.most_common(1)[0]
        if cm_cnt2 >= 0.60 * denom_dw:
            co_mount = cand_mnt2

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
        "ws_root": ws_root,
        "ws_suf": ws_suf,
        "co_mount": co_mount,
        "tools": tools,
        "term_tools": term_tools,
        "term_req_args_tools": term_req_args_tools,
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
    extra_mode: str = "include_tier1",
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
    aux_prim = [t for t, inf in sorted_prim_tools if t not in core_prim]
    prim_term_set = set(prim_sig.get("term_tools", ()))
    prim_term_req_args = list(prim_sig.get("term_req_args_tools", ()))
    prim_ws_root = str(prim_sig.get("ws_root", ""))
    prim_ws_suf = str(prim_sig.get("ws_suf", ""))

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

        sub_term_cands = [u for u in sig.get("term_tools", ()) if u not in used_u]
        for tp in aux_prim:
            if tp in sig["tools"] and tp not in used_u:
                used_u.add(tp)
                tool_map[tp] = tp
                continue
            if tp in prim_term_set and len(sub_term_cands) == 1:
                u_t = sub_term_cands[0]
                used_u.add(u_t)
                tool_map[u_t] = tp
                sub_term_cands = []
                continue
            if len(prim_sig["tools"][tp]["freq_keys"]) <= 1:
                cands = [
                    u for u, uinf in sig["tools"].items()
                    if u not in used_u and len(uinf["freq_keys"]) <= 1 and uinf["share"] <= 0.15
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

        # Dynamically detect mapped tools where primary requires >=1 arg key (`empty_rate <= 0.05`)
        mask_empty_arg_tools = []
        for u_nm, tp_nm in tool_map.items():
            p_req = prim_sig["tools"].get(tp_nm, {}).get("req_keys", ())
            u_emp = float(sig["tools"].get(u_nm, {}).get("empty_rate", 0.0))
            if len(p_req) >= 1 and u_emp > 0.0 and tp_nm not in mask_empty_arg_tools:
                mask_empty_arg_tools.append(tp_nm)
        for tp_nm in prim_term_req_args:
            if tp_nm not in mask_empty_arg_tools:
                mask_empty_arg_tools.append(tp_nm)

        # Dynamically detect non-primary direct workspace mount root (e.g. single-segment mount != prim_ws_root)
        sub_co_mnt = str(sig.get("co_mount", ""))
        sub_ws_mount = ""
        if prim_ws_root and sub_co_mnt and sub_co_mnt != prim_ws_root and not sig.get("ws_root"):
            sub_ws_mount = sub_co_mnt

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
            "ws_mount": sub_ws_mount,
            "mask_empty_arg_tools": mask_empty_arg_tools,
            "trunc_empty_term_tools": list(prim_term_req_args),
        })

    # When `mode` is not `include_tier1` / `all_tiers`, defer Tier-I1 if Tier-I0 volume >= 500M tokens;
    # under `include_tier1` (default in v2), Tier-I1 subsets are admitted specifically for Deficit Repos (`is_def == 1`).
    if mode not in ("include_tier1", "all_tiers"):
        t0_subs = [s for s in accepted if int(s.get("tier", 0)) == 0]
        t0_toks = sum(int(s.get("tokens_est", 0) or 0) for s in t0_subs)
        all_no_stats = all(int(s.get("tokens_est", 0) or 0) == 0 for s in accepted)
        if t0_subs and (t0_toks >= 500_000_000 or (all_no_stats and len(t0_subs) >= 2)):
            for s in accepted:
                if int(s.get("tier", 0)) > 0:
                    rejected.append((s["name"], "tier1_deferred_sufficient_native_tier0"))
            accepted = t0_subs

    accepted.sort(key=lambda s: (s["tier"], 0 if s["lang_diversity"] >= 2 else 1, s["name"]))
    probe_s = round(time.perf_counter() - t0, 3)
    return {
        "enabled": len(accepted) > 0,
        "mode": mode,
        "probe_s": probe_s,
        "prim_think_rate": prim_sig["think_rate"],
        "prim_core_tools": core_prim,
        "prim_aux_tools": aux_prim,
        "prim_term_req_args_tools": prim_term_req_args,
        "prim_ws_root": prim_ws_root,
        "prim_ws_suf": prim_ws_suf,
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
        extra_mode: str = "include_tier1",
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
    """Primary-pass-gated effective-pass-budget WSD mixture controller (`PassBudget-WSD v2`).

    Gates `p_extra = 0.0` until cumulative primary `/data/train` tokens reach `gate_lo * N_prim_eff` (`0.85` pass),
    ramps smoothly across `[gate_lo, gate_hi]` (`0.85 -> 1.00` pass), sizes `p_plat` from the exact remaining
    cooldown-envelope integral so cumulative primary exposure lands on `kappa_target * N_prim_eff`, cosine-anneals
    `p_extra(t) -> 0.0` across `[t_cd, t_zero]`, and holds `100%` target `/data/train` across `[t_zero, 1.0]`.
    """

    def __init__(
        self,
        enabled: bool,
        n_prim_eff_toks: float,
        kappa_target: float = 1.65,
        p_max: float = 0.48,
        t_cd: float = 0.58,
        t_zero: float = 0.76,
        fixed_p_extra: float = -1.0,
        gate_lo: float = 0.85,
        gate_hi: float = 1.00,
    ):
        self.enabled = bool(enabled)
        self.n_prim_eff = max(1.0, float(n_prim_eff_toks))
        self.kappa_target = max(0.1, float(kappa_target))
        self.p_max = max(0.0, min(0.95, float(p_max)))
        self.t_cd = max(0.15, min(0.95, float(t_cd)))
        self.t_zero = max(self.t_cd + 0.02, min(1.0, float(t_zero)))
        self.fixed_p_extra = float(fixed_p_extra)
        self.gate_lo = max(0.0, float(gate_lo))
        self.gate_hi = max(self.gate_lo + 1e-4, float(gate_hi))
        self.cur_p_extra = 0.0
        self.last_b_tot_est = self.n_prim_eff
        self.last_p_bar = 0.0
        self.last_prim_pass = 0.0
        self._prev_tokens = 0.0
        self.prim_tokens_est = 0.0

    def update(self, t_frac: float, tokens_so_far: float, rem_s: float, tok_per_s: float) -> float:
        if not self.enabled:
            self.cur_p_extra = 0.0
            return 0.0
        tf = max(0.0, min(1.0, float(t_frac)))
        toks_f = max(0.0, float(tokens_so_far))
        if toks_f <= 0.0:
            self._prev_tokens = 0.0
            self.prim_tokens_est = 0.0
        else:
            dtok = max(0.0, toks_f - self._prev_tokens)
            self.prim_tokens_est += dtok * (1.0 - self.cur_p_extra)
            self._prev_tokens = toks_f

        min_tps = 1e4 if self.fixed_p_extra >= 0.0 else 1e5
        rem_toks = max(0.0, float(rem_s)) * max(min_tps, float(tok_per_s))
        b_tot = max(toks_f + 1.0, toks_f + rem_toks)
        if self.fixed_p_extra >= 0.0:
            p_bar = min(self.p_max, self.fixed_p_extra)
        else:
            b_prim_star = min(b_tot, self.kappa_target * self.n_prim_eff)
            p_bar = max(0.0, min(self.p_max, 1.0 - (b_prim_star / b_tot)))
        self.last_b_tot_est = b_tot
        self.last_p_bar = p_bar

        e_prim = self.prim_tokens_est / max(1.0, self.n_prim_eff)
        self.last_prim_pass = e_prim
        if self.gate_lo <= 0.0 or e_prim >= self.gate_hi:
            gate_mult = 1.0
        elif e_prim <= self.gate_lo:
            gate_mult = 0.0
        else:
            g_u = (e_prim - self.gate_lo) / max(1e-6, self.gate_hi - self.gate_lo)
            gate_mult = 0.5 * (1.0 - math.cos(math.pi * g_u))

        if gate_mult <= 1e-6 or tf >= self.t_zero:
            self.cur_p_extra = 0.0
            return 0.0

        if self.fixed_p_extra >= 0.0:
            p_plat = min(self.p_max, self.fixed_p_extra)
        else:
            if b_tot <= 1.05 * self.n_prim_eff or rem_toks <= 0.0:
                self.cur_p_extra = 0.0
                return 0.0
            prim_need = max(0.0, self.kappa_target * self.n_prim_eff - self.prim_tokens_est)
            extra_surplus = max(0.0, rem_toks - prim_need)
            if extra_surplus <= 0.0:
                self.cur_p_extra = 0.0
                return 0.0
            pre_cd = max(0.0, self.t_cd - tf)
            u0 = max(tf, self.t_cd)
            w_cd = max(1e-6, self.t_zero - self.t_cd)
            if u0 < self.t_zero:
                x0 = (u0 - self.t_cd) / w_cd
                cd_int = 0.5 * (self.t_zero - u0) - (w_cd / (2.0 * math.pi)) * math.sin(math.pi * x0)
            else:
                cd_int = 0.0
            i_rem = max(1e-5, pre_cd + cd_int)
            active_rem_toks = rem_toks * (i_rem / max(1e-4, 1.0 - tf))
            p_plat = min(self.p_max, extra_surplus / max(1.0, active_rem_toks))

        if tf <= self.t_cd:
            c_tf = 1.0
        else:
            u = (tf - self.t_cd) / max(1e-6, self.t_zero - self.t_cd)
            c_tf = 0.5 * (1.0 + math.cos(math.pi * u))
        p_cur = gate_mult * p_plat * c_tf
        self.cur_p_extra = float(max(0.0, min(self.p_max, p_cur)))
        return self.cur_p_extra


_WS_REGEX_CACHE = {}


def _get_ws_boundary_re(src_ws: str):
    pat = _WS_REGEX_CACHE.get(src_ws)
    if pat is None:
        if len(_WS_REGEX_CACHE) >= 512:
            _WS_REGEX_CACHE.clear()
        pat = re.compile(re.escape(src_ws) + r"(?=/|[\s`'\".,:;)\]}]|$)")
        _WS_REGEX_CACHE[src_ws] = pat
    return pat


def _align_workspace_paths(
    tx: str,
    user_pos: int,
    prim_ws_root: str,
    prim_ws_suf: str,
    sub_ws_mount: str,
    repo_raw: str,
    repo_key: str,
) -> str:
    """Dynamically rewrites non-matching harness workspace roots across `<user>`/`<assistant>`/`<tool_response>`."""
    if not prim_ws_root or user_pos < 0:
        return tx
    org, rname = split_org_repo(repo_raw, repo_key)
    if not org or not rname:
        return tx
    target_ws = f"{prim_ws_root}/{org}__{rname}{prim_ws_suf}"
    probe_slice = tx[user_pos : user_pos + 65536]
    if target_ws in probe_slice:
        return tx
    # Also avoid rewriting if `<prim_ws_root>/<org>__<rname>__<any_ver>` is already present!
    dunder_prefix = f"{prim_ws_root}/{org}__{rname}__"
    if dunder_prefix in probe_slice:
        return tx

    cands = []
    if sub_ws_mount and sub_ws_mount != prim_ws_root and sub_ws_mount != target_ws:
        cands.append(sub_ws_mount)
    cand_dunder = f"{prim_ws_root}/{org}__{rname}"
    if cand_dunder != target_ws:
        cands.append(cand_dunder)
    cand_short = f"{prim_ws_root}/{rname}"
    if cand_short != target_ws:
        cands.append(cand_short)

    tail = tx[user_pos:]
    changed = False
    for cand in cands:
        if cand in tail:
            pat = _get_ws_boundary_re(cand)
            new_tail = pat.sub(target_ws, tail)
            if new_tail != tail:
                tail = new_tail
                changed = True
    return (tx[:user_pos] + tail) if changed else tx


def _truncate_empty_terminal_turn(tx: str, user_pos: int, trunc_tools: list) -> str:
    """Truncates `>= 3` consecutive verbatim-identical `<tool_call>` retry loops AND trailing-only `{}` stubs.

    Preserves mid-trajectory `{}` sentinel calls that are followed by real non-`{}` verification `<tool_call>` turns
    (`_mask_empty_tool_args_in_cats` masks the mid-trajectory `{}` span itself to `cat=10` zero loss), while still
    dropping true trailing `{}` terminal stubs (when `>= 1` non-empty `<tool_call>` precedes them).
    """
    if user_pos < 0:
        return tx
    tset = set(trunc_tools) if trunc_tools else set()
    matches = list(TC_RE.finditer(tx, user_pos))
    if not matches:
        return tx

    # 1. Verbatim Anti-Loop: truncate before the 3rd consecutive identical normalized `<tool_call>`
    prev_norm = None
    run_len = 0
    cut_idx = len(matches)
    for idx_m, m in enumerate(matches):
        norm_tc = " ".join(m.group(1).split())
        if norm_tc == prev_norm:
            run_len += 1
            if run_len >= 3:
                turn_start = tx.rfind(ASST_HDR_LITERAL, user_pos, m.start())
                if turn_start > user_pos:
                    tx = tx[:turn_start]
                    cut_idx = idx_m
                break
        else:
            prev_norm = norm_tc
            run_len = 1
    matches = matches[:cut_idx]
    if not matches or not tset:
        return tx

    # 2. Trailing-only `{}` terminal stub truncation (keeps post-sentinel verification `<tool_call>` turns!)
    is_empty_term = []
    for m in matches:
        raw_tc = m.group(1)
        emp = False
        if "{}" in raw_tc:
            try:
                obj = json.loads(raw_tc)
            except Exception:
                obj = None
            if isinstance(obj, dict) and obj.get("name") in tset and obj.get("arguments") == {}:
                emp = True
        is_empty_term.append(emp)

    trail_start = len(matches)
    while trail_start > 0 and is_empty_term[trail_start - 1]:
        trail_start -= 1

    if trail_start < len(matches):
        prior_real = sum(1 for flag in is_empty_term[:trail_start] if not flag)
        if prior_real >= 1:
            turn_start = tx.rfind(ASST_HDR_LITERAL, user_pos, matches[trail_start].start())
            if turn_start > user_pos:
                return tx[:turn_start]
    return tx


def _canonicalize_extra_text(
    tx: str,
    expect_think: bool,
    modal_sys: str,
    swap_sys: bool,
    tool_map: dict,
    strip_tr: str,
    prim_ws_root: str = "",
    prim_ws_suf: str = "",
    sub_ws_mount: str = "",
    repo_raw: str = "",
    repo_key: str = "",
    trunc_empty_term_tools: list | None = None,
):
    if expect_think and "<think>" not in tx:
        return None
    if (not expect_think) and "<think>" in tx:
        return None
    if tx.startswith(BOS_LITERAL):
        tx = tx[len(BOS_LITERAL):]
    if tx.endswith(EOS_LITERAL):
        tx = tx[:-len(EOS_LITERAL)]
    if not tx:
        return None
    # Every standalone `/data/train/extra/` session is a complete document: strip any literal BOS/EOS above
    # and enforce `(hb=True, he=True)` so `arr[0]=bos_id` and `arr[-1]=eos_id` isolate packed bins in `doc_boundaries`!
    hb = True
    he = True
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

    user_pos = tx.find(USER_HDR_LITERAL)
    if prim_ws_root and user_pos >= 0:
        tx = _align_workspace_paths(
            tx, user_pos, prim_ws_root, prim_ws_suf, sub_ws_mount, repo_raw, repo_key
        )
    if trunc_empty_term_tools and user_pos >= 0:
        tx_tr = _truncate_empty_terminal_turn(tx, user_pos, trunc_empty_term_tools)
        if len(tx_tr) < len(tx):
            tx = tx_tr
            # Always preserve end-of-document `eos_id` boundary (`cat == 0`, zero loss weight) for packed bins
            he = True
    if not tx:
        return None
    return tx, hb, he


class ExtraSessionReservoir:
    """Rank-local pipe consumer holding 3 priority deques:
    `deficit_q` (`Tier-R0/R1`: unseen Deficit Repos) -> `novel_general_q` (novel `<user>` issues) -> `repeat_general_q` (`0.15` prob).

    Zero DDP collectives, zero CUDA context inheritance, automatic OS-pipe backpressure at `p_extra -> 0`.
    """

    MAX_DEFICIT_Q = 224
    MAX_NOVEL_Q = 192
    MAX_REPEAT_Q = 96

    def __init__(
        self,
        worker_cfg_path: str,
        seed: int = 0,
        use_deficit_priority: bool = True,
        argdense_k: int = 3,
        win_prop_alpha: float = 0.15,
    ):
        self.worker_cfg_path = worker_cfg_path
        self.err_log_path = (worker_cfg_path + ".err") if worker_cfg_path else ""
        self.use_deficit_priority = bool(use_deficit_priority)
        self.argdense_k = max(1, int(argdense_k))
        self.win_prop_alpha = float(win_prop_alpha)
        self._rng = np.random.default_rng((int(seed), 424242))
        self._cond = threading.Condition()
        self.deficit_q = collections.deque()
        self.novel_general_q = collections.deque()
        self.repeat_general_q = collections.deque()
        self._open_bins = []  # list of [cur_len, seg_list] where seg is (arr_u16, c_u8, sf, flags)
        self._stop = False
        self._eof = False
        self._proc = None
        self._err_fp = None
        self._thr = None
        self.bins_emitted = 0
        self.deficit_segs = 0
        self.novel_general_segs = 0
        self.repeat_general_segs = 0
        self.tokens_emitted = 0
        self._start()

    @property
    def general_q(self):
        return self.novel_general_q

    @property
    def general_segs(self) -> int:
        return int(self.novel_general_segs + self.repeat_general_segs)

    def _total_queued(self) -> int:
        return len(self.deficit_q) + len(self.novel_general_q) + len(self.repeat_general_q)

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
                cur = self._total_queued()
                if cur >= target:
                    return cur
                if self._proc is not None and self._proc.poll() is not None:
                    break
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=min(0.05, rem))
            return self._total_queued()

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
                n_toks, flags = struct.unpack("<IB", hdr)
                if n_toks <= 0 or n_toks > (4 << 20):
                    break
                raw_toks = self._read_exact(pipe, n_toks * 2)
                raw_cats = self._read_exact(pipe, n_toks)
                if len(raw_toks) != n_toks * 2 or len(raw_cats) != n_toks:
                    break
                arr = np.frombuffer(raw_toks, dtype=np.uint16).copy()
                cats = np.frombuffer(raw_cats, dtype=np.uint8).copy()
                is_def = int(flags & 1)
                is_novel = int((flags >> 1) & 1)
                with self._cond:
                    while (
                        not self._stop
                        and len(self.deficit_q) >= self.MAX_DEFICIT_Q
                        and len(self.novel_general_q) >= self.MAX_NOVEL_Q
                        and len(self.repeat_general_q) >= self.MAX_REPEAT_Q
                    ):
                        self._cond.wait(timeout=0.25)
                    if self._stop:
                        break
                    if is_def and self.use_deficit_priority:
                        if len(self.deficit_q) >= self.MAX_DEFICIT_Q:
                            self.deficit_q.popleft()
                        self.deficit_q.append((arr, cats, int(flags)))
                    elif is_novel:
                        if len(self.novel_general_q) >= self.MAX_NOVEL_Q:
                            self.novel_general_q.popleft()
                        self.novel_general_q.append((arr, cats, int(flags)))
                    else:
                        if len(self.repeat_general_q) >= self.MAX_REPEAT_Q:
                            self.repeat_general_q.popleft()
                        self.repeat_general_q.append((arr, cats, int(flags)))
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
            elif self.novel_general_q and self.repeat_general_q:
                if float(self._rng.random()) < 0.85:
                    item = self.novel_general_q.popleft()
                else:
                    item = self.repeat_general_q.popleft()
            elif self.novel_general_q:
                item = self.novel_general_q.popleft()
            elif self.repeat_general_q:
                item = self.repeat_general_q.popleft()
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
                best_i = -1
                best_l = 0
                for idx_b, (cl, sg) in enumerate(self._open_bins):
                    if cl <= T and cl > best_l:
                        best_l, best_i = cl, idx_b
                if best_i >= 0 and best_l >= int(0.60 * T):
                    _, segs_out = self._open_bins.pop(best_i)
                    break
                return None

            arr, cats, flags = item
            n = len(arr)
            if n < 8:
                continue
            sf = 0
            if n >= T:
                if n == T:
                    segs_out = [(arr, cats, 0, flags)]
                    break
                n_part = 1 + (n - T + stride - 1) // stride
                if self.win_prop_alpha >= 0.0 and n_part >= 2:
                    arg_mask = ((cats == 6) | (cats == 7)).astype(np.int32)
                    arg_ps = np.empty(n + 1, dtype=np.int32)
                    arg_ps[0] = 0
                    np.cumsum(arg_mask, out=arg_ps[1:])
                    cnts = [0] * n_part
                    tot_cnt = 0
                    for w_c in range(n_part):
                        if w_c == 0:
                            a_lo, a_hi = 0, T
                        else:
                            c_sup = T + (w_c - 1) * stride
                            c_lo = c_sup - cw
                            c_hi = min(n, c_lo + T)
                            c_sf = cw
                            if c_hi - c_lo >= int(0.75 * T) and c_hi - c_lo < T:
                                c_lo = n - T
                                c_hi = n
                                c_sf = c_sup - c_lo
                            a_lo, a_hi = c_lo + c_sf, c_hi
                        c_v = int(arg_ps[a_hi] - arg_ps[a_lo]) if a_hi > a_lo else 0
                        cnts[w_c] = c_v
                        tot_cnt += c_v
                    if tot_cnt > 0:
                        fl = max(1e-9, self.win_prop_alpha * (tot_cnt / float(n_part)))
                        tot_wt = tot_cnt + n_part * fl
                        tgt_u = float(self._rng.random()) * tot_wt
                        acc_w = 0.0
                        w_idx = n_part - 1
                        for w_c in range(n_part):
                            acc_w += cnts[w_c] + fl
                            if tgt_u < acc_w:
                                w_idx = w_c
                                break
                    else:
                        w_idx = int(self._rng.integers(0, n_part))
                elif self.argdense_k >= 2 and n_part >= 2:
                    cands = self._rng.integers(0, n_part, size=self.argdense_k)
                    best_w = int(cands[0])
                    best_cnt = -1
                    for w_c in cands:
                        w_c = int(w_c)
                        if w_c == 0:
                            c_lo, c_hi, c_sf = 0, T, 0
                        else:
                            c_sup = T + (w_c - 1) * stride
                            c_lo = c_sup - cw
                            c_hi = min(n, c_lo + T)
                            c_sf = cw
                            if c_hi - c_lo >= int(0.75 * T) and c_hi - c_lo < T:
                                c_lo = n - T
                                c_hi = n
                                c_sf = c_sup - c_lo
                        c_sl = cats[c_lo + c_sf : c_hi]
                        cnt = int(np.count_nonzero((c_sl == 6) | (c_sl == 7)))
                        if cnt > best_cnt:
                            best_cnt = cnt
                            best_w = w_c
                    w_idx = best_w
                else:
                    w_idx = int(self._rng.integers(0, n_part))
                if w_idx == 0:
                    segs_out = [(arr[:T], cats[:T], 0, flags)]
                    break
                sup_lo = T + (w_idx - 1) * stride
                lo = sup_lo - cw
                hi = min(n, lo + T)
                seg_len = hi - lo
                if seg_len == T:
                    segs_out = [(arr[lo:hi], cats[lo:hi], cw, flags)]
                    break
                if seg_len >= int(0.75 * T):
                    lo2 = n - T
                    sf2 = sup_lo - lo2
                    segs_out = [(arr[lo2:n], cats[lo2:n], sf2, flags)]
                    break
                arr = arr[lo:hi]
                cats = cats[lo:hi]
                n = seg_len
                sf = cw

            placed = False
            for idx_b, (cl, sg) in enumerate(self._open_bins):
                if cl + n <= T:
                    sg.append((arr, cats, sf, flags))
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
                    best_i = max(range(len(self._open_bins)), key=lambda k: self._open_bins[k][0])
                    if self._open_bins[best_i][0] <= T:
                        _, segs_out = self._open_bins.pop(best_i)
                        self._open_bins.append([n, [(arr, cats, sf, flags)]])
                        break
                    self._open_bins.pop(best_i)
                self._open_bins.append([n, [(arr, cats, sf, flags)]])

        ids = np.full(T, int(bos_id), dtype=np.int64)
        cats_1d = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        for s_arr, s_cat, sf, flags in segs_out:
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
            if flags & 1:
                self.deficit_segs += 1
            elif flags & 2:
                self.novel_general_segs += 1
            else:
                self.repeat_general_segs += 1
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

    def update_repo_sets(self, holdout_repos: list, prim_res1_repos: list, user_crcs_npz: str = ""):
        """Atomically updates worker config JSON so `_producer_cli_main` hot-reloads repo & `<user>` CRC sets."""
        try:
            with open(self.worker_cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            cfg["holdout_repos"] = list(holdout_repos)
            cfg["prim_res1_repos"] = list(prim_res1_repos)
            if user_crcs_npz:
                cfg["user_crcs_npz"] = str(user_crcs_npz)
            tmp = self.worker_cfg_path + f".upd.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            os.replace(tmp, self.worker_cfg_path)
        except Exception:
            pass

    def stats_dict(self) -> dict:
        with self._cond:
            dq = len(self.deficit_q)
            nq = len(self.novel_general_q)
            rq = len(self.repeat_general_q)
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
            "novel_general_segs": int(self.novel_general_segs),
            "repeat_general_segs": int(self.repeat_general_segs),
            "general_segs": int(self.general_segs),
            "deficit_q_len": int(dq),
            "novel_q_len": int(nq),
            "repeat_q_len": int(rq),
            "general_q_len": int(nq + rq),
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
    """Yields `(text, rk, rp, is_deficit, sub_cfg)` or `None` (pacing tick) with ~0.5us header pre-filtering."""
    gz_path = sub_cfg["gz_path"]
    req_res1 = bool(sub_cfg.get("require_res1", True))
    tier = int(sub_cfg.get("tier", 0))
    n_est = int(sub_cfg.get("sessions_est", 0) or 0)

    # Disperse all DDP ranks across `[0/W, 1/W, ..., (W-1)/W]` on large subsets while ALWAYS rescuing `is_def == 1`
    skip_lines = 0
    if world >= 2 and rank > 0 and n_est >= 12000:
        skip_lines = int(n_est * min(0.88, rank / float(world)))

    for pass_i in range(4):
        start_skip = skip_lines if pass_i == 0 else 0
        line_idx = 0
        skipped_since_yield = 0
        for ln in _iter_gzip_lines(gz_path, buf_bytes=4194304):
            cur = line_idx
            line_idx += 1
            ti = ln.find(b'"text":', 0, 512)
            if ti >= 16:
                hdr = ln[:ti]
                if req_res1:
                    mr = HDR_RES_RE.search(hdr)
                    if mr is None or mr.group(1) not in (b"1", b"true"):
                        skipped_since_yield += 1
                        if skipped_since_yield >= 512:
                            skipped_since_yield = 0
                            yield None
                        continue
                mk_rk = HDR_RK_RE.search(hdr)
                mk_rp = HDR_RP_RE.search(hdr)
                rp_raw = mk_rp.group(1).decode("utf-8", "ignore") if mk_rp else ""
                rk_raw = mk_rk.group(1).decode("utf-8", "ignore") if mk_rk else rp_raw
                rk = canon_repo_key(rk_raw)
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
                rp_raw = ""
                is_def = None

            try:
                d = json.loads(ln)
            except Exception:
                continue
            if not rp_raw:
                rp_raw = str(d.get("repo") or "")
            if is_def is None:
                if req_res1 and d.get("resolved") not in (1, True):
                    continue
                rk = canon_repo_key(str(d.get("repo_key") or rp_raw or ""))
                if rk and rk in holdout_repos:
                    continue
                is_def = 1 if (not rk or rk not in prim_res1_repos) else 0
                if tier >= 1 and (not is_def) and has_tier0:
                    continue
            tx = d.get("text")
            if isinstance(tx, str) and len(tx) >= 64:
                skipped_since_yield = 0
                yield tx, rk, rp_raw, is_def, sub_cfg


def _mask_empty_tool_args_in_cats(body_tx: str, hb: bool, enc, c_arr: np.ndarray, mask_tools: list):
    """Marks any remaining stubbed empty `\"arguments\": {}` on flagged tools as `cat=10` (`elig = False`)."""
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


def _load_user_crc_sets(npz_path: str) -> tuple[set, set]:
    if not npz_path or not os.path.isfile(npz_path):
        return set(), set()
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            excl = set(int(x) for x in z["excl_crcs"].tolist()) if "excl_crcs" in z else set()
            trn = set(int(x) for x in z["train_crcs"].tolist()) if "train_crcs" in z else set()
        excl.discard(0)
        trn.discard(0)
        return excl, trn
    except Exception:
        return set(), set()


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
    excl_crcs, train_crcs = _load_user_crc_sets(str(cfg.get("user_crcs_npz", "")))

    expect_think = float(probe.get("prim_think_rate", 1.0)) >= 0.50
    modal_sys = str(probe.get("prim_modal_sys", ""))
    prim_ws_root = str(probe.get("prim_ws_root", ""))
    prim_ws_suf = str(probe.get("prim_ws_suf", ""))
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
                new_excl, new_trn = _load_user_crc_sets(str(cfg_rl.get("user_crcs_npz", "")))
                if new_excl or new_trn:
                    excl_crcs = new_excl
                    train_crcs = new_trn
        except Exception:
            pass
        next_streams = []
        for st in streams:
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
                tx, rk, rp_raw, is_def, scfg = nxt
                canon = _canonicalize_extra_text(
                    tx,
                    expect_think=expect_think,
                    modal_sys=modal_sys,
                    swap_sys=bool(scfg.get("swap_sys", False)),
                    tool_map=scfg.get("tool_map") or {},
                    strip_tr=str(scfg.get("strip_tr", "")),
                    prim_ws_root=prim_ws_root,
                    prim_ws_suf=prim_ws_suf,
                    sub_ws_mount=str(scfg.get("ws_mount", "")),
                    repo_raw=rp_raw,
                    repo_key=rk,
                    trunc_empty_term_tools=scfg.get("trunc_empty_term_tools") or [],
                )
                if canon is None:
                    continue
                body_tx, hb, he = canon
                u_crc = compute_user_crc(body_tx)
                if u_crc != 0 and u_crc in excl_crcs:
                    continue
                is_novel = 1 if (u_crc == 0 or u_crc not in train_crcs) else 0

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
                flags = (1 if is_def else 0) | ((1 if is_novel else 0) << 1)
                pkt = struct.pack("<IB", int(n_i), int(flags)) + arr.tobytes() + c_arr.tobytes()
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
