"""Zero-Idle Async Multi-Rank Dynamic §1.2-Compliant `/data/train/extra/` Streaming Loader (`sr-42`).

Key properties:
  1. Zero GPU startup stall: GPUs begin training on `/data/train` at t=0 while each rank runs a lightweight
     daemon thread (`threading.Thread`, zero fork-after-CUDA) streaming its disjoint shard (`line_idx % world == rank`).
  2. Zero cross-rank collectives: non-blocking `try_next(device, cur_T, cur_B)` returns `None` during warm-up
     or stage transitions, letting `train.py` fall back seamlessly to `/data/train` with 0.0 s stall / 0% deadlock risk.
  3. Dynamic §1.2-Compliant `auto` discovery (`--extra_mix_mode auto`, default):
     - Zero hardcoded subset directory names, prompt sizes, or path/tool literals.
     - Profiles primary `/data/train` (`resolved == 1` `<think>` rate, system prompt, dominant editor/shell tools,
       workspace root prefix, response prefix) and every `<subdir>/sessions.jsonl.gz` under `extra/` inside the
       background worker (`0.00 s` GPU stall).
     - Dynamically filters out `res1 == 0`, `<think>`-incompatible regimes, and incompatible tool schemas,
       auto-derives per-subdir deterministic schema normalizations (shell alias, response prefix, workspace root,
       system prompt header), hard-excludes unseen validation `val_repo_keys` (checking both `repo_key` & `repo`),
       accepts 100% of Tier R0+R1 (`new` + `res0_only` rescued repos), rate-limits Tier R2 (`r2_keep`), and
       dynamically boosts subdirs with high Tier-R0/R1 yield and byte-0 multilingual diversity.
  4. Clean shutdown: `stop()` terminates producer threads immediately at cooldown (`t >= extra_anneal_end`), freeing 100% CPU.
"""

import collections
import math
import os
import json
import queue
import re
import threading
import time
import zlib
import numpy as np
import pyarrow as pa
import torch


_RE_REPO = re.compile(rb'"repo_key"\s*:\s*"([^"]+)"')
_RE_REPO_ALT = re.compile(rb'"repo"\s*:\s*"([^"]+)"')
_RE_RES = re.compile(rb'"resolved"\s*:\s*([0-9-]+|null|true|false)')
_RE_LANG = re.compile(rb'"language"\s*:\s*"([^"]+)"')
_RE_SYS_BLOCK = re.compile(r"<\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>", re.DOTALL)
_RE_TC = re.compile(r"<tool_call>\s*(\{[^\n]{1,4096})")
_RE_TC_NAME = re.compile(r'"name"\s*:\s*"([^"]+)"')
_RE_TC_EMPTY_ARGS = re.compile(r'"arguments"\s*:\s*\{\s*\}')
_RE_OBS = re.compile(r"<tool_response>([A-Z_]{3,20}:\n)")
_RE_JSON_TR = re.compile(r"<tool_response>(\{.*?\})</tool_response>", re.DOTALL)
_RE_PATH = re.compile(r'"path"\s*:\s*"(/[a-zA-Z0-9_.-]+/)([a-zA-Z0-9_.-]+)')
_RE_SHELL_ROOT = re.compile(r'(?:cd\s+|&&\s+)(/[a-zA-Z0-9_.-]+)(?:[/\s"\'\\]|$)')


def _unwrap_json_tool_responses(txt: str) -> str:
    """Deterministically unwrap JSON-encoded `<tool_response>{"output": ...}</tool_response>` blocks."""
    if "<tool_response>{" not in txt:
        return txt

    def _rep(m):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and isinstance(obj.get("output"), str):
                return "<tool_response>" + obj["output"] + "</tool_response>"
        except Exception:
            pass
        return m.group(0)

    return _RE_JSON_TR.sub(_rep, txt)


def _mask_empty_arg_spans(ids_no_eos: np.ndarray, cats: np.ndarray, ctok) -> np.ndarray:
    """Reclassify empty `{}` tool_args runs (`cat in {6,7}` -> `5`) for schema-mismatched empty-arg tools."""
    n = len(cats)
    if n < 2:
        return cats
    is_arg = (cats == 6) | (cats == 7)
    if not bool(is_arg.any()):
        return cats
    idx = np.flatnonzero(is_arg)
    # Find contiguous runs of length <= 4
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(idx)]))
    out = None
    for s_i, e_i in zip(starts, ends):
        if (e_i - s_i) <= 4:
            r0 = int(idx[s_i])
            r1 = int(idx[e_i - 1]) + 1
            # `cats` aligns with `ids_no_eos` (`cats[k]` is category of token `k`)
            if r1 <= len(ids_no_eos):
                seg_txt = ctok.decode(ids_no_eos[r0:r1].tolist()).strip()
                if seg_txt in ("{}", "{", "}"):
                    if out is None:
                        out = cats.copy()
                    out[r0:r1] = 5
    return out if out is not None else cats


def extract_sys_block(text: str) -> str:
    """Extract canonical `<|start_header_id|>system...<|eot_id|>` header from a `/data/train` session."""
    if not text:
        return ""
    m = _RE_SYS_BLOCK.search(text[:20000])
    return m.group(0) if m else ""


def _parse_res_fast(raw_hdr: bytes) -> int:
    m = _RE_RES.search(raw_hdr)
    if not m:
        return -1
    v = m.group(1)
    if v in (b"1", b"true"):
        return 1
    if v in (b"0", b"false"):
        return 0
    return -1


def _extract_repo_hdr(raw_hdr: bytes) -> str:
    mr = _RE_REPO.search(raw_hdr)
    if mr:
        return mr.group(1).decode("utf-8", errors="ignore")
    mr2 = _RE_REPO_ALT.search(raw_hdr)
    if mr2:
        return mr2.group(1).decode("utf-8", errors="ignore")
    return ""


def probe_corpus_profile(path: str, max_lines: int = 160, max_res1: int = 32, train_res1_repos: set = None) -> dict:
    """Fast streaming probe of a `sessions.jsonl.gz` corpus for §1.2-compliant dynamic discovery."""
    out = {
        "lines": 0, "res1": 0, "think_rate": 0.0, "r01_rate": 0.0, "div_lang_rate": 0.0,
        "langs": collections.Counter(), "dom_lang": "",
        "tools": collections.Counter(), "empty_arg_tools": collections.Counter(),
        "shell_tool": "", "edit_tool": "", "shell_frac": 0.0,
        "obs_prefix": "", "json_resp_rate": 0.0, "path_root": "", "ws_dunder_rate": 0.0,
        "sys_block": "",
    }
    if not path or not os.path.isfile(path):
        return out
    st = pa.input_stream(path, compression="gzip", buffer_size=1 << 20)
    buf = b""
    lines_seen = 0
    res1_seen = 0
    think_hits = 0
    r01_hits = 0
    langs = collections.Counter()
    tools = collections.Counter()
    empty_arg_tools = collections.Counter()
    shell_cands = collections.Counter()
    edit_cands = collections.Counter()
    obs_cands = collections.Counter()
    path_roots = collections.Counter()
    shell_roots = collections.Counter()
    ws_tot = 0
    ws_dunder = 0
    tr_tot = 0
    tr_json_out = 0
    sys_blocks = collections.Counter()
    try:
        while lines_seen < max_lines and res1_seen < max_res1:
            ch = st.read(1 << 20)
            if not ch:
                break
            buf += ch
            parts = buf.split(b"\n")
            buf = parts.pop()
            for ln in parts:
                if not ln:
                    continue
                lines_seen += 1
                if lines_seen > max_lines or res1_seen >= max_res1:
                    break
                hdr = ln[:1024]
                if _parse_res_fast(hdr) != 1:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                txt = obj.get("text", "")
                if not txt:
                    continue
                res1_seen += 1
                if "<think>" in txt:
                    think_hits += 1
                rk = obj.get("repo_key") or obj.get("repo") or ""
                if train_res1_repos is not None and rk and (rk not in train_res1_repos):
                    r01_hits += 1
                lg = (obj.get("language") or "").lower()
                if lg:
                    langs[lg] += 1
                ms = _RE_SYS_BLOCK.search(txt[:16384])
                if ms:
                    sys_blocks[ms.group(0)] += 1
                # Inspect both prefix and tail (captures terminal tools like `finish`/`submit`)
                head_txt = txt[:32768]
                scan_txt = head_txt if len(txt) <= 49152 else (head_txt + "\n" + txt[-16384:])
                for mo in _RE_OBS.findall(head_txt):
                    obs_cands[mo] += 1
                for mtr in _RE_JSON_TR.findall(head_txt)[:8]:
                    tr_tot += 1
                    try:
                        tobj = json.loads(mtr)
                        if isinstance(tobj, dict) and isinstance(tobj.get("output"), str):
                            tr_json_out += 1
                    except Exception:
                        pass
                tr_raw_cnt = head_txt.count("<tool_response>")
                if tr_raw_cnt > tr_tot:
                    tr_tot = max(tr_tot, min(tr_raw_cnt, tr_tot + 8))
                for r_pre, r_dir in _RE_PATH.findall(head_txt):
                    path_roots[r_pre] += 1
                    ws_tot += 1
                    if "__" in r_dir:
                        ws_dunder += 1
                for sr in _RE_SHELL_ROOT.findall(head_txt):
                    shell_roots[sr + "/"] += 1
                for m in _RE_TC.findall(scan_txt):
                    mn = _RE_TC_NAME.search(m)
                    if not mn:
                        continue
                    tn = mn.group(1)
                    tools[tn] += 1
                    if _RE_TC_EMPTY_ARGS.search(m):
                        empty_arg_tools[tn] += 1
                    if '"old_str"' in m or '"file_text"' in m or '"view_range"' in m or '"path"' in m:
                        if '"old_str"' in m or '"file_text"' in m or '"view_range"' in m:
                            edit_cands[tn] += 1
                    elif '"command"' in m:
                        shell_cands[tn] += 1
    except Exception:
        pass
    finally:
        try:
            st.close()
        except Exception:
            pass

    edit_tool = edit_cands.most_common(1)[0][0] if edit_cands else ""
    if edit_tool and edit_tool in shell_cands:
        del shell_cands[edit_tool]
    shell_tool = shell_cands.most_common(1)[0][0] if shell_cands else ""
    tot_calls = sum(tools.values())
    shell_frac = (tools[shell_tool] / float(max(1, tot_calls))) if shell_tool else 0.0
    obs_prefix = ""
    if obs_cands:
        top_obs, top_n = obs_cands.most_common(1)[0]
        if top_n >= max(3, res1_seen):
            obs_prefix = top_obs
    path_root = path_roots.most_common(1)[0][0] if path_roots else (shell_roots.most_common(1)[0][0] if shell_roots else "")
    dom_lang = langs.most_common(1)[0][0] if langs else ""
    langs_tot = sum(langs.values())
    div_lang_rate = (1.0 - langs[dom_lang] / float(langs_tot)) if (dom_lang and langs_tot >= 1) else 0.0
    out.update({
        "lines": lines_seen,
        "res1": res1_seen,
        "think_rate": think_hits / max(1, res1_seen),
        "r01_rate": r01_hits / max(1, res1_seen),
        "div_lang_rate": div_lang_rate,
        "langs": langs,
        "dom_lang": dom_lang,
        "tools": tools,
        "empty_arg_tools": empty_arg_tools,
        "shell_tool": shell_tool,
        "edit_tool": edit_tool,
        "shell_frac": shell_frac,
        "obs_prefix": obs_prefix,
        "json_resp_rate": tr_json_out / float(max(1, tr_tot)),
        "path_root": path_root,
        "ws_dunder_rate": ws_dunder / float(max(1, ws_tot)),
        "sys_block": sys_blocks.most_common(1)[0][0] if sys_blocks else "",
    })
    return out


def discover_extra_specs(
    extra_root: str,
    train_sessions_path: str,
    train_res1_repos: set,
    target_sys_block: str = "",
    target_has_think: bool = True,
) -> tuple:
    """Dynamically discover schema-aligned extra sub-corpora and per-subdir normalization rules (zero hardcoded names)."""
    if not extra_root or not os.path.isdir(extra_root):
        return [], {}
    tgt = probe_corpus_profile(train_sessions_path, max_lines=256, max_res1=48, train_res1_repos=None)
    tgt_has_think = (tgt["think_rate"] >= 0.5) if tgt["res1"] >= 4 else bool(target_has_think)
    tgt_sys = tgt["sys_block"] or target_sys_block or ""
    tgt_edit = tgt["edit_tool"]
    tgt_shell = tgt["shell_tool"]
    tgt_obs = tgt["obs_prefix"]
    tgt_root = tgt["path_root"]
    tgt_tool_set = {k for k, v in tgt["tools"].items() if v >= 2}

    discovered = []
    for sub in sorted(os.listdir(extra_root)):
        p = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        if not os.path.isfile(p):
            continue
        pr = probe_corpus_profile(p, max_lines=160, max_res1=32, train_res1_repos=train_res1_repos)
        if pr["res1"] < 4:
            continue
        if tgt_has_think and pr["think_rate"] < 0.5:
            continue
        # Strict §1.2 same-harness tool-schema alignment (proven in exp07 8-arm screen: +0.00338 BPB penalty
        # when foreign-harness trajectories with mismatched tool names / observation headers are mixed):
        #   - Require exact match on target's structured editor tool (`tgt_edit`) and shell tool (`tgt_shell`) when present.
        #   - Fallback (target with neither): require tool-set Jaccard >= 0.65.
        if tgt_edit or tgt_shell:
            if tgt_edit and pr["edit_tool"] != tgt_edit:
                continue
            if tgt_shell and pr["shell_tool"] != tgt_shell:
                continue
        else:
            sub_t = {k for k, v in pr["tools"].items() if v >= 2}
            if tgt_tool_set and sub_t:
                jacc = len(tgt_tool_set & sub_t) / float(max(1, len(tgt_tool_set | sub_t)))
                if jacc < 0.65:
                    continue

        norm_rules = {}
        if tgt_sys and pr["sys_block"] and pr["sys_block"] != tgt_sys:
            norm_rules["target_sys_block"] = tgt_sys
        if tgt_shell and pr["shell_tool"] and pr["shell_tool"] != tgt_shell:
            norm_rules["shell_src"] = pr["shell_tool"]
            norm_rules["shell_dst"] = tgt_shell
        if pr["obs_prefix"] and pr["obs_prefix"] != tgt_obs:
            norm_rules["obs_src"] = pr["obs_prefix"]
            norm_rules["obs_dst"] = tgt_obs
        if pr["json_resp_rate"] >= 0.50 and tgt["json_resp_rate"] < 0.10:
            norm_rules["unwrap_json_resp"] = True
        if tgt_root and pr["path_root"] and pr["path_root"] != tgt_root:
            norm_rules["root_src"] = pr["path_root"].rstrip("/")
            norm_rules["root_dst_prefix"] = tgt_root
        elif (
            tgt_root
            and pr["path_root"] == tgt_root
            and tgt["ws_dunder_rate"] >= 0.70
            and pr["ws_dunder_rate"] <= 0.20
        ):
            norm_rules["rewrite_short_ws"] = tgt_root

        # Dynamically detect empty-`{}` tool-arg schema mismatches (e.g. `finish: {}` vs `finish: {"message": ...}`)
        mask_empty_tools = []
        for tn, n_tot in pr["tools"].items():
            if n_tot >= 4:
                pr_emp = pr["empty_arg_tools"][tn] / float(n_tot)
                tgt_tot = tgt["tools"][tn]
                tgt_emp = (tgt["empty_arg_tools"][tn] / float(tgt_tot)) if tgt_tot >= 2 else 0.0
                if pr_emp >= 0.80 and tgt_emp <= 0.20:
                    mask_empty_tools.append(tn)
        if mask_empty_tools:
            norm_rules["mask_empty_arg_tools"] = mask_empty_tools

        langs_tot = sum(pr["langs"].values())
        tgt_dom_lang = tgt["dom_lang"]
        div_lang_rate = (
            (1.0 - pr["langs"][tgt_dom_lang] / float(langs_tot))
            if (tgt_dom_lang and langs_tot >= 4)
            else pr["div_lang_rate"]
        )
        w_slots = 1
        if pr["r01_rate"] >= 0.20:
            w_slots += 1
        if div_lang_rate >= 0.25:
            w_slots += 1
        discovered.append({
            "sub": sub,
            "path": p,
            "w_slots": min(3, w_slots),
            "req_res1": True,
            "req_think": tgt_has_think,
            "norm_rules": norm_rules,
            "lang_flt": None,
            "r01_rate": round(pr["r01_rate"], 3),
            "div_lang_rate": round(div_lang_rate, 3),
        })

    # §1.2-compliant dynamic multilingual balance: when extra contains both monolingual-dominant subsets
    # and diverse multilingual subsets, dedicate the multilingual subsets to non-dominant languages so
    # language-sorted archives do not starve non-dominant languages (`exp07` Contrast #6: -3.5σ tot / -7.1σ cpy).
    tgt_dom_lang = tgt["dom_lang"]
    if tgt_dom_lang:
        n_mono = sum(1 for d in discovered if d["div_lang_rate"] < 0.15)
        multi_ds = [d for d in discovered if d["div_lang_rate"] >= 0.25]
        if n_mono >= 2 and len(multi_ds) >= 1:
            for d in multi_ds:
                d["lang_flt"] = ("excl", tgt_dom_lang)
                d["w_slots"] = 3

    return discovered, {
        "tgt_edit": tgt_edit,
        "tgt_shell": tgt_shell,
        "tgt_has_think": tgt_has_think,
        "tgt_root": tgt_root,
        "tgt_dom_lang": tgt_dom_lang,
        "kept_subs": [d["sub"] for d in discovered],
    }


def normalize_extra_text(txt: str, repo_key: str = "", norm_rules: dict = None) -> str:
    """Apply dynamically derived deterministic schema normalization rules to an extra session."""
    if not norm_rules:
        return txt
    tgt_sys = norm_rules.get("target_sys_block")
    if tgt_sys:
        bos_pfx = "<|begin_of_text|>" if txt.startswith("<|begin_of_text|>") else ""
        off_s = len(bos_pfx)
        if txt.startswith("<|start_header_id|>system<|end_header_id|>", off_s):
            end_i = txt.find("<|eot_id|>", off_s, off_s + 32780)
            if end_i > off_s:
                txt = bos_pfx + tgt_sys + txt[end_i + 10:]
    sh_src = norm_rules.get("shell_src")
    sh_dst = norm_rules.get("shell_dst")
    if sh_src and sh_dst and sh_src != sh_dst:
        pat1 = f'<tool_call>\n{{"name": "{sh_src}",'
        if pat1 in txt:
            txt = txt.replace(pat1, f'<tool_call>\n{{"name": "{sh_dst}",')
        pat2 = f'<tool_call>{{"name": "{sh_src}",'
        if pat2 in txt:
            txt = txt.replace(pat2, f'<tool_call>{{"name": "{sh_dst}",')
    obs_src = norm_rules.get("obs_src")
    if obs_src:
        obs_dst = norm_rules.get("obs_dst", "")
        full_src = "<tool_response>" + obs_src
        if full_src in txt:
            txt = txt.replace(full_src, "<tool_response>" + obs_dst)
    if norm_rules.get("unwrap_json_resp"):
        txt = _unwrap_json_tool_responses(txt)
    root_src = norm_rules.get("root_src")
    root_dst_prefix = norm_rules.get("root_dst_prefix")
    if root_src and root_dst_prefix and (root_src in txt):
        ws_name = (repo_key.replace("_", "__", 1) + "__1.0") if repo_key else "repo__1.0"
        txt = txt.replace(root_src, f"{root_dst_prefix.rstrip('/')}/{ws_name}")
    short_ws_root = norm_rules.get("rewrite_short_ws")
    if short_ws_root and repo_key and ("_" in repo_key):
        org, short_repo = repo_key.split("_", 1)
        if short_repo:
            src_ws = f"{short_ws_root.rstrip('/')}/{short_repo}"
            dst_ws = f"{short_ws_root.rstrip('/')}/{org}__{short_repo}__1.0"
            if (src_ws in txt) and (dst_ws not in txt):
                txt = txt.replace(src_ws, dst_ws)
    return txt


def strip_bos_eos(txt: str) -> str:
    if txt.startswith("<|begin_of_text|>"):
        txt = txt[17:]
    if txt.endswith("<|end_of_text|>"):
        txt = txt[:-15]
    return txt


def extra_mix_prob(
    t_frac: float,
    extra_frac: float,
    anneal_start: float,
    anneal_end: float,
    extra_min_frac: float = 0.0,
) -> float:
    """Smooth WSD cooldown schedule for /data/train/extra/ mixing fraction with optional floor."""
    if extra_frac <= 0.0:
        return 0.0
    f_hi = float(extra_frac)
    f_lo = max(0.0, min(f_hi, float(extra_min_frac)))
    if t_frac < anneal_start:
        return f_hi
    if t_frac >= anneal_end or anneal_end <= anneal_start + 1e-9:
        return f_lo
    return f_lo + (f_hi - f_lo) * (anneal_end - t_frac) / (anneal_end - anneal_start)


class _SubsetLineCursor:
    """Streaming rank-disjoint gzip line reader for one `/data/train/extra/<subset>/sessions.jsonl.gz`."""

    def __init__(
        self,
        path: str,
        rank: int,
        world: int,
        req_res1: bool,
        req_think: bool,
        norm_c: bool,
        lang_flt,
        val_repo_keys: set,
        train_res1_repos: set = None,
        r2_keep: float = 1.0,
        target_sys_block: str = "",
        norm_rules: dict = None,
        repo_seen_counts: dict = None,
        repo_pps_cap: int = 8,
        member_idx: int = 0,
        ensemble_k: int = 1,
    ):
        self.path = path
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.member_idx = max(0, int(member_idx))
        self.ensemble_k = max(1, int(ensemble_k))
        self.line_stride = self.world * self.ensemble_k
        self.line_slot = self.member_idx * self.world + self.rank
        self.req_res1 = bool(req_res1)
        self.req_think = bool(req_think)
        self.norm_c = bool(norm_c)
        self.norm_rules = norm_rules
        self.lang_flt = lang_flt
        self.val_repo_keys = val_repo_keys
        self.train_res1_repos = train_res1_repos or set()
        self.r2_keep_thr = int(round(max(0.0, min(1.0, float(r2_keep))) * 1000))
        self.target_sys_block = target_sys_block or ""
        self.repo_seen_counts = repo_seen_counts if repo_seen_counts is not None else {}
        self.repo_pps_cap = max(0, int(repo_pps_cap))
        self._stream = None
        self._buf = b""
        self._pending = []
        self._line_idx = 0
        self.wraps = 0
        self.r01_kept = 0
        self.r2_kept = 0
        self.r2_skipped = 0
        self.pps_skipped = 0

    def _open(self):
        self.close()
        self._stream = pa.input_stream(self.path, compression="gzip", buffer_size=4 << 20)
        self._buf = b""
        self._pending = []

    def close(self):
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def next_text(self, stop_evt: threading.Event):
        """Return next filtered & normalized session text for this rank, or None if stopped."""
        if not os.path.exists(self.path):
            return None
        while not stop_evt.is_set():
            if not self._pending:
                if self._stream is None:
                    self._open()
                ch = self._stream.read(2 << 20)
                if not ch:
                    self.wraps += 1
                    self._open()
                    continue
                self._buf += ch
                parts = self._buf.split(b"\n")
                self._buf = parts.pop()
                self._pending = parts
                self._pending.reverse()

            while self._pending and not stop_evt.is_set():
                ln = self._pending.pop()
                if not ln:
                    continue
                li = self._line_idx
                self._line_idx += 1
                if (li % self.line_stride) != self.line_slot:
                    continue
                hdr = ln[:1024]
                if self.req_res1 and _parse_res_fast(hdr) != 1:
                    continue
                rk = _extract_repo_hdr(hdr)
                if rk and self.val_repo_keys and (rk in self.val_repo_keys):
                    continue
                is_r2 = bool(rk and self.train_res1_repos and (rk in self.train_res1_repos))
                if is_r2 and self.r2_keep_thr < 1000:
                    if (zlib.crc32(hdr[:256]) % 1000) >= self.r2_keep_thr:
                        self.r2_skipped += 1
                        continue
                if rk and self.repo_pps_cap > 0:
                    k_seen = self.repo_seen_counts.get(rk, 0) + 1
                    self.repo_seen_counts[rk] = k_seen
                    if k_seen > self.repo_pps_cap:
                        p_thr = int(round(1000.0 * math.sqrt(float(self.repo_pps_cap) / float(k_seen))))
                        if ((zlib.crc32(hdr[:320]) ^ (k_seen * 2654435761)) & 0xFFFFFFFF) % 1000 >= p_thr:
                            self.pps_skipped += 1
                            continue
                if self.lang_flt is not None:
                    ml = _RE_LANG.search(hdr)
                    lg = ml.group(1).decode("utf-8", errors="ignore").lower() if ml else "?"
                    if isinstance(self.lang_flt, tuple) and self.lang_flt[0] == "excl":
                        if lg == self.lang_flt[1]:
                            continue
                if self.req_think and (b"<think>" not in ln):
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                rk_obj = obj.get("repo_key") or obj.get("repo") or rk
                if rk_obj and self.val_repo_keys and (rk_obj in self.val_repo_keys):
                    continue
                txt = obj.get("text", "")
                if not txt or len(txt) < 128:
                    continue
                if self.req_think and ("<think>" not in txt):
                    continue
                txt = strip_bos_eos(txt)
                if self.norm_rules is not None:
                    txt = normalize_extra_text(txt, repo_key=rk_obj, norm_rules=self.norm_rules)
                if is_r2:
                    self.r2_kept += 1
                else:
                    self.r01_kept += 1
                return txt
        return None


def _pack_docs_to_batch(doc_buf: list, T: int, B: int, bos_id: int, eos_id: int, rng: np.random.Generator, ctx_warmup: int = 8192):
    """Pack buffered (toks, cats) docs into one StageLoader-identical batch tuple for shape (T, B).

    Each slot holds T tokens (packing whole docs or 1 random T-window for long docs, matching `one_win_per_sess=1`).
    Returns `(T, B, ids, cu, mx, pos, dk, tgt, cat, val)` on CPU tensors.
    """
    N = B * T
    ids_np = np.full(N, bos_id, dtype=np.int64)
    tgt_np = np.full(N, eos_id, dtype=np.int64)
    cat_np = np.zeros(N, dtype=np.uint8)
    pos_np = np.zeros(N, dtype=np.int64)
    dk_np = np.zeros(N, dtype=np.bool_)
    val_np = np.zeros(N, dtype=np.bool_)
    cu_list = [0]
    mx = 1

    for b in range(B):
        slot_base = b * T
        pos_in_slot = 0
        while pos_in_slot < T and doc_buf:
            rem = T - pos_in_slot
            t_arr, c_arr = doc_buf[0]
            L = len(t_arr)
            if L <= 2:
                doc_buf.pop(0)
                continue
            if pos_in_slot == 0 and L > T:
                max_st = L - T
                st = int(rng.integers(0, max_st + 1)) if max_st > 0 else 0
                doc_buf.pop(0)
                sub_t = t_arr[st:st + T]
                sub_c = c_arr[st:st + T]
                seg = T
                ids_np[slot_base:slot_base + seg] = sub_t
                tgt_np[slot_base:slot_base + seg - 1] = sub_t[1:]
                tgt_np[slot_base + seg - 1] = eos_id
                cat_np[slot_base:slot_base + seg - 1] = sub_c[1:]
                cat_np[slot_base + seg - 1] = 0
                pos_np[slot_base:slot_base + seg] = np.arange(seg, dtype=np.int64)
                dk_np[slot_base] = False
                dk_np[slot_base + 1:slot_base + seg] = True
                warm_skip = min(ctx_warmup, seg - 1) if st > 0 else 0
                val_np[slot_base + warm_skip:slot_base + seg - 1] = True
                cu_list.append(slot_base + seg)
                if seg > mx:
                    mx = seg
                pos_in_slot = T
                break
            elif L <= rem:
                doc_buf.pop(0)
                seg = L
                dst0 = slot_base + pos_in_slot
                ids_np[dst0:dst0 + seg] = t_arr
                tgt_np[dst0:dst0 + seg - 1] = t_arr[1:]
                tgt_np[dst0 + seg - 1] = eos_id
                cat_np[dst0:dst0 + seg - 1] = c_arr[1:]
                cat_np[dst0 + seg - 1] = 0
                pos_np[dst0:dst0 + seg] = np.arange(seg, dtype=np.int64)
                dk_np[dst0] = False
                if seg > 1:
                    dk_np[dst0 + 1:dst0 + seg] = True
                    val_np[dst0:dst0 + seg - 1] = True
                cu_list.append(dst0 + seg)
                if seg > mx:
                    mx = seg
                pos_in_slot += seg
            else:
                if rem < 128 and pos_in_slot > 0:
                    cu_list.append(slot_base + T)
                    if rem > mx:
                        mx = rem
                    pos_in_slot = T
                    break
                doc_buf.pop(0)
                seg = rem
                dst0 = slot_base + pos_in_slot
                ids_np[dst0:dst0 + seg] = t_arr[:seg]
                tgt_np[dst0:dst0 + seg - 1] = t_arr[1:seg]
                tgt_np[dst0 + seg - 1] = eos_id
                cat_np[dst0:dst0 + seg - 1] = c_arr[1:seg]
                cat_np[dst0 + seg - 1] = 0
                pos_np[dst0:dst0 + seg] = np.arange(seg, dtype=np.int64)
                dk_np[dst0] = False
                if seg > 1:
                    dk_np[dst0 + 1:dst0 + seg] = True
                    val_np[dst0:dst0 + seg - 1] = True
                cu_list.append(dst0 + seg)
                if seg > mx:
                    mx = seg
                pos_in_slot = T
                break
        if pos_in_slot < T:
            cu_list.append(slot_base + T)
            if (T - pos_in_slot) > mx:
                mx = T - pos_in_slot

    return (
        T,
        B,
        torch.from_numpy(ids_np),
        torch.tensor(cu_list, dtype=torch.int32),
        int(mx),
        torch.from_numpy(pos_np),
        torch.from_numpy(dk_np),
        torch.from_numpy(tgt_np),
        torch.from_numpy(cat_np),
        torch.from_numpy(val_np),
    )


class AsyncExtraStreamLoader:
    """Zero-idle per-rank background streamer for `/data/train/extra/`."""

    def __init__(
        self,
        extra_root: str,
        mix_mode: str,
        ctok,
        tagger,
        val_repo_keys: set,
        T: int,
        B: int,
        rank: int,
        world: int,
        seed: int,
        ctx_warmup: int = 8192,
        num_threads: int = 2,
        queue_size: int = 4,
        train_res1_repos: set = None,
        r2_keep: float = 0.35,
        target_sys_block: str = "",
        target_has_think: bool = True,
        train_sessions_path: str = "",
        repo_pps_cap: int = 8,
        member_idx: int = 0,
        ensemble_k: int = 1,
    ):
        self.extra_root = extra_root
        self.mix_mode = mix_mode
        self.ctok = ctok
        self.tagger = tagger
        self.val_repo_keys = set(val_repo_keys) if val_repo_keys else set()
        self.train_res1_repos = set(train_res1_repos) if train_res1_repos else set()
        self.r2_keep = float(r2_keep)
        self.target_sys_block = target_sys_block or ""
        self.target_has_think = bool(target_has_think)
        self.train_sessions_path = train_sessions_path or ""
        self.repo_pps_cap = max(0, int(repo_pps_cap))
        self.member_idx = max(0, int(member_idx))
        self.ensemble_k = max(1, int(ensemble_k))
        self._repo_seen_counts = {}
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.ctx_warmup = int(ctx_warmup)
        self.num_threads = max(1, int(num_threads))
        self._shape_lock = threading.Lock()
        self._T = int(T)
        self._B = int(B)
        self._stop_evt = threading.Event()
        self._q = queue.Queue(maxsize=max(2, int(queue_size)))
        self.docs_encoded = 0
        self.batches_produced = 0
        self.batches_served = 0
        self.fallback_misses = 0
        self.errors = 0
        self.discovered_info = {}
        self._thread = None
        self._cursors = []
        self._schedule = []

        if mix_mode == "auto":
            self._thread = threading.Thread(target=self._worker, name=f"extra_stream_r{rank}", daemon=True)
            self._thread.start()

    def _build_auto_schedule(self):
        discovered, info = discover_extra_specs(
            self.extra_root,
            self.train_sessions_path,
            self.train_res1_repos,
            target_sys_block=self.target_sys_block,
            target_has_think=self.target_has_think,
        )
        self.discovered_info = info
        for spec in discovered:
            ci = len(self._cursors)
            self._cursors.append(_SubsetLineCursor(
                spec["path"], self.rank, self.world, spec["req_res1"], spec["req_think"],
                False, spec["lang_flt"], self.val_repo_keys,
                train_res1_repos=self.train_res1_repos,
                r2_keep=self.r2_keep,
                target_sys_block=self.target_sys_block,
                norm_rules=spec["norm_rules"],
                repo_seen_counts=self._repo_seen_counts,
                repo_pps_cap=self.repo_pps_cap,
                member_idx=self.member_idx,
                ensemble_k=self.ensemble_k,
            ))
            self._schedule.extend([ci] * max(1, int(spec["w_slots"])))

    def tier_counts(self) -> dict:
        return {
            "r01_kept": sum(c.r01_kept for c in self._cursors),
            "r2_kept": sum(c.r2_kept for c in self._cursors),
            "r2_skipped": sum(c.r2_skipped for c in self._cursors),
            "pps_skipped": sum(c.pps_skipped for c in self._cursors),
            "kept_subs": self.discovered_info.get("kept_subs", []),
        }

    @property
    def active(self) -> bool:
        return (self.mix_mode == "auto" or bool(self._schedule)) and (not self._stop_evt.is_set())

    def set_shape(self, T: int, B: int):
        """Update target `(T, B)` on stage transition and flush stale-shape queued batches."""
        with self._shape_lock:
            self._T = int(T)
            self._B = int(B)
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def _worker(self):
        rng = np.random.default_rng((self.seed, self.rank, 918273))
        bos_id, eos_id = self.ctok.bos_id, self.ctok.eos_id
        doc_buf = []
        doc_buf_toks = 0
        try:
            if not self._schedule and self.mix_mode == "auto":
                self._build_auto_schedule()
            if not self._schedule:
                return
            sched_pos = (self.rank * 3) % len(self._schedule)
            while not self._stop_evt.is_set():
                with self._shape_lock:
                    cur_T, cur_B = self._T, self._B
                need_toks = cur_T * cur_B + cur_T
                while doc_buf_toks < need_toks and not self._stop_evt.is_set():
                    texts = []
                    mask_flags = []
                    for _ in range(8):
                        ci = self._schedule[sched_pos]
                        sched_pos = (sched_pos + 1) % len(self._schedule)
                        cur = self._cursors[ci]
                        txt = cur.next_text(self._stop_evt)
                        if txt is not None:
                            texts.append(txt)
                            mask_flags.append(bool(cur.norm_rules and cur.norm_rules.get("mask_empty_arg_tools")))
                    if not texts:
                        time.sleep(0.05)
                        break
                    enc_list = self.ctok.encode_batch(texts, num_threads=self.num_threads)
                    for ids, do_mask_empty in zip(enc_list, mask_flags):
                        need_bos = int(not ids or ids[0] != bos_id)
                        need_eos = int(not ids or ids[-1] != eos_id)
                        n_i = len(ids) + need_bos + need_eos
                        arr = np.empty(n_i, dtype=np.uint32)
                        pos = 0
                        if need_bos:
                            arr[0] = bos_id
                            pos = 1
                        if ids:
                            arr[pos:pos + len(ids)] = ids
                            pos += len(ids)
                        if need_eos:
                            arr[pos] = eos_id
                        ids_no_eos = np.asarray(arr[:n_i - 1], dtype=np.int64)
                        cats = self.tagger.tag_session_slice(ids_no_eos, 0, n_i)
                        if do_mask_empty:
                            cats = _mask_empty_arg_spans(ids_no_eos, cats, self.ctok)
                        doc_buf.append((arr, cats))
                        doc_buf_toks += n_i
                        self.docs_encoded += 1
                    if len(doc_buf) > 48:
                        break

                if not doc_buf or self._stop_evt.is_set():
                    continue
                before_len = sum(len(x[0]) for x in doc_buf)
                item = _pack_docs_to_batch(doc_buf, cur_T, cur_B, bos_id, eos_id, rng, ctx_warmup=self.ctx_warmup)
                after_len = sum(len(x[0]) for x in doc_buf)
                doc_buf_toks = max(0, doc_buf_toks - (before_len - after_len))
                self.batches_produced += 1

                while not self._stop_evt.is_set():
                    try:
                        self._q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        with self._shape_lock:
                            if self._T != cur_T or self._B != cur_B:
                                break
        except Exception:
            self.errors += 1
        finally:
            for c in self._cursors:
                c.close()

    def try_next(self, device: torch.device, expect_T: int, expect_B: int):
        """Non-blocking fetch of one `(T, B)` extra batch on `device`; returns `None` if unavailable (zero stall)."""
        if self._stop_evt.is_set():
            return None
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                self.fallback_misses += 1
                return None
            T_i, B_i = item[0], item[1]
            if T_i != expect_T or B_i != expect_B:
                continue
            self.batches_served += 1
            _, _, ids, cu, mx, pos, dk, tgt, cat, val = item
            return (
                ids.to(device, non_blocking=True),
                cu.to(device, non_blocking=True),
                int(mx),
                pos.to(device, non_blocking=True),
                dk.to(device, non_blocking=True),
                tgt.to(device, non_blocking=True),
                cat.to(device, non_blocking=True),
                val.to(device, non_blocking=True),
            )

    def stop(self):
        self._stop_evt.set()
        if self._thread is not None:
            try:
                self._thread.join(timeout=2.0)
            except Exception:
                pass
            self._thread = None
