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
import concurrent.futures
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
_USER_HDR_STR = "<|start_header_id|>user<|end_header_id|>"
_LANG_ALIASES = {
    "py": "python", "python3": "python",
    "ts": "typescript", "tsx": "typescript",
    "js": "javascript", "jsx": "javascript",
    "golang": "go", "rs": "rust", "rb": "ruby",
    "cpp": "c++", "cxx": "c++", "cc": "c++",
}


def _canon_lang(lg: str) -> str:
    s = (lg or "").strip().lower()
    return _LANG_ALIASES.get(s, s)


def _user_prompt_hash(txt: str) -> int:
    i = txt.find(_USER_HDR_STR)
    if i < 0:
        return 0
    j = txt.find("<|eot_id|>", i, i + 4096)
    seg = txt[i:j if j > i else i + 600][:600]
    return zlib.crc32(seg.encode("utf-8", errors="ignore")) & 0xFFFFFFFF


def _unwrap_json_tool_responses(txt: str) -> str:
    """Deterministically unwrap JSON-encoded `<tool_response>{"output": ...}` or `{"output_head":..., "output_tail":...}` blocks."""
    if "<tool_response>{" not in txt:
        return txt

    def _rep(m):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                if isinstance(obj.get("output"), str):
                    return "<tool_response>" + obj["output"] + "</tool_response>"
                if isinstance(obj.get("output_head"), str) or isinstance(obj.get("output_tail"), str):
                    oh = str(obj.get("output_head") or "")
                    ot = str(obj.get("output_tail") or "")
                    if oh and ot:
                        return "<tool_response>" + oh + "\n[... Observation truncated due to length ...]\n" + ot + "</tool_response>"
                    return "<tool_response>" + (oh or ot) + "</tool_response>"
        except Exception:
            pass
        return m.group(0)

    return _RE_JSON_TR.sub(_rep, txt)


def _mask_empty_arg_spans(ids_no_eos: np.ndarray, cats: np.ndarray, ctok):
    """Demote schema-mismatched empty `{}` `<tool_call>...</tool_call>` spans to `cat = 1` and `elig = False`.

    Returns `(cats_out, elig_out)` both of length `len(cats)` (`L`, aligned with `arr`), keeping 100% of
    causal context tokens intact while masking CE + MTP loss (`elig = False`) on incompatible empty-arg calls.
    """
    n = len(cats)
    elig = np.ones(n, dtype=np.bool_)
    if n >= 1:
        elig[0] = False
        elig[n - 1] = False
    if n < 2:
        return cats, elig
    is_arg = (cats == 6) | (cats == 7)
    if not bool(is_arg.any()):
        return cats, elig
    idx = np.flatnonzero(is_arg)
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(idx)]))
    out = None
    n_ids = len(ids_no_eos)
    for s_i, e_i in zip(starts, ends):
        if (e_i - s_i) <= 4:
            r0 = int(idx[s_i])
            r1 = int(idx[e_i - 1]) + 1
            if r1 <= n_ids:
                seg_txt = ctok.decode(ids_no_eos[r0:r1].tolist()).strip()
                if seg_txt in ("{}", "{", "}"):
                    if out is None:
                        out = cats.copy()
                    tc0 = r0
                    while tc0 > 0 and int(cats[tc0 - 1]) in (5, 6, 7):
                        tc0 -= 1
                    tc1 = r1
                    while tc1 < n and int(cats[tc1]) in (5, 6, 7):
                        tc1 += 1
                    out[tc0:tc1] = 1
                    elig[tc0:min(n, tc1 + 1)] = False
    return (out if out is not None else cats), elig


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


def _raw_user_crc(ln: bytes) -> int:
    """Fast raw-JSONL-byte CRC32 of user prompt (zero `json.loads`, matches `_META_WORKER_CODE`)."""
    marker = b"<|start_header_id|>user<|end_header_id|>"
    idx = ln.find(marker, 0, 24576)
    if idx < 0:
        return 0
    s = idx + len(marker)
    seg = ln[s:s + 512].replace(b"\\n", b"\n").strip()
    if len(seg) < 24:
        return 0
    return zlib.crc32(seg[:320]) & 0xFFFFFFFF


def _extract_repo_hdr(raw_hdr: bytes) -> str:
    mr = _RE_REPO.search(raw_hdr)
    if mr:
        return mr.group(1).decode("utf-8", errors="ignore")
    mr2 = _RE_REPO_ALT.search(raw_hdr)
    if mr2:
        return mr2.group(1).decode("utf-8", errors="ignore")
    return ""


def probe_corpus_profile(
    path: str,
    max_lines: int = 1200,
    max_res1: int = 32,
    train_res1_repos: set = None,
    train_user_hashes: set = None,
    collect_user_hashes: int = 0,
) -> dict:
    """Fast streaming probe of a `sessions.jsonl.gz` corpus for §1.2-compliant dynamic discovery.

    Reads up to `max_lines` fast headers (`ln[:1024]`, zero `json.loads`) for non-clustered `r01_rate`,
    `res1_rate`, and `div_lang_rate`, while deep-parsing up to `max_res1` resolved sessions for tool/schema
    alignment and user-prompt task-overlap detection.
    """
    out = {
        "lines": 0, "res1": 0, "hdr_res1": 0, "res1_rate": 0.0,
        "think_rate": 0.0, "r01_rate": 0.0, "div_lang_rate": 0.0, "task_dup_rate": 0.0,
        "est_total_lines": 0,
        "langs": collections.Counter(), "dom_lang": "",
        "tools": collections.Counter(), "empty_arg_tools": collections.Counter(),
        "shell_tool": "", "edit_tool": "", "shell_frac": 0.0,
        "obs_prefix": "", "json_resp_rate": 0.0, "path_root": "", "ws_dunder_rate": 0.0,
        "sys_block": "", "user_hashes": set(),
    }
    if not path or not os.path.isfile(path):
        return out
    gz_size = os.path.getsize(path)
    st = pa.input_stream(path, compression="gzip", buffer_size=1 << 20)
    buf = b""
    lines_seen = 0
    uncomp_line_bytes = 0
    hdr_res1 = 0
    res1_seen = 0
    think_hits = 0
    r01_hits = 0
    task_dup_hits = 0
    task_dup_tot = 0
    langs = collections.Counter()
    tools = collections.Counter()
    empty_arg_tools = collections.Counter()
    shell_cands = collections.Counter()
    edit_cands = collections.Counter()
    obs_cands = collections.Counter()
    path_roots = collections.Counter()
    shell_roots = collections.Counter()
    user_hashes = set()
    ws_tot = 0
    ws_dunder = 0
    tr_tot = 0
    tr_json_out = 0
    sys_blocks = collections.Counter()
    # Stride deep parses slightly across the first ~max_lines so repo-clustered files sample diverse repos
    deep_stride = max(1, min(8, int(max_lines) // max(1, int(max_res1) * 4)))
    try:
        while lines_seen < max_lines:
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
                if lines_seen > max_lines:
                    break
                uncomp_line_bytes += len(ln) + 1
                hdr = (ln[:1024] + b" " + ln[-1024:]) if len(ln) > 2048 else ln
                if _parse_res_fast(hdr) != 1:
                    continue
                hdr_res1 += 1
                rk_h = _extract_repo_hdr(hdr)
                if train_res1_repos is not None and rk_h and (rk_h not in train_res1_repos):
                    r01_hits += 1
                ml = _RE_LANG.search(hdr)
                if ml:
                    lg_h = _canon_lang(ml.group(1).decode("utf-8", errors="ignore"))
                    if lg_h:
                        langs[lg_h] += 1

                want_uh = (collect_user_hashes > 0 and len(user_hashes) < collect_user_hashes)
                want_deep = (res1_seen < max_res1) and (res1_seen < 8 or ((hdr_res1 - 1) % deep_stride) == 0)
                if not want_deep and not want_uh:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                txt = obj.get("text", "")
                if not txt:
                    continue
                uh = _user_prompt_hash(txt)
                if want_uh and uh:
                    user_hashes.add(uh)
                if not want_deep:
                    continue
                res1_seen += 1
                if train_user_hashes is not None and uh:
                    task_dup_tot += 1
                    if uh in train_user_hashes:
                        task_dup_hits += 1
                if "<think>" in txt:
                    think_hits += 1
                if not ml:
                    lg = _canon_lang(obj.get("language") or "")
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
                        if isinstance(tobj, dict) and (
                            isinstance(tobj.get("output"), str)
                            or isinstance(tobj.get("output_head"), str)
                            or isinstance(tobj.get("output_tail"), str)
                        ):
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
    mean_ln_bytes = uncomp_line_bytes / float(max(1, lines_seen))
    # Conservative full-file line estimate assuming ~4.2x JSONL gzip ratio (`0.000 s` overhead).
    est_total_lines = int(round((gz_size * 4.2) / max(64.0, mean_ln_bytes))) if lines_seen >= 32 else lines_seen
    out.update({
        "lines": lines_seen,
        "est_total_lines": est_total_lines,
        "res1": res1_seen,
        "hdr_res1": hdr_res1,
        "res1_rate": hdr_res1 / float(max(1, lines_seen)),
        "think_rate": think_hits / max(1, res1_seen),
        "r01_rate": r01_hits / float(max(1, hdr_res1)),
        "div_lang_rate": div_lang_rate,
        "task_dup_rate": task_dup_hits / float(max(1, task_dup_tot)),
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
        "user_hashes": user_hashes,
    })
    return out


def _interleave_schedule(weights: list) -> list:
    """Proportional Bresenham-style interleaving of slot weights so subsets mix smoothly across batches."""
    rem = [max(1, int(w)) for w in weights]
    tot = sum(rem)
    if tot <= 0:
        return []
    acc = [0.0] * len(rem)
    out = []
    for _ in range(tot):
        best_i = -1
        best_v = -1e9
        for i, w in enumerate(rem):
            acc[i] += float(weights[i]) / float(tot)
            if w > 0 and acc[i] > best_v:
                best_v = acc[i]
                best_i = i
        if best_i < 0:
            break
        out.append(best_i)
        rem[best_i] -= 1
        acc[best_i] -= 1.0
    return out


def discover_extra_specs(
    extra_root: str,
    train_sessions_path: str,
    train_res1_repos: set,
    target_sys_block: str = "",
    target_has_think: bool = True,
    train_lang_counts: dict = None,
) -> tuple:
    """Dynamically discover schema-aligned extra sub-corpora and per-subdir normalization rules (zero hardcoded names)."""
    if not extra_root or not os.path.isdir(extra_root):
        return [], {}
    tgt = probe_corpus_profile(
        train_sessions_path, max_lines=600, max_res1=40,
        train_res1_repos=None, collect_user_hashes=400,
    )
    tgt_has_think = (tgt["think_rate"] >= 0.5) if tgt["res1"] >= 4 else bool(target_has_think)
    tgt_sys = tgt["sys_block"] or target_sys_block or ""
    tgt_edit = tgt["edit_tool"]
    tgt_shell = tgt["shell_tool"]
    tgt_obs = tgt["obs_prefix"]
    tgt_root = tgt["path_root"]
    tgt_tool_set = {k for k, v in tgt["tools"].items() if v >= 2}
    tgt_uh = tgt["user_hashes"] if len(tgt["user_hashes"]) >= 32 else None

    # Use full-corpus target language distribution when supplied by train.py (`0.00 s` extra cost),
    # avoiding byte-0 bias on language-sorted primary archives.
    eff_tgt_langs = collections.Counter()
    if train_lang_counts:
        for k, v in train_lang_counts.items():
            ck = _canon_lang(k)
            if ck and int(v) > 0:
                eff_tgt_langs[ck] += int(v)
    if not eff_tgt_langs:
        eff_tgt_langs = tgt["langs"]
    tgt_dom_lang = eff_tgt_langs.most_common(1)[0][0] if eff_tgt_langs else tgt["dom_lang"]
    tgt_langs_tot = sum(eff_tgt_langs.values())
    tgt_non_dom_frac = (
        (1.0 - eff_tgt_langs[tgt_dom_lang] / float(tgt_langs_tot))
        if (tgt_dom_lang and tgt_langs_tot >= 16)
        else 0.22
    )

    cand_subs = []
    for sub in sorted(os.listdir(extra_root)):
        p = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        if os.path.isfile(p):
            cand_subs.append((sub, p))

    def _probe_one(item):
        sub, p = item
        # Stage 1: ultra-fast 80-line schema gate rejects incompatible harnesses in ~0.03 s
        pr0 = probe_corpus_profile(p, max_lines=80, max_res1=12, train_res1_repos=train_res1_repos)
        if pr0["res1"] < 4:
            return None
        if tgt_has_think and pr0["think_rate"] < 0.5:
            return None
        if tgt_edit or tgt_shell:
            if tgt_edit and pr0["edit_tool"] != tgt_edit:
                return None
            if tgt_shell and pr0["shell_tool"] != tgt_shell:
                return None
        else:
            sub_t = {k for k, v in pr0["tools"].items() if v >= 2}
            if tgt_tool_set and sub_t:
                jacc = len(tgt_tool_set & sub_t) / float(max(1, len(tgt_tool_set | sub_t)))
                if jacc < 0.65:
                    return None
        # Stage 2: deeper 800-line header + 32-doc strided profile ONLY on schema-aligned survivors
        pr = probe_corpus_profile(
            p, max_lines=800, max_res1=32,
            train_res1_repos=train_res1_repos,
            train_user_hashes=tgt_uh,
        )
        return (sub, p, pr)

    discovered = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, len(cand_subs)))) as ex:
        probed = [r for r in ex.map(_probe_one, cand_subs) if r is not None]

    for sub, p, pr in probed:
        if pr["res1"] < 4:
            continue
        if tgt_has_think and pr["think_rate"] < 0.5:
            continue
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
        div_lang_rate = (
            (1.0 - pr["langs"][tgt_dom_lang] / float(langs_tot))
            if (tgt_dom_lang and langs_tot >= 4)
            else pr["div_lang_rate"]
        )

        # Principled zero-hardcode continuous quality/novelty score (all runtime-measured):
        #   - Boost high novel-repo (`R0+R1`) subsets and high-yield (`res1_rate >= 0.85`) subsets.
        #   - Gently damp subsets whose user prompts duplicate `/data/train` tasks (`task_dup_rate >= 0.25`).
        q_w = 1.0
        if pr["r01_rate"] >= 0.25:
            q_w *= 2.0
        elif pr["r01_rate"] >= 0.10:
            q_w *= 1.4
        if pr["res1_rate"] >= 0.85:
            q_w *= 1.25
        if pr["task_dup_rate"] >= 0.25:
            q_w *= 0.60

        discovered.append({
            "sub": sub,
            "path": p,
            "q_w": q_w,
            "w_slots": 1,
            "req_res1": True,
            "req_think": tgt_has_think,
            "norm_rules": norm_rules,
            "lang_flt": None,
            "r01_rate": round(pr["r01_rate"], 3),
            "res1_rate": round(pr["res1_rate"], 3),
            "task_dup_rate": round(pr["task_dup_rate"], 3),
            "div_lang_rate": round(div_lang_rate, 3),
            "est_total_lines": int(pr.get("est_total_lines", 0)),
            # Only apply R2 subsampling when subset actually contains >=5% R0+R1 repos; avoids
            # wasting 3x gzip decompression & discarding 65% of clean R2-only twin corpora.
            "use_r2_filter": bool(pr["r01_rate"] >= 0.05),
        })

    # §1.2-compliant target-matched multilingual balance:
    # With rank-octile seeking active across language-sorted subsets, cap dedicated non-dominant
    # slot share to `clamp(tgt_non_dom_frac * 1.00, 0.16, 0.24)` so total realized non-dominant
    # share lands near `25–30%` while maximizing novel-repo (`R0+R1`) throughput.
    if discovered:
        mono_ds = [d for d in discovered if d["div_lang_rate"] < 0.15]
        multi_ds = [d for d in discovered if d["div_lang_rate"] >= 0.25]
        if tgt_dom_lang and len(mono_ds) >= 2 and len(multi_ds) >= 1:
            target_multi_share = min(0.24, max(0.16, float(tgt_non_dom_frac) * 1.00))
            mono_sum = sum(d["q_w"] for d in discovered if d not in multi_ds)
            multi_sum = sum(d["q_w"] for d in multi_ds)
            if mono_sum > 0.0 and multi_sum > 0.0:
                desired_multi_sum = mono_sum * (target_multi_share / max(1e-6, 1.0 - target_multi_share))
                scale_m = desired_multi_sum / multi_sum
                for d in multi_ds:
                    d["lang_flt"] = ("excl", tgt_dom_lang)
                    d["q_w"] *= scale_m

        # Quantize continuous weights cleanly to integer slots summing to ~12
        tot_qw = sum(d["q_w"] for d in discovered)
        target_slots = max(len(discovered), min(14, len(discovered) * 3))
        for d in discovered:
            d["w_slots"] = max(1, int(round(target_slots * d["q_w"] / max(1e-6, tot_qw))))
            d.pop("q_w", None)

    return discovered, {
        "tgt_edit": tgt_edit,
        "tgt_shell": tgt_shell,
        "tgt_has_think": tgt_has_think,
        "tgt_root": tgt_root,
        "tgt_dom_lang": tgt_dom_lang,
        "tgt_non_dom_frac": round(float(tgt_non_dom_frac), 4),
        "kept_subs": [d["sub"] for d in discovered],
        "w_slots": {d["sub"]: d["w_slots"] for d in discovered},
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
    mask_empty_tools = norm_rules.get("mask_empty_arg_tools")
    if mask_empty_tools:
        # Dynamically truncate right before the FIRST assistant turn invoking a schema-mismatched
        # empty-`{}` terminal tool (works identically for both CopyTikTok and MarinTok `tagger=None`,
        # and also eliminates double-submit review loops without hardcoding any tool names).
        sys_end = txt.find("<|eot_id|>", 0, 32780)
        search_lo = (sys_end + 10) if sys_end >= 0 else 0
        pat_names = "|".join(re.escape(str(t)) for t in mask_empty_tools if t)
        if pat_names:
            m_emp = re.search(
                r'<tool_call>\s*\{\s*"name"\s*:\s*"(?:' + pat_names + r')"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>',
                txt[search_lo:],
            )
            if m_emp is not None:
                hit_pos = search_lo + m_emp.start()
                asst_hdr = "<|start_header_id|>assistant<|end_header_id|>"
                asst_pos = txt.rfind(asst_hdr, search_lo, hit_pos)
                if asst_pos >= search_lo:
                    txt = txt[:asst_pos]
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
        train_prompt_crcs: set = None,
        octile_skip_lines: int = 0,
        boot_docs: int = 12,
        bg_seek: bool = False,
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
        self.train_prompt_crcs = train_prompt_crcs or set()
        self.r2_keep_thr = int(round(max(0.0, min(1.0, float(r2_keep))) * 1000))
        self.target_sys_block = target_sys_block or ""
        self.repo_seen_counts = repo_seen_counts if repo_seen_counts is not None else {}
        self.repo_pps_cap = max(0, int(repo_pps_cap))
        self.octile_skip_lines = int(octile_skip_lines)
        self.boot_docs = max(1, int(boot_docs))
        self.bg_seek = bool(bg_seek)
        self._seek_lock = threading.Lock()
        self._ready_seek = None
        self._emitted_docs = 0
        self.octile_sought = False
        self._stream = None
        self._buf = b""
        self._pending = []
        self._line_idx = 0
        self.wraps = 0
        self.r01_kept = 0
        self.r2_kept = 0
        self.r2_skipped = 0
        self.pps_skipped = 0
        self.task_dup_skipped = 0

    def _open(self):
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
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
        with self._seek_lock:
            rs = self._ready_seek
            self._ready_seek = None
        if rs is not None and rs[0] is not None:
            try:
                rs[0].close()
            except Exception:
                pass

    def prepare_octile_seek_bg(self, stop_evt: threading.Event):
        """Non-blocking background octile seeker: opens an independent gzip stream, skips
        `octile_skip_lines` newlines at raw-byte speed (~4 MiB RAM), and publishes it for
        zero-stall atomic hand-off into `next_text()`."""
        n_skip = self.octile_skip_lines
        if n_skip <= 0 or stop_evt.is_set() or not os.path.exists(self.path):
            return
        st = None
        try:
            st = pa.input_stream(self.path, compression="gzip", buffer_size=4 << 20)
            skipped = 0
            buf = b""
            pending = []
            while skipped < n_skip and not stop_evt.is_set():
                ch = st.read(4 << 20)
                if not ch:
                    # Estimate overshot EOF: discard cleanly and let main stream keep running
                    try:
                        st.close()
                    except Exception:
                        pass
                    return
                rem = n_skip - skipped
                n_nl = ch.count(b"\n")
                if n_nl < rem:
                    skipped += n_nl
                    last_nl = ch.rfind(b"\n")
                    buf = ch[last_nl + 1:] if last_nl >= 0 else b""
                else:
                    buf_all = buf + ch
                    parts = buf_all.split(b"\n")
                    buf = parts.pop()
                    if len(parts) > rem:
                        rest = parts[rem:]
                        rest.reverse()
                        pending = rest
                    else:
                        pending = []
                    skipped = n_skip
            if stop_evt.is_set():
                try:
                    st.close()
                except Exception:
                    pass
                return
            with self._seek_lock:
                if self._ready_seek is not None and self._ready_seek[0] is not None:
                    try:
                        self._ready_seek[0].close()
                    except Exception:
                        pass
                self._ready_seek = (st, buf, pending, skipped)
            st = None
        except Exception:
            if st is not None:
                try:
                    st.close()
                except Exception:
                    pass

    def _fast_skip_lines(self, n_skip: int, stop_evt: threading.Event):
        """Zero-RAM byte-level newline skip into this rank's disjoint file octile."""
        if n_skip <= 0 or self._stream is None:
            return
        skipped = 0
        # Drain any lines already parsed into _pending first
        if self._pending:
            take = min(len(self._pending), n_skip)
            del self._pending[-take:]
            skipped += take
            self._line_idx += take
        while skipped < n_skip and not stop_evt.is_set():
            ch = self._stream.read(4 << 20)
            if not ch:
                # Hit EOF cleanly (e.g. conservative estimate exceeded EOF): wrap to start
                self.wraps += 1
                self._open()
                return
            rem = n_skip - skipped
            n_nl = ch.count(b"\n")
            if n_nl < rem:
                skipped += n_nl
                self._line_idx += n_nl
                # Only keep bytes after the last newline so _buf doesn't accumulate megabytes
                last_nl = ch.rfind(b"\n")
                self._buf = ch[last_nl + 1:] if last_nl >= 0 else b""
            else:
                # Find the exact rem-th newline inside ch
                buf_all = self._buf + ch
                parts = buf_all.split(b"\n")
                self._buf = parts.pop()
                if len(parts) > rem:
                    rest = parts[rem:]
                    rest.reverse()
                    self._pending = rest
                else:
                    self._pending = []
                self._line_idx += rem
                skipped = n_skip

    def next_text(self, stop_evt: threading.Event):
        """Return next filtered & normalized session text for this rank, or None if stopped."""
        if not os.path.exists(self.path):
            return None
        if (not self.octile_sought) and self.octile_skip_lines >= 0:
            if self.octile_skip_lines == 0:
                if self._emitted_docs >= self.boot_docs:
                    self.octile_sought = True
            elif self.bg_seek:
                rs = None
                if self._ready_seek is not None:
                    with self._seek_lock:
                        rs = self._ready_seek
                        self._ready_seek = None
                if rs is not None:
                    old_st = self._stream
                    self._stream, self._buf, self._pending, self._line_idx = rs
                    if old_st is not None:
                        try:
                            old_st.close()
                        except Exception:
                            pass
                    self.octile_sought = True
            elif self._emitted_docs >= self.boot_docs:
                if self._stream is None:
                    self._open()
                self._fast_skip_lines(self.octile_skip_lines, stop_evt)
                self.octile_sought = True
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
                # Before octile seek (or when file is too small for octile seeking), stride cleanly across ranks;
                # once positioned inside this rank's disjoint octile, stream contiguously (stride=1) with zero overlap.
                if (not self.octile_sought) and (li % self.line_stride) != self.line_slot:
                    continue
                hdr = (ln[:1024] + b" " + ln[-1024:]) if len(ln) > 2048 else ln
                if self.req_res1 and _parse_res_fast(hdr) != 1:
                    continue
                rk = _extract_repo_hdr(hdr)
                if rk and self.val_repo_keys and (rk in self.val_repo_keys):
                    continue
                if self.train_prompt_crcs:
                    pcrc = _raw_user_crc(ln)
                    if pcrc and (pcrc in self.train_prompt_crcs):
                        self.task_dup_skipped += 1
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
                    lg = _canon_lang(ml.group(1).decode("utf-8", errors="ignore")) if ml else "?"
                    if isinstance(self.lang_flt, tuple) and self.lang_flt[0] == "excl":
                        if lg == _canon_lang(self.lang_flt[1]):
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
                self._emitted_docs += 1
                return txt
        return None


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


def _retag_window_antecedents_(win_ids: np.ndarray, win_cats: np.ndarray, canon_lut: np.ndarray):
    """Demote `cat=7` copy tokens to `cat=6` synthesis if their only bigram antecedent preceded the window (`st > 0`)."""
    c7 = np.flatnonzero(win_cats == 7)
    if len(c7) == 0 or len(win_ids) < 2:
        return
    c7 = c7[c7 >= 1]
    if len(c7) == 0:
        return
    canon = canon_lut[win_ids]
    bg = (canon[:-1] << 24) | canon[1:]
    i_c7 = c7 - 1
    uniq_k, inv = np.unique(bg[i_c7], return_inverse=True)
    U = len(uniq_k)
    idx_c = np.searchsorted(uniq_k, bg)
    hit_c = (idx_c < U) & (uniq_k[np.minimum(idx_c, U - 1)] == bg)
    q_c = np.flatnonzero(hit_c)
    first_q = np.full(U, len(win_ids) + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, idx_c[q_c], q_c)
    no_ant = first_q[inv] >= i_c7
    if bool(no_ant.any()):
        win_cats[c7[no_ant]] = 6


def _tile_long_doc_golden(
    t_arr: np.ndarray,
    c_arr: np.ndarray,
    el_arr: np.ndarray,
    T: int,
    bos_id: int,
    eos_id: int,
    rng: np.random.Generator,
    ctx_warmup: int = 1024,
    max_tiles_per_doc: int = 4,
    canon_lut: np.ndarray = None,
) -> list:
    """GoldenPartTile multi-window tiling for `L > T` `extra/` sessions (`0%` discarded late-session patches).

    Covers `[0 .. L]` with `K = min(max_tiles_per_doc, ceil((L - warm) / (T - warm)))` tiles:
      - `k = 0`: `[0 : T]` (`sf = 1`, full prefix from `<bos>`)
      - `k = K - 1` (`K >= 2`): `[L - T : L]` (`sf = warm`, guarantees terminal bug-fix patch + pytest coverage)
      - interior `0 < k < K - 1`: evenly partitioned across `(0, L - T)` with golden-ratio jitter, `sf = warm`.
    Returns list of `(T, ids_1d, cats_1d, elig_1d)` bins matching `StageLoader.assemble_and_tag_bin_fast`.
    """
    L = len(t_arr)
    warm = min(max(0, int(ctx_warmup)), max(0, T // 8))
    stride = max(1, T - warm)
    n_tiles = min(max(1, int(max_tiles_per_doc)), int(math.ceil(max(1, L - warm) / float(stride))))
    max_st = max(0, L - T)
    if n_tiles <= 1 or max_st == 0:
        starts = [int(rng.integers(0, max_st + 1)) if max_st > 0 else 0]
    else:
        starts = [0]
        jit_lim = max(1, min(256, stride // 8))
        phi_frac = float((rng.random() + 0.6180339887498949) % 1.0)
        for k in range(1, n_tiles - 1):
            st_c = int(round(k * max_st / float(n_tiles - 1)))
            jit = int(round((((k * 0.6180339887498949 + phi_frac) % 1.0) * 2.0 - 1.0) * jit_lim))
            starts.append(min(max_st - 1, max(1, st_c + jit)))
        starts.append(max_st)

    out_bins = []
    for st in starts:
        ids_1d = np.asarray(t_arr[st:st + T], dtype=np.int64).copy()
        cats_1d = c_arr[st:st + T].copy()
        elig_1d = el_arr[st:st + T].copy()
        sf = 1 if st == 0 else min(warm, T)
        if st > 0 and canon_lut is not None:
            _retag_window_antecedents_(ids_1d, cats_1d, canon_lut)
        if sf > 0:
            elig_1d[:sf] = False
        if ids_1d[-1] == eos_id:
            elig_1d[-1] = False
        out_bins.append((T, ids_1d, cats_1d, elig_1d))
    return out_bins


def _pack_short_docs_to_bin(short_buf: list, T: int, bos_id: int, eos_id: int):
    """Best-Fit non-truncating packing of `L <= T` `(t_arr, c_arr, el_arr)` docs into one `T`-bin."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig = np.zeros(T, dtype=np.bool_)
    pos = 0
    while pos < T and short_buf:
        rem = T - pos
        best_i = -1
        best_len = -1
        for i, item in enumerate(short_buf):
            L_i = len(item[0])
            if L_i <= rem and L_i > best_len:
                best_len = L_i
                best_i = i
                if L_i == rem:
                    break
        if best_i < 0:
            break
        t_arr, c_arr, el_arr = short_buf.pop(best_i)
        L = len(t_arr)
        if L <= 2:
            continue
        ids[pos:pos + L] = t_arr
        cats[pos:pos + L] = c_arr
        elig[pos:pos + L] = el_arr
        elig[pos] = False
        if ids[pos + L - 1] == eos_id:
            elig[pos + L - 1] = False
        pos += L
        if pos < T and pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
    if pos == 0:
        return None, 0
    _pad_tail_2048(ids, pos, T, eos_id)
    return (T, ids, cats, elig), pos


class AsyncExtraStreamLoader:
    """Zero-idle per-rank background bin-level streamer for `/data/train/extra/`."""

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
        ctx_warmup: int = 1024,
        num_threads: int = 2,
        queue_size: int = 48,
        train_res1_repos: set = None,
        r2_keep: float = 0.35,
        target_sys_block: str = "",
        target_has_think: bool = True,
        train_sessions_path: str = "",
        repo_pps_cap: int = 8,
        member_idx: int = 0,
        ensemble_k: int = 1,
        max_tiles_per_doc: int = 4,
        train_lang_counts: dict = None,
        train_prompt_crcs=None,
    ):
        self.extra_root = extra_root
        self.mix_mode = mix_mode
        self.ctok = ctok
        self.tagger = tagger
        self.val_repo_keys = set(val_repo_keys) if val_repo_keys else set()
        self.train_res1_repos = set(train_res1_repos) if train_res1_repos else set()
        self.train_lang_counts = dict(train_lang_counts) if train_lang_counts else None
        self.train_prompt_crcs = set(int(x) for x in train_prompt_crcs) if train_prompt_crcs is not None and len(train_prompt_crcs) > 0 else set()
        self.r2_keep = float(r2_keep)
        self.target_sys_block = target_sys_block or ""
        self.target_has_think = bool(target_has_think)
        self.train_sessions_path = train_sessions_path or ""
        self.repo_pps_cap = max(0, int(repo_pps_cap))
        self.member_idx = max(0, int(member_idx))
        self.ensemble_k = max(1, int(ensemble_k))
        self.max_tiles_per_doc = max(1, int(max_tiles_per_doc))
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
        self._bin_q = queue.Queue(maxsize=max(8, int(queue_size)))
        self.docs_encoded = 0
        self.tiles_from_long = 0
        self.empty_tc_masked_toks = 0
        self.batches_produced = 0
        self.batches_served = 0
        self.fallback_misses = 0
        self.errors = 0
        self.discovered_info = {}
        self._thread = None
        self._seek_thread = None
        self._cursors = []
        self._schedule = []

        if mix_mode == "auto":
            self._thread = threading.Thread(target=self._worker, name=f"extra_stream_r{rank}", daemon=True)
            self._thread.start()

    def _octile_seek_worker(self):
        """Background daemon thread that prepares disjoint-octile gzip streams sequentially (~4 MiB RAM)."""
        for cur in list(self._cursors):
            if self._stop_evt.is_set():
                break
            if cur.octile_skip_lines > 0:
                cur.prepare_octile_seek_bg(self._stop_evt)

    def _build_auto_schedule(self):
        discovered, info = discover_extra_specs(
            self.extra_root,
            self.train_sessions_path,
            self.train_res1_repos,
            target_sys_block=self.target_sys_block,
            target_has_think=self.target_has_think,
            train_lang_counts=self.train_lang_counts,
        )
        self.discovered_info = info
        slot_weights = []
        total_slots = max(1, self.world * self.ensemble_k)
        my_slot = (self.member_idx * self.world + self.rank) % total_slots
        for ci, spec in enumerate(discovered):
            eff_r2 = self.r2_keep if spec.get("use_r2_filter", True) else 1.0
            est_lines = int(spec.get("est_total_lines", 0))
            # Stagger rank octile start across `[0%, 62%]` of large files (`est_lines >= 2000`)
            # after emitting `boot_docs` from byte 0 so all 4 quartiles (`Q0..Q3`) stream in parallel
            # with 0.0 s GPU boot stall and 0 extra RAM. `perm_slot` is a bijection across ranks for
            # every cursor `ci`, balancing total seek work evenly across all ranks.
            if total_slots > 1 and est_lines >= max(2000, 400 * total_slots):
                perm_slot = (my_slot + ci * max(1, total_slots // max(1, len(discovered)))) % total_slots
                octile_skip = int(round(0.62 * est_lines * perm_slot / float(total_slots)))
            else:
                octile_skip = -1
            # Stagger boot_docs per cursor so at most one cursor seeks at a time while queue_size=48 stays full
            boot_n = 10 + 14 * ci
            self._cursors.append(_SubsetLineCursor(
                spec["path"], self.rank, self.world, spec["req_res1"], spec["req_think"],
                False, spec["lang_flt"], self.val_repo_keys,
                train_res1_repos=self.train_res1_repos,
                r2_keep=eff_r2,
                target_sys_block=self.target_sys_block,
                norm_rules=spec["norm_rules"],
                repo_seen_counts=self._repo_seen_counts,
                repo_pps_cap=self.repo_pps_cap,
                member_idx=self.member_idx,
                ensemble_k=self.ensemble_k,
                train_prompt_crcs=self.train_prompt_crcs,
                octile_skip_lines=octile_skip,
                boot_docs=boot_n,
                bg_seek=True,
            ))
            slot_weights.append(max(1, int(spec["w_slots"])))
        self._schedule = _interleave_schedule(slot_weights)
        if any(c.octile_skip_lines > 0 for c in self._cursors) and not self._stop_evt.is_set():
            self._seek_thread = threading.Thread(
                target=self._octile_seek_worker,
                name=f"extra_seek_r{self.rank}",
                daemon=True,
            )
            self._seek_thread.start()

    def tier_counts(self) -> dict:
        return {
            "r01_kept": sum(c.r01_kept for c in self._cursors),
            "r2_kept": sum(c.r2_kept for c in self._cursors),
            "r2_skipped": sum(c.r2_skipped for c in self._cursors),
            "pps_skipped": sum(c.pps_skipped for c in self._cursors),
            "task_dup_skipped": sum(c.task_dup_skipped for c in self._cursors),
            "octiles_sought": sum(1 for c in self._cursors if c.octile_sought),
            "tiles_from_long": int(self.tiles_from_long),
            "empty_tc_masked_toks": int(self.empty_tc_masked_toks),
            "kept_subs": self.discovered_info.get("kept_subs", []),
        }

    @property
    def active(self) -> bool:
        return (self.mix_mode == "auto" or bool(self._schedule)) and (not self._stop_evt.is_set())

    def set_shape(self, T: int, B: int):
        """Update target `(T, B)` on stage transition and flush stale-`T` queued bins."""
        with self._shape_lock:
            self._T = int(T)
            self._B = int(B)
            self.ctx_warmup = min(1024, max(0, int(T) // 8))
        while True:
            try:
                self._bin_q.get_nowait()
            except queue.Empty:
                break

    def _worker(self):
        rng = np.random.default_rng((self.seed, self.rank, 918273))
        bos_id = getattr(self.ctok, "bos_id", None)
        eos_id = getattr(self.ctok, "eos_id", None)
        if bos_id is None and hasattr(self.ctok, "tk"):
            bos_id = self.ctok.tk.token_to_id("<|begin_of_text|>")
        if eos_id is None and hasattr(self.ctok, "tk"):
            eos_id = self.ctok.tk.token_to_id("<|end_of_text|>")
        if bos_id is None:
            _b = self.ctok.encode("<|begin_of_text|>")
            bos_id = int(_b[0]) if _b else 128000
        if eos_id is None:
            _e = self.ctok.encode("<|end_of_text|>")
            eos_id = int(_e[0]) if _e else 128001
        bos_id, eos_id = int(bos_id), int(eos_id)
        raw_docs = collections.deque()
        short_buf = []
        short_toks = 0
        tile_reservoir = []
        built_T = -1
        try:
            if not self._schedule and self.mix_mode == "auto":
                self._build_auto_schedule()
            if not self._schedule:
                return
            sched_pos = (self.rank * 3) % len(self._schedule)
            while not self._stop_evt.is_set():
                with self._shape_lock:
                    cur_T = self._T
                    cur_warm = self.ctx_warmup
                if cur_T != built_T:
                    tile_reservoir.clear()
                    # Re-check any buffered short docs in case `cur_T` shrank (normally `cur_T` grows 8K->16K->32K)
                    if short_buf:
                        still_short = []
                        still_toks = 0
                        for doc_tup in short_buf:
                            if len(doc_tup[0]) > cur_T:
                                raw_docs.append(doc_tup)
                            else:
                                still_short.append(doc_tup)
                                still_toks += len(doc_tup[0])
                        short_buf = still_short
                        short_toks = still_toks
                    built_T = cur_T

                while len(tile_reservoir) < 20 and not self._stop_evt.is_set():
                    if not raw_docs and short_toks < 2 * cur_T:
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
                        if hasattr(self.ctok, "encode_batch"):
                            enc_list = self.ctok.encode_batch(texts, num_threads=self.num_threads)
                        elif hasattr(self.ctok, "tk") and hasattr(self.ctok.tk, "encode_batch"):
                            enc_list = [e.ids for e in self.ctok.tk.encode_batch(texts, add_special_tokens=False)]
                        else:
                            enc_list = [self.ctok.encode(t) for t in texts]
                        for ids, do_mask_empty in zip(enc_list, mask_flags):
                            need_bos = int(not ids or ids[0] != bos_id)
                            need_eos = int(not ids or ids[-1] != eos_id)
                            n_i = len(ids) + need_bos + need_eos
                            if n_i <= 3:
                                continue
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
                            if self.tagger is not None:
                                cats = self.tagger.tag_session_slice(ids_no_eos, 0, n_i)
                            else:
                                cats = np.zeros(n_i, dtype=np.uint8)
                            if do_mask_empty and self.tagger is not None:
                                cats, elig_doc = _mask_empty_arg_spans(ids_no_eos, cats, self.ctok)
                                self.empty_tc_masked_toks += int(max(0, (n_i - 2) - int(elig_doc.sum())))
                            else:
                                elig_doc = np.ones(n_i, dtype=np.bool_)
                                elig_doc[0] = False
                                elig_doc[n_i - 1] = False
                            raw_docs.append((arr, cats, elig_doc))
                            self.docs_encoded += 1

                    while raw_docs:
                        t_arr, c_arr, el_arr = raw_docs.popleft()
                        L = len(t_arr)
                        if L > cur_T:
                            new_tiles = _tile_long_doc_golden(
                                t_arr, c_arr, el_arr, cur_T, bos_id, eos_id, rng,
                                ctx_warmup=cur_warm, max_tiles_per_doc=self.max_tiles_per_doc,
                                canon_lut=(self.tagger.canon_lut if self.tagger is not None and hasattr(self.tagger, "canon_lut") else None),
                            )
                            self.tiles_from_long += len(new_tiles)
                            tile_reservoir.extend(new_tiles)
                        else:
                            short_buf.append((t_arr, c_arr, el_arr))
                            short_toks += L

                    while short_toks >= cur_T or (len(short_buf) >= 24 and short_toks > 0):
                        before_s = sum(len(x[0]) for x in short_buf)
                        bin_item, used_pos = _pack_short_docs_to_bin(short_buf, cur_T, bos_id, eos_id)
                        after_s = sum(len(x[0]) for x in short_buf)
                        short_toks = max(0, short_toks - (before_s - after_s))
                        if bin_item is None:
                            break
                        tile_reservoir.append(bin_item)
                        if short_toks < cur_T and len(short_buf) < 24:
                            break

                    if len(tile_reservoir) >= 8:
                        break

                if not tile_reservoir or self._stop_evt.is_set():
                    continue

                # Pop a random tile from `tile_reservoir` so multi-window tiles from one trajectory disperse across steps
                pick_i = int(rng.integers(0, len(tile_reservoir))) if len(tile_reservoir) > 1 else 0
                if pick_i == len(tile_reservoir) - 1:
                    out_bin = tile_reservoir.pop()
                else:
                    out_bin = tile_reservoir[pick_i]
                    tile_reservoir[pick_i] = tile_reservoir.pop()
                self.batches_produced += 1

                while not self._stop_evt.is_set():
                    try:
                        self._bin_q.put(out_bin, timeout=0.1)
                        break
                    except queue.Full:
                        with self._shape_lock:
                            if self._T != cur_T:
                                break
        except Exception:
            self.errors += 1
        finally:
            for c in self._cursors:
                c.close()

    def try_pop_bin(self, expect_T: int):
        """Non-blocking pop of one `(ids_1d, cats_1d, elig_1d)` `extra/` bin of length `expect_T` (`0.0 ms` stall)."""
        if self._stop_evt.is_set():
            return None
        while True:
            try:
                T_i, ids_1d, cats_1d, elig_1d = self._bin_q.get_nowait()
            except queue.Empty:
                self.fallback_misses += 1
                return None
            if T_i != expect_T:
                continue
            self.batches_served += 1
            return ids_1d, cats_1d, elig_1d

    def try_pop_batch(self, expect_T: int, expect_B: int):
        """Trunk-agnostic non-blocking pop of `(ids[B,T], cats[B,T], elig[B,T])` (drops partial if queue short)."""
        if self._stop_evt.is_set() or self._bin_q.qsize() < expect_B:
            return None
        bins = []
        for _ in range(expect_B):
            b = self.try_pop_bin(expect_T)
            if b is None:
                return None
            bins.append(b)
        ids = np.stack([b[0] for b in bins], axis=0)
        cats = np.stack([b[1] for b in bins], axis=0)
        elig = np.stack([b[2] for b in bins], axis=0)
        return ids, cats, elig

    def stop(self):
        self._stop_evt.set()
        if self._seek_thread is not None:
            try:
                self._seek_thread.join(timeout=2.0)
            except Exception:
                pass
            self._seek_thread = None
        if self._thread is not None:
            try:
                self._thread.join(timeout=2.0)
            except Exception:
                pass
            self._thread = None
        for c in self._cursors:
            c.close()
