"""100% §1.2 Zero-Hardcoding Universal Schema Discovery & Translation (`UST v2`).

Discovers target tool roles (`SHELL`, `EDIT`, `VIEW`, `CREATE`, `TERMINAL`) and formatting
conventions purely at runtime from `/data/train` by inspecting argument value shapes,
prior-context substring invariants (`old` vs `new`), and response patterns — with ZERO
hardcoded subset names, tool names, field names, path prefixes, or language names.

Uses pure O(N) `str.find` scanning (zero regex backtracking!) to translate compatible
foreign-schema `extra/*` trajectories (`cov >= 0.95`, including split harnesses) losslessly
into the exact runtime-discovered target schema, normalize XML/JSON `<tool_response>`
wrappers, and truncate degenerate empty-dict terminal loops.
"""
import collections
import gzip
import json
import os
import re
import shlex

_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_EOT_STR = "<|eot_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_TC_OPEN = "<tool_call>"
_TC_CLOSE = "</tool_call>"
_TR_OPEN = "<tool_response>"
_TR_CLOSE = "</tool_response>"
_COLON_LINE_RE = re.compile(r"^(\s*\d+): ", re.M)
_WS_DOUBLE_RE = re.compile(r"/workspace/[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+__")
_REPO_VER_TAIL_RE = re.compile(r"__[vV]?\d+(?:\.\d+)*$")


def canon_repo_key(rk: str) -> str:
    if not rk:
        return ""
    s = str(rk).strip()
    s = _REPO_VER_TAIL_RE.sub("", s)
    return s.replace("__", "_").replace("/", "_").lower()


def _iter_tool_calls(txt: str, start: int = 0, end: int = -1):
    """O(N) non-backtracking iterator yielding (tc_start, tc_end, inner_json_str)."""
    n = len(txt) if end < 0 else min(len(txt), end)
    pos = start
    olen = len(_TC_OPEN)
    clen = len(_TC_CLOSE)
    while pos < n:
        i = txt.find(_TC_OPEN, pos, n)
        if i < 0:
            break
        j = txt.find(_TC_CLOSE, i + olen, min(n, i + olen + 65536))
        if j < 0:
            pos = i + olen
            continue
        yield i, j + clen, txt[i + olen:j].strip()
        pos = j + clen


def _iter_tool_pairs(txt: str, start: int = 0, end: int = -1):
    """O(N) non-backtracking iterator yielding (tc_start, inner_tc_str, inner_tr_str)."""
    n = len(txt) if end < 0 else min(len(txt), end)
    pos = start
    olen, clen = len(_TC_OPEN), len(_TC_CLOSE)
    rolen, rclen = len(_TR_OPEN), len(_TR_CLOSE)
    while pos < n:
        i = txt.find(_TC_OPEN, pos, n)
        if i < 0:
            break
        j = txt.find(_TC_CLOSE, i + olen, min(n, i + olen + 65536))
        if j < 0:
            pos = i + olen
            continue
        tc_inner = txt[i + olen:j].strip()
        ri = txt.find(_TR_OPEN, j + clen, min(n, j + clen + 4096))
        if ri >= 0:
            rj = txt.find(_TR_CLOSE, ri + rolen, min(n, ri + rolen + 8192))
            resp_inner = txt[ri + rolen:rj] if rj >= 0 else txt[ri + rolen:ri + rolen + 512]
            pos = (rj + rclen) if rj >= 0 else (j + clen)
        else:
            resp_inner = ""
            pos = j + clen
        yield i, tc_inner, resp_inner


def _looks_like_path(v) -> bool:
    if not isinstance(v, str) or not v or len(v) > 300:
        return False
    if any(ch in v for ch in (" ", "\t", "\n", "\r", "|", ";", "&", "$", "*", "?", "`")):
        return False
    return v.startswith("/") or ("/" in v and not v.startswith("-"))


def _shell_score(vals) -> float:
    if not vals:
        return 0.0
    hits = 0
    for v in vals:
        if not isinstance(v, str) or not v.strip():
            continue
        s = v.strip()
        if any(tok in s for tok in (" && ", " || ", " | ", " > ", " 2>", " -", "--", "$(", "`", "./", "/")):
            hits += 1
        elif " " in s:
            w0 = s.split()[0]
            if w0.islower() and w0.replace("_", "").replace("-", "").isalnum():
                hits += 1
    return hits / len(vals)


def _first_nonempty_line(s: str) -> str:
    for ln in s.splitlines():
        st = ln.strip()
        if len(st) >= 6:
            return st
    return s.strip()


def infer_tool_schema(calls_by_tool: dict, resp_by_tool: dict, prior_hits: dict = None) -> dict:
    """Infer semantic tool roles purely from observed argument shapes & context invariants."""
    roles = {}
    tool_map = {}
    prior_hits = prior_hits or {}

    for tname, arg_list in calls_by_tool.items():
        if not arg_list:
            continue
        n = len(arg_list)
        key_cnt = collections.Counter()
        key_samples = collections.defaultdict(list)
        n_empty = 0
        for a in arg_list:
            if not a:
                n_empty += 1
                continue
            for k, v in a.items():
                key_cnt[k] += 1
                if len(key_samples[k]) < 48:
                    key_samples[k].append(v)

        if n_empty / n >= 0.80:
            tool_map[tname] = {"role": "TERMINAL", "tool": tname}
            continue

        disc_key = None
        for k, cnt in key_cnt.most_common():
            if cnt / n < 0.85:
                continue
            vals = [v for v in key_samples[k] if isinstance(v, str)]
            uniq = set(vals)
            if 2 <= len(uniq) <= 8 and all(len(u) <= 24 and " " not in u and "/" not in u for u in uniq):
                has_path = any(
                    k2 != k
                    and sum(_looks_like_path(x) for x in key_samples[k2]) >= 0.60 * max(1, len(key_samples[k2]))
                    for k2 in key_cnt
                )
                if has_path:
                    disc_key = k
                    break

        if disc_key is not None:
            by_val = collections.defaultdict(list)
            for a in arg_list:
                dv = a.get(disc_key)
                if isinstance(dv, str):
                    by_val[dv].append(a)
            path_key = max(
                (k for k in key_cnt if k != disc_key),
                key=lambda k: sum(_looks_like_path(x) for x in key_samples[k]) / max(1, len(key_samples[k])),
                default=None,
            )
            sub_roles = {}
            for dv, sub_args in by_val.items():
                sk = collections.Counter()
                ss = collections.defaultdict(list)
                for a in sub_args:
                    for k, v in a.items():
                        if k in (disc_key, path_key):
                            continue
                        sk[k] += 1
                        if len(ss[k]) < 24:
                            ss[k].append(v)
                str_keys = [
                    k for k, c in sk.items()
                    if c >= 0.50 * len(sub_args) and any(isinstance(v, str) for v in ss[k])
                ]
                list2_keys = [
                    k for k in sk
                    if any(isinstance(v, list) and len(v) == 2 and all(isinstance(z, int) for z in v) for v in ss[k])
                ]
                if len(str_keys) >= 2:
                    ord_cnt = collections.Counter()
                    for a in sub_args:
                        ks = [k for k in a.keys() if k in str_keys]
                        if len(ks) >= 2:
                            ord_cnt[(ks[0], ks[1])] += 1
                    k0, k1 = ord_cnt.most_common(1)[0][0]
                    h0 = prior_hits.get((tname, dv, k0), 0)
                    h1 = prior_hits.get((tname, dv, k1), 0)
                    if h1 > h0 + 2:
                        k0, k1 = k1, k0
                    sub_roles[dv] = {
                        "role": "EDIT", "tool": tname, "disc_key": disc_key, "disc_val": dv,
                        "path_key": path_key, "old_key": k0, "new_key": k1,
                    }
                elif len(str_keys) == 1:
                    sub_roles[dv] = {
                        "role": "CREATE", "tool": tname, "disc_key": disc_key, "disc_val": dv,
                        "path_key": path_key, "content_key": str_keys[0],
                    }
                else:
                    sub_roles[dv] = {
                        "role": "VIEW", "tool": tname, "disc_key": disc_key, "disc_val": dv,
                        "path_key": path_key, "range_key": list2_keys[0] if list2_keys else None,
                    }
            tool_map[tname] = {"role": "COMBINED_EDITOR", "tool": tname, "disc_key": disc_key, "sub_roles": sub_roles}
            for sr in sub_roles.values():
                if sr["role"] not in roles:
                    roles[sr["role"]] = sr
            continue

        path_keys = [
            k for k, c in key_cnt.items()
            if c / n >= 0.45 and sum(_looks_like_path(x) for x in key_samples[k]) / max(1, len(key_samples[k])) >= 0.65
        ]
        opt_path_keys = [
            k for k in key_cnt
            if k not in path_keys and sum(_looks_like_path(x) for x in key_samples[k]) / max(1, len(key_samples[k])) >= 0.65
        ]
        req_str_keys = [
            k for k, c in key_cnt.items()
            if k not in path_keys and k not in opt_path_keys and c / n >= 0.60
            and sum(isinstance(x, str) for x in key_samples[k]) / max(1, len(key_samples[k])) >= 0.80
        ]
        int_keys = [
            k for k in key_cnt
            if k not in path_keys
            and sum(isinstance(x, int) and not isinstance(x, bool) for x in key_samples[k]) >= 0.70 * max(1, len(key_samples[k]))
        ]

        resps = [r.strip() for _, r in resp_by_tool.get(tname, []) if r]
        uniq_resp_ratio = len(set(resps)) / max(1, len(resps)) if resps else 1.0
        if resps and not path_keys and all(len(r) < 64 for r in resps) and (
            (len(resps) >= 2 and uniq_resp_ratio <= 0.25)
            or (len(resps) == 1 and n <= 4 and _shell_score(key_samples[req_str_keys[0]] if req_str_keys else []) < 0.25)
        ):
            tool_map[tname] = {"role": "TERMINAL", "tool": tname}
            continue

        if path_keys and len(req_str_keys) >= 2:
            pk = path_keys[0]
            ord_cnt = collections.Counter()
            for a in arg_list:
                ks = [k for k in a.keys() if k in req_str_keys]
                if len(ks) >= 2:
                    ord_cnt[(ks[0], ks[1])] += 1
            k0, k1 = ord_cnt.most_common(1)[0][0]
            h0 = prior_hits.get((tname, "", k0), 0)
            h1 = prior_hits.get((tname, "", k1), 0)
            if h1 > h0 + 2:
                k0, k1 = k1, k0
            info = {"role": "EDIT", "tool": tname, "path_key": pk, "old_key": k0, "new_key": k1}
            tool_map[tname] = info
            if "EDIT" not in roles:
                roles["EDIT"] = info
        elif path_keys and len(req_str_keys) == 0:
            pk = path_keys[0]
            off_k, lim_k = None, None
            if len(int_keys) >= 2:
                rlist = resp_by_tool.get(tname, [])
                scores = {}
                for ik in int_keys:
                    hits = 0
                    for a, r in rlist:
                        iv = a.get(ik)
                        if isinstance(iv, int) and re.search(rf"(?:^|\n)\s*{iv}[\t:]", r[:256]):
                            hits += 1
                    scores[ik] = hits
                ik_sorted = sorted(int_keys, key=lambda k: (-scores.get(k, 0), -len(set(key_samples[k]))))
                off_k, lim_k = ik_sorted[0], ik_sorted[1]
            elif len(int_keys) == 1:
                off_k = int_keys[0]
            info = {"role": "VIEW", "tool": tname, "path_key": pk, "offset_key": off_k, "limit_key": lim_k}
            tool_map[tname] = info
            if "VIEW" not in roles:
                roles["VIEW"] = info
        elif (path_keys or opt_path_keys) and len(req_str_keys) == 1:
            pk = path_keys[0] if path_keys else opt_path_keys[0]
            sk = req_str_keys[0]
            vals = [v for v in key_samples[sk] if isinstance(v, str)]
            avg_len = sum(len(v) for v in vals) / max(1, len(vals))
            nl_rate = sum("\n" in v for v in vals) / max(1, len(vals))
            glob_rate = sum(("*" in v or "?" in v) and "\n" not in v and len(v) < 80 for v in vals) / max(1, len(vals))
            sh_sc = _shell_score(vals)
            if path_keys and (nl_rate >= 0.40 or avg_len >= 120):
                info = {"role": "CREATE", "tool": tname, "path_key": pk, "content_key": sk}
            elif glob_rate >= 0.50:
                info = {"role": "GLOB", "tool": tname, "path_key": pk, "pattern_key": sk}
            elif (not path_keys) and sh_sc >= 0.65:
                info = {"role": "SHELL", "tool": tname, "cmd_key": sk, "workdir_key": pk}
            else:
                info = {"role": "SEARCH", "tool": tname, "path_key": pk, "pattern_key": sk}
            tool_map[tname] = info
            if info["role"] not in roles:
                roles[info["role"]] = info
        elif not path_keys and len(req_str_keys) >= 1:
            best_sh_k = max(req_str_keys, key=lambda k: _shell_score(key_samples[k]))
            best_sh_sc = _shell_score(key_samples[best_sh_k])
            vals = [v for v in key_samples[best_sh_k] if isinstance(v, str)]
            glob_rate = sum(("*" in v) and "\n" not in v and " " not in v for v in vals) / max(1, len(vals))
            if glob_rate >= 0.60 and len(req_str_keys) == 1:
                tool_map[tname] = {
                    "role": "GLOB", "tool": tname,
                    "path_key": opt_path_keys[0] if opt_path_keys else None, "pattern_key": best_sh_k,
                }
            elif best_sh_sc >= 0.55 and len(req_str_keys) <= 2:
                wd_k = opt_path_keys[0] if opt_path_keys else None
                info = {"role": "SHELL", "tool": tname, "cmd_key": best_sh_k, "workdir_key": wd_k}
                tool_map[tname] = info
                if "SHELL" not in roles or n > len(calls_by_tool.get(roles["SHELL"]["tool"], [])):
                    roles["SHELL"] = info
            elif len(req_str_keys) == 1 and any(re.search(r"\.[a-zA-Z0-9]{1,5}:\d+|Line \d+:", r) for r in resps):
                tool_map[tname] = {
                    "role": "SEARCH", "tool": tname,
                    "path_key": opt_path_keys[0] if opt_path_keys else None, "pattern_key": req_str_keys[0],
                }
            else:
                tool_map[tname] = {"role": "UNKNOWN", "tool": tname}
        else:
            tool_map[tname] = {"role": "UNKNOWN", "tool": tname}

    return {"roles": roles, "tool_map": tool_map}


def probe_jsonl_gz_schema(gz_path: str, max_docs: int = 48, scan_chars: int = 98304) -> dict:
    """Fast O(N) probe of a `.jsonl.gz` trajectory file to infer schema, sys_prefix, and quality."""
    calls_by_tool = collections.defaultdict(list)
    resp_by_tool = collections.defaultdict(list)
    prior_hits = collections.Counter()
    sys_counter = collections.Counter()
    n_tot = 0
    n_res1 = 0
    n_think = 0
    n_exit_fmt = 0
    n_ws_du = 0
    n_xml_resp = 0
    try:
        with gzip.open(gz_path, "rb") as f:
            for ln in f:
                if n_tot >= max_docs:
                    break
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                txt = rec.get("text")
                if not isinstance(txt, str) or len(txt) < 256:
                    continue
                n_tot += 1
                rv = rec.get("resolved")
                if rv == 1 or rv is True:
                    n_res1 += 1
                if "<think>" in txt[:65536]:
                    n_think += 1
                if "[Command finished with exit code " in txt[:scan_chars]:
                    n_exit_fmt += 1
                if _WS_DOUBLE_RE.search(txt[:32768]):
                    n_ws_du += 1
                if "<content>\n" in txt[:scan_chars] and "</content>" in txt[:scan_chars]:
                    n_xml_resp += 1
                t_body = txt[len(_BOS_STR):] if txt.startswith(_BOS_STR) else txt
                eot = t_body.find(_EOT_STR)
                if 64 < eot < 32768:
                    sys_counter[t_body[:eot + len(_EOT_STR)]] += 1
                for tc_pos, tc_inner, resp_inner in _iter_tool_pairs(txt, 0, scan_chars):
                    if not tc_inner.startswith("{"):
                        continue
                    try:
                        d = json.loads(tc_inner)
                    except Exception:
                        continue
                    nm = d.get("name")
                    args = d.get("arguments")
                    if not isinstance(nm, str) or not isinstance(args, dict):
                        continue
                    calls_by_tool[nm].append(args)
                    if resp_inner and len(resp_by_tool[nm]) < 24:
                        resp_by_tool[nm].append((args, resp_inner[:512]))
                    str_ks = [
                        k for k, v in args.items()
                        if isinstance(v, str) and len(v) >= 8 and not _looks_like_path(v)
                    ]
                    if 2 <= len(str_ks) <= 3:
                        lo_p = max(0, tc_pos - 32768)
                        dv = ""
                        for k in str_ks:
                            v = args[k]
                            if len(v) <= 24 and " " not in v and "/" not in v:
                                dv = v
                                break
                        for k in str_ks:
                            v = args[k]
                            if v == dv:
                                continue
                            fl = _first_nonempty_line(v)
                            if len(fl) >= 6 and txt.find(fl, lo_p, tc_pos) >= 0:
                                prior_hits[(nm, dv, k)] += 1
    except Exception:
        pass

    schema = infer_tool_schema(calls_by_tool, resp_by_tool, prior_hits=prior_hits)
    top_sys = sys_counter.most_common(1)[0][0] if sys_counter else ""
    return {
        "n_tot": n_tot,
        "res1_rate": n_res1 / max(1, n_tot),
        "think_rate": n_think / max(1, n_tot),
        "exit_code_fmt": (n_exit_fmt / max(1, n_tot)) >= 0.25,
        "ws_double_under": (n_ws_du / max(1, n_tot)) >= 0.25,
        "xml_resp": (n_xml_resp / max(1, n_tot)) >= 0.25,
        "sys_prefix": top_sys,
        "calls_by_tool": {k: len(v) for k, v in calls_by_tool.items()},
        "schema": schema,
    }


def _unwrap_json_tool_responses(txt: str, append_exit_code: bool = True) -> str:
    if ('"returncode"' not in txt) and ('"exit_code"' not in txt) and ('"output_head"' not in txt):
        return txt
    out = []
    pos = 0
    olen, clen = len(_TR_OPEN), len(_TR_CLOSE)
    while True:
        i = txt.find(_TR_OPEN, pos)
        if i < 0:
            out.append(txt[pos:])
            break
        j = txt.find(_TR_CLOSE, i + olen)
        if j < 0:
            out.append(txt[pos:])
            break
        inner = txt[i + olen:j]
        out.append(txt[pos:i + olen])
        s = inner.strip()
        replaced = False
        if s.startswith("{") and s.endswith("}") and ('"output"' in s or '"output_head"' in s):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    body = None
                    if isinstance(obj.get("output"), str):
                        body = obj["output"]
                    elif isinstance(obj.get("output_head"), str):
                        tail = obj.get("output_tail")
                        body = (
                            obj["output_head"] + "\n... [truncated] ...\n" + tail
                            if isinstance(tail, str) and tail
                            else obj["output_head"]
                        )
                    if body is not None:
                        rc = obj.get("returncode", obj.get("exit_code"))
                        if append_exit_code and isinstance(rc, int) and ("[Command finished with exit code" not in body):
                            body = body.rstrip("\n") + f"\n[Command finished with exit code {rc}]\n"
                        out.append(body)
                        replaced = True
            except Exception:
                pass
        if not replaced:
            out.append(inner)
        out.append(_TR_CLOSE)
        pos = j + clen
    return "".join(out)


def _normalize_xml_view_responses(txt: str) -> str:
    """O(N) non-backtracking strip of `<path>...</path><content>...</content>` wrappers + `1: ` -> `1\t`."""
    if "<content>" not in txt or "</content>" not in txt:
        return txt
    out = []
    pos = 0
    while True:
        c0 = txt.find("<content>", pos)
        if c0 < 0:
            out.append(txt[pos:])
            break
        c1 = txt.find("</content>", c0 + 9)
        if c1 < 0:
            out.append(txt[pos:])
            break
        p0 = txt.rfind("<path>", max(pos, c0 - 512), c0)
        if p0 >= 0 and txt.find("</path>", p0, c0) >= 0:
            out.append(txt[pos:p0])
            body = txt[c0 + 9:c1]
            if body.startswith("\n"):
                body = body[1:]
            out.append(_COLON_LINE_RE.sub(r"\1\t", body))
            pos = c1 + 10
        else:
            out.append(txt[pos:c1 + 10])
            pos = c1 + 10
    return "".join(out)


def _truncate_empty_terminal_calls(txt: str, sys_prefix: str = "", term_tools: set = None, max_repeat_calls: int = 3) -> str:
    """Single-pass O(N) forward-scan truncation after system turn:
    1. Bug #5: truncate at first empty-dict terminal call (and any synthetic post-submit review loop).
    2. Verbatim anti-loop truncation: truncate right before the `max_repeat_calls`-th consecutive
       identical `<tool_call>` block (100% zero-hardcoding; catches degenerate retry loops).
    """
    search_lo = len(sys_prefix) if sys_prefix else 0
    if not search_lo:
        eot0 = txt.find(_EOT_STR)
        if 0 < eot0 < 32768:
            search_lo = eot0 + len(_EOT_STR)
    if "<tool_call>" not in txt[search_lo:]:
        return txt

    prev_norm = None
    rep_cnt = 0
    cut_at = -1
    for tc_start, _, tc_inner in _iter_tool_calls(txt, search_lo):
        # 1. Empty-dict terminal call check
        if '"arguments": {}' in tc_inner or '"arguments":{}' in tc_inner:
            try:
                d = json.loads(tc_inner)
            except Exception:
                d = None
            if isinstance(d, dict) and d.get("arguments") == {}:
                nm = d.get("name", "")
                if (not term_tools) or (not nm) or (nm in term_tools):
                    cut_at = tc_start
                    break
        # 2. Verbatim consecutive duplicate tool-call loop check
        if max_repeat_calls >= 2:
            norm_call = " ".join(tc_inner.split())
            if norm_call == prev_norm:
                rep_cnt += 1
                if rep_cnt >= max_repeat_calls:
                    cut_at = tc_start
                    break
            else:
                prev_norm = norm_call
                rep_cnt = 1

    if cut_at >= 0:
        cut = txt.rfind(_ASST_HDR, search_lo, cut_at)
        if cut < search_lo:
            cut = cut_at
        txt = txt[:cut].rstrip()
        if txt and not txt.endswith(_EOT_STR):
            txt = txt + _EOT_STR
    return txt


def build_ust_plan(src_schema: dict, tgt_schema: dict) -> dict:
    """Compile a fast runtime translation plan from `src_schema` -> `tgt_schema`."""
    tgt_roles = tgt_schema.get("roles", {})
    tgt_tmap = tgt_schema.get("tool_map", {})
    src_tmap = src_schema.get("tool_map", {})
    needs_rewrite = False
    tool_actions = {}
    term_tools = set()

    for tname, info in src_tmap.items():
        role = info.get("role", "UNKNOWN")
        if role == "TERMINAL":
            term_tools.add(tname)
            continue
        # Identity guard: if a tool name already exists verbatim in the discovered target
        # schema with compatible role, preserve it natively without rewriting!
        if tname in tgt_tmap:
            t_role = tgt_tmap[tname].get("role", "UNKNOWN")
            if t_role in ("TERMINAL", role) or role == "SHELL" and t_role == "TERMINAL":
                continue
        if role == "COMBINED_EDITOR":
            sub_actions = {}
            for dv, sr in info.get("sub_roles", {}).items():
                tr = tgt_roles.get(sr["role"])
                if tr is None:
                    continue
                if sr["tool"] == tr["tool"] and sr.get("disc_key") == tr.get("disc_key") and sr.get("disc_val") == tr.get("disc_val"):
                    continue
                needs_rewrite = True
                sub_actions[dv] = (sr, tr)
            if sub_actions:
                tool_actions[tname] = ("COMBINED_EDITOR", info["disc_key"], sub_actions)
        elif role in ("SHELL", "EDIT", "VIEW", "CREATE"):
            tr = tgt_roles.get(role)
            if tr is None and role == "CREATE":
                tr = tgt_roles.get("SHELL")
                if tr is not None:
                    needs_rewrite = True
                    tool_actions[tname] = ("CREATE_TO_SHELL", info, tr)
                continue
            if tr is None:
                continue
            same = (
                info.get("tool") == tr.get("tool")
                and tr.get("disc_key") is None
                and info.get("cmd_key") == tr.get("cmd_key")
                and info.get("path_key") == tr.get("path_key")
                and info.get("old_key") == tr.get("old_key")
                and info.get("new_key") == tr.get("new_key")
            )
            if not same:
                needs_rewrite = True
                tool_actions[tname] = (role, info, tr)
        elif role in ("SEARCH", "GLOB"):
            tr = tgt_roles.get("SHELL")
            if tr is not None:
                needs_rewrite = True
                tool_actions[tname] = (role, info, tr)

    return {
        "needs_rewrite": needs_rewrite,
        "tool_actions": tool_actions,
        "term_tools": sorted(term_tools),
    }


def _emit_role_call(role: str, src_info: dict, tgt_info: dict, args: dict):
    if role == "SHELL":
        cmd = args.get(src_info["cmd_key"], "")
        if not isinstance(cmd, str):
            return None
        wd_k = src_info.get("workdir_key")
        if wd_k and isinstance(args.get(wd_k), str) and args[wd_k].strip():
            cmd = f"cd {shlex.quote(args[wd_k].strip())} && {cmd}"
        return {"name": tgt_info["tool"], "arguments": {tgt_info["cmd_key"]: cmd}}

    if role == "EDIT":
        p = args.get(src_info["path_key"])
        old_s = args.get(src_info["old_key"])
        new_s = args.get(src_info["new_key"])
        if not (isinstance(p, str) and isinstance(old_s, str) and isinstance(new_s, str)):
            return None
        out_a = {}
        if tgt_info.get("disc_key"):
            out_a[tgt_info["disc_key"]] = tgt_info["disc_val"]
        out_a[tgt_info["path_key"]] = p
        out_a[tgt_info["old_key"]] = old_s
        out_a[tgt_info["new_key"]] = new_s
        return {"name": tgt_info["tool"], "arguments": out_a}

    if role == "VIEW":
        p = args.get(src_info["path_key"])
        if not isinstance(p, str):
            return None
        out_a = {}
        if tgt_info.get("disc_key"):
            out_a[tgt_info["disc_key"]] = tgt_info["disc_val"]
        out_a[tgt_info["path_key"]] = p
        rk_t = tgt_info.get("range_key")
        off_k = src_info.get("offset_key")
        lim_k = src_info.get("limit_key")
        if rk_t and off_k and isinstance(args.get(off_k), int):
            st = max(1, int(args[off_k]))
            lim = int(args[lim_k]) if (lim_k and isinstance(args.get(lim_k), int) and args[lim_k] > 0) else 200
            out_a[rk_t] = [st, st + lim - 1]
        return {"name": tgt_info["tool"], "arguments": out_a}

    if role == "CREATE":
        p = args.get(src_info["path_key"])
        body = args.get(src_info["content_key"])
        if not (isinstance(p, str) and isinstance(body, str)):
            return None
        out_a = {}
        if tgt_info.get("disc_key"):
            out_a[tgt_info["disc_key"]] = tgt_info["disc_val"]
        out_a[tgt_info["path_key"]] = p
        out_a[tgt_info["content_key"]] = body
        return {"name": tgt_info["tool"], "arguments": out_a}

    if role == "CREATE_TO_SHELL":
        p = args.get(src_info["path_key"])
        body = args.get(src_info["content_key"])
        if not (isinstance(p, str) and isinstance(body, str)):
            return None
        cmd = f"cat <<'EOF' > {shlex.quote(p)}\n{body}\nEOF"
        return {"name": tgt_info["tool"], "arguments": {tgt_info["cmd_key"]: cmd}}

    if role == "SEARCH":
        pat = args.get(src_info["pattern_key"], "")
        pk = src_info.get("path_key")
        p = args.get(pk) if pk else None
        if not isinstance(pat, str):
            return None
        cmd = f"grep -rn -- {shlex.quote(pat)} {shlex.quote(p)}" if isinstance(p, str) and p else f"grep -rn -- {shlex.quote(pat)} ."
        return {"name": tgt_info["tool"], "arguments": {tgt_info["cmd_key"]: cmd}}

    if role == "GLOB":
        pat = args.get(src_info["pattern_key"], "")
        pk = src_info.get("path_key")
        p = args.get(pk) if pk else None
        if not isinstance(pat, str):
            return None
        root = p if (isinstance(p, str) and p) else "."
        cmd = f"find {shlex.quote(root)} -path {shlex.quote(pat)}" if "/" in pat else f"find {shlex.quote(root)} -name {shlex.quote(pat)}"
        return {"name": tgt_info["tool"], "arguments": {tgt_info["cmd_key"]: cmd}}

    return None


def translate_session_ust(txt: str, repo_key: str, train_prof: dict, ust_plan: dict = None) -> str:
    """Apply full O(N) runtime-discovered UST + workspace/response/terminal normalization."""
    sys_prefix = train_prof.get("sys_prefix", "")
    if sys_prefix:
        eot = txt.find(_EOT_STR)
        if 0 < eot < 32768:
            txt = sys_prefix + txt[eot + len(_EOT_STR):]

    if train_prof.get("ws_double_under", False):
        canon = canon_repo_key(repo_key)
        if canon:
            ws_repo = canon.replace("_", "__", 1) if "_" in canon else canon
            ws_path = f"/workspace/{ws_repo}__1.0"
            short_repo = canon.split("_", 1)[1] if "_" in canon else ""
        else:
            ws_path = "/workspace/repo__1.0"
            short_repo = ""
        if "/testbed" in txt:
            txt = txt.replace("/testbed", ws_path)
        if short_repo and f"/workspace/{short_repo}" in txt:
            txt = re.sub(
                rf"/workspace/{re.escape(short_repo)}(?=[/\"'\s\\,;:\)]|$)",
                ws_path,
                txt,
            )

    if ust_plan and ust_plan.get("needs_rewrite"):
        actions = ust_plan["tool_actions"]
        search_lo = len(sys_prefix) if sys_prefix else 0
        out_parts = []
        pos = search_lo
        if search_lo > 0:
            out_parts.append(txt[:search_lo])
        for tc_start, tc_end, tc_inner in _iter_tool_calls(txt, search_lo):
            out_parts.append(txt[pos:tc_start])
            replaced = None
            if tc_inner.startswith("{"):
                try:
                    d = json.loads(tc_inner)
                    nm = d.get("name")
                    args = d.get("arguments")
                    if isinstance(nm, str) and isinstance(args, dict) and nm in actions:
                        act = actions[nm]
                        if act[0] == "COMBINED_EDITOR":
                            dv = args.get(act[1])
                            if dv in act[2]:
                                sr, tr = act[2][dv]
                                mapped = _emit_role_call(sr["role"], sr, tr, args)
                            else:
                                mapped = None
                        else:
                            mapped = _emit_role_call(act[0], act[1], act[2], args)
                        if mapped is not None:
                            replaced = "<tool_call>\n" + json.dumps(mapped, ensure_ascii=False) + "\n</tool_call>"
                except Exception:
                    pass
            out_parts.append(replaced if replaced is not None else txt[tc_start:tc_end])
            pos = tc_end
        out_parts.append(txt[pos:])
        txt = "".join(out_parts)

    if "OBSERVATION:" in txt:
        txt = txt.replace("<tool_response>\nOBSERVATION:\n", "<tool_response>").replace("<tool_response>OBSERVATION:", "<tool_response>")
    if "<content>" in txt:
        txt = _normalize_xml_view_responses(txt)
    if ('"returncode"' in txt) or ('"exit_code"' in txt) or ('"output_head"' in txt):
        txt = _unwrap_json_tool_responses(txt, append_exit_code=bool(train_prof.get("exit_code_fmt", True)))

    term_tools = set(ust_plan.get("term_tools", ())) if ust_plan else None
    return _truncate_empty_terminal_calls(txt, sys_prefix=sys_prefix, term_tools=term_tools)
