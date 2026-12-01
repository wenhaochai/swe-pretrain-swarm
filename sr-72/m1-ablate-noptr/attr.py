"""Per-token attribution of tool-argument bits on held-out *train* sessions (sr-72).

Run inside train.py after the weights are saved; never touches /data/dev. Every scored argument character gets
categories (tool/field, bash command kind, copied-or-novel, distance to the copy source, value head, session position);
the bits of a token go to the categories of its last character (the judge's rule), the bytes to each character.
Windows and bits are the judge's own (nanotb.bpb.token_bits) at several window caps.
"""
import bisect
import collections
import json
import re

import numpy as np
import torch

from nanotb import bpb as NB
from nanotb.score import assistant_spans, tool_call_spans

CALL_RE = re.compile(r"<tool_call>\n\{\"name\": \"([^\"]*)\", \"arguments\": (.*?)\}\n</tool_call>", re.S)
K = 32           # a character is "copied" if it lies in a K-char substring that starts earlier in the session
HEAD = 4         # first HEAD characters of each argument value
_DEC = json.JSONDecoder()


def _bash_kind(cmd):
    c = cmd.lstrip()
    c = re.sub(r"^cd\s+\S+\s*(&&|;)\s*", "", c)
    w = re.match(r"[A-Za-z0-9_./-]+", c)
    w = w.group(0).rsplit("/", 1)[-1] if w else ""
    if w.startswith("python"):
        return "python-c" if re.match(r"python[0-9.]*\s+-c", c) else ("python-heredoc" if "<<" in c[:80] else "python")
    if w in ("grep", "cat", "find", "sed", "ls", "git", "pytest", "cd", "rg", "head", "tail", "pip", "echo"):
        return w
    return "other"


def _fields(text, a, b, tool):
    """[(lo, hi, label)] character ranges of each argument value inside the args JSON text[a:b]; the rest is syntax."""
    out = []
    try:
        obj = json.loads(text[a:b])
    except Exception:
        return out, tool
    sub = obj.get("command") if tool == "str_replace_editor" and isinstance(obj, dict) else None
    tl = tool + (":" + sub if isinstance(sub, str) else "")
    i = a
    if text[i] != "{":
        return out, tl
    i += 1
    while i < b:
        while i < b and text[i] in " ,\n":
            i += 1
        if i >= b or text[i] == "}":
            break
        try:
            key, j = _DEC.raw_decode(text, i)
            while text[j] in " :":
                j += 1
            _, e = _DEC.raw_decode(text, j)
        except (ValueError, IndexError):
            break
        lab = tl + "." + str(key)
        if tool == "execute_bash" and key == "command" and isinstance(obj.get("command"), str):
            lab += "/" + _bash_kind(obj["command"])
        out.append((j, e, lab))
        i = e
    return out, tl


def classify(text):
    """Per scored argument character: dict of label arrays; plus the list of (a, b) args spans."""
    spans = assistant_spans(text)
    calls = [m for s, e in tool_call_spans(text, spans) for m in CALL_RE.finditer(text, s, e)]
    n = len(text)
    field = {}                                 # char -> label
    head = np.zeros(n, bool)
    in_args = np.zeros(n, bool)
    for m in calls:
        a, b = m.span(2)
        in_args[a:b] = True
        flds, tl = _fields(text, a, b, m.group(1))
        for p in range(a, b):
            field[p] = tl + ".$syntax"
        for lo, hi, lab in flds:
            for p in range(lo, hi):
                field[p] = lab
            head[lo:min(hi, lo + 1 + HEAD)] = True   # opening quote + first HEAD chars
    # copy detection: K-gram occurrence lists over the whole session
    occ = collections.defaultdict(list)
    for p in range(0, n - K + 1):
        occ[text[p:p + K]].append(p)
    cdist = np.full(n, -1, np.int64)           # char distance to the nearest earlier source of a covering K-gram
    for p in np.flatnonzero(in_args):
        if p + K > n or not in_args[p + K - 1]:
            continue
        lst = occ.get(text[p:p + K])
        if not lst or lst[0] >= p:
            continue
        src = lst[bisect.bisect_left(lst, p) - 1]
        d = p - src
        seg = cdist[p:p + K]
        upd = (seg < 0) | (seg > d)
        seg[upd] = d
    return in_args, field, head, cdist


def _dist_bucket(td):
    if td < 0:
        return "novel"
    for lim, lab in ((256, "<256"), (2048, "256-2K"), (8192, "2K-8K"), (16384, "8K-16K"), (32768, "16K-32K")):
        if td < lim:
            return lab
    return ">32K"


def _pos_bucket(t):
    for lim, lab in ((4096, "<4K"), (16384, "4K-16K"), (32768, "16K-32K"), (65536, "32K-64K")):
        if t < lim:
            return lab
    return ">64K"


def attribute(Mo, texts, device, windows=(32768, 8192)):
    """Returns {window: {table: {label: [bits, bytes, tokens]}}} summed over texts."""
    res = {w: collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0, 0])) for w in windows}
    for text in texts:
        if not text.startswith("<|begin_of_text|>"):
            text = "<|begin_of_text|>" + text
        ids = Mo.tokenize(text)
        off = np.asarray(Mo.token_offsets(text), np.int64).reshape(-1, 2)
        in_args, field, head, cdist = classify(text)
        nb = np.array([len(ch.encode("utf-8")) for ch in text], np.int64)
        last = np.maximum(off[:, 1] - 1, off[:, 0])
        tok_of_char = np.zeros(len(text), np.int64)
        for t, (s, e) in enumerate(off):
            tok_of_char[s:e] = t
        bits_w = {w: NB.token_bits(Mo, ids, device, max_window=w) for w in windows}
        # character labels -> bytes; token labels (last char) -> bits
        args_chars = np.flatnonzero(in_args)
        def labels(p):
            d = cdist[p]
            td = -1 if d < 0 else int(tok_of_char[p] - tok_of_char[p - d])
            cp = "copy" if d >= 0 else "novel"
            f = field.get(int(p), "?")
            return {
                "all": "args",
                "field": f,
                "copy": cp,
                "field_x_copy": f.split("/")[0] + "|" + cp,
                "dist": _dist_bucket(td),
                "head": ("head|" if head[p] else "body|") + cp,
                "pos": _pos_bucket(int(tok_of_char[p])),
            }
        for p in args_chars:
            lab = labels(p)
            for w in windows:
                for tb, l in lab.items():
                    res[w][tb][l][1] += int(nb[p])
        targ = np.flatnonzero(in_args[last] & (off[:, 1] > off[:, 0]))
        for t in targ:
            lab = labels(int(last[t]))
            for w in windows:
                b = bits_w[w][t]
                if not np.isfinite(b):
                    continue
                for tb, l in lab.items():
                    r = res[w][tb][l]
                    r[0] += float(b)
                    r[2] += 1
    return {w: {tb: {l: list(v) for l, v in d.items()} for tb, d in res[w].items()} for w in res}


def merge(parts):
    out = {}
    for part in parts:
        for w, tabs in part.items():
            for tb, d in tabs.items():
                for l, v in d.items():
                    r = out.setdefault(w, {}).setdefault(tb, {}).setdefault(l, [0.0, 0, 0])
                    for i in range(3):
                        r[i] += v[i]
    return out


def report(res, n_docs, prefix="[attr]", brief=False):
    lines = []
    ws = sorted(res, reverse=True)
    w0 = ws[0]
    tot_b = res[w0]["all"]["args"][1]
    lines.append(f"{prefix} docs={n_docs} arg_bytes={tot_b} " + " ".join(
        f"bpb@{w}={res[w]['all']['args'][0] / max(1, res[w]['all']['args'][1]):.4f}" for w in ws))
    for tb in (("copy", "field") if brief else ("copy", "dist", "head", "pos", "field_x_copy", "field")):
        d = res[w0].get(tb, {})
        rows = sorted(d.items(), key=lambda kv: -kv[1][0])
        for l, (bits, byts, nt) in rows[:{"field": 18, "field_x_copy": 12}.get(tb, 24)]:
            if byts < 0.002 * tot_b and tb == "field":
                continue
            alt = " ".join(f"@{w}={res[w][tb].get(l, [0, 1])[0] / max(1, byts):.3f}" for w in ws[1:])
            lines.append(f"{prefix} {tb:12s} {l[:44]:44s} byte%={100 * byts / max(1, tot_b):5.1f} "
                         f"bit%={100 * bits / max(1e-9, res[w0]['all']['args'][0]):5.1f} "
                         f"bpb={bits / max(1, byts):.3f} B/tok={byts / max(1, nt):.2f} {alt}")
    return "\n".join(lines)
