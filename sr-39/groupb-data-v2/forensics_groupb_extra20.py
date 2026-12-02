#!/usr/bin/env python3
"""
Group B Data-Efficiency Forensics across /data/train and ALL 20 subsets of /data/train/extra/.
Zero /data/dev reads. Measures:
1. Exact current discover_extra_sources_auto() selection & weights.
2. Per-subset & resolved-vs-failed metrics on /data/train and all 20 extra subsets:
   - <think> rate, <tool_call> rate, top tool names, args byte fraction
   - Verbatim repeated tool-call loop fraction (agent stuck-in-loop noise!)
   - Language distribution (python vs other)
   - Hashed 3-gram DSIR log-likelihood ratio against /data/train tool_args (train-only!)
"""
import collections
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, "/workspace/exp16_inkling2_1pass_groupb_nextt")
import extra_streamer as ES

RE_TC = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
RE_NAME = re.compile(r'"name"\s*:\s*"([^"]+)"')
RE_ARGS = re.compile(r'"arguments"\s*:\s*(\{.*\})', re.DOTALL)
RE_TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,31}|[0-9]+|[^\sA-Za-z0-9_]")

HASH_B = 16384


def hash_ngrams(text: str, max_toks: int = 2000):
    toks = RE_TOK.findall(text)[:max_toks]
    if len(toks) < 2:
        return []
    out = []
    for i in range(len(toks) - 1):
        h2 = int.from_bytes(hashlib.blake2b((toks[i] + "\x01" + toks[i + 1]).encode("utf-8", "ignore"), digest_size=4).digest(), "little") % HASH_B
        out.append(h2)
    return out


def analyze_jsonl_gz(path: str, max_docs: int = 300, step: int = 1):
    docs = []
    with gzip.open(path, "rb") as f:
        for idx, raw in enumerate(f):
            if idx % step != 0:
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            docs.append(obj)
            if len(docs) >= max_docs:
                break
    return docs


def summarize_docs(docs, ref_logp=None, bg_logp=None):
    n = len(docs)
    if n == 0:
        return {}
    think_n = 0
    tc_doc_n = 0
    res_counts = collections.Counter()
    lang_counts = collections.Counter()
    tool_counts = collections.Counter()
    tot_chars = 0
    tot_args_chars = 0
    tot_tc = 0
    tot_dup_tc = 0
    dsir_scores = []
    gram_counts = np.zeros(HASH_B, dtype=np.float64)

    for obj in docs:
        txt = obj.get("text") or ""
        tot_chars += len(txt)
        rv = obj.get("resolved")
        res_counts[int(rv) if rv is not None else -1] += 1
        lang_counts[str(obj.get("language") or "?").lower()] += 1
        if "<think>" in txt:
            think_n += 1
        tcs = RE_TC.findall(txt)
        if tcs:
            tc_doc_n += 1
        seen_tc = set()
        args_buf = []
        for tc in tcs:
            tot_tc += 1
            tc_s = tc.strip()
            if tc_s in seen_tc:
                tot_dup_tc += 1
            else:
                seen_tc.add(tc_s)
            mn = RE_NAME.search(tc_s)
            if mn:
                tool_counts[mn.group(1)] += 1
            ma = RE_ARGS.search(tc_s)
            if ma:
                a = ma.group(1)
                tot_args_chars += len(a)
                args_buf.append(a)
        if args_buf:
            gs = hash_ngrams("\n".join(args_buf), max_toks=1200)
            if gs:
                np.add.at(gram_counts, gs, 1.0)
                if ref_logp is not None and bg_logp is not None:
                    dsir_scores.append(float((ref_logp[gs] - bg_logp[gs]).mean()))

    top_tools = ",".join(f"{k}:{v}" for k, v in tool_counts.most_common(3))
    py_frac = lang_counts.get("python", 0) / max(1, n)
    res1_frac = res_counts.get(1, 0) / max(1, n)
    return {
        "n": n,
        "avg_kb": tot_chars / max(1, n) / 1024.0,
        "think": think_n / n,
        "tc_doc": tc_doc_n / n,
        "args_pct": 100.0 * tot_args_chars / max(1, tot_chars),
        "dup_tc_pct": 100.0 * tot_dup_tc / max(1, tot_tc),
        "py_pct": 100.0 * py_frac,
        "res1_pct": 100.0 * res1_frac,
        "dsir_llr": float(np.mean(dsir_scores)) if dsir_scores else float("nan"),
        "top_tools": top_tools,
        "gram_counts": gram_counts,
    }


def main():
    t0 = time.perf_counter()
    print("=== 1. Current extra_streamer.discover_extra_sources_auto() ===")
    auto_srcs = ES.discover_extra_sources_auto("/data/train/extra", "/data/train")
    for s in auto_srcs:
        print(" ", s)

    print("\n=== 2. Building /data/train tool-args 2-gram reference (train-only, 0 /data/dev reads) ===")
    prim_docs = analyze_jsonl_gz("/data/train/sessions.jsonl.gz", max_docs=600, step=10)
    prim_res1 = [d for d in prim_docs if int(d.get("resolved", -1)) == 1]
    prim_res0 = [d for d in prim_docs if int(d.get("resolved", -1)) == 0]
    p_all = summarize_docs(prim_docs)
    ref_counts = p_all["gram_counts"]

    # Collect all 20 extra subsets (sample 200 docs each, strided by 5 to reduce file-order sort bias)
    extra_root = "/data/train/extra"
    subsets = sorted(d for d in os.listdir(extra_root) if os.path.isfile(os.path.join(extra_root, d, "sessions.jsonl.gz")))
    sub_docs = {}
    bg_counts = np.zeros(HASH_B, dtype=np.float64)
    for sub in subsets:
        docs = analyze_jsonl_gz(os.path.join(extra_root, sub, "sessions.jsonl.gz"), max_docs=180, step=5)
        sub_docs[sub] = docs
        s_tmp = summarize_docs(docs)
        if "gram_counts" in s_tmp:
            bg_counts += s_tmp["gram_counts"]

    # Compute smoothed log-probabilities for DSIR LLR = E_doc[log P_train(g) - log P_extra_bg(g)]
    ref_p = (ref_counts + 1.0) / (ref_counts.sum() + HASH_B)
    bg_p = (bg_counts + 1.0) / (bg_counts.sum() + HASH_B)
    ref_logp = np.log(ref_p)
    bg_logp = np.log(bg_p)

    print("\n=== 3. Quantitative Forensics: /data/train (all / res=1 / res=0) + ALL 20 /data/train/extra subsets ===")
    hdr = f"{'subset':10s} | {'avgKB':6s} | {'think':5s} | {'args%':5s} | {'dupTC%':6s} | {'py%':5s} | {'res1%':5s} | {'DSIR_LLR':8s} | top_tools"
    print(hdr)
    print("-" * len(hdr) + "-" * 30)

    for name, dlist in [("TRAIN_ALL", prim_docs), ("TRAIN_r1", prim_res1), ("TRAIN_r0", prim_res0)]:
        st = summarize_docs(dlist, ref_logp, bg_logp)
        print(
            f"{name:10s} | {st['avg_kb']:6.1f} | {st['think']:5.2f} | {st['args_pct']:5.2f} | "
            f"{st['dup_tc_pct']:6.2f} | {st['py_pct']:5.1f} | {st['res1_pct']:5.1f} | "
            f"{st['dsir_llr']:+8.4f} | {st['top_tools']}"
        )
    print("-" * len(hdr) + "-" * 30)

    rows = []
    for sub in subsets:
        st = summarize_docs(sub_docs[sub], ref_logp, bg_logp)
        rows.append((sub, st))
        print(
            f"{sub:10s} | {st['avg_kb']:6.1f} | {st['think']:5.2f} | {st['args_pct']:5.2f} | "
            f"{st['dup_tc_pct']:6.2f} | {st['py_pct']:5.1f} | {st['res1_pct']:5.1f} | "
            f"{st['dsir_llr']:+8.4f} | {st['top_tools']}"
        )

    print(f"\n[forensics] completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
