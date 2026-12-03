"""Build repo-disjoint `<think>`-wrapped native OpenHands extra pools (`b2`, `b5`, resolved=1)
matching `bench_cache/bench_data.pkl` (0% overlap with `val_docs`, ZERO `/data/dev` access).

Zero-hardcoding normalization rule (`normalize_think_wrap`):
  When `target_sig["think_rate"] >= 0.5` and a native-schema subset has `think_rate < 0.25`,
  wrap any assistant pre-`<tool_call>` reasoning prose in `<think>\n...\n</think>\n` so the
  turn-transition format (`</think>\n<tool_call>\n{...}`) matches the target harness.
"""

import hashlib
import pickle
import re
import sys
import time
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np

sys.path.insert(0, "/workspace/group_b_phase3")
import prep_bench_data as pbd
import split_tool_norm as stn

_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_TC_OPEN = "<tool_call>"


def normalize_think_wrap(text: str) -> str:
    """Wrap non-`<think>` assistant pre-`<tool_call>` prose in `<think>\\n...\\n</think>\\n`."""
    if "<think>" in text:
        return text
    parts = text.split(_ASST_HDR)
    if len(parts) <= 1:
        return text
    out = [parts[0]]
    for seg in parts[1:]:
        p_tc = seg.find(_TC_OPEN)
        if p_tc < 0:
            out.append(_ASST_HDR + seg)
            continue
        pre = seg[:p_tc].strip()
        rest = seg[p_tc:]
        if pre:
            out.append(f"{_ASST_HDR}\n<think>\n{pre}\n</think>\n{rest}")
        else:
            out.append(f"{_ASST_HDR}\n<think>\n\n</think>\n{rest}")
    return "".join(out)


def main():
    t0 = time.time()
    out_dir = pbd.OUT_DIR
    tok = Tokenizer.from_file(str(out_dir / "tokenizer.json"))

    # Reconstruct exact val_repo_set & psig from the same primary slice as prep_bench_data.py
    prim_all = pbd.read_docs("/data/train/sessions.jsonl.gz", max_keep=320, res_filter="any", stride=2)
    by_repo = {}
    for d in prim_all:
        by_repo.setdefault(d["repo"], []).append(d)
    repos_sorted = sorted(by_repo.keys())
    val_repos = {r for r in repos_sorted if int(hashlib.sha1(r.encode()).hexdigest()[:4], 16) % 4 == 0}
    train_docs = [d for r in repos_sorted if r not in val_repos for d in by_repo[r]][:28]
    val_docs = [d for r in repos_sorted if r in val_repos for d in by_repo[r] if d["resolved"] == 1][:40]
    val_repo_set = {d["repo"] for d in val_docs}
    psig = stn.extract_primary_signature([d["text"] for d in train_docs], res_labeled_frac=1.0)

    pools_tw = {}
    for sub, per_sub in (("b5", 36), ("b2", 36)):
        gz = f"/data/train/extra/{sub}/sessions.jsonl.gz"
        docs = pbd.read_docs(gz, max_keep=180, res_filter="res1", exclude_repos=val_repo_set, stride=2)[:per_sub]
        spec = stn.discover_subset_spec([d["text"] for d in docs[:40]], psig, 1.0)
        enc_list = []
        for i, d in enumerate(docs):
            t = stn.normalize_trajectory(d["text"], spec, psig["sys_block"], strip_review=False)
            t_tw = normalize_think_wrap(t)
            ex = pbd.encode_and_tag(tok, t_tw, use_second_half=(i % 2 == 1))
            if ex is not None:
                enc_list.append(ex)
        pools_tw[sub] = enc_list
        cats = np.concatenate([x["cat"] for x in enc_list])
        bc = np.bincount(cats, minlength=8)
        tot = len(cats)
        print(
            f"  {sub:4s}_tw: docs={len(enc_list):3d} tok={tot/1e3:6.1f}K think={100*bc[3]/tot:4.1f}% "
            f"tc={100*bc[5]/tot:4.1f}% arg6={100*bc[6]/tot:4.1f}% arg7={100*bc[7]/tot:4.1f}% "
            f"(args={100*(bc[6]+bc[7])/tot:5.2f}%)",
            flush=True,
        )

    with open(out_dir / "b2b5_thinkwrap_pool.pkl", "wb") as f:
        pickle.dump(pools_tw, f)
    print(f"Saved b2b5_thinkwrap_pool.pkl in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
