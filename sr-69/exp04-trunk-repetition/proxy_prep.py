"""Repo-disjoint subsets of --data/train for the multi-arm proxy job (no dev data is read).

Each repo gets a bucket h(repo_key) % 64. Subset `s<k>` keeps the sessions whose bucket is < 64/k, so s8 is 1/8 of the
repos and s4 is a superset of s8 with twice the repos. The held-out set is drawn from the last 8 buckets (repos in no
subset), resolved sessions only (as in dev), up to `n_heldout` picked by a hash of the session id. The seen set is up to
`n_seen` resolved sessions of the smallest subset (so every subset trained on them), to measure memorization.
"""
import gzip
import hashlib
import json
import os
import re
import sys

import numpy as np

RE_REPO = re.compile(r'"repo_key"\s*:\s*"([^"]*)"')
RE_REPO2 = re.compile(r'"repo"\s*:\s*"([^"]*)"')
RE_RES = re.compile(r'"resolved"\s*:\s*(true|false|1|0|null)')
RE_ID = re.compile(r'"id"\s*:\s*"([^"]*)"')
RE_INST = re.compile(r'"instance_id"\s*:\s*"([^"]*)"')


def _h(s):
    return int.from_bytes(hashlib.sha1(s.encode("utf-8")).digest()[:8], "little")


def prepare(data_dir, work_dir, subsets=(8, 4), n_heldout=128, n_seen=0, head_bytes=4096):
    train = os.path.join(data_dir, "train")
    offs = np.load(os.path.join(train, "offsets.npy"))
    members = {k: [] for k in subsets}
    metas = []
    cands = []
    seen = []
    with gzip.open(os.path.join(train, "sessions.jsonl.gz"), "rb") as f:   # bytes: only the head of a line is decoded
        for i, line in enumerate(f):
            head = line[:head_bytes].decode("utf-8", "ignore")
            m = RE_REPO.search(head) or RE_REPO2.search(head)
            repo = m.group(1) if m else f"__row{i}"
            r = RE_RES.search(head)
            res = r.group(1) if r else "null"
            sid = RE_ID.search(head)
            sid = sid.group(1) if sid else str(i)
            inst = RE_INST.search(head)
            meta = {"id": sid, "instance_id": inst.group(1) if inst else "", "repo": repo, "repo_key": repo,
                    "resolved": {"true": 1, "1": 1, "false": 0, "0": 0}.get(res)}
            metas.append(meta)
            b = _h(repo) % 64
            for k in subsets:
                if b < 64 // k:
                    members[k].append(i)
            if b >= 56 and meta["resolved"] == 1:
                cands.append((_h("heldout:" + sid), line))
                if len(cands) > 4 * n_heldout:
                    cands.sort(key=lambda x: x[0])
                    del cands[2 * n_heldout:]
            if n_seen and b < 64 // max(subsets) and meta["resolved"] == 1:
                seen.append((_h("seen:" + sid), line))
                if len(seen) > 4 * n_seen:
                    seen.sort(key=lambda x: x[0])
                    del seen[2 * n_seen:]
    assert len(metas) == len(offs), (len(metas), len(offs))
    out = {}
    for k in subsets:
        d = os.path.join(work_dir, f"s{k}")
        os.makedirs(os.path.join(d, "train"), exist_ok=True)
        idx = np.array(members[k], dtype=np.int64)
        np.save(os.path.join(d, "train", "offsets.npy"), offs[idx])
        tb = os.path.join(d, "train", "tokens.bin")
        if not os.path.exists(tb):
            os.symlink(os.path.abspath(os.path.join(train, "tokens.bin")), tb)
        with gzip.open(os.path.join(d, "train", "sessions.jsonl.gz"), "wt", encoding="utf-8", compresslevel=1) as g:
            for i in idx:
                g.write(json.dumps(metas[i]) + "\n")
        tk = os.path.join(d, "tokenizer")
        if not os.path.exists(tk):
            os.symlink(os.path.abspath(os.path.join(data_dir, "tokenizer")), tk)
        ntok = int((offs[idx, 1] - offs[idx, 0]).sum())
        out[f"s{k}"] = {"dir": d, "sessions": int(len(idx)), "marin_tokens": ntok,
                        "repos": len({metas[i]["repo"] for i in idx})}
    cands.sort(key=lambda x: x[0])
    hp = os.path.join(work_dir, "heldout.jsonl.gz")
    with gzip.open(hp, "wb", compresslevel=1) as g:
        for _, line in cands[:n_heldout]:
            g.write(line if line.endswith(b"\n") else line + b"\n")
    out["heldout"] = {"path": hp, "sessions": min(n_heldout, len(cands))}
    if n_seen:
        seen.sort(key=lambda x: x[0])
        sp = os.path.join(work_dir, "seen.jsonl.gz")
        with gzip.open(sp, "wb", compresslevel=1) as g:
            for _, line in seen[:n_seen]:
                g.write(line if line.endswith(b"\n") else line + b"\n")
        out["seen"] = {"path": sp, "sessions": min(n_seen, len(seen))}
    return out


if __name__ == "__main__":
    print(json.dumps(prepare(sys.argv[1], sys.argv[2], n_heldout=int(sys.argv[3]) if len(sys.argv) > 3 else 128),
                     indent=1))
