#!/usr/bin/env python3
"""
Automatically collect finished [EPOCH] arms across sr-72, sr-65, sr-66 from
`/shared/nanotb/index.jsonl` by matching `/shared/epoch/SHA256SUMS` digests.
"""
import argparse
import json
import os
import re


def load_sha_map(sums_path: str = "/shared/epoch/SHA256SUMS") -> dict[str, str]:
    sha_to_key = {}
    with open(sums_path, "r", encoding="utf-8") as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) != 2:
                continue
            sha, fname = parts[0].lower(), os.path.basename(parts[1])
            m = re.match(r"^epoch_([AB][1-4])_s([01])\.tar\.gz$", fname)
            if m:
                sha_to_key[sha] = f"{m.group(1)}_s{m.group(2)}"
    return sha_to_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sums", default="/shared/epoch/SHA256SUMS")
    ap.add_argument("--index", default="/shared/nanotb/index.jsonl")
    ap.add_argument("--out", default="/workspace/epoch_runs/arms_live.json")
    args = ap.parse_args()

    sha_map = load_sha_map(args.sums)
    found = {}
    with open(args.index, "r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            files = rec.get("files") or []
            if not files:
                continue
            fsha = str(files[0].get("sha256", "")).lower()
            if fsha not in sha_map:
                continue
            nums = rec.get("numbers") or {}
            if not nums.get("ok"):
                continue
            key = sha_map[fsha]
            found[key] = {
                "arm_key": key,
                "id": rec.get("id"),
                "n": rec.get("n"),
                "agent": rec.get("agent"),
                "job": (rec.get("source") or {}).get("job"),
                "time": rec.get("time"),
                "sha256": fsha,
                "steps": nums.get("steps"),
                "dev_bpb_tool_args": nums.get("dev_bpb_tool_args"),
                "dev_bpb": nums.get("dev_bpb"),
                "dev_bpb_tool_call": nums.get("dev_bpb_tool_call"),
                "dev_bpb_reply": nums.get("dev_bpb_reply"),
                "train_wall_seconds": nums.get("train_wall_seconds"),
                "score_seconds": nums.get("score_seconds"),
                "total_seconds": nums.get("total_seconds"),
                "ok": nums.get("ok"),
            }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as wf:
        json.dump(found, wf, indent=2)
        wf.write("\n")
    print(json.dumps({"n_completed_epoch_arms": len(found), "arms": found}, indent=2))


if __name__ == "__main__":
    main()
