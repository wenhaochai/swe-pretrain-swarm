#!/usr/bin/env python3
"""Read-only `python3 -I` inspector for `/shared/epoch/*.tar.gz` tarballs before unchanged submission."""
import argparse
import hashlib
import json
import re
import sys
import tarfile


ARM_SPECS = {
    ("A1", 0): {"frac": 0.1, "passes": 1, "mode": "scratch", "seed": 0, "slot": "3h"},
    ("A1", 1): {"frac": 0.1, "passes": 1, "mode": "scratch", "seed": 1, "slot": "3h"},
    ("A2", 0): {"frac": 0.1, "passes": 2, "mode": "scratch", "seed": 0, "slot": "3h"},
    ("A2", 1): {"frac": 0.1, "passes": 2, "mode": "scratch", "seed": 1, "slot": "3h"},
    ("A3", 0): {"frac": 0.1, "passes": 2, "mode": "continue", "seed": 0, "slot": "3h"},
    ("A3", 1): {"frac": 0.1, "passes": 2, "mode": "continue", "seed": 1, "slot": "3h"},
    ("A4", 0): {"frac": 0.2, "passes": 1, "mode": "scratch", "seed": 0, "slot": "3h"},
    ("A4", 1): {"frac": 0.2, "passes": 1, "mode": "scratch", "seed": 1, "slot": "3h"},
    ("B1", 0): {"frac": 0.05, "passes": 1, "mode": "scratch", "seed": 0, "slot": "3h"},
    ("B1", 1): {"frac": 0.05, "passes": 1, "mode": "scratch", "seed": 1, "slot": "3h"},
    ("B2", 0): {"frac": 0.05, "passes": 2, "mode": "scratch", "seed": 0, "slot": "3h"},
    ("B2", 1): {"frac": 0.05, "passes": 2, "mode": "scratch", "seed": 1, "slot": "3h"},
    ("B3", 0): {"frac": 0.2, "passes": 2, "mode": "scratch", "seed": 0, "slot": "6.5h"},
    ("B3", 1): {"frac": 0.2, "passes": 2, "mode": "scratch", "seed": 1, "slot": "6.5h"},
    ("B4", 0): {"frac": 0.4, "passes": 1, "mode": "scratch", "seed": 0, "slot": "6.5h"},
    ("B4", 1): {"frac": 0.4, "passes": 1, "mode": "scratch", "seed": 1, "slot": "6.5h"},
    ("SMK_SCR", 0): {"frac": 0.0008, "passes": 2, "mode": "scratch", "seed": 0, "slot": "smoke", "smoke": True},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tarball")
    ap.add_argument("--arm", required=True, choices=["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "SMK_SCR"])
    ap.add_argument("--seed", required=True, type=int, choices=[0, 1])
    ap.add_argument("--expect-sha256", required=True)
    args = ap.parse_args()

    spec = ARM_SPECS[(args.arm, args.seed)]
    with open(args.tarball, "rb") as f:
        raw = f.read()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if not actual_sha.startswith(args.expect_sha256.lower()):
        raise SystemExit(f"SHA256 MISMATCH: expected {args.expect_sha256}, got {actual_sha}")
    if len(raw) > 64 * 1024 * 1024:
        raise SystemExit(f"Archive exceeds 64 MiB: {len(raw)} bytes")

    train_src = None
    budget_obj = None
    members = []
    with tarfile.open(args.tarball, "r:gz") as tf:
        for m in tf.getmembers():
            members.append(m.name)
            bn = m.name.lstrip("./")
            if bn == "train.py":
                train_src = tf.extractfile(m).read().decode("utf-8")
            elif bn == "budget.json":
                budget_obj = json.loads(tf.extractfile(m).read().decode("utf-8"))

    if train_src is None or budget_obj is None:
        raise SystemExit(f"Missing train.py or budget.json in {members}")

    m_frac = re.search(r'^FRAC\s*=\s*float\(os\.environ\.get\("V2_FRAC",\s*"([^"]+)"\)\)', train_src, re.M)
    m_pass = re.search(r'^EP_PASSES\s*=\s*int\(os\.environ\.get\("EP_PASSES",\s*"([^"]+)"\)\)', train_src, re.M)
    m_mode = re.search(r'^EP_MODE\s*=\s*os\.environ\.get\("EP_MODE",\s*"([^"]+)"\)', train_src, re.M)
    has_seed_override = re.search(r"^\s*args\.seed\s*=\s*(\d+)\s*$", train_src, re.M)

    got_frac = float(m_frac.group(1)) if m_frac else None
    got_pass = int(m_pass.group(1)) if m_pass else None
    got_mode = m_mode.group(1) if m_mode else None
    got_seed = int(has_seed_override.group(1)) if has_seed_override else 0

    if got_frac != spec["frac"] or got_pass != spec["passes"] or got_mode != spec["mode"] or got_seed != spec["seed"]:
        raise SystemExit(
            f"KNOB MISMATCH for {args.arm} s{args.seed}: expected {spec}, "
            f"got frac={got_frac}, passes={got_pass}, mode={got_mode}, seed={got_seed}"
        )

    expect_smoke = bool(spec.get("smoke", False))
    if bool(budget_obj.get("smoke", False)) != expect_smoke:
        raise SystemExit(f"ERROR: smoke mismatch (expected {expect_smoke}) in budget.json: {budget_obj}")
    if budget_obj.get("test_time_adaptation", False) is not False:
        raise SystemExit(f"ERROR: test_time_adaptation must be False: {budget_obj}")

    sec = budget_obj.get("seconds")
    if spec["slot"] in ("smoke", "3h"):
        if sec is not None and float(sec) > 9000.0:
            raise SystemExit(f"ERROR: {args.arm} should fit 3h/smoke slot (<=9000s), got budget.json={budget_obj}")
    else:
        if sec is None or float(sec) <= 9000.0:
            raise SystemExit(f"ERROR: {args.arm} needs >9000s budget for 6.5h slot, got budget.json={budget_obj}")

    has_carry_log = ("EP_CARRYS" in train_src) and ("EP_CARRY " in train_src)
    if not has_carry_log:
        raise SystemExit("ERROR: tarball train.py is missing EP_CARRYS / EP_CARRY boundary logging from d7babd78e")
    print(json.dumps({
        "ok": True,
        "arm": args.arm,
        "seed": args.seed,
        "tarball": args.tarball,
        "bytes": len(raw),
        "sha256": actual_sha,
        "n_files": len(members),
        "frac": got_frac,
        "ep_passes": got_pass,
        "ep_mode": got_mode,
        "parsed_seed": got_seed,
        "has_carry_log": has_carry_log,
        "budget": budget_obj,
    }, indent=2))


if __name__ == "__main__":
    main()
