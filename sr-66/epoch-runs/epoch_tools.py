#!/usr/bin/env python3
"""Helper utilities for sr-66 [EPOCH] study arms (#2153d44, /opt/start/mainline/EPOCH.md).

Run strictly with `python3 -I /workspace/epoch_tools.py ...`:
  1. `verify` / `verify-all`:
     - Verifies SHA-256 of `/shared/epoch/epoch_<arm>_s<seed>.tar.gz` in-place (read-only) against
       the official `#2153d44` table and `/shared/epoch/SHA256SUMS`.
     - Extracts a read-only copy into a brand-new empty directory (`tempfile.mkdtemp`) with path-traversal
       checks, parses `budget.json` and `train.py` text (`V2_FRAC`, `EP_PASSES`, `EP_MODE`, `args.seed`),
       checks `/shared/long_run/sr-66` slot state, and removes the temporary directory cleanly.
  2. `report`:
     - Parses `sandboxctl status <job_id>` JSON/text output (and optional collector `auto/<n>.json`)
       plus `EP_PASS_START`, `EP_PASS_END`, `EP_PASS_ENDS`, `EP_CARRYS`, and `TRAIN_DONE` from `log_tail`,
       and renders the exact `[EPOCH] <arm> s<seed>` Markdown comment specified in `EPOCH.md` lines 75-77.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
from typing import Any, Dict, List, Optional, Tuple

OFFICIAL_ARMS: Dict[str, Dict[str, Any]] = {
    "A1_s0": {
        "arm": "A1",
        "seed": 0,
        "tarball": "/shared/epoch/epoch_A1_s0.tar.gz",
        "sha256": "9ab4fcbf654ce96efbc4de3c45cc50b235c04a679126c2c72727101ca038302c",
        "frac": 0.1,
        "ep_passes": 1,
        "ep_mode": "scratch",
        "long_slot": False,
        "expected_budget": {"test_time_adaptation": False},
    },
    "A1_s1": {
        "arm": "A1",
        "seed": 1,
        "tarball": "/shared/epoch/epoch_A1_s1.tar.gz",
        "sha256": "f06ecd6a918391bb7fe821c01bcc291f8fa7376425a060a8b6e6327990025934",
        "frac": 0.1,
        "ep_passes": 1,
        "ep_mode": "scratch",
        "long_slot": False,
        "expected_budget": {"test_time_adaptation": False},
    },
    "A2_s0": {
        "arm": "A2",
        "seed": 0,
        "tarball": "/shared/epoch/epoch_A2_s0.tar.gz",
        "sha256": "250d04475b25520f4bd6c26351d74674dc4923e9898e49327e038040f4418526",
        "frac": 0.1,
        "ep_passes": 2,
        "ep_mode": "scratch",
        "long_slot": False,
        "expected_budget": {"test_time_adaptation": False},
    },
    "A2_s1": {
        "arm": "A2",
        "seed": 1,
        "tarball": "/shared/epoch/epoch_A2_s1.tar.gz",
        "sha256": "dd12ccc3f66f2e8f4f0424b50e79ecda962a008505b6cc2209343057896983b1",
        "frac": 0.1,
        "ep_passes": 2,
        "ep_mode": "scratch",
        "long_slot": False,
        "expected_budget": {"test_time_adaptation": False},
    },
    "A3_s0": {
        "arm": "A3",
        "seed": 0,
        "tarball": "/shared/epoch/epoch_A3_s0.tar.gz",
        "sha256": "b0f59b1a588787e9aa12ef7e7b5b714a2ac3c443b954bb456d868711d07014d0",
        "frac": 0.1,
        "ep_passes": 2,
        "ep_mode": "continue",
        "long_slot": False,
        "expected_budget": {"test_time_adaptation": False},
    },
    "A3_s1": {
        "arm": "A3",
        "seed": 1,
        "tarball": "/shared/epoch/epoch_A3_s1.tar.gz",
        "sha256": "1e7ff42f047d6153e258c3a76a73f6a86f7e824da0e4147a83827219ea979a7e",
        "frac": 0.1,
        "ep_passes": 2,
        "ep_mode": "continue",
        "long_slot": False,
        "expected_budget": {"test_time_adaptation": False},
    },
    "A4_s0": {
        "arm": "A4",
        "seed": 0,
        "tarball": "/shared/epoch/epoch_A4_s0.tar.gz",
        "sha256": "c2e0abbbd583356c6f9bc0f49624498bdf0868343422c2c29c79a2afe3f01c5c",
        "frac": 0.2,
        "ep_passes": 1,
        "ep_mode": "scratch",
        "long_slot": False,
        "expected_budget": {"test_time_adaptation": False},
    },
    "A4_s1": {
        "arm": "A4",
        "seed": 1,
        "tarball": "/shared/epoch/epoch_A4_s1.tar.gz",
        "sha256": "1ecb194fdf4340250b75a5edc5d5cd38844a0bda0233b9b61c01c287413c4065",
        "frac": 0.2,
        "ep_passes": 1,
        "ep_mode": "scratch",
        "long_slot": False,
        "expected_budget": {"test_time_adaptation": False},
    },
    "B1_s0": {
        "arm": "B1",
        "seed": 0,
        "tarball": "/shared/epoch/epoch_B1_s0.tar.gz",
        "sha256": "5bf335f0bbfc678e6a46da7a43fcd3b313f343ec96b5099bb9bd9a8662e17f83",
        "frac": 0.05,
        "ep_passes": 1,
        "ep_mode": "scratch",
        "long_slot": False,
        "expected_budget": {"test_time_adaptation": False},
    },
    "B2_s0": {
        "arm": "B2",
        "seed": 0,
        "tarball": "/shared/epoch/epoch_B2_s0.tar.gz",
        "sha256": "e30e52c57e3a9143990a00b1e6db5a3d15990ecabd86afde5f0050ed1e49c52d",
        "frac": 0.05,
        "ep_passes": 2,
        "ep_mode": "scratch",
        "long_slot": False,
        "expected_budget": {"test_time_adaptation": False},
    },
    "B3_s0": {
        "arm": "B3",
        "seed": 0,
        "tarball": "/shared/epoch/epoch_B3_s0.tar.gz",
        "sha256": "c9b2d367a276a31f767a39f93fc6056c2d681320b987db1a127f94d3fc7e7d1c",
        "frac": 0.2,
        "ep_passes": 2,
        "ep_mode": "scratch",
        "long_slot": True,
        "expected_budget": {"seconds": 18000, "test_time_adaptation": False},
    },
    "B4_s0": {
        "arm": "B4",
        "seed": 0,
        "tarball": "/shared/epoch/epoch_B4_s0.tar.gz",
        "sha256": "bd8a84ca7dc7c176a29559f2fc446188fbe6c6e64c352382ab010166055f5bdf",
        "frac": 0.4,
        "ep_passes": 1,
        "ep_mode": "scratch",
        "long_slot": True,
        "expected_budget": {"seconds": 18000, "test_time_adaptation": False},
    },
}

LONG_RUN_FLAG = "/shared/long_run/sr-66"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract_tar(tar_path: str, dest_dir: str) -> List[str]:
    extracted: List[str] = []
    real_dest = os.path.realpath(dest_dir)
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.issym() or m.islnk() or m.isdev():
                raise ValueError(f"Refusing special tar member: {m.name}")
            target = os.path.realpath(os.path.join(real_dest, m.name))
            if target != real_dest and not target.startswith(real_dest + os.sep):
                raise ValueError(f"Path traversal in tar member: {m.name}")
        try:
            tf.extractall(real_dest, filter="data")
        except TypeError:
            tf.extractall(real_dest)
        extracted = [m.name for m in tf.getmembers() if m.isfile()]
    return extracted


def verify_one(
    key: str,
    spec: Dict[str, Any],
    check_slot_flag: bool = False,
    expected_sha_override: Optional[str] = None,
) -> Dict[str, Any]:
    tar_path = spec["tarball"]
    exp_sha = expected_sha_override or spec["sha256"]
    if not os.path.isfile(tar_path):
        raise FileNotFoundError(f"Missing tarball: {tar_path}")
    size_bytes = os.path.getsize(tar_path)
    if size_bytes > 64 * 1024 * 1024:
        raise ValueError(f"Archive exceeds 64 MiB cap: {size_bytes} B")
    actual_sha = sha256_file(tar_path)
    if actual_sha != exp_sha:
        raise ValueError(f"{key}: sha256 mismatch: actual={actual_sha} != expected={exp_sha}")

    tmp_dir = tempfile.mkdtemp(prefix=f"sr66_ep_verify_{key}_")
    try:
        files = safe_extract_tar(tar_path, tmp_dir)
        budget_path = os.path.join(tmp_dir, "budget.json")
        train_path = os.path.join(tmp_dir, "train.py")
        model_path = os.path.join(tmp_dir, "model.py")
        for req in (budget_path, train_path, model_path):
            if not os.path.isfile(req):
                raise FileNotFoundError(f"{key}: missing required file {os.path.basename(req)}")

        with open(budget_path, "r", encoding="utf-8") as f:
            budget = json.load(f)
        if budget != spec["expected_budget"]:
            raise ValueError(f"{key}: budget.json={budget} != expected={spec['expected_budget']}")

        with open(train_path, "r", encoding="utf-8") as f:
            train_src = f.read()

        m_frac = re.search(r'^FRAC\s*=\s*float\(os\.environ\.get\("V2_FRAC",\s*"([^"]+)"\)\)', train_src, re.M)
        m_passes = re.search(r'^EP_PASSES\s*=\s*int\(os\.environ\.get\("EP_PASSES",\s*"([^"]+)"\)\)', train_src, re.M)
        m_mode = re.search(r'^EP_MODE\s*=\s*os\.environ\.get\("EP_MODE",\s*"([^"]+)"\)', train_src, re.M)
        if not (m_frac and m_passes and m_mode):
            raise ValueError(f"{key}: could not parse FRAC/EP_PASSES/EP_MODE defaults in train.py")

        frac_val = float(m_frac.group(1))
        passes_val = int(m_passes.group(1))
        mode_val = m_mode.group(1)
        if abs(frac_val - spec["frac"]) > 1e-12:
            raise ValueError(f"{key}: FRAC={frac_val} != expected {spec['frac']}")
        if passes_val != spec["ep_passes"]:
            raise ValueError(f"{key}: EP_PASSES={passes_val} != expected {spec['ep_passes']}")
        if mode_val != spec["ep_mode"]:
            raise ValueError(f"{key}: EP_MODE={mode_val} != expected {spec['ep_mode']}")

        m_seed_override = re.search(r"^\s*args\s*=\s*parse\(\)\n\s*args\.seed\s*=\s*(\d+)\s*$", train_src, re.M)
        seed_val = int(m_seed_override.group(1)) if m_seed_override else 0
        if seed_val != spec["seed"]:
            raise ValueError(f"{key}: parsed seed={seed_val} != expected {spec['seed']}")

        if "EP_PASS_ENDS" not in train_src or "EP_CARRYS" not in train_src:
            raise ValueError(f"{key}: train.py missing EP_PASS_ENDS or EP_CARRYS logging")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    long_flag_exists = os.path.exists(LONG_RUN_FLAG)
    if check_slot_flag:
        if spec["long_slot"] and not long_flag_exists:
            raise ValueError(f"{key}: requires 6.5h slot; run `touch {LONG_RUN_FLAG}` before submitting!")
        if (not spec["long_slot"]) and long_flag_exists:
            raise ValueError(f"{key}: uses default 3h slot; remove `{LONG_RUN_FLAG}` before submitting!")

    return {
        "key": key,
        "tarball": tar_path,
        "bytes": size_bytes,
        "n_files": len(files),
        "sha256": actual_sha,
        "frac": frac_val,
        "ep_passes": passes_val,
        "ep_mode": mode_val,
        "seed": seed_val,
        "budget": budget,
        "long_slot": spec["long_slot"],
        "long_flag_exists": long_flag_exists,
    }


def _extract_json_lines(log_text: str, prefix: str) -> List[Any]:
    out: List[Any] = []
    pat = re.compile(r"^" + re.escape(prefix) + r"\s+(\{.*\}|\[.*\])\s*$")
    for line in log_text.splitlines():
        m = pat.match(line.strip())
        if m:
            try:
                out.append(json.loads(m.group(1)))
            except Exception:
                pass
    return out


def parse_status_payload(raw_text: str) -> Tuple[Dict[str, Any], str]:
    """Parse either JSON (`auto/<n>.json` or `sandboxctl status` JSON) or key-value + log_tail text."""
    stripped = raw_text.strip()
    numbers: Dict[str, Any] = {}
    log_tail = ""
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            if isinstance(obj.get("returned"), dict):
                ret = obj["returned"]
                for k, v in ret.items():
                    if not isinstance(v, (dict, list)):
                        numbers.setdefault(k, v)
                if isinstance(ret.get("seeds"), dict) and len(ret["seeds"]) == 1:
                    only_seed = next(iter(ret["seeds"].values()))
                    if isinstance(only_seed, dict):
                        for k, v in only_seed.items():
                            if not isinstance(v, (dict, list)):
                                numbers.setdefault(k, v)
                for lk in ("log_tail", "train_log_tail", "tail"):
                    if isinstance(ret.get(lk), str):
                        log_tail += "\n" + ret[lk]
            if isinstance(obj.get("numbers"), dict):
                numbers.update(obj["numbers"])
            for k, v in obj.items():
                if k not in ("numbers", "returned") and not isinstance(v, (dict, list)):
                    numbers.setdefault(k, v)
            if isinstance(obj.get("source"), dict):
                for k, v in obj["source"].items():
                    numbers.setdefault(f"source_{k}", v)
            for lk in ("log_tail", "train_log_tail", "tail"):
                if isinstance(obj.get(lk), str):
                    log_tail += "\n" + obj[lk]
            return numbers, log_tail
    except Exception:
        pass

    # Fallback: parse embedded JSON objects or key: value lines + raw log lines
    for line in raw_text.splitlines():
        m_kv = re.match(r"^\s*([A-Za-z0-9_]+)\s*[:=]\s*(.+?)\s*$", line)
        if m_kv:
            k, v = m_kv.group(1), m_kv.group(2)
            if v in ("true", "True"):
                numbers[k] = True
            elif v in ("false", "False"):
                numbers[k] = False
            elif v in ("null", "None"):
                numbers[k] = None
            else:
                try:
                    numbers[k] = int(v) if re.fullmatch(r"-?\d+", v) else float(v)
                except Exception:
                    numbers[k] = v
    log_tail = raw_text
    return numbers, log_tail


def format_report(
    arm: str,
    seed: int,
    branch_commit: str,
    lead_commit: str,
    tarball_sha256: str,
    job_id: str,
    status_text: str,
    extra_notes: Optional[str] = None,
) -> str:
    numbers, log_tail = parse_status_payload(status_text)
    train_done_list = _extract_json_lines(log_tail, "TRAIN_DONE")
    train_done = train_done_list[-1] if train_done_list else {}

    pass_ends_list = _extract_json_lines(log_tail, "EP_PASS_ENDS")
    if pass_ends_list and isinstance(pass_ends_list[-1], list):
        pass_ends = pass_ends_list[-1]
    else:
        pass_ends = _extract_json_lines(log_tail, "EP_PASS_END")
        if not pass_ends and isinstance(train_done.get("pass_end"), list):
            pass_ends = train_done["pass_end"]

    carrys_list = _extract_json_lines(log_tail, "EP_CARRYS")
    if carrys_list and isinstance(carrys_list[-1], list):
        carrys = carrys_list[-1]
    else:
        carrys = _extract_json_lines(log_tail, "EP_CARRY")

    pass_starts = _extract_json_lines(log_tail, "EP_PASS_START")
    loss200_list = _extract_json_lines(log_tail, "EP_LOSS200")
    loss200 = loss200_list[-1] if (loss200_list and isinstance(loss200_list[-1], list)) else []

    steps = train_done.get("step", numbers.get("steps", "N/A"))
    tokens_seen = train_done.get(
        "tokens_seen",
        int(steps) * 524288 if isinstance(steps, int) else numbers.get("tokens_seen", "N/A"),
    )
    frac = train_done.get("frac", OFFICIAL_ARMS.get(f"{arm}_s{seed}", {}).get("frac", "N/A"))
    ep_passes = train_done.get("ep_passes", OFFICIAL_ARMS.get(f"{arm}_s{seed}", {}).get("ep_passes", "N/A"))
    ep_mode = train_done.get("ep_mode", OFFICIAL_ARMS.get(f"{arm}_s{seed}", {}).get("ep_mode", "N/A"))

    def fmt_f(key: str, nd: int = 6) -> str:
        val = numbers.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return f"{val:.{nd}f}"
        return str(val) if val is not None else "N/A"

    lines = [
        f"**[EPOCH] {arm} s{seed}**",
        "",
        f"- **branch@commit**: `{branch_commit}` (tarball built from `{lead_commit}`)",
        f"- **tarball**: `/shared/epoch/epoch_{arm}_s{seed}.tar.gz`",
        f"- **tarball sha256**: `{tarball_sha256}`",
        f"- **arm config**: `U (FRAC) = {frac}`, `EP_PASSES = {ep_passes}`, `EP_MODE = {ep_mode}`, `seed = {seed}`",
        f"- **job id**: `{job_id}`",
        f"- **steps**: `{steps}`",
        f"- **tokens_seen**: `{tokens_seen:,}`" if isinstance(tokens_seen, int) else f"- **tokens_seen**: `{tokens_seen}`",
        f"- **dev_bpb_tool_args**: **`{fmt_f('dev_bpb_tool_args', 6)}`**",
        f"- **dev_bpb**: `{fmt_f('dev_bpb', 6)}`",
        f"- **dev_bpb_tool_call**: `{fmt_f('dev_bpb_tool_call', 6)}`",
        f"- **dev_bpb_reply**: `{fmt_f('dev_bpb_reply', 6)}`",
    ]

    if pass_ends:
        lines.append("- **end-of-pass train loss & args_nll (last 200 steps)**:")
        for rec in pass_ends:
            p = rec.get("pass")
            s = rec.get("step")
            n_st = rec.get("n_steps")
            ls = rec.get("loss_last200")
            an = rec.get("args_nll_last200")
            lines.append(
                f"  - `pass {p}` (`step={s}`, `n={n_st}`): `loss = {ls:.6f}`, `args_nll = {an:.6f}`"
                if isinstance(ls, (int, float)) and isinstance(an, (int, float))
                else f"  - `{json.dumps(rec)}`"
            )
        lines.append(f"  - raw `EP_PASS_ENDS`: `{json.dumps(pass_ends)}`")
    else:
        lines.append("- **end-of-pass train loss & args_nll**: `N/A (check full train.log)`")

    if pass_starts:
        lines.append(f"- **EP_PASS_START**: `{json.dumps(pass_starts)}`")
    if carrys:
        lines.append(f"- **EP_CARRYS**: `{json.dumps(carrys)}`")
    if train_done:
        lines.append(
            f"- **TRAIN_DONE**: `stop_reason={train_done.get('stop_reason')}`, "
            f"`stream_sessions={train_done.get('stream_sessions')}`, "
            f"`stream_tokens={train_done.get('stream_tokens')}`, "
            f"`clock_seconds={train_done.get('clock_seconds')}`"
        )
    if loss200:
        lines.append(
            f"- **EP_LOSS200**: `len={len(loss200)}`, `step1={loss200[0]:.6f}`, `step200={loss200[-1]:.6f}`"
        )

    lines.extend([
        f"- **train_wall_seconds**: `{fmt_f('train_wall_seconds', 3)}` (`score_seconds`: `{fmt_f('score_seconds', 3)}`)",
        f"- **total_seconds**: `{fmt_f('total_seconds', 3)}`",
        f"- **ok**: `{numbers.get('ok')}`",
        (
            f"- **integrity checks**: "
            f"`roundtrip_check={numbers.get('roundtrip_check')}`, "
            f"`offsets_check={numbers.get('offsets_check')}`, "
            f"`causal_check={numbers.get('causal_check')}`, "
            f"`stateless_check={numbers.get('stateless_check')}`"
        ),
    ])
    if extra_notes:
        lines.extend(["", extra_notes.strip()])
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_va = sub.add_parser("verify-all")
    p_va.add_argument("--sums-file", default="/shared/epoch/SHA256SUMS")

    p_v = sub.add_parser("verify")
    p_v.add_argument("--arm", required=True)
    p_v.add_argument("--seed", type=int, required=True)
    p_v.add_argument("--expected-sha256", default=None)
    p_v.add_argument("--check-slot-flag", action="store_true")

    p_r = sub.add_parser("report")
    p_r.add_argument("--arm", required=True)
    p_r.add_argument("--seed", type=int, required=True)
    p_r.add_argument("--branch-commit", required=True)
    p_r.add_argument("--lead-commit", default="sr-72/wip@d7babd78e")
    p_r.add_argument("--tarball-sha256", required=True)
    p_r.add_argument("--job-id", required=True)
    p_r.add_argument("--status-file", required=True)
    p_r.add_argument("--notes", default=None)

    p_st = sub.add_parser("selftest")

    args = ap.parse_args()
    if args.cmd == "verify-all":
        sums_map: Dict[str, str] = {}
        if os.path.isfile(args.sums_file):
            with open(args.sums_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        fname = os.path.basename(parts[1].lstrip("*"))
                        sums_map[fname] = parts[0]
        results = []
        for k, spec in OFFICIAL_ARMS.items():
            res = verify_one(k, spec, check_slot_flag=False)
            fname = os.path.basename(spec["tarball"])
            if sums_map and sums_map.get(fname) != res["sha256"]:
                raise ValueError(f"{fname}: SHA256SUMS mismatch ({sums_map.get(fname)} != {res['sha256']})")
            results.append(res)
            print("VERIFY_OK", json.dumps(res))
        print(f"ALL_{len(results)}_SR66_EPOCH_TARBALLS_VERIFIED_OK")
    elif args.cmd == "verify":
        key = f"{args.arm}_s{args.seed}"
        if key not in OFFICIAL_ARMS:
            raise KeyError(f"Unknown sr-66 arm {key}; expected one of {list(OFFICIAL_ARMS)}")
        res = verify_one(
            key,
            OFFICIAL_ARMS[key],
            check_slot_flag=args.check_slot_flag,
            expected_sha_override=args.expected_sha256,
        )
        print("VERIFY_OK", json.dumps(res))
    elif args.cmd == "report":
        with open(args.status_file, "r", encoding="utf-8") as f:
            status_text = f.read()
        sys.stdout.write(
            format_report(
                arm=args.arm,
                seed=args.seed,
                branch_commit=args.branch_commit,
                lead_commit=args.lead_commit,
                tarball_sha256=args.tarball_sha256,
                job_id=args.job_id,
                status_text=status_text,
                extra_notes=args.notes,
            )
        )
    elif args.cmd == "selftest":
        fake = json.dumps({
            "numbers": {
                "dev_bpb_tool_args": 0.146123,
                "dev_bpb": 0.412345,
                "dev_bpb_tool_call": 0.198765,
                "dev_bpb_reply": 0.523456,
                "train_wall_seconds": 4812.345,
                "score_seconds": 38.210,
                "total_seconds": 4850.555,
                "ok": True,
                "roundtrip_check": True,
                "offsets_check": True,
                "causal_check": True,
                "stateless_check": True,
                "steps": 24070,
            },
            "log_tail": "\n".join([
                'EP_PASS_START {"pass": 0, "step": 0, "k": 0, "first_window": 123, "a": 7, "b": 123, "n": 385120, "pass_steps": 24070, "mode": "scratch"}',
                'EP_PASS_ENDS [{"pass": 0, "step": 24070, "n_steps": 200, "loss_last200": 0.812345, "args_nll_last200": 0.101234}]',
                'TRAIN_DONE {"step": 24070, "tokens_seen": 12619612160, "frac": 0.2, "ep_passes": 1, "ep_mode": "scratch"}',
            ]),
        })
        out = format_report(
            arm="A4",
            seed=0,
            branch_commit="sr-66/epoch-runs@00000000",
            lead_commit="sr-72/wip@d7babd78e",
            tarball_sha256=OFFICIAL_ARMS["A4_s0"]["sha256"],
            job_id="job=6 (nanotb/800)",
            status_text=fake,
        )
        assert "0.146123" in out and "12,619,612,160" in out and "loss = 0.812345" in out
        print(out)
        print("SELFTEST_OK")


if __name__ == "__main__":
    main()
