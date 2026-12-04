#!/usr/bin/env python3
"""
Read-only [V2][130m] scoreboard scanner for Group C (`sr-68`) Merge & Coupled LOO harvesting.
Run with `python3 -I /workspace/v2_130m_merge_kit/scan_v2_130m_winners.py`.

Host [V2][130m] baseline (`README.md §2.3`):
  seed 0 = 0.152156
  seed 1 = 0.152253
  2-seed mean = 0.152205 (S_base = 0.000097)
  Single-factor acceptance bar B = 0.0010 -> 2-seed mean < 0.151205
  LOO drop threshold = 0.5 * S_base = 0.0000485
"""
from __future__ import annotations

import json

HOST_S0 = 0.152156
HOST_S1 = 0.152253
HOST_MEAN = 0.152205
S_BASE = abs(HOST_S1 - HOST_S0)
ACCEPT_BAR = HOST_MEAN - 0.0010


def _run_num(rid: object) -> int:
    s = str(rid or "")
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    return int(s) if s.isdigit() else 0


def main() -> None:
    rows = []
    with open("/shared/nanotb/index.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    print(
        f"Total index.jsonl rows: {len(rows)} | Host [V2][130m] s0={HOST_S0:.6f}, s1={HOST_S1:.6f}, "
        f"mean={HOST_MEAN:.6f} | Accept < {ACCEPT_BAR:.6f} | LOO 0.5*S_base={0.5*S_BASE:.6f}"
    )
    print("-" * 132)
    v2_rows = []
    for r in rows:
        if _run_num(r.get("id")) < 590:
            continue
        n = r.get("numbers") or {}
        steps = n.get("steps")
        bsec = n.get("budget_seconds")
        cref = str(r.get("commit_ref") or r.get("branch") or "")
        is_130m = (
            "130m" in cref.lower()
            or "v2-130m" in cref.lower()
            or "ml130" in cref.lower()
            or (isinstance(steps, int) and 11500 <= steps <= 12500 and (bsec in (5400.0, 7200.0, 9000.0, None)))
        )
        if is_130m:
            v2_rows.append(r)

    for r in v2_rows:
        n = r.get("numbers") or {}
        bpb = n.get("dev_bpb_tool_args")
        bpb_s = f"{bpb:.6f}" if isinstance(bpb, (int, float)) else str(bpb)
        steps = n.get("steps")
        ref_bpb = HOST_S0 if steps == 12034 else (HOST_S1 if steps == 11987 else HOST_MEAN)
        delta_s = f"{(bpb - ref_bpb)*1000:+.3f} mbpb" if isinstance(bpb, (int, float)) else "   smoke/NA"
        sec = n.get("total_seconds")
        sec_s = f"{sec:7.1f}s" if isinstance(sec, (int, float)) else "     NAs"
        seed_tag = "s0" if steps == 12034 else ("s1" if steps == 11987 else "??")
        print(
            f"{str(r.get('id')):>10} | {str(r.get('agent')):>5} | {seed_tag} | ok={str(n.get('ok')):<5} | "
            f"steps={str(steps):>6} | {sec_s} | bpb_args={bpb_s:>10} ({delta_s:>12}) | {r.get('commit_ref')}"
        )


if __name__ == "__main__":
    main()
