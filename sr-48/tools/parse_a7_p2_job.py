"""Safe isolated (`python3 -I`) parser for Area A7 Part 2 4-shape Rule-12 benchmark outputs."""
from __future__ import annotations

import json
import sys


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 -I /workspace/parse_a7_p2_job.py <train_log> [status_json]")
        sys.exit(1)

    log_path = sys.argv[1]
    status_path = sys.argv[2] if len(sys.argv) > 2 else None

    unit_op = None
    p130 = None
    shapes = []
    bench_sum = None

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            for tag in (
                "A7_P2_UNIT_AND_OP_BENCH ",
                "A7_P2_130M_PARITY200 ",
                "A7_P2_LADDER_SHAPE ",
                "A7_P2_BENCH_SUMMARY ",
            ):
                idx = s.find(tag)
                if idx != -1:
                    payload = json.loads(s[idx + len(tag) :])
                    t = tag.strip()
                    if t == "A7_P2_UNIT_AND_OP_BENCH":
                        unit_op = payload
                    elif t == "A7_P2_130M_PARITY200":
                        p130 = payload
                    elif t == "A7_P2_LADDER_SHAPE":
                        shapes.append(payload)
                    elif t == "A7_P2_BENCH_SUMMARY":
                        bench_sum = payload

    if status_path is not None:
        with open(status_path, "r", encoding="utf-8", errors="replace") as sf:
            st = json.load(sf)
        print("=== JUDGE STATUS ===")
        print(json.dumps({k: v for k, v in st.items() if k != "logs"}, indent=2))

    if unit_op is not None:
        print("\n=== UNIT & OP MICROBENCH ===")
        print(json.dumps(unit_op, indent=2))

    rows = bench_sum if bench_sum is not None else ([p130] if p130 else []) + shapes
    print("\n=== 4-SHAPE RULE-12 SUMMARY ===")
    for r in rows:
        if r:
            print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
