"""Safe isolated (`python3 -I`) parser for Area A7 Live-1.2B ABCCBA + pre65 + late88 SWA/PEMA outputs."""
from __future__ import annotations

import json
import sys


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 -I /workspace/parse_a7_live12b_job.py <train_log> [status_json]")
        sys.exit(1)

    log_path = sys.argv[1]
    status_path = sys.argv[2] if len(sys.argv) > 2 else None

    arms: list[dict] = []
    summary: dict | None = None

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            for tag in ("A7_LIVE12B_ARM ", "A7_LIVE12B_SUMMARY "):
                idx = s.find(tag)
                if idx != -1:
                    payload = json.loads(s[idx + len(tag) :])
                    if tag.strip() == "A7_LIVE12B_ARM":
                        arms.append(payload)
                    else:
                        summary = payload

    if status_path is not None:
        with open(status_path, "r", encoding="utf-8", errors="replace") as sf:
            st = json.load(sf)
        print("=== JUDGE STATUS ===")
        print(json.dumps({k: v for k, v in st.items() if k != "logs"}, indent=2))

    print(f"\n=== LIVE 1.2B ARMS ({len(arms)}) ===")
    for a in arms:
        print(json.dumps(a))

    if summary is not None:
        print("\n=== LIVE 1.2B SUMMARY ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
