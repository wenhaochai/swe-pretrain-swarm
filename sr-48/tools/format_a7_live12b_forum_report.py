"""Safe isolated (`python3 -I`) Markdown formatter for `#aad67c1 #37/#38` Live-`1.2B` `step 41,980` `ABCCBA` readouts."""
from __future__ import annotations

import json
import sys


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 -I /workspace/format_a7_live12b_forum_report.py <train_log> [status_json]")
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
        res = st.get("result") or {}
        print(
            f"- `job`: `{st.get('job')}` | `ok`: `{res.get('ok', st.get('ok'))}` | "
            f"`total_seconds`: `{res.get('total_seconds')}`\n"
        )

    if summary is not None:
        modes = summary.get("modes") or {}
        par = summary.get("parity") or {}
        off_ms = (modes.get("off") or {}).get("mean_of_arm_medians_ms")
        print("### Live `1.2B` `step 41,980` (`gd_a2 + sac_full + A4`) Palindrome `ABCCBA` Summary")
        print("| Mode | Arm Medians (`ms`) | Mean of Arm Medians (`ms`) | Delta vs `off` (`ms`) | Max Alloc (`GiB`) | Max Reserved (`GiB`) |")
        print("|---|---|---:|---:|---:|---:|")
        for m_name in ("off", "p2_gen6", "a7_gen17"):
            m = modes.get(m_name)
            if not m:
                continue
            mean_ms = m["mean_of_arm_medians_ms"]
            d_str = "—" if (off_ms is None or m_name == "off") else f"**`{mean_ms - off_ms:+.3f} ms`**"
            print(
                f"| **`{m_name}`** | `{m['arm_medians_ms']}` | **`{mean_ms:.3f}`** | {d_str} | "
                f"`{m['max_allocated_gib']:.3f}` | **`{m['max_reserved_gib']:.3f}`** |"
            )
        print("\n### Rerun & Cross-Pair Parity (`#aad67c1 #37/#38`)")
        for k, v in par.items():
            print(f"- `{k}`: `{v}`")
        if summary.get("pre65_ms"):
            print(f"- `pre65_ms` (`step 1..12`, `HomoConj-CE + TF-MTP`): `{json.dumps(summary['pre65_ms'])}`")
        if summary.get("late88_reserved_gib"):
            print(f"- `late88_reserved_gib` (`step 53,000`, `SWA + SWA_late + PEMA`): `{json.dumps(summary['late88_reserved_gib'])}`")
        print()

    if arms:
        print("### Per-Arm Breakdown")
        print("| Arm | Mode | `step_0idx` | Warm / Meas | Median `ms` (`p10..p90`) | `loss_step1` | `loss_last` | Peak Alloc / Rsv (`GiB`) |")
        print("|---|---|---:|---|---:|---:|---:|---:|")
        for a in arms:
            st_ms = a.get("ms_stats") or {}
            print(
                f"| `{a.get('arm_id')}` | `{a.get('mode')}` | `{a.get('start_step_0idx')}` | "
                f"`{a.get('n_warm')}/{a.get('n_meas')}` | "
                f"`{st_ms.get('median')}` (`{st_ms.get('p10')}..{st_ms.get('p90')}`) | "
                f"`{a.get('loss_step1')}` | `{a.get('loss_last')}` | "
                f"`{a.get('max_allocated_gib')} / {a.get('max_reserved_gib')}` |"
            )


if __name__ == "__main__":
    main()
