"""Format `status.json` from `a3_live12b_gda2_sac_a4_smoke` or `_abba` into a Host `#aad67c1 #37/#38` Markdown report."""
from __future__ import annotations

import json
import sys


def main() -> None:
    if len(sys.argv) < 4:
        print("Usage: python3 -I format_a3_live12b_a4_comment.py <status.json> <job_id> <commit_sha>", file=sys.stderr)
        sys.exit(2)
    status_path, job_id, commit_ref = sys.argv[1], sys.argv[2], sys.argv[3]
    st = json.load(open(status_path, encoding="utf-8"))
    res = st.get("result") or {}
    tail = st.get("log_tail") or ""

    recs: dict[str, list[dict]] = {}
    for raw in tail.splitlines():
        line = raw.strip()
        for prefix in (
            "A3_SMOKE_ABBA_A4 ",
            "A3_SMOKE_VISIT_A4 ",
            "A3_12B_COLD200_ABBA_A4 ",
            "A3_12B_WARM40_ABBA_A4 ",
            "A3_12B_BLOCK_VISIT_A4 ",
            "A3_200STEP ",
        ):
            if line.startswith(prefix):
                tag = prefix.strip()
                recs.setdefault(tag, []).append(json.loads(line[len(prefix) :]))

    out = []
    out.append(
        f"**[KERNEL][A3] Live `1.2B` (`gd_a2 + sac_full + A4`, `scan_r32_u1_w1` pinned) `ABBA` & Block-Visit Report "
        f"(`job {job_id}`, `{commit_ref}`, `step 41,980` Window `#aad67c1 #37/#38`)**"
    )
    out.append("")
    out.append(
        f"- **Judge / Scorer**: `state={st.get('state')}`, `ok={res.get('ok')}`, `error={st.get('error')}`, "
        f"`dev_access={res.get('dev_access')}`, `roundtrip_check={res.get('roundtrip_check')}`, "
        f"`offsets_check={res.get('offsets_check')}`, `causal_check={res.get('causal_check')}`, "
        f"`stateless_check={res.get('stateless_check')}`, `dev_bpb={res.get('dev_bpb')}`, "
        f"`score_seconds={res.get('score_seconds')}`."
    )

    for tag in ("A3_SMOKE_ABBA_A4", "A3_12B_WARM40_ABBA_A4", "A3_12B_COLD200_ABBA_A4"):
        for r in recs.get(tag, []):
            out.append("")
            out.append(f"### `{r['tag']}` (`1.2B` `gd_a2 + sac_full + A4`, `scan_r32_u1_w1`, 8xH100)")
            out.append("")
            out.append("| Arm | `A3 v3.1` | Median `ms/step` | Per-Rank Peak Reserved GiB (8 ranks) |")
            out.append("|---|---|---:|---|")
            out.append(f"| `A` | `off` | `{r['A_off_ms']:.2f}` | `{r['off_rank_reserved_gb']}` (`max={r['off_peak_reserved_gb']:.2f}`) |")
            out.append(f"| `B` | `on` | `{r['B_on_ms']:.2f}` | `{r['on_rank_reserved_gb']}` (`max={r['on_peak_reserved_gb']:.2f}`) |")
            out.append(f"| `C` | `on` | `{r['C_on_ms']:.2f}` | `{r['on_rank_reserved_gb']}` (`max={r['on_peak_reserved_gb']:.2f}`) |")
            out.append(f"| `D` | `off` | `{r['D_off_ms']:.2f}` | `{r['off_rank_reserved_gb']}` (`max={r['off_peak_reserved_gb']:.2f}`) |")
            out.append("")
            out.append(
                f"- **Paired `ABBA` Speedup**: `{r['abba_off_ms']:.2f} -> {r['abba_on_ms']:.2f} ms/step` "
                f"(**`-{r['delta_ms']:.2f} ms/step`**, **`{r['speedup_x']:.4f}x`**)"
            )
            out.append(
                f"- **Parity**: `step-1 |dL| <= {r['step1_max_dL']:.2e}`, largest cross-pair `|dL| = {r['cross_max_dL']:.2e}` "
                f"(`RMS <= {r.get('cross_rms_dL', 0.0):.2e}`, `final <= {r['cross_final_max_dL']:.2e}`); "
                f"rerun pairs: `A-D max |dL| = {r['rerun_AD_max_dL']:.2e}` (`RMS = {r.get('rerun_AD_rms_dL', 0.0):.2e}`, "
                f"`final = {r['rerun_AD_final_dL']:.2e}`), `B-C max |dL| = {r['rerun_BC_max_dL']:.2e}` "
                f"(`RMS = {r.get('rerun_BC_rms_dL', 0.0):.2e}`, `final = {r['rerun_BC_final_dL']:.2e}`); "
                f"`sd_l1_match = {r['sd_l1_match']}`, `scratch_entries = {r['scratch_entries']}`."
            )
            if "pairs" in r:
                out.append("")
                out.append("| Pair | Kind | `step-1 \\|dL\\|` | `max \\|dL\\|` | `RMS \\|dL\\|` | `final \\|dL\\|` |")
                out.append("|---|---|---:|---:|---:|---:|")
                for pk, kind in (
                    ("AD", "rerun (`off` vs `off`)"),
                    ("BC", "rerun (`on` vs `on`)"),
                    ("AB", "cross (`A_off` vs `B_on`)"),
                    ("AC", "cross (`A_off` vs `C_on`)"),
                    ("DB", "cross (`D_off` vs `B_on`)"),
                    ("DC", "cross (`D_off` vs `C_on`)"),
                ):
                    if pk in r["pairs"]:
                        pv = r["pairs"][pk]
                        out.append(
                            f"| `{pk}` | {kind} | `{pv['step1']:.2e}` | `{pv['max']:.2e}` | "
                            f"`{pv['rms']:.2e}` | `{pv['final']:.2e}` |"
                        )

    for tag in ("A3_SMOKE_VISIT_A4", "A3_12B_BLOCK_VISIT_A4"):
        for v in recs.get(tag, []):
            out.append("")
            out.append(f"- **Per-Block Visit Breakdown (`{tag}`)**: `{json.dumps(v)}`")

    print("\n".join(out))


if __name__ == "__main__":
    main()
