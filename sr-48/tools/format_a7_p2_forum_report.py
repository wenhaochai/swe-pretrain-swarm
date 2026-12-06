"""Safe isolated (`python3 -I`) Markdown table formatter for Area A7 Part 2 (`sr-48`) `#90c1a4b` readouts."""
from __future__ import annotations

import json
import sys


def _fmt(v: object, digits: int | None = None, signed: bool = False) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "`True`" if v else "`False`"
    if isinstance(v, (int, float)):
        if digits is None:
            return f"{v:g}"
        fmt_str = f"{{:{'+' if signed else ''}.{digits}f}}"
        return fmt_str.format(float(v))
    return str(v)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 -I /workspace/format_a7_p2_forum_report.py <train_log> [status_json]")
        sys.exit(1)

    log_path = sys.argv[1]
    status_path = sys.argv[2] if len(sys.argv) > 2 else None

    unit_op: dict | None = None
    p130: dict | None = None
    shapes: list[dict] = []
    bench_sum: list[dict] | None = None
    train_done: dict | None = None

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            for tag in (
                "A7_P2_UNIT_AND_OP_BENCH ",
                "A7_P2_130M_PARITY200 ",
                "A7_P2_LADDER_SHAPE ",
                "A7_P2_BENCH_SUMMARY ",
                "TRAIN_DONE ",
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
                    elif t == "TRAIN_DONE":
                        train_done = payload

    if status_path is not None:
        with open(status_path, "r", encoding="utf-8", errors="replace") as sf:
            st = json.load(sf)
        res = st.get("result") or {}
        scoring = res.get("scoring") or res
        checks = scoring.get("checks") or res.get("checks") or {}
        print("### Judge & Integrity Gate Summary")
        print(
            f"- `job`: `{st.get('job')}` | `ok`: `{res.get('ok', st.get('ok'))}` | "
            f"`total_seconds`: `{_fmt(res.get('total_seconds'), 2)}` | "
            f"`dev_bpb_tool_args`: `{_fmt(scoring.get('dev_bpb_tool_args', res.get('dev_bpb_tool_args')), 6)}`"
        )
        if checks:
            print(f"- `checks`: `{json.dumps(checks, sort_keys=True)}`")
        if train_done:
            print(
                f"- `TRAIN_DONE`: `step={train_done.get('step')}/{train_done.get('total_steps')}`, "
                f"`clock_s={train_done.get('clock_seconds')}`, `stop_reason={train_done.get('stop_reason')}`"
            )
        print()

    if unit_op is not None:
        uf = unit_op.get("unit_fp32_bf16") or {}
        ob = unit_op.get("op_microbench_ms_per_step") or {}
        if uf:
            print("### Unit Exactness & Determinism (`FP32` + `BF16`)")
            print(
                "| Shape (`D`) | `fwd_fp32_ulp` | `fwd_bf16_ulp` | `bwd_max_diff` | `bwd_rerun_diff` | `scatter_rerun_diff` |"
            )
            print("|---|---:|---:|---:|---:|---:|")
            for s_name, u in uf.items():
                print(
                    f"| `{s_name}` (`D={u.get('D')}`) | `{u.get('fwd_fp32_max_diff', 0.0)}` | "
                    f"`{u.get('fwd_bf16_max_diff', 0.0)}` | "
                    f"`{u.get('bwd_fp32_max_diff', '—')}` (`rel={u.get('bwd_fp32_rel_l2', '—')}`) | "
                    f"`{u.get('bwd_rerun_max_diff', '—')}` | "
                    f"`{u.get('scatter_grad_rerun_max_diff', '—')}` |"
                )
            print()
        if ob:
            has_gen5 = any("sr48_a7_p2_gen5" in v for v in ob.values())
            print("### Isolated Op-Level CUDA-Event Microbenchmark (`ms/step` across `n_micro`)")
            if has_gen5:
                print(
                    "| Shape (`D`, `n_micro`) | Stock `v1` (`ms`) | `sr-53 G2b` (`ms`) | `A7-P2 Gen-5 r2` (`ms`) | `A7-P2 Gen-6r2` (`ms`) | Saved vs Stock | Speedup vs Stock |"
                )
                print("|---|---:|---:|---:|---:|---:|---:|")
                for s_name, b in ob.items():
                    st_ms = b["stock_v1"]["total_lex_step_ms"]
                    g2_ms = b["sr53_g2b"]["total_lex_step_ms"]
                    g5_ms = b["sr48_a7_p2_gen5"]["total_lex_step_ms"]
                    a7_ms = b["sr48_a7_p2"]["total_lex_step_ms"]
                    print(
                        f"| `{s_name}` (`D={b['D']}`, `m={b['n_micro']}`) | `{st_ms:.4f}` | `{g2_ms:.4f}` | "
                        f"`{g5_ms:.4f}` | **`{a7_ms:.4f}`** | **`-{b['saved_ms_vs_stock']:.4f} ms`** | **`{b['speedup_vs_stock_x']:.2f}x`** |"
                    )
            else:
                print(
                    "| Shape (`D`, `n_micro`) | Stock `v1` (`ms`) | `sr-53 G2b` (`ms`) | `A7-P2` (`ms`) | Saved vs Stock | Speedup vs Stock |"
                )
                print("|---|---:|---:|---:|---:|---:|")
                for s_name, b in ob.items():
                    st_ms = b["stock_v1"]["total_lex_step_ms"]
                    g2_ms = b["sr53_g2b"]["total_lex_step_ms"]
                    a7_ms = b["sr48_a7_p2"]["total_lex_step_ms"]
                    print(
                        f"| `{s_name}` (`D={b['D']}`, `m={b['n_micro']}`) | `{st_ms:.4f}` | `{g2_ms:.4f}` | "
                        f"**`{a7_ms:.4f}`** | **`-{b['saved_ms_vs_stock']:.4f} ms`** | **`{b['speedup_vs_stock_x']:.2f}x`** |"
                    )
            print()

    rows = bench_sum if bench_sum is not None else (([p130] if p130 else []) + shapes)
    rows = [r for r in rows if r]
    if rows:
        print("### 4-Shape x 200-Step Rule-12 End-to-End DDP Table (`max`-over-ranks post-20 median `ms/step` + Paired `AB-BA`)")
        print(
            "| Shape | Steps | `|dLoss_1|` | `max |dLoss|` | `RMS dLoss` | Seq Ref `ms` | Seq Cand `ms` | Seq `Delta ms` | `AB-BA` Ref `ms` | `AB-BA` Cand `ms` | `AB-BA` Paired `Delta ms` (`wins`) | Peak Alloc `GiB` (`Ref -> Cand`) | Rsv `GiB` (`Ref -> Cand`) |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| **`{r.get('shape')}`** | `{r.get('n_steps')}` | `{r.get('step1_abs_dloss')}` | "
                f"`{_fmt(r.get('max_abs_dloss'), 6)}` | `{_fmt(r.get('rms_dloss'), 6)}` | "
                f"`{_fmt(r.get('ref_med_ms_post20'), 3)}` | `{_fmt(r.get('cand_med_ms_post20'), 3)}` | "
                f"**`{_fmt(r.get('delta_ms'), 3, signed=True)}`** | "
                f"`{_fmt(r.get('abba_ref_med_ms'), 3)}` | `{_fmt(r.get('abba_cand_med_ms'), 3)}` | "
                f"**`{_fmt(r.get('abba_paired_med_delta_ms', r.get('abba_delta_ms')), 3, signed=True)}`** (`{r.get('abba_wins', '—')}`) | "
                f"`{_fmt(r.get('ref_peak_gb'), 3)} -> {_fmt(r.get('cand_peak_gb'), 3)}` | "
                f"`{_fmt(r.get('ref_rsv_gb'), 3)} -> {_fmt(r.get('cand_rsv_gb'), 3)}` |"
            )
        if p130 and "resume_step201_abs_dloss" in p130:
            print(
                f"\n- **Rule 12(e) Checkpoint / Optimizer State Exactness (`130M`)**: "
                f"`ckpt_keys_match={p130.get('ckpt_keys_match')}`, "
                f"`opt_keys_match={p130.get('opt_keys_match')}`, "
                f"`resume_step201_abs_dloss={p130.get('resume_step201_abs_dloss')}`"
            )


if __name__ == "__main__":
    main()
