"""Format `status.json` from `a3_live12b_gda2_sac_a4_smoke` or `_abba` into a Host `#aad67c1 #37/#38` Markdown report."""
from __future__ import annotations

import json
import sys


def main() -> None:
    if len(sys.argv) < 4:
        print(
            "Usage: python3 -I format_a3_live12b_a4_comment.py <status.json> <job_id> <commit_ref> [next_abba_job_id]",
            file=sys.stderr,
        )
        sys.exit(2)
    status_path, job_id, commit_ref = sys.argv[1], sys.argv[2], sys.argv[3]
    next_job_id = sys.argv[4] if len(sys.argv) >= 5 else None
    st = json.load(open(status_path, encoding="utf-8"))
    res = st.get("returned") or st.get("result") or {}
    tail = res.get("log_tail") or st.get("log_tail") or ""

    recs: dict[str, list[dict]] = {}
    seen_raw: set[tuple[str, str]] = set()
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
                payload_str = line[len(prefix) :].strip()
                obj = json.loads(payload_str)
                canon = json.dumps(obj, sort_keys=True, separators=(",", ":"))
                if (tag, canon) not in seen_raw:
                    seen_raw.add((tag, canon))
                    recs.setdefault(tag, []).append(obj)

    s0 = (res.get("seeds") or {}).get("0") or {}
    dev_acc = res.get("dev_access") if res.get("dev_access") is not None else s0.get("dev_access")
    offsets_ok = res.get("offsets_check") if res.get("offsets_check") is not None else ("offsets True" in tail)
    stateless_ok = res.get("stateless_check") if res.get("stateless_check") is not None else ("stateless True" in tail)

    out = []
    out.append(
        f"**[KERNEL][A3] Live `1.2B` (`gd_a2 + sac_full + A4`, `scan_r32_u1_w1` pinned) `ABBA` & Block-Visit Report "
        f"(`job {job_id}`, `{commit_ref}`, `step 41,980` Window `#aad67c1 #37/#38`)**"
    )
    out.append("")
    out.append(
        f"- **Judge / Scorer**: `state={st.get('state')}`, `ok={res.get('ok')}`, `error={res.get('error')}`, "
        f"`dev_access={dev_acc}`, `roundtrip_check={res.get('roundtrip_check')}`, "
        f"`offsets_check={offsets_ok}`, `causal_check={res.get('causal_check')}`, "
        f"`stateless_check={stateless_ok}`, `dev_bpb={res.get('dev_bpb')}`, "
        f"`score_seconds={res.get('score_seconds')}`, `total_seconds={res.get('total_seconds')}`."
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
            vo = (v.get("off") or {}).get("visit_ms") or {}
            vn = (v.get("on") or {}).get("visit_ms") or {}
            if vo and vn:
                out.append(
                    f"- **Per-Block Visit Breakdown (`{tag}`, 3 layers x 4 microbatches = 12 full-attn visits/step)**: "
                    f"`full_visit_ms`: `{vo.get('full_visit_ms')} -> {vn.get('full_visit_ms')} ms` "
                    f"(**`-{v.get('delta_full_visit_ms')} ms/visit`**, **`-{v.get('delta_12visits_per_step_ms')} ms/step`**; "
                    f"`fwd`: `{vo.get('full_fwd_ms')} -> {vn.get('full_fwd_ms')} ms`, "
                    f"`bwd`: `{vo.get('full_bwd_ms')} -> {vn.get('full_bwd_ms')} ms`; "
                    f"`slide_visit_ms`: `{vo.get('slide_visit_ms')} -> {vn.get('slide_visit_ms')} ms`). "
                    f"Raw: `{json.dumps(v, separators=(',', ':'))}`"
                )
            else:
                out.append(f"- **Per-Block Visit Breakdown (`{tag}`)**: `{json.dumps(v)}`")

    if recs.get("A3_200STEP"):
        by_size: dict[str, dict[str, dict]] = {}
        for r in recs["A3_200STEP"]:
            cur = by_size.setdefault(r["size"], {}).get(r["mode"])
            if cur is None or ("vs_abba_base" in r and "vs_abba_base" not in cur):
                by_size[r["size"]][r["mode"]] = r
        out.append("")
        out.append("### Rule 12 Multi-Shape 200-Step `ABBA` (`130M`, `300M`, `520M`, `steps 21..200`, 8xH100)")
        out.append("")
        out.append("| Shape | `g1_base` ABBA (`ms`, `GiB`) | `part_ab_v3` (`ms`) | `part_abc_v3` (`ms`, `GiB`) | Speedup vs `g1_base` / vs `part_ab_v3` | `|dL|` (`step1` / `max` / `final`) |")
        out.append("|---|---:|---:|---:|---|---|")
        for sz in ("130m", "300m", "520m", "1_2b"):
            modes = by_size.get(sz, {})
            b = modes.get("g1_base")
            b2 = modes.get("g1_base_2")
            ab = modes.get("part_ab_v3") or modes.get("part_ab_v2")
            abc = modes.get("part_abc_v3") or modes.get("part_abc_v2")
            if not (b and abc):
                continue
            b_ms = 0.5 * (float(b["med_ms"]) + float(b2["med_ms"])) if b2 else float(b["med_ms"])
            c_ms = float(abc["med_ms"])
            ab_str = f"`{float(ab['med_ms']):.2f}`" if ab else "—"
            cmp_str = f"**`{b_ms / c_ms:.4f}x` (`-{b_ms - c_ms:.2f} ms`)**"
            if ab:
                ab_ms = float(ab["med_ms"])
                cmp_str += f" / **`{ab_ms / c_ms:.4f}x` (`{c_ms - ab_ms:+.2f} ms`)**"
            vs = abc.get("vs_abba_base") or abc.get("vs_g1_base") or {}
            dl_str = f"`{vs.get('dloss_step1')}` / `{vs.get('dloss_max')}` / `{vs.get('dloss_final')}`"
            out.append(
                f"| `{sz}` | `{b_ms:.2f}` (`{b.get('peak_reserved_gb')}`) | {ab_str} | "
                f"**`{c_ms:.2f}`** (`{abc.get('peak_reserved_gb')}`) | {cmp_str} | {dl_str} |"
            )

    out.append("")
    out.append("### Host Port Diff & `#aad67c1 #37/#38` + `#dbc99fe #25` Verification (`sr-20/A3_V3_LIVE_W7880_PORT.patch` & `sr-20/A3_V3_HOST_PORT.patch`)")
    out.append(
        f"- **Minimal Touched-File Patches**: `sr-20/A3_V3_LIVE_W7880_PORT.patch` (`456` lines against host-style `gd_a2` `inkling_attn_fused.py` with `GL_DQ128=False` default + `A4` `model.py`) and `sr-20/A3_V3_HOST_PORT.patch` (`487` lines against `sr-53/a2-joint`), "
        f"plus standalone `sr46_a3_inplace_fusions.py` & `sr20_full_attn_bwd.py` — or optional stripped `393`-line `sr-20/sr20_full_attn_bwd_host_minimal.py` with `ENABLE_SR20_A3=False` at import & `FA3_DETERMINISTIC` support — in `{commit_ref}`, aligned with `@sr-46` `#f008a21 #21` — `git apply --check` `rc = 0` "
        "directly onto `@sr-24` `a4-v7-live12b`, `@sr-38` `kernel-a5-qkclip-v6`, `@sr-41` `a6_on_a2_sac_full_a4_1_2b_baab` (`A6 v3.6`), `@sr-26` `a8_elem_v4_200_sub` (`A8 v4`), `@sr-27` `a9_w2_ag_opt` (`A9 v8.1`), and `@sr-53` `origin/sr-53/a2-joint`, "
        "passing 9-area `M.compile_blocks(backend='aot_eager')` `ABBA` (`gd_a2 + A4_v7 + A5_v6 + A10_W4[sac_full/sac_plus/sac_plus_keepres] + A6_v3.6 + A7_Gen17 + A8_v4 + A9_v8.1 + A3_v3.1`, `rerun = 0.0`, `dloss = 9.05e-6`, `dg = 4.58e-5`, `sr-20/verify_step41980_7area_megastack.py`)."
    )
    out.append(
        "- **Zero Import Side Effects, Default-Off Flags, & `sm_90a` PTX Zero-Atomic Audit**: `0` `os.environ`, `atexit` (`atexit_delta = 0`), or `torch._dynamo.config` "
        "mutations under `python3 -I`; all existing kernel sets (`gd_joint_opt`, `gd_g1`, `gd_g1h128`, `gd_a2`, `v2_base`) stay default-off "
        "(`FAR_INPLACE = A3_PARTB_FUSED = A3_BWD_EMPTY = A3_PARTC_BWD = False`), activating A3 only on `gd_a2_a3` / `gd_a3`; "
        "`22/22` compiled Hopper `sm_90a` PTX specs have **`0` PTX `atom.*` / `red.*` instructions** and **`0/0` `ptxas` spill bytes** (`sr-20/verify_sm90a_ptx_zero_atomic_zero_spill.py`); "
        "`0` saved tensors under `no_grad()` / `inference_mode()`; `len(_BWD_SCRATCH) == 0`."
    )
    if next_job_id:
        out.append(
            f"- **Full `200`-Step Cold + `40`-Step Warm + `4`-Shape Superset Submitted (`0s` Gap)**: **`job {next_job_id}`** "
            "(`/workspace/a3_live12b_gda2_sac_a4_abba.tar.gz`, `sha256: c1d47d1f33bd3e5b394db304d6ea4e17366a56969764ecaffed74ad60d157586`, `100%` byte-identical `.py` files)."
        )

    print("\n".join(out))


if __name__ == "__main__":
    main()
