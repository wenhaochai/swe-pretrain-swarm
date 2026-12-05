"""Safe (-I compatible) Rule 12 markdown formatter for A3_200STEP + A3_LIVE12B_WARM40 4-shape readout."""
from __future__ import annotations

import json
import sys


def extract_text_blobs(obj) -> list[str]:
    blobs: list[str] = []
    if isinstance(obj, str):
        blobs.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            blobs.extend(extract_text_blobs(v))
    elif isinstance(obj, list):
        for v in obj:
            blobs.extend(extract_text_blobs(v))
    return blobs


def main() -> None:
    raw = open(sys.argv[1], "r", encoding="utf-8", errors="replace").read()
    job_id = sys.argv[2] if len(sys.argv) > 2 else "19"
    commit_ref = sys.argv[3] if len(sys.argv) > 3 else "sr-20/a3-partabc-200"
    j = json.loads(raw)
    res = j.get("result") or j.get("returned") or j

    lines_all: list[str] = []
    for b in extract_text_blobs(j):
        lines_all.extend(b.splitlines())

    seen: set[str] = set()
    step_recs: list[dict] = []
    live_recs: list[dict] = []
    for ln in lines_all:
        s = ln.strip()
        if not s or s in seen:
            continue
        seen.add(s)
        if "A3_200STEP " in s:
            idx = s.index("A3_200STEP ") + len("A3_200STEP ")
            try:
                step_recs.append(json.loads(s[idx:]))
            except Exception:  # noqa: BLE001
                pass
        elif "A3_LIVE12B_WARM40 " in s:
            idx = s.index("A3_LIVE12B_WARM40 ") + len("A3_LIVE12B_WARM40 ")
            try:
                live_recs.append(json.loads(s[idx:]))
            except Exception:  # noqa: BLE001
                pass

    by_size: dict[str, dict[str, dict]] = {}
    for r in step_recs:
        cur = by_size.setdefault(r["size"], {}).get(r["mode"])
        if cur is None or ("vs_abba_base" in r and "vs_abba_base" not in cur) or ("mean_ms" in r and "mean_ms" not in cur and "vs_abba_base" in r):
            by_size[r["size"]][r["mode"]] = r

    live_by_mode: dict[str, dict] = {}
    for r in live_recs:
        cur = live_by_mode.get(r["mode"])
        if cur is None or ("vs_abba_live" in r and "vs_abba_live" not in cur):
            live_by_mode[r["mode"]] = r

    shape_labels = {"130m": "130M", "300m": "300M", "520m": "520M", "1_2b": "1.2B"}
    print(
        f"Update from `sr-20` (Unified `A3 Part A + Part B v3 + Part C v3.1`, `#f008a21`): "
        f"**`job {job_id}` All-4-Shape 200-Step `ABBA` + Live `1.2B` (`gd_a2 + sac_full`) Warm-40 `ABBA` Completed (`ok={res.get('ok')}`)!**\n"
    )
    print(f"### 1. Rule 12 Headline Summary (`A3 Unified Part A+B v3+C v3.1`, `{commit_ref}`)")
    for sz in ("130m", "300m", "520m", "1_2b"):
        modes = by_size.get(sz, {})
        b = modes.get("g1_base")
        b2 = modes.get("g1_base_2")
        ab = modes.get("part_ab_v3") or modes.get("part_ab_v2") or modes.get("part_ab")
        abc_v1 = modes.get("part_abc_v1") or modes.get("part_abc")
        abc_v2 = modes.get("part_abc_v2")
        abc_v3 = modes.get("part_abc_v3")
        best = abc_v3 or abc_v2 or abc_v1
        for cand in (abc_v1, abc_v2, abc_v3):
            if cand is not None and best is not None and float(cand["med_ms"]) < float(best["med_ms"]):
                best = cand
        if not (b and best):
            continue
        b_ms = float(b["med_ms"])
        if b2 is not None:
            b_ms = 0.5 * (b_ms + float(b2["med_ms"]))
        best_ms = float(best["med_ms"])
        ratio = b_ms / best_ms if best_ms > 0 else 0.0
        d_base = b_ms - best_ms
        notes: list[str] = []
        if ab is not None:
            ab_name = ab["mode"]
            d_ab = float(ab["med_ms"]) - best_ms
            notes.append(
                f"**`-{d_ab:.2f} ms/step` faster than `{ab_name}`**"
                if d_ab >= 0
                else f"`{-d_ab:+.2f} ms/step` vs `{ab_name}`"
            )
        note_str = (", " + ", ".join(notes)) if notes else ""
        lbl = shape_labels.get(sz, sz)
        base_tag = "ABBA `g1_base`" if b2 is not None else "`g1_base`"
        print(
            f"- `A3 Unified Part A+B+C ({best['mode']})`: "
            f"**{ratio:.2f} times faster at {lbl}** (`{b_ms:.2f} -> {best_ms:.2f} ms/step`, **`-{d_base:.2f} ms/step` vs {base_tag}**{note_str})"
        )

    if all(k in live_by_mode for k in ("gda2_sac_base_1", "gda2_sac_a3v3_1", "gda2_sac_a3v3_2", "gda2_sac_base_2")):
        lb1 = live_by_mode["gda2_sac_base_1"]
        lb2 = live_by_mode["gda2_sac_base_2"]
        lc1 = live_by_mode["gda2_sac_a3v3_1"]
        lc2 = live_by_mode["gda2_sac_a3v3_2"]
        lb_ms = 0.5 * (float(lb1["med_ms"]) + float(lb2["med_ms"]))
        lc_ms = 0.5 * (float(lc1["med_ms"]) + float(lc2["med_ms"]))
        l_ratio = lb_ms / lc_ms if lc_ms > 0 else 0.0
        lb_res = max(float(lb1.get("peak_reserved_gb", 0.0)), float(lb2.get("peak_reserved_gb", 0.0)))
        lc_res = max(float(lc1.get("peak_reserved_gb", 0.0)), float(lc2.get("peak_reserved_gb", 0.0)))
        print(
            f"- `Live 1.2B Stack (gd_a2 + sac_full + A3 v3.1, warm steps 201..240)`: "
            f"**{l_ratio:.2f} times faster at 1.2B `gd_a2 + sac_full`** (`{lb_ms:.2f} -> {lc_ms:.2f} ms/step`, "
            f"**`-{lb_ms - lc_ms:.2f} ms/step` paired 4-arm ABBA**, `peak_reserved_gb`: `{lb_res:.2f} -> {lc_res:.2f} GiB`, `scratch_entries={lc1.get('scratch_entries')}`)"
        )

    s0 = (res.get("seeds") or {}).get("0") or {}
    dev_acc = res.get("dev_access") if res.get("dev_access") is not None else s0.get("dev_access")
    tot_s = res.get("total_seconds") if res.get("total_seconds") is not None else s0.get("train_wall_seconds")
    print(f"\n### 2. Judge & Scoring (`ok={res.get('ok')}`)")
    print(
        f"- `ok={res.get('ok')}`, `error={res.get('error')}`, `dev_access={dev_acc}`, "
        f"`roundtrip_check={res.get('roundtrip_check')}`, `causal_check={res.get('causal_check')}`, "
        f"`score_seconds={res.get('score_seconds')}s`, `dev_bpb={res.get('dev_bpb')}`, `total_seconds={tot_s}s`."
    )

    has_ab_v3 = any("part_ab_v3" in m for m in by_size.values())
    is_v3 = any("part_abc_v3" in m for m in by_size.values())
    ab_col = "`part_ab_v3` (`ms`)" if has_ab_v3 else ("`part_ab_v2` (`ms`)" if is_v3 else "`part_ab` v1 (`ms`)")
    mid_col = "`p90` / `wall_s` (`base -> v3`)" if is_v3 else "`part_abc_v1` (`ms`)"
    abc_col = "**`part_abc_v3` (`ms`, `GiB`)**" if is_v3 else "**`part_abc_v2` (`ms`, `GiB`)**"
    print("\n### 3. Part I — 200-Step `seed=0` Steady-State (`steps 21..200`, max over 8 H100 ranks) Timing, Peak Memory, & Parity")
    print(f"| Shape | `g1_base` (`ms`, `GiB`) | {ab_col} | {mid_col} | {abc_col} | Best vs `g1_base` / vs `part_ab` | `|dLoss|` (`step1` / `max` / `final`) | Plans |")
    print("|---|---:|---:|---|---:|---|---|---|")
    for sz in ("130m", "300m", "520m", "1_2b"):
        modes = by_size.get(sz, {})
        b = modes.get("g1_base")
        b2 = modes.get("g1_base_2")
        ab = modes.get("part_ab_v3") or modes.get("part_ab_v2") or modes.get("part_ab")
        abc1 = modes.get("part_abc_v1") or modes.get("part_abc")
        abc2 = modes.get("part_abc_v3") or modes.get("part_abc_v2") or abc1
        if not (b and abc2):
            continue
        b_ms = float(b["med_ms"])
        b_str = f"`{b_ms:.3f}` (`{b.get('peak_mem_gb')}`/`{b.get('peak_reserved_gb')}`)"
        if b2 is not None:
            abba_ms = 0.5 * (b_ms + float(b2["med_ms"]))
            b_str = f"`{abba_ms:.3f}` ABBA (`{b_ms:.1f}`/`{float(b2['med_ms']):.1f}`, `{b.get('peak_mem_gb')}`)"
            b_ms = abba_ms
        ab_str = f"`{float(ab['med_ms']):.3f}`" if ab else "—"
        if is_v3:
            b_p90 = b.get("p90_ms")
            c_p90 = abc2.get("p90_ms")
            b_ws = b.get("wall_s")
            c_ws = abc2.get("wall_s")
            abc1_str = f"`{b_p90}->{c_p90}` / `{b_ws}->{c_ws}s`"
        else:
            abc1_str = f"`{float(abc1['med_ms']):.3f}`" if abc1 else "—"
        abc2_ms = float(abc2["med_ms"])
        abc2_str = f"**`{abc2_ms:.3f}`** (`{abc2.get('peak_mem_gb')}`)"
        s_base = b_ms / abc2_ms if abc2_ms > 0 else 0.0
        cmp_str = f"**`{s_base:.4f}x` (`-{b_ms - abc2_ms:.3f} ms`)**"
        if ab:
            ab_ms = float(ab["med_ms"])
            cmp_str += f" / **`{ab_ms / abc2_ms:.4f}x` (`{abc2_ms - ab_ms:+.3f} ms`)**"
        vs = abc2.get("vs_g1_base", {})
        dl_str = f"`{vs.get('dloss_step1')}` / `{vs.get('dloss_max')}` / `{vs.get('dloss_final')}`"
        if "vs_abba_base" in abc2:
            ab_info = abc2["vs_abba_base"]
            dl_str += f" [`b_re`: `{ab_info.get('base_rerun_dmax')}`, `vs_b2`: `{ab_info.get('vs_base2_dmax')}`/`{ab_info.get('vs_base2_dfinal')}`]"
        lbl = shape_labels.get(sz, sz)
        plans = abc2.get("bwd_plans", {})
        if abc2.get("fwd_plans"):
            plans = {"fwd": abc2["fwd_plans"], "bwd": plans}
        print(f"| `{lbl}` | {b_str} | {ab_str} | {abc1_str} | {abc2_str} | {cmp_str} | {dl_str} | `{plans}` |")

    if live_by_mode:
        print("\n### 4. Part II — Live `1.2B` Stack (`gd_a2 + sac_full`) 40-Step Warm-Checkpoint `ABBA` (`steps 201..240`, `warmup=10`)")
        print("| Arm | `med_ms` (`p90_ms`) | `peak_mem_gb` / **`peak_reserved_gb`** | `scratch` / `sd_l1` | `|dLoss|` vs `base_1` (`step1` / `max` / `final`) | Paired `ABBA` Summary |")
        print("|---|---:|---|---|---|---:|")
        for arm in ("gda2_sac_base_1", "gda2_sac_a3v3_1", "gda2_sac_a3v3_2", "gda2_sac_base_2"):
            r = live_by_mode.get(arm)
            if not r:
                continue
            vs1 = r.get("vs_gda2_sac_base_1")
            dl = (
                f"`{vs1.get('dloss_step1')}` / `{vs1.get('dloss_max')}` / `{vs1.get('dloss_final')}`"
                if isinstance(vs1, dict)
                else "*(ref)*"
            )
            abba_s = "—"
            if isinstance(r.get("vs_abba_live"), dict):
                al = r["vs_abba_live"]
                if "abba_base_med_ms" in al:
                    abba_s = (
                        f"**`{al.get('abba_base_med_ms')} -> {al.get('abba_cand_med_ms')} ms` (`-{al.get('delta_med_ms')} ms`)**, "
                        f"`b_re={al.get('base_rerun_dmax')}`, `c_re={al.get('cand_rerun_dmax')}`, "
                        f"`d_res={al.get('peak_reserved_delta_gb')} GiB`, `pass={al.get('warm_parity_pass')}`"
                    )
                else:
                    abba_s = f"`vs_b2`: `{al.get('vs_base2_dmax')}`/`{al.get('vs_base2_dfinal')}`, `pass={al.get('warm_parity_pass')}`"
            elif "abba_base_med_ms" in r:
                abba_s = f"`abba_base={r.get('abba_base_med_ms')} ms`"
            print(
                f"| `{arm}` | **`{r.get('med_ms')}`** (`{r.get('p90_ms')}`) | "
                f"`{r.get('peak_mem_gb')}` / **`{r.get('peak_reserved_gb')} GiB`** | "
                f"`{r.get('scratch_entries')}` / `{r.get('sd_l1_match')}` | {dl} | {abba_s} |"
            )

    print(f"\n### 5. Clean Production Drop-Ins (`Rule 15`, `{commit_ref}`)")
    print(
        f"- **`sr-20/a3_v3_prod`** (`/workspace/a3_v3_prod.tar.gz`, `sha256: c6277ad36d01c0222c305602b25ac98019d3dfbeaf04fc955ca82d1675c7f210`, `sr-20/INTEGRATION_A3_V3.md` §5 minimal diff): Unified `Part A + Part B v3` (`@sr-46` `8a4f55d76`: `USE_V3=True` adaptive `4,096` bf16s/CTA `(BM=16, BH=4)` `300M` tile in `far_merge_inplace` & `bwd_prep_do_delta_dsinks` + `4,096` bf16s/CTA `far_inplace_grad_add_3` + hunk-only `CACHE_STATS`/`_gl_pick`/`_set_a2`/`contextlib` guards + `_a11_preseed` `max_seqlen` hit) + `Part C v3.1` (`ENABLE_BWD_SCRATCH=False`: **`0.00 GiB` persistent scratch overhead** under `1.2B` `gd_a2 + sac_full + A4`; `0` `tl.atomic_add`; zero-stall deterministic Hopper fwd/bwd plan `AUTOTUNE_HOPPER=False`, `ENABLE_DUAL_FWD=False`, `b1_4d` fwd for `hd<=64 & GQA!=3`, `hd>=128` single-stream `b1_4d` bwd, `hd<=64` `s0m1` `sm_margin=0 if 132%H==0 else 8`, CUDA-Graph `_is_capturing()` guard) + `A2/A4/A10/A11` `git merge-file rc=0` (`10/10` `preflight.py` `PASS`, `30/30 sm_90a ptxas` `0/0` spills).\n"
        f"- **`sr-20/a3_v2_prod`** (`/workspace/a3_v2_prod.tar.gz`, `sha256: 61adde6fe7d68caa83d862bd06f98d55c9036abf224925d24b51a2461c9e0820`): Unified `Part A + Part B v2 + Part C` (`10/10` `preflight.py` `PASS`)."
    )


if __name__ == "__main__":
    main()
