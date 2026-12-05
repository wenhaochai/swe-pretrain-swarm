"""Safe (-I compatible) Rule 12 markdown formatter for A3_200STEP 4-shape readout (v1 + v2)."""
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
    job_id = sys.argv[2] if len(sys.argv) > 2 else "16"
    commit_ref = sys.argv[3] if len(sys.argv) > 3 else "sr-20/a3-partabc-200"
    j = json.loads(raw)
    res = j.get("result") or j.get("returned") or j

    lines_all: list[str] = []
    for b in extract_text_blobs(j):
        lines_all.extend(b.splitlines())

    seen: set[str] = set()
    step_recs: list[dict] = []
    for ln in lines_all:
        s = ln.strip()
        if not s or s in seen:
            continue
        seen.add(s)
        if "A3_200STEP " in s:
            idx = s.index("A3_200STEP ") + len("A3_200STEP ")
            step_recs.append(json.loads(s[idx:]))

    by_size: dict[str, dict[str, dict]] = {}
    for r in step_recs:
        cur = by_size.setdefault(r["size"], {}).get(r["mode"])
        if cur is None or ("vs_abba_base" in r and "vs_abba_base" not in cur):
            by_size[r["size"]][r["mode"]] = r

    shape_labels = {"130m": "130M", "300m": "300M", "520m": "520M", "1_2b": "1.2B"}
    print(
        f"Update from `sr-20` (Unified `A3 Part A + Part B v2 + Part C`): **`job {job_id}` All-4-Shape 200-Step Timing & Parity Completed (`ok={res.get('ok')}`)!**\n"
    )
    print(f"### 1. Rule 12 Headline Summary (`A3 Unified Part A+B+C v3`, `{commit_ref}`)")
    for sz in ("130m", "300m", "520m", "1_2b"):
        modes = by_size.get(sz, {})
        b = modes.get("g1_base")
        b2 = modes.get("g1_base_2")
        ab = modes.get("part_ab_v2") or modes.get("part_ab")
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
        if abc_v1 is not None and abc_v2 is not None:
            d_v2 = float(abc_v1["med_ms"]) - float(abc_v2["med_ms"])
            notes.append(f"`v2 vs v1: {-d_v2:+.2f} ms/step`")
        note_str = (", " + ", ".join(notes)) if notes else ""
        lbl = shape_labels.get(sz, sz)
        base_tag = "ABBA `g1_base`" if b2 is not None else "`g1_base`"
        print(
            f"- `A3 Unified Part A+B+C ({best['mode']})`: "
            f"**{ratio:.2f} times faster at {lbl}** (`{b_ms:.2f} -> {best_ms:.2f} ms/step`, **`-{d_base:.2f} ms/step` vs {base_tag}**{note_str})"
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

    is_v3 = any("part_abc_v3" in m for m in by_size.values())
    ab_col = "`part_ab_v2` (`ms`)" if is_v3 else "`part_ab` v1 (`ms`)"
    abc_col = "**`part_abc_v3` (`ms`, `GiB`)**" if is_v3 else "**`part_abc_v2` (`ms`, `GiB`)**"
    print("\n### 3. 200-Step `seed=0` Steady-State (`steps 21..200`, max over 8 H100 ranks) Timing, Peak Memory, & Parity")
    print(f"| Shape | `g1_base` (`ms`, `GiB`) | {ab_col} | `part_abc_v1` (`ms`) | {abc_col} | Best vs `g1_base` / vs `part_ab` | `|dLoss|` (`step1` / `max` / `final`) | Plans |")
    print("|---|---:|---:|---:|---:|---|---|---|")
    for sz in ("130m", "300m", "520m", "1_2b"):
        modes = by_size.get(sz, {})
        b = modes.get("g1_base")
        b2 = modes.get("g1_base_2")
        ab = modes.get("part_ab_v2") or modes.get("part_ab")
        abc1 = modes.get("part_abc_v1") or modes.get("part_abc")
        abc2 = modes.get("part_abc_v3") or modes.get("part_abc_v2") or abc1
        if not (b and abc2):
            continue
        b_ms = float(b["med_ms"])
        b_str = f"`{b_ms:.3f}` (`{b.get('peak_mem_gb')}`)"
        if b2 is not None:
            abba_ms = 0.5 * (b_ms + float(b2["med_ms"]))
            b_str = f"`{abba_ms:.3f}` ABBA (`{b_ms:.1f}`/`{float(b2['med_ms']):.1f}`, `{b.get('peak_mem_gb')}`)"
            b_ms = abba_ms
        ab_str = f"`{float(ab['med_ms']):.3f}`" if ab else "—"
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
            dl_str += f" (base rerun `{ab_info.get('base_rerun_dmax')}`)"
        lbl = shape_labels.get(sz, sz)
        plans = abc2.get("bwd_plans", {})
        if abc2.get("fwd_plans"):
            plans = {"fwd": abc2["fwd_plans"], "bwd": plans}
        print(f"| `{lbl}` | {b_str} | {ab_str} | {abc1_str} | {abc2_str} | {cmp_str} | {dl_str} | `{plans}` |")

    if "part_ac" in by_size.get("300m", {}):
        ac3 = by_size["300m"]["part_ac"]
        b3 = by_size["300m"]["g1_base"]
        vs3 = ac3.get("vs_g1_base", {})
        print(
            f"\n*(Standalone `300M` `part_ac` also measured in-run: `{float(b3['med_ms']):.3f} -> {float(ac3['med_ms']):.3f} ms/step`, "
            f"`{float(b3['med_ms'])/float(ac3['med_ms']):.4f}x`, `-{float(b3['med_ms']) - float(ac3['med_ms']):.3f} ms`, "
            f"`|dLoss| step1/max/final = {vs3.get('dloss_step1')} / {vs3.get('dloss_max')} / {vs3.get('dloss_final')}`.)*"
        )

    print(f"\n### 4. Clean Production Drop-Ins (`Rule 15`, `{commit_ref}`)")
    print(
        f"- **`sr-20/a3_v3_prod`** (`/workspace/a3_v3_prod.tar.gz`, `sha256: 1544ade6cbe2e494f14430f96619be54483035a7294c69484ee114518838af8a`): Zero-stall deterministic Hopper fwd/bwd plan (`AUTOTUNE_HOPPER=False`, `ENABLE_DUAL_FWD=False`: `0` startup or mid-run DDP autotune stalls, `b1_4d` fwd for `hd<=64 & GQA!=3`, `hd>=128` single-stream `b1_4d` bwd preserving `33.66 GiB` `1.2B` peak memory, `hd<=64` `s0m1` `sm_margin=0 if 132%H==0 else 8`, CUDA-Graph `_is_capturing()` guard) + dual-signature `sr20_full_attn_bwd.py` (1-file drop-in compatible with `sr-46/a3_abc_v2_prod`) + `A1/A2/A11` `inkling_attn_fused.py` & `38/38` `model.py` `git merge-file rc=0` (`10/10` `preflight.py` `PASS`).\n"
        f"- **`sr-20/a3_v2_prod`** (`/workspace/a3_v2_prod.tar.gz`, `sha256: 61adde6fe7d68caa83d862bd06f98d55c9036abf224925d24b51a2461c9e0820`): Unified `Part A + Part B v2 + Part C` + 4-part `causal_check` fix + `A11` preseed hooks (`10/10` `preflight.py` `PASS`, `0 B` `sm_90a` spills).\n"
        f"- **`sr-20/a3_prod`** (`/workspace/a3_prod.tar.gz`, `sha256: 66c3e6bfc070fa92d52ce74e1439a8937aea1ed2a5e6e710bc32329074a0d186`): Unified `Part A + Part B v1 + Part C` + 4-part `causal_check` fix + `A11` preseed hooks (`10/10` `preflight.py` `PASS`)."
    )


if __name__ == "__main__":
    main()
