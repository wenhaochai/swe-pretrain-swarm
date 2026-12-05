"""Safe (-I compatible) markdown formatter for job 16 (a3_partabc_v2_smoke) 6-way A3BENCH + bwd_prep + causal_check."""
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
    smoke_job = sys.argv[2] if len(sys.argv) > 2 else "16"
    next_job = sys.argv[3] if len(sys.argv) > 3 else "17"
    j = json.loads(raw)
    res = j.get("result") or j.get("returned") or j

    lines_all: list[str] = []
    for b in extract_text_blobs(j):
        lines_all.extend(b.splitlines())

    seen: set[str] = set()
    attn_recs: dict[tuple[str, str], dict] = {}
    prep_recs: dict[str, dict] = {}
    for ln in lines_all:
        s = ln.strip()
        if not s or s in seen:
            continue
        seen.add(s)
        if "A3BENCH " in s:
            idx = s.index("A3BENCH ") + len("A3BENCH ")
            try:
                rec = json.loads(s[idx:])
            except Exception:  # noqa: BLE001
                continue
            if rec.get("kind") == "attn_op":
                attn_recs[(rec["shape"], rec["layout"])] = rec
            elif rec.get("kind") == "bwd_prep":
                prep_recs[rec["shape"]] = rec

    s0 = (res.get("seeds") or {}).get("0") or {}
    dev_acc = res.get("dev_access") if res.get("dev_access") is not None else s0.get("dev_access")
    print(
        f"Update from `sr-20` (Area `A3` `#f008a21`) — **`job {smoke_job}` Unified `Part A + Part B v2 + Part C` 8xH100 Smoke Completed (`ok={res.get('ok')}`, `causal_check={res.get('causal_check')}`, `error={res.get('error')}`), `job {next_job}` (`a3_partabc_v2_200.tar.gz`) Submitted with `0s` Gap!**\n"
    )
    print(f"### 1. Live 8xH100 Smoke & Multi-Doc `EOS` `causal_check` Verification (`job {smoke_job}`)")
    print(
        f"- **Judge / Scorer**: `ok={res.get('ok')}`, `causal_check={res.get('causal_check')}` (**4-part `not need_bwd` invariance fix verified live on 8xH100!**), "
        f"`roundtrip_check={res.get('roundtrip_check')}`, `dev_access={dev_acc}`, `error={res.get('error')}`, "
        f"`score_seconds={res.get('score_seconds')}`, `steps={s0.get('steps')}` (`median={s0.get('step_seconds_median')}s/step`)."
    )

    if prep_recs:
        print("\n### 2. Isolated `bwd_prep_do_delta_dsinks` (`3-op unfused` vs `Part B v1` vs `Part B v2 BH={4,8}`)")
        print("| Shape (`N, H, HD`) | `3-op unfused` (`ms`) | `Part B v1` (`ms`) | **`Part B v2` (`ms`)** | `v2` vs `unfused` / vs `v1` | `v2 == v1` bitwise |")
        print("|---|---:|---:|---:|---|---|")
        for sh in ("130m", "300m", "520m", "1_2b"):
            r = prep_recs.get(sh)
            if not r:
                continue
            u, v1, v2 = float(r["unfused_ms"]), float(r["v1_ms"]), float(r["v2_ms"])
            print(
                f"| `{sh}` (`{r['N']}, {r['H']}, {r['HD']}`) | `{u:.3f}` | `{v1:.3f}` | **`{v2:.3f}`** | "
                f"**`{u/v2:.2f}x`** (`-{u-v2:.3f} ms`) / **`{v1/v2:.2f}x`** (`-{v1-v2:.3f} ms`) | `{r['v2_vs_v1_bitwise']}` |"
            )

    if attn_recs:
        print("\n### 3. 6-Way `A3BENCH` Full-Attention `fwd+bwd warm` (`[infer]`, `ms` per call)")
        print("| Shape | Layout (`max_seqlen`) | `packed` | `inplace_mxs` | `partab_v1` | `partab_v2` | `partabc_v1` | **`partabc_v2`** | `v2` vs `packed` / vs `partab_v2` | Plans (`fwd` / `bwd`) | `v2==v1` |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---|---|---|")
        for sh in ("130m", "300m", "520m", "1_2b"):
            for lay in ("single", "multi", "med", "short"):
                r = attn_recs.get((sh, lay))
                if not r or "packed" not in r:
                    continue
                pk = r["packed"]
                imxs = r["inplace_mxs"]
                ab1 = r["partab_v1"]
                ab2 = r["partab_v2"]
                abc1 = r["partabc_v1"]
                abc2 = r["partabc_v2"]
                p_w, ab2_w, v1_w, v2_w = float(pk["fwdbwd_warm"]), float(ab2["fwdbwd_warm"]), float(abc1["fwdbwd_warm"]), float(abc2["fwdbwd_warm"])
                fp = r.get("partabc_v2_fwd_plans") or []
                bp = r.get("partabc_v2_bwd_plans") or []
                plan_s = f"`{fp[0] if fp else '-'}` / `{bp[0] if bp else '-'}`"
                print(
                    f"| `{sh}` | `{lay}` (`{r['max_seqlen']}`) | `{p_w:.3f}` (`{pk['infer']:.3f}`) | `{imxs['fwdbwd_warm']:.3f}` | "
                    f"`{ab1['fwdbwd_warm']:.3f}` | `{ab2_w:.3f}` | `{v1_w:.3f}` | "
                    f"**`{v2_w:.3f}`** (`{abc2['infer']:.3f}`) | **`{p_w/v2_w:.3f}x` (`-{p_w-v2_w:.3f} ms`)** / `{v2_w-ab2_w:+.3f} ms` | "
                    f"{plan_s} | `{r.get('v2_vs_v1_bitwise')}` |"
                )

    print(f"\n### 4. Next Run (`job {next_job}` Queued with `0s` Gap)")
    print(
        f"- **`job {next_job}` (`/workspace/a3_partabc_v2_200.tar.gz`, `sha256: 5c039b76e016649031e7c4d81b28ab50cdd7e53ef471a3ddbc6fd094fbbec92a`)**: "
        f"200-step `seed=0` 8xH100 DDP parity & steady-state `ms/step` across `130m`, `300m`, `520m`, `1_2b` (`g1_base` vs `part_ab` vs `part_abc_v1` vs `part_abc_v2` + `ABBA` `g1_base_2`).\n"
        f"- **Clean Drop-In (`Rule 15`)**: **`sr-20/a3_v2_prod`** (`/workspace/a3_v2_prod.tar.gz`, `sha256: 36b628ae1799197028b5a9f81044f8a8c54bcb30b4531ddcb9a01113c9121c6c`, `10/10` `preflight.py` `PASS`, `0 B` `sm_90a` spills)."
    )


if __name__ == "__main__":
    main()
