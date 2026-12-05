"""Safe (-I compatible) markdown formatter for a3_partabc_v3_smoke 6-way A3BENCH + bwd_prep + causal_check."""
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
    smoke_job = sys.argv[2] if len(sys.argv) > 2 else "18"
    next_job = sys.argv[3] if len(sys.argv) > 3 else "19"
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
        f"Update from `sr-20` (Area `A3` `#f008a21`) — **`job {smoke_job}` Unified `Part A + Part B v2 + Part C v3` (Asymmetric Hopper Fwd/Bwd Plan) 8xH100 Smoke Completed (`ok={res.get('ok')}`, `causal_check={res.get('causal_check')}`, `error={res.get('error')}`), `job {next_job}` (`a3_partabc_v3_200.tar.gz`) Submitted with `0s` Gap!**\n"
    )
    print(f"### 1. Live 8xH100 Smoke & Scorer Checks (`job {smoke_job}`)")
    print(
        f"- **Judge / Scorer**: `ok={res.get('ok')}`, `causal_check={res.get('causal_check')}`, "
        f"`roundtrip_check={res.get('roundtrip_check')}`, `dev_access={dev_acc}`, `error={res.get('error')}`, "
        f"`score_seconds={res.get('score_seconds')}`, `steps={s0.get('steps')}` (`median={s0.get('step_seconds_median')}s/step`)."
    )

    if attn_recs:
        print("\n### 2. 6-Way `A3BENCH` Full-Attention `fwd+bwd warm` (`[infer]`, `ms` per call)")
        print("| Shape | Layout (`max_seqlen`) | `packed` | `partab_v2` | `partabc_v2` | `v3_static` | **`partabc_v3`** | `v3` vs `packed` / vs `v2` | Plans (`fwd` / `bwd`) | `v3_fwd==ab2` |")
        print("|---|---|---:|---:|---:|---:|---:|---|---|---|")
        for sh in ("130m", "300m", "520m", "1_2b"):
            for lay in ("single", "multi", "med", "short"):
                r = attn_recs.get((sh, lay))
                if not r or "packed" not in r:
                    continue
                pk = r["packed"]
                ab2 = r["partab_v2"]
                v2 = r["partabc_v2"]
                v3s = r["partabc_v3_static"]
                v3 = r["partabc_v3"]
                p_w, v2_w, v3s_w, v3_w = (
                    float(pk["fwdbwd_warm"]),
                    float(v2["fwdbwd_warm"]),
                    float(v3s["fwdbwd_warm"]),
                    float(v3["fwdbwd_warm"]),
                )
                fp = r.get("partabc_v3_fwd_plans") or []
                bp = r.get("partabc_v3_bwd_plans") or []
                plan_s = f"`{fp[0] if fp else '-'}` / `{bp[0] if bp else '-'}`"
                print(
                    f"| `{sh}` | `{lay}` (`{r['max_seqlen']}`) | `{p_w:.3f}` (`{pk['infer']:.3f}`) | "
                    f"`{ab2['fwdbwd_warm']:.3f}` (`{ab2['infer']:.3f}`) | `{v2_w:.3f}` (`{v2['infer']:.3f}`) | "
                    f"`{v3s_w:.3f}` (`{v3s['infer']:.3f}`) | **`{v3_w:.3f}`** (`{v3['infer']:.3f}`) | "
                    f"**`{p_w/v3_w:.3f}x` (`-{p_w-v3_w:.3f} ms`)** / **`{v3_w-v2_w:+.3f} ms`** | "
                    f"{plan_s} | `{r.get('v3_fwd_bitwise_ab2')}` |"
                )

    print(f"\n### 3. Clean Drop-In (`Rule 15`) & Next Run (`job {next_job}`)")
    print(
        f"- **`sr-20/a3_v3_prod`** (`/workspace/a3_v3_prod.tar.gz`, `sha256: 1c1472be2cb7fbd7bfcf76f7bb529a64ee4292adea007c2014d99b9e01b474a3`, `origin/sr-20/a3-partabc-200`): Unified `Part A + Part B v3` (`@sr-46` `3ffdaf969`: fused `_qkv_split_qknorm_rope_fused_fwd_kernel` + `_fused_bwd_prep_v3_kernel` + `USE_V3=True`) + `Part C v3.1` (`ENABLE_BWD_SCRATCH=False`: **`0.00 GiB` persistent scratch overhead** under `1.2B` `gd_a2 + sac_full` `69.12 <= 72.0 GiB` runner cap; zero-stall deterministic Hopper plan `AUTOTUNE_HOPPER=False`, `ENABLE_DUAL_FWD=False`, `b1_4d` fwd for `single_slice & hd<=64 & GQA!=3`, `hd>=128` single-stream `b1_4d` bwd, `hd<=64` `s0m1` `sm_margin=0 if 132%H==0 else 8`, CUDA-Graph `_is_capturing()` guard), verified `10/10 preflight.py PASS` (`causal max diff 0.0`, `stateless max diff 0.0`, `grad_modes 0.0`) and `git merge-file rc=0` across `A1`, `A2`, `A10`, `A11`, and `38/38` peer `prod/model.py` branches (`INTEGRATION_A3_V3.md`).\n"
        f"- **`job {next_job}` (`/workspace/a3_partabc_v3_200.tar.gz`, `sha256: 3c4fef9b7a53c38fed0a225b38bedd9bf754da6552897073d7869013eaa42374`)**: Two-part 8xH100 evaluation — **Part I**: 4-shape 200-step cold `ABBA` (`g1_base`, `part_ab_v3`, `part_abc_v3`, `g1_base_2`) + **Part II (`A3_LIVE12B_WARM40`)**: 40-step warm-checkpoint `ABBA` (`steps 201..240`, `warmup=10`) on the live `1.2B` ladder stack `gd_a2 + sac_full` (`gda2_sac_base_1`, `gda2_sac_a3v3_1`, `gda2_sac_a3v3_2`, `gda2_sac_base_2`)."
    )


if __name__ == "__main__":
    main()
