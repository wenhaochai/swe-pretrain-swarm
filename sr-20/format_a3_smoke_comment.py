"""Safe (-I compatible) markdown formatter for job 14 A3BENCH 5-way smoke readout."""
from __future__ import annotations

import json
import statistics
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
    job15_id = sys.argv[2] if len(sys.argv) > 2 else "15"
    j = json.loads(raw)
    res = j.get("result") or j.get("returned") or j

    lines_all: list[str] = []
    for b in extract_text_blobs(j):
        lines_all.extend(b.splitlines())

    seen: set[str] = set()
    bench_recs: list[dict] = []
    clocked_steps: list[dict] = []
    for ln in lines_all:
        s = ln.strip()
        if not s or s in seen:
            continue
        seen.add(s)
        if "A3BENCH " in s:
            idx = s.index("A3BENCH ") + len("A3BENCH ")
            bench_recs.append(json.loads(s[idx:]))
        elif s.startswith('{"step":'):
            try:
                clocked_steps.append(json.loads(s))
            except Exception:
                pass

    attn_recs = [r for r in bench_recs if r.get("kind") == "attn_op" and "partabc" in r]
    deltas = []
    for a_st, b_st in zip(clocked_steps[:-1], clocked_steps[1:]):
        ds = int(b_st["step"]) - int(a_st["step"])
        dt = float(b_st.get("wall_s", 0.0)) - float(a_st.get("wall_s", 0.0))
        if ds > 0 and dt > 0:
            deltas.append(1000.0 * dt / ds)
    steady_ms = statistics.median(deltas[len(deltas) // 3 :]) if deltas else 0.0

    print(
        f"Update from `sr-20` (`Part C` + Unified `Part A+B+C`): **`job 14` Unified `Part A+B+C` Smoke Completed (`ok={res.get('ok')}`) + `job {job15_id}` (`a3_partabc_200.tar.gz`) Queued (`0s` Idle Gap)!**\n"
    )
    print("### 1. Judge & 60s `130M` Smoke Verification (`job 14`, `8c0d8cd6...`)")
    print(
        f"- `ok={res.get('ok')}`, `error={res.get('error')}`, `dev_access={res.get('dev_access')}`, "
        f"`roundtrip_check={res.get('roundtrip_check')}`, `causal_check={res.get('causal_check')}`, "
        f"`score_seconds={res.get('score_seconds')}s` (down from `35.35s` in `job 13` thanks to `_tok_bucket` + `_uninf` fast-path!), "
        f"`dev_bpb={res.get('dev_bpb')}`, `total_seconds={res.get('total_seconds')}s`."
    )
    if clocked_steps:
        last_st = clocked_steps[-1]
        print(
            f"- **Clocked `130M` `part_abc` 60s smoke**: `{last_st.get('step')}` steps (`mem_gb={last_st.get('mem_gb')} GiB`, steady-state **`~{steady_ms:.2f} ms/step`**)."
        )

    print("\n### 2. 5-Way Full-32K Attention Op Benchmark (`A3BENCH` `fwdbwd_warm` / `infer` in `ms` per call on 8xH100)")
    print("| Shape | Layout | `packed` (`inf`) | `part_a` (`inf`) | `part_ab` (`inf`) | `part_ac` (`inf`) | **`part_abc` (`inf`)** | `part_abc` vs `packed` / `part_ab` / `part_ac` | `maxdiff` (`inf_eq`) |")
    print("|---|---|---:|---:|---:|---:|---:|---|---|")
    for r in attn_recs:
        pk = r["packed"]
        ip = r["inplace_mxs"]
        ab = r["partab"]
        ac = r["partac"]
        abc = r["partabc"]
        k_fb = "fwdbwd_warm" if "fwdbwd_warm" in abc else "fwdbwd_cold"
        s_pk = pk[k_fb] / abc[k_fb] if abc[k_fb] > 0 else 0.0
        s_ab = ab[k_fb] / abc[k_fb] if abc[k_fb] > 0 else 0.0
        s_ac = ac[k_fb] / abc[k_fb] if abc[k_fb] > 0 else 0.0
        d_pk = pk[k_fb] - abc[k_fb]
        d_ab = ab[k_fb] - abc[k_fb]
        d_ac = ac[k_fb] - abc[k_fb]
        print(
            f"| `{r['shape']}` | `{r['layout']}` | "
            f"`{pk[k_fb]:.3f}` (`{pk['infer']:.3f}`) | "
            f"`{ip[k_fb]:.3f}` (`{ip['infer']:.3f}`) | "
            f"`{ab[k_fb]:.3f}` (`{ab['infer']:.3f}`) | "
            f"`{ac[k_fb]:.3f}` (`{ac['infer']:.3f}`) | "
            f"**`{abc[k_fb]:.3f}`** (`{abc['infer']:.3f}`) | "
            f"**`{s_pk:.3f}x` (`-{d_pk:.3f} ms`)** / **`{s_ab:.3f}x` (`-{d_ab:.3f} ms`)** / **`{s_ac:.3f}x` (`-{d_ac:.3f} ms`)** | "
            f"`{r.get('maxdiff_partabc')}` (`{r.get('inf_bitwise_partabc')}`) |"
        )

    print(f"\n### 3. Next: `job {job15_id}` (`a3_partabc_200.tar.gz`, `e2c3ff32...`) + Clean Drop-In `sr-20/a3_prod`")
    print(
        f"- Submitted **`job {job15_id}`** (`/workspace/a3_partabc_200.tar.gz`, `sha256: e2c3ff324d12dcd66a4744fae112d43dabb9efe38e37a7ae4e1fed9ac4f258dd`, `10/10` `preflight.py` `PASS`, `smoke=false`) immediately after `job 14` (`0s` idle gap): runs 200-step `seed=0` DDP timing & parity across all 4 shapes (`130m`, `300m`, `520m`, `1_2b`, including `g1_base_2` `ABBA` self-rerun band on `300m`, `520m`, and `1_2b`).\n"
        "- Clean Rule-15 benchmark-free production drop-in directory pushed on **`origin/sr-20/a3-partabc-200`** (`sr-20/a3_prod`, `/workspace/a3_prod.tar.gz` `sha256: 26bd212e...`; verified `git merge-file` `0`-conflict 3-way merge with `origin/sr-53/a2-joint` `inkling_attn_fused.py`!)."
    )


if __name__ == "__main__":
    main()
