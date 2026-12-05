"""Safe (-I compatible) parser for sandboxctl A3_200STEP / A3BENCH job output."""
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
    lines_all: list[str] = []
    try:
        j = json.loads(raw)
        print("TOP_KEYS:", sorted(j.keys()) if isinstance(j, dict) else type(j).__name__)
        if isinstance(j, dict):
            for k in ("kind", "job", "state", "ok", "error", "exit_code", "dev_bpb", "train_seconds", "score_seconds", "mem_gb", "dev_access"):
                if k in j:
                    print(f"  {k}: {j[k]!r}")
            for sub_name in ("result", "returned"):
                res = j.get(sub_name)
                if isinstance(res, dict):
                    for k in ("ok", "error", "exit_code", "dev_bpb", "train_wall_seconds", "score_seconds", "total_seconds", "mem_gb", "dev_access", "roundtrip_check", "causal_check"):
                        if k in res:
                            print(f"  {sub_name}.{k}: {res[k]!r}")
        for b in extract_text_blobs(j):
            lines_all.extend(b.splitlines())
    except Exception:
        lines_all = raw.splitlines()

    seen: set[str] = set()
    step_recs: list[dict] = []
    bench_recs: list[dict] = []
    other_lines: list[str] = []
    for ln in lines_all:
        s = ln.strip()
        if not s or s in seen:
            continue
        seen.add(s)
        if "A3_200STEP " in s:
            idx = s.index("A3_200STEP ") + len("A3_200STEP ")
            step_recs.append(json.loads(s[idx:]))
        elif "A3BENCH " in s:
            idx = s.index("A3BENCH ") + len("A3BENCH ")
            bench_recs.append(json.loads(s[idx:]))
        elif s.startswith('{"step":') or any(tag in s for tag in ("TRAIN_DONE", "CLOCKED", "Error", "Traceback", "PermissionError", "RuntimeError", "step=", "[v2_130m]", "[sr20_a3 summary]")):
            other_lines.append(s)

    if step_recs:
        print("\n=== A3_200STEP SUMMARY ===")
        by_size: dict[str, dict[str, dict]] = {}
        for r in step_recs:
            by_size.setdefault(r["size"], {})[r["mode"]] = r
        for sz, modes in by_size.items():
            b = modes.get("g1_base")
            b2 = modes.get("g1_base_2")
            b_ms = float(b["med_ms"]) if b else 0.0
            abba_ms = 0.5 * (b_ms + float(b2["med_ms"])) if (b and b2) else 0.0
            for m_name, r in modes.items():
                ms = float(r["med_ms"])
                ratio = (b_ms / ms) if (b_ms > 0 and ms > 0) else 0.0
                vs = r.get("vs_g1_base", {})
                extra = []
                if abba_ms > 0 and ms > 0 and m_name not in ("g1_base", "g1_base_2"):
                    extra.append(f"abba={abba_ms/ms:.4f}x({abba_ms - ms:+.3f}ms)")
                if "vs_part_ab" in r:
                    extra.append(f"vs_ab={r['vs_part_ab'].get('delta_med_ms', 0.0):+.3f}ms")
                if "vs_part_ac" in r:
                    extra.append(f"vs_ac={r['vs_part_ac'].get('delta_med_ms', 0.0):+.3f}ms")
                ext_s = (" " + " ".join(extra)) if extra else ""
                print(
                    f"  {sz:5s} {m_name:10s}: med={ms:8.3f} ms (p10={r.get('p10_ms')}, p90={r.get('p90_ms')}) "
                    f"speedup={ratio:.4f}x (delta={vs.get('delta_med_ms', 0.0):+7.3f} ms){ext_s} "
                    f"d1={vs.get('dloss_step1')} dmax={vs.get('dloss_max')} dfinal={vs.get('dloss_final')} "
                    f"pass={vs.get('parity_pass')} mem={r.get('peak_mem_gb')} GiB"
                )
                if r.get("bwd_plans"):
                    print(f"        bwd_plans={r['bwd_plans']}")

    if bench_recs:
        print(f"\n=== A3BENCH RECORDS ({len(bench_recs)}) ===")
        attn_recs = [r for r in bench_recs if r.get("kind") == "attn_op" and "partabc" in r]
        if attn_recs:
            print("  Shape  Layout |  packed(inf) |  ip_mxs(inf) |  partab(inf) |  partac(inf) | partabc(inf) | vs_pk / vs_ab / vs_ac | maxdiff_abc | inf_eq")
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
                print(
                    f"  {r['shape']:5s} {r['layout']:7s} | "
                    f"{pk[k_fb]:6.3f}({pk['infer']:5.3f}) | "
                    f"{ip[k_fb]:6.3f}({ip['infer']:5.3f}) | "
                    f"{ab[k_fb]:6.3f}({ab['infer']:5.3f}) | "
                    f"{ac[k_fb]:6.3f}({ac['infer']:5.3f}) | "
                    f"{abc[k_fb]:6.3f}({abc['infer']:5.3f}) | "
                    f"{s_pk:.3f}x / {s_ab:.3f}x / {s_ac:.3f}x | "
                    f"{r.get('maxdiff_partabc')} | {r.get('inf_bitwise_partabc')}({r.get('inf_maxdiff_partabc')})"
                )
        for r in bench_recs:
            print(" ", json.dumps(r))

    clocked_steps: list[dict] = []
    for s in other_lines:
        if s.startswith('{"step":'):
            try:
                clocked_steps.append(json.loads(s))
            except Exception:
                pass
    if len(clocked_steps) >= 3:
        import statistics
        deltas = []
        for a_st, b_st in zip(clocked_steps[:-1], clocked_steps[1:]):
            ds = int(b_st["step"]) - int(a_st["step"])
            dt = float(b_st.get("wall_s", b_st.get("elapsed_s", 0.0))) - float(a_st.get("wall_s", a_st.get("elapsed_s", 0.0)))
            if ds > 0 and dt > 0:
                deltas.append(1000.0 * dt / ds)
        if deltas:
            tail_d = deltas[len(deltas) // 3 :] or deltas
            print(f"\n=== CLOCKED STEP DELTAS ({len(deltas)} intervals, steady median={statistics.median(tail_d):.2f} ms/step) ===")

    if other_lines:
        print("\n=== DIAGNOSTIC LINES (tail 30) ===")
        for s in other_lines[-30:]:
            print(" ", s)


if __name__ == "__main__":
    main()
