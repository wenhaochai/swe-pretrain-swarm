"""Summarise a sandboxctl status JSON: smoke/judge lines, A3BENCH table, A/B ms/step from train_log records."""
import json
import re
import statistics
import sys

st = json.load(open(sys.argv[1]))
tail = "\n".join(str(st.get(k) or "") for k in ("log_tail", "train_log_tail", "score_log_tail"))
print("state:", st.get("state"), "| keys:", sorted(st))
for ln in tail.splitlines():
    if re.search(r"smoke|ok=|error|Traceback|setup|peak|stop_reason|TRAIN_DONE|dev_bpb", ln, re.I) and "A3BENCH" not in ln:
        print("  ", ln[:300])

bench = [json.loads(m) for m in re.findall(r"A3BENCH (\{.*\})", tail)]
seen = set()
for b in bench:
    key = (b["shape"], b["layout"])
    if key in seen:
        continue
    seen.add(key)
    if "error" in b:
        print("BENCH", key, "ERROR", b["error"])
        continue
    p, i = b["packed"], b["inplace"]
    sp = lambda k: "%.3f->%.3f (%.2fx)" % (p[k], i[k], p[k] / max(i[k], 1e-9))
    print("BENCH %-5s %-6s bitwise=%s maxdiff=%s nan=%s inf_bitwise=%s" % (
        b["shape"], b["layout"], b["bitwise"], b["maxdiff"], b["nan"], b["inf_bitwise"]))
    print("      fwd %s | fwdbwd %s | warm %s | infer %s" % (sp("fwd"), sp("fwdbwd"), sp("fwdbwd_warm"), sp("infer")))
    extra = {k: v for k, v in b.items() if k.startswith(("inplace_", "bitwise_"))}
    if extra:
        print("     ", extra)

recs = []
for m in re.findall(r"(\{[^{}]*\"step\"[^{}]*\})", tail):
    try:
        recs.append(json.loads(m))
    except ValueError:
        pass
ab = {True: [], False: []}
for r in recs:
    if "far_inplace" in r and "step_ms" in r and r.get("step", 0) > int(sys.argv[2] if len(sys.argv) > 2 else 200):
        ab[bool(r["far_inplace"])].append(r["step_ms"])
if ab[True] or ab[False]:
    print("A/B ms/step inplace:", ab[True], "packed:", ab[False])
    if ab[True] and ab[False]:
        mi, mp = statistics.median(ab[True]), statistics.median(ab[False])
        print("A/B median inplace %.1f packed %.1f -> %.3fx" % (mi, mp, mp / mi))
for r in recs[-3:]:
    print("rec:", {k: r[k] for k in list(r)[:12]})
