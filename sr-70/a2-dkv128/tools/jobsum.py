"""Summarise a `sandboxctl status <job>` JSON (stdin): state, score, the kernel lines of its log tail and a dkv ranking."""
import json
import re
import sys
from collections import defaultdict

raw = sys.stdin.read()
try:
    st = json.loads(raw)
except ValueError:
    print(raw[:2000])
    sys.exit(0)
res = st.get("returned") or st.get("result")
print({k: v for k, v in st.items() if k not in ("log_tail", "result", "returned", "stdout", "stderr")})
if isinstance(res, dict):
    print("result:", {k: v for k, v in res.items() if not isinstance(v, (str, dict)) or len(str(v)) < 300})
text = ""
for k in ("log_tail", "train_log_tail", "stdout", "stderr"):
    v = st.get(k) or (res.get(k) if isinstance(res, dict) else None)
    if isinstance(v, str):
        text += v + "\n"
    elif isinstance(v, list):
        text += "\n".join(map(str, v)) + "\n"
pat = re.compile(r"\[ab\]|\[hd128|Error|error|Traceback|MISMATCH|TRAIN_DONE|misaligned")
seen = set()
for line in text.splitlines():
    if pat.search(line) and line not in seen:
        seen.add(line)
        print(line[:1200])
# dkv ranking: median ms per candidate and N over all "[gl] dkv" lines (OK candidates only)
ms = defaultdict(list)
for line in text.splitlines():
    if not line.startswith("[gl] dkv"):
        continue
    n = re.search(r"N=(\d+)", line).group(1)
    ms[(n, "v3")].append(float(re.search(r"v3=([\d.]+)", line).group(1)))
    for name, ok, t in re.findall(r"\| (\S+) (OK|MISMATCH)[^|]*?ms=([\d.]+)", line):
        ms[(n, name + ("" if ok == "OK" else "!MISMATCH"))].append(float(t))
for n in sorted({k[0] for k in ms}, key=int):
    rows = sorted(((sorted(v)[len(v) // 2], name, len(v)) for (nn, name), v in ms.items() if nn == n))
    print(f"dkv N={n}: " + ", ".join(f"{name} {t:.2f}" + (f" (x{c})" if c > 1 else "") for t, name, c in rows))
