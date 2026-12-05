# Print the dataflow tree (to depth 7) of each cvt.rn.bf16.f32 in a PTX file: fma/mul/add structure of y
import re, sys
src = open(sys.argv[1]).read().splitlines()
defs = {}
for ln in src:
    t = ln.strip().rstrip(";")
    m = re.match(r"(?:@%p\d+\s+)?([a-z0-9_.]+)\s+(%[a-z]+\d+),\s*(.*)", t)
    if m:
        op, dst, rest = m.groups()
        args = [a.strip() for a in rest.split(",")]
        defs.setdefault(dst, (op, args))
def tree(r, d):
    if d == 0 or r not in defs:
        return r if r.startswith("%") else r
    op, args = defs[r]
    if op.startswith("ld.") or op.startswith("mov"):
        return op.split(".")[0] + ("" if op.startswith("ld") else "(" + args[0] + ")")
    short = op.replace(".rn", "").replace(".f32", "").replace(".bf16", "").replace(".ftz", "")
    return f"{short}(" + ", ".join(tree(a, d - 1) for a in args) + ")"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
cnt = 0
for r, (op, args) in defs.items():
    if op.startswith("cvt.rn.bf16.f32") and cnt < n:
        print(tree(r, 9)); cnt += 1
