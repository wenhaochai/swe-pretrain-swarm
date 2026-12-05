import sys
sys.argv = ["x"]
exec(open("/tmp/ep_check_a.py").read().split("rng = np.random.default_rng(7)")[0])
import numpy as np
for n in (192558, 38511):
    for seed in (42, 43):
        a = mk(V1, n, seed); b = mk(EP, n, seed, passes=1)
        P = n // 16; hi = P * 16 + 64
        i = np.arange(hi, dtype=np.int64)
        w1 = (a.a * (i % n) + a.b) % n
        ok_vec = all(a.wid(int(x)) == int(w1[x]) for x in range(0, hi, 997))
        w2 = np.array([b.wid(int(x)) for x in range(hi)])
        print("n", n, "seed", seed, "a,b", (a.a, a.b), "ep", b.ab, "all", hi, "equal", bool((w1 == w2).all()), ok_vec)
        b2 = mk(EP, n, seed, passes=2)
        ws = [b2.wid(x) for x in range(2 * P * 16)]
        print("   2 passes: ab", b2.ab, "pass1 first", ws[P * 16], "pass0 is v1", ws[:P*16] == list(w1[:P*16]),
              "pass1 is a permutation of P*B distinct windows", len(set(ws[P*16:])) == P * 16)
