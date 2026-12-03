#!/usr/bin/env -S python3 -IB
"""Verify the saved anonymous aggregates, then print all matched comparisons."""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGES = ('96','256')
BUCKETS = ('arg_bits','other_bits')
GROUPS = ('older_only','latest_only','neither')
# Independent fingerprints of the verified prior JSON files and their fresh
# conflict_only arrays (in order: entire prior file, age 96 array, age 256 array).
PINS = {
    46211: ('993dd95ddd908eb5e1dcb0a5815a8da6a874dc7e77ba81a63d80aa65fb5e3c14',
            '8d1e32a25d4c9d4981bde04fb52d8285e4a2426bc382b9ae720db039820bbc3b',
            '9fffd880c083430af04a5a9266c05aef9cbf914b7e8b6675f85657f696e94b05'),
    46212: ('c9357cd555e5f9264a2d790513c03cfe0120efb16635710e6266b9b8aa72009d',
            '12bbf93b650abb41665fdec68665de6b77c9c2f29fa541a984a3b04b343aa598',
            '06da8630c17eacfbb5b93c6e3410a2a2208f2ddd3ca0ce7f127b0bf160b190c6'),
}

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    if not (sys.flags.isolated and sys.dont_write_bytecode) or sys.flags.optimize:
        sys.exit('Run with python3 -IB (without -O), or execute this file directly.')
    expected_source = hashlib.sha256((ROOT/'run.py').read_bytes()).hexdigest()
    shared_counts = {}; exact = 0
    for seed,pins in PINS.items():
        r = json.loads((ROOT/f'{seed}.json').read_bytes())
        assert r['source_sha256']==expected_source and r['fresh_history_sha']==pins[0]
        assert r['stage_sha256']=='30630ff31888744af4c212497032896e87a0b02d3fa6ead4208c00659195799a'
        assert (r['seed'],r['seeds'],r['cpu'],r['steps'],r['batch'],r['train_context'],r['fit_windows'],r['vocab'])==(seed,[seed],{46211:25,46212:29}[seed],256,2,160,1469,2048)
        assert 0 < r['seconds'] <= 1800 and r['arms']==['conflict_only','two_copy'] and r['conflict_weights']==[.8,.1,.1]
        assert fingerprint(r['selection'])=='ba68a7b73e5088df3541ee61543f78b6f7d041f0843c4c389d2a744ce8d17414'
        assert fingerprint(r['denominators'])=='f08c3778be83aab8d58b232517314ec7948fe8c5bb52a0b6aaffa69b7b69a98d'
        den=r['denominators']['fresh']; assert [sum(den[k]) for k in ('arg_bytes','arg_targets','other_targets')]==[7456,2791,29913]
        assert set(r['runs'])==set(r['groups'])==set(AGES)
        print(f'Seed {seed}, CPU {r["cpu"]}, elapsed {r["seconds"]:.1f}s')
        for age,pin in zip(AGES,pins[1:],strict=True):
            arms=r['runs'][age]; detail=r['groups'][age]
            assert set(arms)==set(r['arms']) and set(detail)==set(BUCKETS)
            base,split=(arms[a] for a in r['arms']); assert set(base)==set(split)==set(BUCKETS)
            assert fingerprint(base)==pin, (seed,age,'historical conflict-only mismatch')
            for k,d,conflicts,latest in zip(BUCKETS,(7456,29913),(59,1747),(9,362),strict=True):
                assert len(base[k])==len(split[k])==32 and all(math.isfinite(x) and x>=0 for x in base[k]+split[k]); exact+=32
                diff=[x-y for x,y in zip(split[k],base[k],strict=True)]; delta=math.fsum(diff); by=detail[k]
                assert set(by)==set(GROUPS)
                n=[]; bits=[]
                for g in GROUPS:
                    cell=by[g]; assert set(cell)=={'rows','delta_bits'}
                    count,value=cell['rows'],cell['delta_bits']; assert type(count) is int and count>=0 and math.isfinite(value)
                    assert shared_counts.setdefault((k,g),count)==count
                    if g=='neither' or count==0: assert value==0
                    elif g=='latest_only': assert 0<value<=count+1e-10
                    else: assert value<0
                    n.append(count); bits.append(value)
                assert sum(n)==conflicts and n[1]==latest and math.isclose(math.fsum(bits),delta,abs_tol=1e-8,rel_tol=0)
                wtl='/'.join(str(i) for i in (sum(x<0 for x in diff),sum(x==0 for x in diff),sum(x>0 for x in diff)))
                print(f'  age {age:>3} {k:<10} base {math.fsum(base[k])/d:.8f} split {math.fsum(split[k])/d:.8f} delta {delta/d:+.8f} W/T/L {wtl}')
                print('    '+', '.join(f'{g}: {c} rows {b:+.6f} bits' for g,c,b in zip(GROUPS,n,bits,strict=True))+f'; net {delta:+.6f} bits')
    assert exact==256
    print('PASS: all 256 historical fresh conflict-only per-repo bit sums replay exactly; both complete seeds, ages, denominators, group counts and bit decompositions verified.')

if __name__=='__main__': main()
