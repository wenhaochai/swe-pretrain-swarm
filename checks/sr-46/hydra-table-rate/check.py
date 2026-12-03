"""Paired fixed-minus-learned contrasts and their change with projection rate."""
import hashlib
import json
import math
import sys
from pathlib import Path
assert not sys.flags.optimize
here = Path(__file__).resolve().parent
ws = Path('/workspace')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())
pins = {
    46211: ('d9013af7b819ca31cad4d32061f4c794a866571ab246c50a7e37b5bd1394a724','1afd1872e37fb97538b40f873d12981d9330cef907a8503e7e1e06a3e89ba026','3ba3d6e5f450ae0ec27ed4c909bcd26dc1b4e20010332f82d41d35b2851af865','69031dc017d176c59d72cb3a7d4a072f2101898fd33f9de2823f5469b9803206'),
    46212: ('07c9e6a881d1a49b4a77412d0debea33f49774ceabb3b64016284f491ebc4fed','e73b0e715311d569e759854fd9e37c022ceb4a32462b7af206e35cc727aa4aa3','88635c9b94cff7c4f6c7f977df869a123ec931c478a21077e78d881c6cd34299','e3c4ef065d13b6c0dc9226420a9f8c77420f1a4d8b2fce0052b5e98b2cca9980'),
}
for seed, hashes in pins.items():
    paths = [ws/'hydra-fixedtable46'/f'{seed}.json', *[ws/'hydra-projrate46'/f'{seed}-{arm}.json' for arm in ('unit','scaled')], ws/'hydra-memoryage46'/f'{seed}-zero.json']
    assert tuple(map(sha,paths)) == hashes
    old, lu, ls, zero = map(read,paths)
    fu, fs = (read(here/f'{seed}-{arm}.json') for arm in ('unit','scaled'))
    for row,arm in [(fu,'unit'),(fs,'scaled')]:
        assert row['seed']==seed and row['arm']==arm and row['table_mode']=='fixed' and row['fixed_ref_sha']==hashes[0] and row['seconds']>0
        assert row['source_sha256']==sha(here/'run.py') and row['rate_source_sha']==sha(ws/'hydra-projrate46/run.py') and row['table_init_sha']==old['table_init_sha']
        assert row['projection_lr']==.002*(1 if arm=='unit' else .5/math.sqrt(160)) and list(row['runs'])==['32','96','256'] and all(v>0 and math.isfinite(v) for v in row['projection_norms'].values())
    for field in ('per_repo_bytes','per_repo_targets','other_tokens','stage_sha256','archive_sha'):
        assert all(r[field]==old[field] for r in (lu,ls,fu,fs,zero))
    assert [sum(old[k]) for k in ('per_repo_bytes','per_repo_targets','other_tokens')] == [3924,1562,12746]
    for st in ('32','96','256'):
        assert fu['runs'][st]==old['runs'][st]['native']
        reports={}
        for k,den in [('arg_bits',3924),('other_bits',12746)]:
            a,b,c,d=[r['runs'][st][k] for r in (fu,lu,fs,ls)]; z=zero['runs'][st]['native'][k]
            assert all(len(v)==14 and all(math.isfinite(x) and x>0 for x in v) for v in [a,b,c,d,z])
            sub=lambda p,q: [x-y for x,y in zip(p,q)]
            u=sub(a,b); s=sub(c,d)
            for label,v in [('fixed-learned_unit',u),('fixed-learned_scaled',s),('scaled_gap-unit_gap',sub(s,u)),('fixed_scaled-zero',sub(c,z))]:
                reports.setdefault(label,[]).extend([round(sum(v)/den,7),sum(x<0 for x in v)])
        for label,row in reports.items(): print(seed,st,label,'arg BPB/n<0, other BPT/n<0',*row)
print('Four trajectories complete; 168 archived fixed/unit repo sums replayed exactly.')
