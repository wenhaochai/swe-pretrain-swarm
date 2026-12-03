"""Stand-alone verification of completed seed aggregates; no corpus, Torch, or prior files required."""
import hashlib,json,math,sys
from pathlib import Path
root=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
hist={46211:('03a89dcb50305698e0d52579f7e7ea024be9c90b691355f48170f72d1027ec72','42d8bd4cdfbc77eabf78909d81b24cb204c00a6980f172c5860ca7075327b956','6d21533cc7e01d665da9db4904382889f53d5b374988f9ee3b8301f66d689c4d'),46212:('894c01df4f0a265077dace3ce9cc608d2a0ad0e96ecfa92960332f5d28d6f910','87a8ce978f444ec1b02f2bb16db6c678599f10abf933e3b777d4f6eebcbb6e76','3b4afdd66077ed31c5ee66aa06a03de6bd72b4da181c7a86d48585aba865bc2e')}
ages=('96','256'); fields=('arg_bits','other_bits'); groups=('inactive','first','agree','conflict'); arms=('raw','w0.2','w0.8','conflict_only','agree_only'); baseline_counts={}; shared=None; exact=0
def digest(x):return hashlib.sha256(x).hexdigest()
def chash(x):return digest(json.dumps(x,sort_keys=True,separators=(',',':')).encode())
def close(x,y):assert math.isclose(x,y,abs_tol=1e-8,rel_tol=0),(x,y)
for seed,pins in hist.items():
    r=json.loads((root/f'{seed}.json').read_bytes());assert r['history_sha']==pins[0] and r['source_sha256']==digest((root/'run.py').read_bytes());assert r['stage_sha256']=='30630ff31888744af4c212497032896e87a0b02d3fa6ead4208c00659195799a'
    assert (r['seed'],r['seeds'],r['cpu'],r['steps'],r['batch'],r['train_context'],r['fit_windows'],r['vocab'])==(seed,[seed],{46211:25,46212:29}[seed],256,2,160,1469,2048) and 0<r['seconds']<=1800
    s=r['selection'];assert s['range']==[1800,3000] and 32<=s['scanned']<=1200 and [s[k] for k in ('original_repos','old_transfer_repos','diag_repo_keys','fresh_repos','fresh_repo_keys')]==[166,32,12,32,32];assert s['alias_overlap_counts']==[0,0,0]
    assert 1<=s['diag_repo_values']<=12 and 12<=s['diag_alias_union']<=24 and 32<=s['fresh_alias_union']<=64
    counts=r['denominators'];assert set(counts)=={'original','fresh'}
    assert chash(counts['original'])=='12690e4a3f7dac63cac68379e9b1d28bb51b1955043b2420a0b594c53452e74c'
    if shared is None:shared=(s,counts)
    assert (s,counts)==shared
    for name,c in counts.items():
        assert set(c)=={'arg_bytes','arg_targets','other_targets'} and all(len(v)==(14 if name=='original' else 32) and all(type(n)==int and n>0 for n in v) for v in c.values())
    assert [sum(counts['original'][k]) for k in ('arg_bytes','arg_targets','other_targets')]==[3924,1562,12746];fresh=counts['fresh'];den=[sum(fresh[k]) for k in ('arg_bytes','other_targets')];print('Seed',seed,'elapsed seconds',round(r['seconds'],1),'fresh arg bytes/targets/other targets',den[0],sum(fresh['arg_targets']),den[1]);assert tuple(r['arms'])==arms
    for k in ('runs','groups','controls'):assert set(r[k])==set(ages)
    for index,age in enumerate(ages,1):
        c=r['controls'][age];assert chash(c)==pins[index];assert set(c)==set(arms[:3]);assert all(set(v)==set(fields) and all(len(x)==14 for x in v.values()) for v in c.values());exact+=84
        z=r['runs'][age];details=r['groups'][age];assert set(z)==set(arms) and set(details)==set(arms[3:]);assert all(set(v)==set(fields) and all(len(val)==32 and all(math.isfinite(t) and t>=0 for t in val) for val in v.values()) for v in z.values())
        print('age',age,'arm: pooled arg BPB / other non-EOS BPT')
        for a in arms:print(a,*(f'{math.fsum(z[a][k])/d:.7f}' for k,d in zip(fields,den)))
        print('arm - comparator: delta arg BPB (wins/ties/losses); delta other BPT (wins/ties/losses)')
        for a,b in [(a,b) for a in arms[3:] for b in arms[1:3]]+[(arms[3],arms[4])]:
            v=[]
            for k,d in zip(fields,den):
                diff=[x-y for x,y in zip(z[a][k],z[b][k],strict=True)];v.extend([f'{math.fsum(diff)/d:+.7f}','/'.join(str(sum(test(t) for t in diff)) for test in (lambda t:t<0,lambda t:t==0,lambda t:t>0))]);
            print(a,'-',b,*v)
        for a in arms[3:]:
            assert set(details[a])==set(fields)
            for k,d in zip(fields,den):
                by=details[a][k];assert set(by)==set(groups);assert sum(c['rows'] for c in by.values())==sum(fresh['arg_targets'] if k=='arg_bits' else fresh['other_targets']);hit_cost=0.;miss_saved=0.;down_hits=0;down_misses=0
                for g in groups:
                    c=by[g];assert set(c)=={'rows','hits','miss_delta','hit_delta'};n=c['rows'];h=c['hits'];assert type(n)==type(h)==int and 0<=h<=n and (g!='inactive' or h==0)
                    key=(k,g);assert baseline_counts.setdefault(key,(n,h))==(n,h);down=g=='conflict' or (a=='agree_only' and g=='first');md=c['miss_delta'];hd=c['hit_delta'];close(md,-2*(n-h)*down);assert -1e-10<=hd<=2*h*down+1e-10
                    if down:down_hits+=h;down_misses+=n-h
                    hit_cost+=hd;miss_saved-=md
                delta=math.fsum(x-y for x,y in zip(z[a][k],z['w0.8'][k],strict=True));close(delta,hit_cost-miss_saved)
                lo=-2*down_misses/d;hi=2*(down_hits-down_misses)/d;assert lo-1e-10<=delta/d<=hi+1e-10
                print(a,k,'vs .8: downweighted misses/hits',down_misses,down_hits,'bits saved/cost',f'{miss_saved:.6f}',f'{hit_cost:.6f}','net rate and analytic interval',f'{delta/d:+.7f}',f'[{lo:+.7f}, {hi:+.7f}]')
print('Fresh selection audit',shared[0]);print('Counts by bucket/confidence (rows,hits)',baseline_counts);assert exact==336;print('PASS: 336 exact historical per-repo bit sums; both age/seed panels and confidence decompositions verified.')
