"""Reconstruct all paired rates. --partial checks only completed saved cells."""
import hashlib,json,math,sys
from pathlib import Path
root=Path(__file__).resolve().parent; parent=Path(sys.argv[1]); partial='--partial' in sys.argv[2:];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();old=json.loads(parent.read_text());assert sha(parent)=='5be47911538411aac370537524da8d93718dba7aadf1884d1acd8090ddd2ae38'
for seed in old['seeds']:
    r=json.loads((root/f'seed{seed}.json').read_text());assert r['seed']==seed and r['parent_result_sha']==sha(parent) and r['source_sha256']==sha(root/'run.py') and r['parent_source_sha']==old['source_sha256']
    assert r['checkpoints']==[32,96,256] and r['steps']==256 and set(r['runs'])<=set(map(str,r['checkpoints']))
    if not partial: assert r['seconds']>0 and set(r['runs'])==set(map(str,r['checkpoints']))
    for k in ('vocab','fit_windows','stage_sha256','per_repo_bytes','per_repo_targets','cal_windows','cal_arg','cal_lex','cal_sha256'):assert r[k]==old[k]
    if r['runs']:assert r['other_tokens']==old['other_tokens'] and sum(r['per_repo_bytes'])==3924 and sum(r['other_tokens'])==12746
    for step,cell in r['runs'].items():
        if step=='32':
            for k,j in [('refit','residual'),('early','residual'),('raw','raw'),('matched_prior','matched_prior')]: assert cell[k]==old['runs'][str(seed)][j]
        assert set(cell)=={'raw','early','matched_prior','refit'}
        for key,den in [('arg_bits',sum(r['per_repo_bytes'])),('other_bits',sum(r['other_tokens']))]:
            for v in cell.values(): assert len(v[key])==14 and all(math.isfinite(z) and z>0 for z in v[key]);
            print(seed,step,key, {k:round(sum(v[key])/den,7) for k,v in cell.items()});
            for a,b in [('refit','raw'),('early','raw'),('refit','early')]:
                ds=[x-y for x,y in zip(cell[a][key],cell[b][key])];assert abs(sum(ds)-sum(cell[a][key])+sum(cell[b][key]))<1e-8;print(' ',a,'minus',b,round(sum(ds)/den,7),'wins',sum(x<0 for x in ds))
