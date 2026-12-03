"""Fixed transfer comparison; no parameter changes from the six-repo experiment."""
import hashlib,json,math,runpy,sys
from pathlib import Path
base=Path('/workspace/rescal-transfer46'); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base/'confirm.py')=='3a8de2f03565ea6b0334b6774ea9f73561b7abe9dfadb3e0efe81653b5b0fc80' and sha(base/'results.json')=='e5185f999259ff15b5e2c2047787318f3980fc43bd4b4c14cccd3b93c322a295'
s=runpy.run_path(str(base/'confirm.py'));old=json.loads((base/'results.json').read_bytes()); t,F,r,c,V=[s[k] for k in ('torch','F','r','c','V')]; small=json.loads(Path(__file__).with_name('result.json').read_bytes());
@t.inference_mode()
def main():
    fit,rows,indices=s['select'](); assert indices==[p['row_index'] for p in old['repos']]; voc=c['vocabulary'](fit); fd,fi,_=r['panel'](fit,voc,'fit'); assert fi==old['fit']; x,y,a=fd; v=y!=-100
    occ=t.bincount(x[v],minlength=V).double(); pos=t.bincount(x[a],minlength=V).double(); mean=a.sum().item()/v.sum().item(); gate=((pos+16*mean)/(occ+16)).float(); constant=gate[x[v]].double().mean().item(); assert constant==small['constant']
    models={name:r['d']['load'](name,V) for name in r['MODELS']}; bias={name:r['fit_residual'](m,fd)[0] for name,m in models.items()}; report=dict(source_sha=sha(Path(__file__)),baseline_sha=sha(base/'results.json'),repos=[])
    for row,arch in zip(rows,old['repos']):
        (x,y,a),info,_=r['panel']([row],voc,'check'); den=info['counts']['total']; assert den==arch['den']; p=dict(repo=arch['repo'],den=den,scores={}); report['repos'].append(p)
        for name,m in models.items():
            cells={k:[0.,0.] for k in ('raw','full','constant','token')}
            for xx,yy,aa in zip(x.split(8),y.split(8),a.split(8)):
                z=m(xx); om=(yy!=-100)&~aa
                for arm,w in [('raw',0.),('full',1.),('constant',constant),('token',gate[xx].unsqueeze(-1))]:
                    loss=F.cross_entropy((z+w*bias[name]).transpose(1,2),yy,reduction='none').double()/math.log(2); cells[arm][0]+=float(loss[aa].sum()); cells[arm][1]+=float(loss[om].sum())
            for arm,ref in [('raw','raw'),('full','residual')]:
                for i,k in enumerate(('arg_bits','nonarg_bits')): assert abs(cells[arm][i]-arch['scores'][name][ref][k])<1e-7
            p['scores'][name]=cells
    with Path(sys.argv[1]).open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
if __name__=='__main__':main()
