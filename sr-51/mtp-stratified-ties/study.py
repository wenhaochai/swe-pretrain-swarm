"""CPU quality screen, using the exact parent controls only as comparators."""
import hashlib,shutil,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;donor=here.parent/'role-prior-quality'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(donor/'quality.py')=='c09470ddbbf540ef77bf2d6034f8b94ab30422307f2e2d994590f12063d899ed';sys.path.insert(0,str(donor));import quality as Q
PINS={2:('8886a7fb50001b1ca14e62af1695abbd77dece135a3c45e67ad50f951e482cd2','7fe040c902cc86fd1017f105bc04cffe6e242ac0fc61f7303424e579f6c145f1','2cb76d86a296735749a619fcc9993d8fd2ee0e59f8324383c57f2cbffe994c7c','74a0ddf1be2026583417c15204017d76f680f33a9c091f08dc8f4747969bad8a'),3:('c063d439232f9906e591674a647823369ad04ca2e33cc7bbd9cf87820e9e39fb','8ec16ee3f524e1b86806e557d0b38aea24c658dd862c55d983f9ae46e76da390','e56d739bee0c51df243b4b8c52bb1c98a7174eea614530d47f35e4d0c2cdb4d1','0097da16750726b2e6693f4e25f3053178a157c0b9a9ab642b9e4d034f7fe621')}

def prepare(out,prior):
    assert sha(prior/'panel.json')=='d7c573bfdf2c666a0e1bc0530603b2a5db970959c591bbc37d425552b42d326b' and Q.load(prior/'fixture.json')=='/tmp/sr51-eb-smoke/data';out.mkdir();src=out/'src';src.mkdir()
    for f in Q.stock.iterdir():
        if f.is_file() and f.name!='train.py':shutil.copyfile(f,src/f.name)
    shutil.copyfile(here/'ties.py',src/'ties.py');p=Q.stock/'train.py';assert sha(p)=='a45341b38c702866e5618dd4e59d700274c4e9816ec581a32cd26f407c2b0664';text=p.read_text();text=text.replace('import cuda_kernels as CK','from ties import select\nimport cuda_kernels as CK');
    for h in (2,3):
        orig=f'w{h}_sel, idx{h} = torch.topk(w{h}_cand, k=k{h}, largest=True, sorted=False)';new=f'''w{h}_sel, idx{h} = select(w{h}_cand,k{h})
                    if lr_cur > 0:
                        oldv,oldi=torch.topk(w{h}_cand,k{h},sorted=False)
                        assert torch.equal(oldv.sort().values,w{h}_sel.sort().values)
                        kept=torch.zeros_like(w{h}_cand,dtype=torch.bool);kept[oldi]=True
                        changed=((w{h}_sel>0)&(~kept[idx{h}])).sum().item()
                        print(f'[tier{h}] changed={{changed}} positive={{(w{h}_sel>0).sum().item()}}',flush=True)''';assert text.count(orig)==1;text=text.replace(orig,new)
    compile(text,'train.py','exec');(src/'train.py').write_text(text)
    for name in ('panel.json','fixture.json'):(out/name).symlink_to((prior/name).resolve())
    for s,pins in PINS.items():
        c=prior/f'{s}-control';f=prior/f'pair{s}.json';assert tuple(sha(x) for x in (c/'model.pt',c/'custom_tok.json',c/'config.json',f))==pins and (c/'done').exists();(out/f'{s}-control').symlink_to(c.resolve());(out/f'old{s}.json').symlink_to(f.resolve())
    (out/'verified').touch(exist_ok=False)

def pair(out,s):
    Q.pair(out,s);old=np.array(Q.load(out/f'old{s}.json'));new=np.array(Q.load(out/f'pair{s}.json'));assert np.array_equal(new[:,:3],old[:,:3]);np.testing.assert_allclose(new[:,3],old[:,3],rtol=1e-7,atol=1e-6);(out/f'matched{s}').touch(exist_ok=False)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]);
    if cmd=='prepare':prepare(out,Path(sys.argv[3]))
    else:
        assert (out/'verified').exists()
        if cmd=='train':Q.train(out,int(sys.argv[3]),'bridge') # parent harness treatment slot, not a prior change
        elif cmd=='pair':pair(out,int(sys.argv[3]))
        elif cmd=='report':
            assert all((out/f'matched{s}').exists() for s in PINS);Q.report(out)
        else:raise ValueError(cmd)
