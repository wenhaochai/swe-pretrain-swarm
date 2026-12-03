"""Equal-task matched sibling mixture on two seeds; never read evaluation data from the judge."""
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-nextt-1pass-60m'))
import screen as S
from screen import np, TR


def fixture():
    rng=np.random.default_rng(5231)
    toks,off=TR.load_source_tokens('/data/train'); med=float(np.median(off[:,1]-off[:,0]))
    groups=defaultdict(list)
    meta,_,err=TR.AsyncMetadataScanner('/data/train',len(off),timeout_s=900.).join()
    assert meta is not None,err
    for i,(resolved,repo,task) in enumerate(zip(*meta)):
        if repo and task and resolved in (0,1): groups[repo,task].append((i,int(resolved)))
    byrepo=defaultdict(list)
    for (repo,_),g in groups.items():
        primary=max(g,key=lambda x:(x[1],-abs(int(off[x[0],1]-off[x[0],0])-med),-x[0]))
        siblings=[i for i,rv in g if i!=primary[0] and rv==primary[1]]
        if siblings: byrepo[repo].append((primary[0],int(rng.choice(siblings))))
    repos=sorted(byrepo); rng.shuffle(repos); assert len(repos)>=288
    old=set(repos[:192]); repos=repos[192:288]; assert old.isdisjoint(repos) and len(set(repos))==96
    train=[byrepo[k][rng.integers(len(byrepo[k]))] for k in repos[:64]]
    test=[byrepo[k][rng.integers(len(byrepo[k]))] for k in repos[64:96]]; assert len(test)>=16
    dec=TR.SourceDecoder('/data/tokenizer/tokenizer.json'); ix=np.array(train).ravel()
    tok=TR.fit_copy_tokenizer(toks,off[ix],dec,target_vocab=2048,fit_docs=80,seed=42,slice_toks=2048,max_mb=4.,tc_frac=.1)
    tag=TR.ToolArgsTokenTagger(tok); assert tag.enabled
    def windows(i, numerators=(2,6)):
        a,b=map(int,off[i]); text,_,_=dec.decode_body(toks,a,min(b,a+16384)); ids=np.asarray(tok.encode(text),np.int64); c=tag.tag_session_slice(ids,0,len(ids)); pos=np.flatnonzero((c==6)|(c==7)); pos=pos[(pos>=80)&(pos+16<=len(ids))]
        if not len(pos): return []
        return [(ids[x-80:x+16].copy(),c[x-80:x+16].copy()) for x in pos[[k*len(pos)//8 for k in numerators]]]
    train_w=[]
    for a,b in train:
        x,y=windows(a),windows(b)
        if x and y: train_w.extend(x+y+windows(a,(1,7)))
    val_groups=[[w for i in pair for w in windows(i)] for pair in test]
    val_groups=[g for g in val_groups if g]; val=[w for g in val_groups for w in g]; assert len(train_w)>=32*6 and len(val)>=32
    return dict(val_groups=val_groups,train_wins=train_w,val_wins=val,pb_lens=np.asarray(tok.pb_lens),bos_id=tok.bos_id,eos_id=tok.eos_id,vocab_size=tok.vocab_size)


def run():
    data=fixture(); wins=data['train_wins']; n=len(wins)//6
    def exposure(win):
        ids,cats=win; ids=ids[None,:]; cats=cats[None,:]; eligible=np.ones_like(cats,dtype=bool); eligible[:,:16]=False
        targets,labels,valid=TR.build_dense_targets(ids,cats,eligible,data['eos_id']); args=targets[valid.astype(bool)&np.isin(labels,(6,7))]
        return len(args),data['pb_lens'][args].sum()
    counts=np.array([exposure(w) for w in wins]); val_counts=np.array([exposure(w) for w in data['val_wins']]).sum(axis=0)
    for seed in (307,431):
        rng=np.random.default_rng(seed+900); shape=(108,4)
        task=rng.integers(n,size=shape); slot=rng.integers(2,size=shape); u=rng.random(shape)
        base=u<.22/1.22; extra=(u<.5/1.5)&~base
        stock=6*task+slot+2*base
        for arm,inc in [('stock',0),('alternate',4),('sibling',2)]:
            plan=stock+inc*extra
            assert np.array_equal(plan[~extra],stock[~extra])
            changed=sum(not np.array_equal(wins[i][0],wins[j][0]) for i,j in zip(stock[extra],plan[extra]))
            _,_,bpb,_=S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,dict(data,batch_plan=plan))
            print('RESULT',json.dumps(dict(seed=seed,arm=arm,bpb=bpb,extra=int(extra.sum()),changed=changed,pairs=n,train_args=counts[plan].sum(axis=(0,1)).tolist(),eval_args=val_counts.tolist(),eval_repos=len(data['val_groups']))),flush=True)


if __name__=='__main__':run()
