"""Two update rules x two reset rules on identical post-pointer TRAIN logits (#0632df6).
Posterior definition follows sr-54/confidence-mix@55d654b; only observed-target likelihoods are needed.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]/'sr-45/temp-range'
sys.path[:0] = [str(HERE), str(CODE), '/task']
from copy_strata import partition, oracle_check as copy_check
from preflight import FLAGS, train_slice, variant


NAMES = ('identity','newton_doc','newton_call','mixture_doc','mixture_call')


def target_logp(z, x, enter, leave, eot, eos):
    import torch
    from online_temp import scales
    idx, beta = scales(x,z,enter,leave,eot,eos,1.,True)
    ix = idx[idx < len(x)-1]; beta = beta[:len(ix)]
    logp = lambda rows,y: rows.log_softmax(-1).gather(1,y[:,None]).flatten().double()
    raw = logp(z[:-1], x[1:]); out = raw.repeat(5,1)
    if not len(ix): return out
    # doc/history never carries past EOS; call/history restarts at every opener.
    zd = z[ix]; y = x[ix+1]; out[1,ix] = logp(zd*beta[:,None],y)
    calls = (x==enter).long().cumsum(0)[ix]; docs = (x==eos).long().cumsum(0)[ix]
    lp = torch.stack([logp(zd*s,y) for s in (.85,1.,1.15)],1)
    prior = lp.new_tensor([.125,.75,.125]).log()
    for arm, group in ((3,docs),(4,calls)):
        for group_rows in torch.arange(len(ix)).split(group.unique_consecutive(return_counts=True)[1].tolist()):
            observed = lp[group_rows]; past = torch.cat([torch.zeros_like(observed[:1]), observed.cumsum(0)[:-1]])
            out[arm,ix[group_rows]] = ((past+prior).log_softmax(1)+observed).logsumexp(1)
            if arm==4:
                a,b=int(ix[group_rows[0]]),int(ix[group_rows[-1]])+1
                qi,bc=scales(x[a:b+1],z[a:b+1],enter,leave,eot,eos,1.,True)
                # A following opener may itself be the last, unscored query in the slice.
                assert torch.equal(qi[:len(group_rows)]+a,ix[group_rows])
                out[2,ix[group_rows]]=logp(zd[group_rows]*bc[:len(group_rows),None],y[group_rows])
    return out


def oracle_check():
    import torch
    gen=torch.Generator().manual_seed(947); x=torch.randint(0,12,(67,),generator=gen)
    for q,val in [(1,12),(9,13),(13,12),(22,12),(35,14),(38,12),(46,15),(48,12),(65,13)]: x[q]=val
    z=torch.randn(67,16,generator=gen); measured=target_logp(z,x,12,13,14,15); hist=[[],[]]; active=False
    for q,(tok,y) in enumerate(zip(x.tolist(),x[1:].tolist())):
        if tok==12: hist[1]=[]; active=True
        if tok in (13,14,15): active=False
        if tok==15: hist=[[],[]]
        row=z[q].double(); base=row.log_softmax(0)[y]; want=[base]*5
        if active:
            lp=torch.stack([(row*s).log_softmax(0)[y] for s in (.85,1.,1.15)])
            p=row.softmax(0); mu=p@row; obs=(float(mu-row[y]),float(p@(row-mu).square()),lp)
            for j,hist_j in enumerate(hist):
                beta=np.clip(1-sum(o[0] for o in hist_j)/(64+sum(o[1] for o in hist_j)),.8,1.2)
                want[j+1]=(row*beta).log_softmax(0)[y]
                w=(row.new_tensor([.125,.75,.125]).log()+sum(o[2] for o in hist_j)).log_softmax(0)
                want[j+3]=(w+lp).logsumexp(0); hist_j.append(obs)
        torch.testing.assert_close(measured[:,q],torch.stack(want),atol=2e-6,rtol=0)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--copy-strata',action='store_true'); p.add_argument('--seed',type=int,required=True); p.add_argument('--report',type=Path,required=True); a=p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_TRITON_CPU='0',NANOTB_CPU_BF16_TEST='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',NANOTB_ROOT='/task',NANOTB_TRAIN_SECONDS='900',HF_HUB_OFFLINE='1')
    import torch
    from train import SourceDecoder
    from nanotb import bpb,score
    from nanotb.appl import decode_offsets
    torch.set_num_threads(2); oracle_check(); copy_check()
    with tempfile.TemporaryDirectory(prefix='sr45-reset-',dir='/tmp') as tmp:
        w=Path(tmp); data=w/'data'; out=w/'out'; train_slice(Path('/data'),data)
        flags=list(FLAGS); flags[flags.index('--seed')+1]=str(a.seed)
        subprocess.run([sys.executable,'-I','-B',str(CODE/'train.py'),'--data',str(data),'--out',str(out),*flags,'--max_steps','512'],cwd=w,env=dict(os.environ,TMPDIR=tmp),check=True,timeout=600)
        cfg=json.loads((out/'config.json').read_text()); summary=cfg['train_summary']; assert summary['steps']==512
        m=score.load_model(str(CODE),str(variant(out,w,'raw',cfg,None,False)),torch.device('cpu')); assert m.pointer is not None
        decoder=SourceDecoder(str(data/'tokenizer.json')); off=np.load(data/'train/offsets.npy',allow_pickle=False)
        tok=np.memmap(data/'train/tokens.bin',mode='r',dtype=np.uint32); rows=[]
        for i in summary['temperature_calibration']['confirmation']['source_ids']:
            lo,hi=map(int,off[i]); text=decoder.decode_body(tok,lo,hi)[0]; ids=list(m.tokenize(text)); t=torch.tensor(ids)
            offsets=decode_offsets(m,ids,text); assert offsets is not None
            spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text))); mask=score.model_output_mask(text,offsets,spans)
            bits=np.zeros(5); n=0
            if a.copy_strata:
                flags,by,mixed=partition(text,offsets,spans,mask); part=np.zeros((2,5))
            for lo,hi,s,bos in bpb.plan(len(t),bpb.window_len(m,max_window=256),m.bos_id,ids[0]):
                target=np.flatnonzero(mask[s:hi])+s
                if not len(target): continue
                x=t[lo:hi]; x=torch.cat((torch.tensor([m.bos_id]),x)) if bos else x
                q=torch.from_numpy(target-lo+int(bos)-1); assert q.min()>=0
                lp=target_logp(m.logits(x[None])[0],x,m._enter_id,m._leave_id,m.eot_id,m.eos_id)
                scored=-lp[:,q].numpy()/math.log(2); bits+=scored.sum(1); n+=len(q)
                if a.copy_strata:
                    for c in (0,1): part[c]+=scored[:,flags[target]==c].sum(1)
            assert n==mask.sum(); rows.append(dict(source_id=i,bytes=score.span_bytes(text,spans),bits=bits.tolist()))
            if a.copy_strata:
                np.testing.assert_allclose(bits,part.sum(0),rtol=1e-10); assert sum(by)==rows[-1]['bytes']
                rows[-1].update(new_copied_bytes=by.tolist(),new_copied_bits=part.tolist(),mixed_tokens=mixed,scored_tokens=n)
        den=sum(r['bytes'] for r in rows); bpbs=np.sum([r['bits'] for r in rows],axis=0)/den
        report=dict(seed=a.seed,bytes=den,bpb=dict(zip(NAMES,bpbs)),per_doc=rows)
        with a.report.open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
        print(a.seed,den,report['bpb'],flush=True)


if __name__=='__main__': main()
