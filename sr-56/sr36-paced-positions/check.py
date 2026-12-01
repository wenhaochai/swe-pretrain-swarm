"""Train-only CPU diagnostic. CLI args: fasttag source, slot experiment, parent train,
patched train, parent model, ready_wait.py, data root. Only metrics are persistent."""
import ast
import hashlib
import heapq
import importlib.util
import json
from pathlib import Path
import queue
from statistics import median
import sys
import tempfile
import threading
from time import perf_counter,sleep
from types import SimpleNamespace
import numpy as np
import torch


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def stream(ref,t,cfg,rank,seed,pace,verify=False):
    toks,cats,offs,hashes,bos,eos=cfg; B=16 if t==16384 else 8
    def pack(T,ep):return ref.pack_epoch_sharded_bins(offs,T,np.zeros(len(offs),np.int32),1,None,hashes,True,128,ep,[2048,-1]*6)
    l=ref.StageLoader(toks,cats,t,B,rank,8,seed,bos,eos,64,{},pack,autostart=False)
    probe=ReadyWait();q=l.q
    class Measured:
        def get(self):return probe.get(q)
        def __getattr__(self,name):return getattr(q,name)
    l.q=Measured();cpu=torch.device('cpu');l.start();h=hashlib.sha256();captured=[]
    try:
        for i in range(8):l.next(cpu)
        probe.reset();start=perf_counter()
        for j in range(64):
            batch=l.next(cpu)
            if verify:
                for x in batch:
                    if torch.is_tensor(x):h.update(memoryview(x.numpy()).cast('B'))
                    else:h.update(int(x).to_bytes(8,'little'))
                if j<8:captured.append([x[::64].clone() for x in (batch[0],batch[3],batch[4],batch[5],batch[6],batch[7])])
            if pace:sleep(.002)
        wall=perf_counter()-start; report=probe.report();assert report['calls']==64 and l._cur_ep>0
    finally:l.stop()
    return dict(seconds=wall,**report),h.hexdigest(),captured


def replay(a,b,seed):
    import copy
    torch.manual_seed(seed); net=torch.nn.Sequential(torch.nn.Embedding(256,24),torch.nn.Linear(24,256)); nets=[net,copy.deepcopy(net)];opts=[torch.optim.AdamW(m.parameters(),lr=.002) for m in nets];losses=[]
    for rows in zip(a,b):
        vals=[]
        for (ids,pos,keep,tgt,cat,valid),m,opt in zip(rows,nets,opts):
            opt.zero_grad();ce=torch.nn.functional.cross_entropy(m((ids+pos)%256),tgt%256,reduction='none');w=valid*(1.+cat.float()/10+keep.float()/20);loss=(ce*w).sum()/w.sum().clamp_min(1.);loss.backward();opt.step();vals.append(loss.item())
        assert vals[0]==vals[1] and all(torch.equal(x,y) for x,y in zip(nets[0].parameters(),nets[1].parameters()));losses.append(vals[0])
    return losses


if __name__=='__main__':
    fast,slot,parent,patched,model,probe_file,data=map(Path,sys.argv[1:]);sys.path.insert(0,str(slot.resolve())); fixture=load('slot_check',slot/'check.py'); ReadyWait=load('probe',probe_file).ReadyWait
    assert hashlib.sha256(parent.read_bytes()).hexdigest()=='794b0c136a0a7ab40629486941484ea219c51393095a5058b5827060ab7a7b76'
    assert hashlib.sha256(model.read_bytes()).hexdigest()=='d15f8d01ef6f2f54dfd97efe88ac224e3f82f4cb75b92f7cad2b4ca6e8fe8a77'
    assert hashlib.sha256(patched.read_bytes()).hexdigest()=='1158a24a0427e1ee1e813255926263bbbc5c6e51acacadc151a65acc8a8bee3f'
    from slot_positions import slot_positions
    M=fixture.extract(model,{'doc_boundaries_and_pos_np'},dict(np=np,EOS_ID=2));names={'StageLoader','build_serpentine_workmatched_perm','pack_epoch_sharded_bins','compute_bin_costs','build_eval_aligned_bins','_pad_tail_2048','assemble_and_tag_bin_fast','build_dense_targets'}
    refs=[fixture.extract(p,names,dict(np=np,heapq=heapq,M=M,queue=queue,threading=threading,torch=torch,slot_positions=slot_positions,GoldenEpochResampler=object)) for p in (parent,patched)]
    assert 'slot_positions' not in refs[0].StageLoader._run.__code__.co_names and 'slot_positions' in refs[1].StageLoader._run.__code__.co_names
    sys.path.insert(0,str(fast.resolve()));import train as prep
    torch.set_num_threads(1);src,off=prep.load_source_tokens(data/'train');dec=prep.SourceDecoder(str(data/'tokenizer'/'tokenizer.json'))
    tok=prep.fit_copy_tokenizer(src,off,dec,4096,32,5657,slice_toks=1024,max_mb=4.0);docs=np.linspace(0,len(off)-1,min(96,len(off)),dtype=np.int64)
    with tempfile.TemporaryDirectory() as tmp:
        prep._FUSED_SETUP_CTX=src,off,dec,tok,prep.ToolArgsTokenTagger(tok),docs,tmp
        _,lens,_,hashes,_=prep._fused_worker_pass1((0,0,len(docs)));ends=lens.cumsum();offs=np.stack([ends-lens,ends],axis=1);toks=np.memmap(Path(tmp)/'tok_0.u16',np.uint16,'r');cats=np.memmap(Path(tmp)/'cat_0.u8',np.uint8,'r');assert len(toks)==len(cats)==ends[-1]
        cfg=toks,cats,offs,hashes,tok.bos_id,tok.eos_id; cells=[]
        for t in (16384,32768):
            verified=[]
            for rank,seed in ((0,56),(7,57)):
                runs=[stream(ref,t,cfg,rank,seed,False,True) for ref in refs];assert runs[0][1]==runs[1][1];verified.append(dict(rank=rank,seed=seed,losses=replay(runs[0][2],runs[1][2],seed)))
            for pace in (False,True):
                pairs=[]
                for i,rank in enumerate((0,7,1,6,3,4)):
                    pair=[None,None];seed=56+i
                    for k in ((0,1) if i%2==0 else (1,0)):pair[k]=stream(refs[k],t,cfg,rank,seed,pace)[0]
                    pairs.append(pair)
                cells.append(dict(t=t,pace=pace,pairs=pairs,verified=verified,ratio=median(a['seconds']/b['seconds'] for a,b in pairs),get_us=[median(pair[k]['get_seconds']*1e6/64 for pair in pairs) for k in (0,1)]));print('finished',t,pace,file=sys.stderr,flush=True)
        print(json.dumps(dict(docs=len(docs),tokens=len(toks),cells=cells)))
