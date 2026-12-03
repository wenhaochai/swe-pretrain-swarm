"""Dense FP64 oracle, shifted/chunked label audit, Gloo, BF16 and fit memory."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import train as T


def fixture():
    sp = {s: 256+i for i,s in enumerate(T.CANONICAL_SPECIALS)}
    tok = T.M.CopyTikTok(T.M.COPY_BPE_PAT, {bytes([i]): i for i in range(256)}, sp,
                         256+len(sp), 256, 257)
    tagger = T.ToolArgsTokenTagger(tok)
    def call(payload):
        return '<tool_call>\n{"name": "edit", "arguments": '+json.dumps({'x':payload}, ensure_ascii=False)+'}\n</tool_call>'
    seqs, tags = [], []
    for i in range(5):
        text = ('<|start_header_id|>user<|end_header_id|>\n'+call('not a label')+'<|eot_id|>'
                '<|start_header_id|>assistant<|end_header_id|>\n<think>'+call('not scored')+'</think>\n'+
                call('ab'*(300+i)+'π')+'\n'+call('xyz'*41)+'<|eot_id|>')
        ids = np.array(tok.encode(text)); cats = tagger.tag_session_slice(ids,0,len(ids))
        seqs.append(ids); tags.append(cats)
    # Strict scorer rejects relaxed wrapper syntax accepted by the optimizer tagger.
    bad = np.array(tok.encode(text.replace('"arguments": ', '"arguments":')))
    cats = tagger.tag_session_slice(bad, 0, len(bad)); pos=np.flatnonzero(np.isin(cats, (6,7)))
    assert len(pos) and not T.labels_agree(tok, bad, 1, len(bad), pos)
    return tok, seqs, tags


def check(rank, path):
    assert torch.get_num_threads() == 1
    dist.init_process_group('gloo', init_method='file://'+path, rank=rank, world_size=2)
    try:
        tok, seqs, tags = fixture(); v=tok.vocab_size; width=7; window=830
        torch.manual_seed(87); embed=torch.randn(v,width); head=torch.nn.Linear(width,v,bias=False)
        # Force opposite optima on frequent previous IDs 'a'/'b', not the target ID.
        embed[97:99]=0; embed[97,0]=1.; embed[98,1]=1.
        head.weight.data[98,0]=2.; head.weight.data[97,1]=-2.
        model=SimpleNamespace(c={'seq_len':window},lm_head=head,hidden=lambda ids,*_:embed[ids])
        for n_docs in (1, 5):
            ends=np.r_[0,np.cumsum([len(x) for x in seqs[:n_docs]])]
            args=(model,tok,np.concatenate(seqs[:n_docs]),np.concatenate(tags[:n_docs]),np.column_stack((ends[:-1],ends[1:])),list(range(n_docs)),window,torch.device('cpu'))
            blocks=[]; packet=T.InputIdFit(tok.pb_lens,'cpu'); add=packet.add
            def audit(z,p,y):
                blocks.append((p.tolist(),y.tolist()))
                assert 0 < len(z) <= T.HEAD_TILE
                add(z,p,y)
            packet.add=audit
            T.eval_static_val_bpb(*args,rank,2,True,max_windows=1,id_fit=packet)
            ids, ys, local = [], [], []
            for d,(seq,cat) in enumerate(zip(seqs[:n_docs],tags[:n_docs])):
                label=np.flatnonzero(np.isin(cat[1:window],(6,7)))+1
                assert T.labels_agree(tok,seq,1,len(seq),np.flatnonzero(np.isin(cat,(6,7))))
                p,y=seq[label-1],seq[label]; ids.extend(p); ys.extend(y)
                if d%2==rank:
                    local.extend(zip(p,y))
            assert [(p,y) for ps,ys_ in blocks for p,y in zip(ps,ys_)] == local
            if blocks: assert max(len(p) for p,_ in blocks)==T.HEAD_TILE
            frozen, info = packet.finish(True)
            single=T.InputIdFit(tok.pb_lens,'cpu'); T.eval_static_val_bpb(*args,0,1,False,max_windows=1,id_fit=single)
            assert (frozen,info)==single.finish(False) and info['verified_docs']==n_docs
            if n_docs < 4:
                assert frozen is None; continue
            p,y=torch.tensor(ids),torch.tensor(ys); z=head(embed[p]).detach().double()
            losses=torch.stack([F.cross_entropy(z*s,y,reduction='none') for s in T.ID_GRID]); base=int(losses.sum(1).argmin())
            lengths=tok.pb_lens
            def bucket(n): return 0 if n==0 else 1 if n==1 else 2 if n==2 else 3 if n<5 else 4
            groups=torch.tensor([bucket(n) for n in lengths]); curves=torch.empty(len(T.ID_GRID),v,dtype=torch.float64)
            for i in range(v):
                same=groups[p]==groups[i]
                prior=(losses[:,same].sum(1)+256*losses.mean(1))/(same.sum()+256)
                curves[:,i]=losses[:,p==i].sum(1)+64*prior
            chosen=curves.argmin(0).tolist(); want=[[i,T.ID_GRID[k]] for i,k in enumerate(chosen) if k!=base]
            assert frozen==dict(base=T.ID_GRID[base],overrides=want) and want and info['targets']==len(y)
            if rank==0: print('Distributed/serial/dense agreement:',info,'overrides:',want)
        for n,bad in [(0,False),(255,False),(256,True)]:
            packet=T.InputIdFit(tok.pb_lens,'cpu'); packet.docs.fill_(2)
            if rank==0:
                packet.packet[-1,0]=n
                if bad: packet.packet[4,1]=torch.nan
            assert packet.finish(True)[0] is None
    finally: dist.destroy_process_group()


def memory_and_rounding():
    torch.manual_seed(17); v=32768; n=T.HEAD_TILE
    fit=T.InputIdFit(np.ones(v, dtype=np.int32),'cpu'); ptr=fit.packet.data_ptr(); p=torch.arange(n); ids=p*2
    class Bound(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in tree_leaves(out):
                if isinstance(t,torch.Tensor):
                    assert t.numel() <= n*v, (func,t.shape)
            return out
    with Bound():
        for _ in range(3): fit.add(torch.randn(n,v),p,ids)
    assert fit.packet.data_ptr()==ptr and fit.packet.shape==(32,v) and fit.packet[-1].sum()==3*n
    print('V=32768 retained packet bytes:',fit.packet.nbytes,'two FP32 tile bytes:',2*n*v*4)
    h=torch.randn(67,32); w=torch.randn(127,32); s=torch.linspace(.55,1.95,len(h))[:,None]
    for dtype in (torch.float32,torch.bfloat16):
        hd,wd=h.to(dtype),w.to(dtype)
        prescaled=hd.clone().mul_(s)  # same in-place kernel as the deployed head
        assert torch.equal(prescaled,(hd.float()*s).to(dtype))
        pre=F.linear(prescaled,wd); post=(F.linear(hd,wd).float()*s).to(dtype)
        diff=(pre.float()-post.float()).abs(); print(dtype,'pre/post max:',diff.max().item(),'unequal:',int(diff.count_nonzero()),'/',diff.numel())
        if dtype==torch.float32: assert diff.max()<1e-4
        else: assert diff.count_nonzero() and diff.max()>0.01


if __name__=='__main__':
    # With exact integer losses, an absent ID must inherit its distinctive group,
    # while an entirely empty group must fall back to global.
    fit=T.InputIdFit([1,2,2,3,4,5,0], 'cpu'); fit.docs.fill_(5)
    fit.packet[-1,:2]=torch.tensor([1000,400]); fit.packet[:-1,:2]=10000
    fit.packet[0,:2]=torch.tensor([0,400]); fit.packet[1,:2]=torch.tensor([1000,0])
    frozen,_=fit.finish(False)
    assert frozen=={'base':T.ID_GRID[0],'overrides':[[1,T.ID_GRID[1]],[2,T.ID_GRID[1]]]}
    memory_and_rounding()
    with TemporaryDirectory() as d:
        torch.multiprocessing.start_processes(check,args=(str(Path(d)/'init'),),nprocs=2,start_method='fork')
