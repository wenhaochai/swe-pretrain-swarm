"""Run with python -IB check.py. CPU only; no access to dev, queue or launcher."""
import hashlib, importlib.util, json, os, sys, tarfile, tempfile
from pathlib import Path
import numpy as np
import torch

root=Path(__file__).resolve().parents[3]; parent=root/'sr-50/data-inkref15-control'; payload=root/'sr-50/data-inkref15-argweight'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def check(src,out):
    os.environ.update(CUDA_VISIBLE_DEVICES='',NANOTB_ROOT='/task'); sys.path.insert(0,str(src))
    import train as tr
    torch.set_num_threads(1); torch.manual_seed(381)
    text=''.join('<|start_header_id|>assistant<|end_header_id|>\n<tool_call>{"name":"editor","arguments":'+p+'}</tool_call><|eot_id|>' for p in ['{}','{"command":"q é z a longer payload x y z"}','{"command":"q é z a longer payload x y z"}'])
    source_vocab={c:n for c,n in tr._bytes_to_unicode().items()}; tok_path=out/'synthetic.json'; tok_path.write_text(json.dumps({'model':{'vocab':source_vocab},'added_tokens':[]}))
    chunk=np.array(list(text.encode()),np.uint32); offs=np.arange(9)*len(chunk)
    tok=tr.fit_copy_tokenizer(np.tile(chunk,8),np.stack([offs[:-1],offs[1:]],1),tr.SourceDecoder(tok_path),384,8,0); tok.save(str(out/'custom_tok.json'))
    x=np.array([tok.bos_id,*tok.encode(text),tok.eos_id]); cats=tr.ToolArgsTokenTagger(tok).tag_session_slice(x[:-1],0,len(x))
    ti,ci,va=tr.build_dense_targets(x[None],cats[None],np.ones((1,len(x)),bool),tok.eos_id); t,c,v=map(torch.from_numpy,(ti,ci,va)); short=torch.from_numpy(tok.pb_lens<=2)
    for W in [(1.24,.96),(1.12,.98),(1.,1.)]:
        w=torch.tensor([.11,.04,.28,.2,.28,.36,*W,.42])[c.long()]*v
        new=tr.redistribute_arg_weight(w,t,c,v,short); other=~v|((c!=6)&(c!=7)); assert torch.equal(new[other],w[other]); assert torch.all(new[v]>0)
        for role in [6,7]:
            m=(c==role)&v; torch.testing.assert_close(w[m].sum(),new[m].sum(),rtol=2e-6,atol=1e-6)
        for mask in [torch.zeros_like(v),v & short[t],v & ~short[t],v & (c!=6) & (c!=7)]:
            a=w*mask; assert torch.equal(a,tr.redistribute_arg_weight(a,t,c,mask,short))
    assert not torch.equal(w,new)
    M=tr.M; tr.inkling_sconv.patch(M); tr.inkling_static_sconv.patch(M); tr.inkling_ckpt.patch(M)
    cfg=dict(M.CONFIG,hidden=64,inter=128,layers=4,heads=4,kv_heads=2,head_dim=16,loop_start=0,loop_end=4,seq_len=512,sliding_window_size=8,rel_extent=8,vocab=tok.vocab_size,bos_id=tok.bos_id,eos_id=tok.eos_id,eot_id=tok.token_to_id('<|eot_id|>'))
    model=M.Inkling2Mini(cfg); model.init_weights(381); opt=tr.OZ.ShardedInklingMuonH(model,rank=0,world=1,head_row_eq=.15)
    ids=torch.from_numpy(x); cu,mx=M.doc_boundaries(ids[None],eos_id=tok.eos_id); ws=tr.CK.DenseBF16CEWorkspace(len(x),tok.vocab_size,cfg['hidden'],torch.device('cpu'))
    head=model.lm_head.weight.detach().clone(); opt.zero_grads(); h=model.hidden(ids,cu,mx); works=[]
    args_mask=((c==6)|(c==7)).float()*v; z=0.
    loss=tr.CK.FusedDenseBF16CE.apply(h,opt.head_act,t,new,args_mask,new.sum(),None,1.,ws,opt.g_head_sh,works,[torch.zeros(()),torch.zeros(())],None,0.,True,z)
    assert torch.isfinite(loss); loss.backward(); opt.step(.001,.001,ws.gW_fp32_pad,works); assert not torch.equal(head,model.lm_head.weight)
    torch.save(model.state_dict(),out/'model.pt'); (out/'config.json').write_text(json.dumps({'model':cfg}))
    api=M.load(str(out),'cpu').eval(); ids=ids[None]
    with torch.inference_mode():
        y=api.logits(ids); assert torch.equal(y,api.logits(ids)) and torch.isfinite(y).all(); ids2=ids.clone(); ids2[0,-2:]=0
        torch.testing.assert_close(y[:,:-2],api.logits(ids2)[:,:-2],atol=1e-6,rtol=0); assert api.detokenize(api.tokenize(text))==text
    return dict(changed_targets=int((w!=new).sum()),synth=int((c[v]==6).sum()),copy=int((c[v]==7).sum()),weighted_main_loss=float(loss.detach()),early_middle_late=True,missing_pure_invalid=True,updated_head=True,strict_reload=True,roundtrip=True,repeated_logits_exact=True,causal_prefix=True)

if __name__=='__main__':
    ctl=json.loads((parent/'attempt.json').read_text()); live=Path('/opt/start/data_ref'); assert sha(live/'DATA_TRACK.md')==ctl['reference']['track_sha256']
    rec=json.loads((root/'auto/381.json').read_text()); assert all(sha(live/n)==v for n,v in rec['files_sha256'].items()); assert sha(parent/'submission.tar.gz')==ctl['submission_sha256']
    with tempfile.TemporaryDirectory() as tmp,tempfile.TemporaryDirectory() as dest,tarfile.open(payload/'submission.tar.gz') as tar,tarfile.open(parent/'submission.tar.gz') as ctl_tar:
        src=Path(tmp); members=tar.getmembers(); assert sorted(m.name for m in members)==sorted(ctl_tar.getnames())
        changed=[]
        for m in members:
            assert m.isfile() and m.name==Path(m.name).name
            b=tar.extractfile(m).read(); assert b==(payload/m.name).read_bytes(); (src/m.name).write_bytes(b)
            if b!=ctl_tar.extractfile(m.name).read(): changed.append(m.name)
        assert changed==['train.py']; result=check(src,Path(dest)); result.update(changed_members=changed,archive_sha256=sha(payload/'submission.tar.gz'),member_count=len(members));print(json.dumps(result,indent=2))
