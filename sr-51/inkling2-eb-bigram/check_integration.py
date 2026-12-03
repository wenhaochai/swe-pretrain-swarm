"""CPU test of generated trainer/score modules, private import, and miniature reload."""
from pathlib import Path
import sys,torch,numpy as np,json,tempfile,importlib.util as iu
root=Path(sys.argv[1]).resolve();sys.path[:0]=[str(root),'/task'];torch.set_num_threads(1)
sp=iu.spec_from_file_location('private_fixture',root/'model.py');M=iu.module_from_spec(sp);sp.loader.exec_module(M);assert 'private_fixture' not in sys.modules
import train as T
from args_prior import distributed_prior

def counts():
    class Bytes:
        ps=[chr(i) if i<128 else None for i in range(256)]+[''];vocab_size=257;eos_id=256
        def decode(self,ids):return bytes(ids).decode('utf8',errors='replace')
    tok=Bytes();ex='"EXCLUDED"';arg=json.dumps({'c':'ababa甲🙂'},ensure_ascii=False)
    shell=lambda x:'<tool_call>\n{"name": "test", "arguments": '+x+'}\n</tool_call>'
    turn=lambda role,y:'<|start_header_id|>'+role+'<|end_header_id|>\n'+y+'<|eot_id|>'
    docs=[turn('assistant',shell(arg)),turn('user',shell(ex)),turn('assistant',shell(ex)),turn('assistant','<think>'+shell(ex)+'</think>\n'+shell('73'))]*5
    held=set(range(2,len(docs),4)); rows=[np.asarray([*i.encode(),256]) for i in docs];ends=np.cumsum([0,*map(len,rows)]);off=np.column_stack((ends[:-1],ends[1:]));got=distributed_prior(np.concatenate(rows),off,held,tok,0,torch.device('cpu'),0,1)
    expected=np.zeros((257,257),np.int64)
    for text in (arg,'73'):
        seq=b' '+text.encode();np.add.at(expected,(list(seq[:-1]),list(seq[1:])),5)
    p=expected.sum(0)+8.;p/=p.sum();assert np.array_equal(np.log(p).astype(np.float32),got[0].numpy());mask=expected>=3;s=.5*np.clip(np.log((expected+64*p)/((expected.sum(1)[:,None]+64)*p)),0.,6.);scores=np.zeros_like(s)
    labels,bonuses=(z.numpy() for z in got[1:]);np.add.at(scores,(np.arange(len(scores))[:,None],labels),bonuses);assert np.array_equal(scores.astype(np.float32),(mask*s).astype(np.float32));return got


def ce():
    torch.manual_seed(921);v,d,n=73,16,33; bias=torch.randn(v);left=torch.randint(v,(n,));labels=torch.stack([torch.randperm(v)[:32] for _ in range(v)]).int();val=torch.rand(v,32)*3
    h=torch.randn(n,d,requires_grad=True);W=torch.randn(v,d,requires_grad=True);weights=torch.rand(n);weights[::5]=0;argmask=torch.randint(2,(n,)).float();y=labels[left,1].long();conj=labels[left,2].long();conj[::4]=-1;conj[1::5]=y[1::5]
    errors=[0.]*4
    for beta in [0.,.1]:
        for detach in [False,True]:
            W.grad=h.grad=None;ws=T.CK.DenseBF16CEWorkspace(9,v,d,torch.device('cpu'),alloc_wgrad=not detach,marginal_bias=bias);stats=[None,None]
            loss=T.CK.FusedDenseBF16CE.apply(h,W.detach(),y,weights,argmask,weights.sum(),None,1.,ws,None,None,stats,conj,beta,not detach,left,labels,val);loss.backward();dh=h.grad.clone();h.grad=None
            scores=23*((h@W.T+5)/7.5).sigmoid()+bias;assert torch.equal(M.head_logits(h@W.T,bias,left,labels,val),scores.scatter_add(1,labels[left].long(),val[left]));lp=scores.scatter_add(1,labels[left].long(),val[left]).log_softmax(-1);idx=torch.arange(n);a=-lp[idx,y];b=beta*((conj>=0)&(conj!=y));ref=(weights*((1-b)*a-b*lp[idx,conj.clamp_min(0)])).sum()/weights.sum();ref.backward()
            checks=[(loss,ref),(stats[0],(argmask*a).sum()),(dh,h.grad)];checks+=[] if detach else [(ws.gW_fp32,W.grad)]
            for i,(x,z) in enumerate(checks):torch.testing.assert_close(x,z,atol=5e-6,rtol=2e-5);errors[i]=max(errors[i],(x-z).detach().abs().max().item())
    print('actual CPU CE loss/stats/dH/dW max abs',errors)


def reload():
    v=258;cfg=dict(M.CONFIG,vocab=v,hidden=48,inter=64,layers=6,heads=3,kv_heads=1,head_dim=16,loop_start=3,loop_end=3,loop_num_passes=1,d_rel=8,rel_extent=32,sliding_window_size=32,seq_len=64,checkpoint_loop=False,bos_id=256,eos_id=257)
    model=M.Inkling2Mini(cfg);model.init_weights(5);model.eval();torch.manual_seed(91);model.marginal_bias.copy_(torch.randn(v));model.eb_labels=torch.stack([torch.randperm(v)[:32] for _ in range(v)]).int();model.eb_bonuses=torch.rand(v,32)*3
    tok=M.CopyTikTok(pat_str='(?s:.)',mergeable_ranks={bytes([i]):i for i in range(256)},special_tokens={'<bos>':256,'<eos>':257},vocab_size=v,bos_id=256,eos_id=257)
    with tempfile.TemporaryDirectory() as p:
        p=Path(p);tok.save(str(p/'custom_tok.json'));torch.save(model.state_dict(),p/'model.pt');torch.save({'labels':model.eb_labels,'bonuses':model.eb_bonuses},p/'eb.pt');(p/'config.json').write_text(json.dumps({'model':cfg}));m=M.load(str(p),torch.device('cpu'));orig=M._M(model,tok,'cpu',64);x=torch.randint(0,v-2,(2,48));x[:,15]=257;x2=x.clone();x2[:,27:]=(x2[:,27:]+7)%v;g=m.logits(x);assert torch.equal(g,orig.logits(x));changed=m.logits(x2);assert torch.equal(g[:,:27],changed[:,:27]) and torch.equal(g,m.logits(x))
        for s in ('a甲🙂','x\\n','<bos>test<eos>'):assert m.detokenize(m.tokenize(s))==s
    print('private-import miniature checkpoint roundtrip, 2x48 suffix perturbation, repeated call exact')

def check_trained(out):
    m=M.load(str(out),torch.device('cpu')); text='read_file({"path":"目录/🙂.py"})\n'*8
    ids=m.tokenize(text);assert m.detokenize(ids)==text
    x=torch.tensor([ids[:64]]);y=x.clone();v=m.model.c['vocab'];y[:,32:]=(y[:,32:]+1)%v
    z=m.logits(x);assert torch.isfinite(z).all() and torch.equal(z[:,:32],m.logits(y)[:,:32]) and torch.equal(z,m.logits(x))
    active=int((m.model.eb_bonuses>0).sum());assert active>0;print('trained checkpoint logits, active slots',list(z.shape),active)

if __name__=='__main__':
    counts();ce();reload()
    if len(sys.argv)>2:check_trained(Path(sys.argv[2]))
