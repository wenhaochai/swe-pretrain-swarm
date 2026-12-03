"""From neutral cwd: timeout -k 2 900 python -IB /absolute/screen.py /absolute/tok.json /absolute/results.json"""
import ast
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

started = time.monotonic()
os.environ.update(TOKENIZERS_PARALLELISM='false', TRITON_INTERPRET='0', TORCH_COMPILE_DISABLE='1')
here = Path(__file__).resolve().parent
proxy = here.parent / 'data-shortboost-proxy'
spec = importlib.util.spec_from_file_location('proxy_screen', proxy/'screen.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)
p, torch, np = q.p, q.torch, q.np
root = p.root
BOOST = '98ed52d5c266c5cc471a8d9861c90fc7cd29c4e0'


def sources():
    def read_tar(blob, pin):
        assert p.sha(blob) == pin
        with tarfile.open(fileobj=io.BytesIO(blob)) as t:
            return {m.name:t.extractfile(m).read() for m in t if m.isfile()}
    ctl = read_tar((p.control/'submission.tar.gz').read_bytes(), 'df0856bf0032130def87f1b193d83304b8fd3e3df757b732b196382360d57149')
    for name, data in ctl.items():
        assert Path(name).name == name and data == (p.control/name).read_bytes()
    candidate = subprocess.check_output(['git','-C',str(root),'show',BOOST+':sr-50/data-inkref15-shortboost/submission.tar.gz'])
    tx = read_tar(candidate,'bc85ae801f61445c77124cf69ff59abea274ef4cd9f49ea653ec4745c966fdbd')
    assert ctl.keys() == tx.keys() and [k for k in ctl if tx[k]!=ctl[k]] == ['train.py']
    assert p.sha(ctl['model.py']) == json.loads((root/'auto/381.json').read_bytes())['files_sha256']['model.py']
    helper, = [n for n in ast.parse(tx['train.py']).body if getattr(n,'name',None)=='redistribute_arg_weight']
    code = ast.get_source_segment(tx['train.py'].decode(),helper)
    ns = {'torch':torch}; exec(compile(code,'<archived boost>','exec'),ns)
    sys.path.insert(0,str(p.control)); import train as tr
    assert Path(tr.__file__).resolve() == p.control/'train.py' and Path(tr.M.__file__).resolve()==p.control/'model.py'
    return tr, ns[helper.name], p.sha(code.encode())


class Predictor(torch.nn.Module):
    def __init__(self, M, cfg, seed):
        super().__init__(); self.M=M; self.net=M.Inkling2Mini(cfg); self.net.init_weights(seed)
        assert [layer.is_sliding for layer in self.net.layers]==[True,True,True,False]

    def forward(self, x, rows=None):
        assert x.device.type=='cpu' and x.shape[1]==128
        cu,mx=self.M.doc_boundaries(x, self.net.c['eos_id'])
        h=self.net.hidden(x.reshape(-1),cu,mx,num_passes=1)
        return self.net.lm_head(h if rows is None else h[rows])


@torch.no_grad()
def probe(net):
    x=torch.arange(256).view(2,128)+300
    z=net(x); a=x.clone(); a[0,:32]+=1000
    za=net(a); b=x.clone(); b[:,96:]+=1000; zb=net(b)
    far=float((z[96]-za[96]).abs().max()); future=float((z-zb).view(2,128,-1)[:,:96].abs().max()); cross=float((z[128:]-za[128:]).abs().max())
    assert far>1e-5 and max(future,cross)<=1e-6
    return dict(distant_prefix_effect=far,suffix_leak=future,cross_window_leak=cross)


def stream(td, seed, tr, tok, prior):
    plan=p.windows(td,seed,True); orig=p.batches(td,plan,64,tr,tok.eos_id)
    h=hashlib.sha256(); context=hashlib.sha256(); batches=[]; counts=np.zeros(9,np.int64)
    for coords,(x,y,c,v,_) in zip(plan,orig,strict=True):
        for t in (x,y,c,v): h.update(t.numpy().tobytes())
        starts=[max(0,s-64) for _,s in coords]
        wide=torch.from_numpy(np.stack([td[i][0][k:k+128] for (i,_),k in zip(coords,starts)]))
        rows=torch.cat([torch.arange(64)+s-k+j*128 for j,((i,s),k) in enumerate(zip(coords,starts))]); flat=wide.flatten()
        assert torch.equal(flat[rows],x.flatten()) and torch.equal(flat[rows[v]+1],y[v]) and not v.view(2,64)[:,-1].any()
        for t in (wide,rows,y,c,v): context.update(t.numpy().tobytes())
        counts+=np.bincount(c[v].numpy(),minlength=9); batches.append((wide,rows,y,c,v))
    assert len(batches)==192 and h.hexdigest()==prior['stream_sha256'] and counts.tolist()==prior['train_category_counts']
    return batches,dict(parent_stream_sha256=h.hexdigest(),context_stream_sha256=context.hexdigest(),train_category_counts=counts.tolist(),valid_targets=int(counts.sum()),train_argument_targets=int(counts[6:8].sum()),input_tokens=len(batches)*256,original_crop_tokens=len(batches)*128)


def main(cache, out):
    assert __debug__
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    result=dict(status='incomplete',seeds={},torch_version=str(torch.__version__),numpy_version=np.__version__,python=sys.version)
    def save(stage):
        result.update(stage=stage,elapsed_seconds=round(time.monotonic()-started,2)); temp=out.with_suffix('.tmp'); temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); temp.replace(out)
    save('loading archives and train panel')
    prior_data=(proxy/'results.json').read_bytes(); assert p.sha(prior_data)=='3486a505b66a538c629177e07abe489f0f8751bac7b3ee257fc983386cee9311'; prior=json.loads(prior_data)
    tr,boost,fn_sha=sources(); M=tr.M; lut=p.panel_control_lut()
    # Bind the frozen early proxy calibration to actual archived control CLI defaults.
    argv=sys.argv; sys.argv=['train.py','--data','/unused','--out','/unused','--seed','381']
    try: args=tr.parse()
    finally: sys.argv=argv
    assert torch.equal(lut,torch.tensor([args.w_tool,args.w_sys,args.w_user,args.w_think,args.w_reply,args.w_tc_shell,args.w_args_synth,args.w_args_copy,args.w_copy_src]))
    assert lut.tolist()==prior['control_lut']; assert p.sha(cache.read_bytes())==prior['tokenizer_sha256']
    tok=M.CopyTikTok.load(str(cache)); tag=tr.ToolArgsTokenTagger(tok); short=torch.from_numpy(tok.pb_lens<=2); assert tag.enabled and tok.vocab_size==32768
    src,off=tr.load_source_tokens(str(p.train_dir)); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json')
    split=prior['split']; held,train=split['held_indices'],split['train_indices']; assert len(off)==split['native_rows'] and len(held)==32 and len(train)==128 and len(set(held+train))==160 and split['held_train_overlap']==0
    def docs(indices,e): return [p.document(i,tok,tag,src,off,dec,tr,e) for i in indices]
    hd=docs(held,True); td=docs(train,False); ep=p.windows(hd,51864,False); eb=list(p.batches(hd,ep,128,tr,tok.eos_id)); eh=p.sha(json.dumps(ep).encode()); assert eh==prior['held_plan_sha256'] and len(ep)==prior['held_windows']
    cfg=dict(M.CONFIG,hidden=32,inter=96,layers=4,heads=4,kv_heads=1,head_dim=8,d_rel=4,sliding_window_size=32,rel_extent=32,qk_l2_clip_threshold=2*math.sqrt(8),rel_l2_clip_threshold=4.,seq_len=128,loop_start=0,loop_end=0,loop_num_passes=1,checkpoint_loop=False,emb_drop=0.,vocab=tok.vocab_size,bos_id=tok.bos_id,eos_id=tok.eos_id,eot_id=tok.token_to_id('<|eot_id|>'))
    result.update(model_config=cfg,model_sha256=p.sha((p.control/'model.py').read_bytes()),boost_helper_sha256=fn_sha,tokenizer_sha256=prior['tokenizer_sha256'],control_lut=lut.tolist(),parent_results_sha256=p.sha(prior_data),held_keyset_sha256=split['held_keyset_sha256'],train_keyset_sha256=split['train_keyset_sha256'],held_windows=len(ep),held_plan_sha256=eh)
    streams={}
    for seed in (51862,51863):
        streams[seed],pair=stream(td,seed,tr,tok,prior['seeds'][str(seed)]); result['seeds'][seed]=pair
    for seed,tb in streams.items():
        pair=result['seeds'][seed]; pair['arms']={}; byrepo={}
        audit=dict(checked_batches=0,max_relative_mass_error=0.,min_coefficient=1.,short_mass_gain={'6':0.,'7':0.})
        for arm in ('control','boost'):
            torch.manual_seed(seed); net=Predictor(M,cfg,seed); optim=torch.optim.Adam(net.parameters(),lr=.003)
            init=p.sha(b''.join(t.detach().numpy().tobytes() for t in net.parameters())); assert init==pair.setdefault('init_sha256',init)
            record=pair['arms'][arm]=dict(updates=0,init_probe=probe(net)); result['params']=net.net.param_counts(); save(f'train {seed} {arm}')
            for x,rows,y,c,v in tb:
                w=lut[c.long()]*v
                if arm=='boost':
                    expected=q.boost(w,y,c,v,short,audit); w=boost(w,y,c,v,short)
                    assert torch.equal(w.view(torch.int32),expected.view(torch.int32))
                ce=p.F.cross_entropy(net(x,rows),y,reduction='none'); loss=(ce*w).sum()/w.sum(); assert torch.isfinite(loss)
                optim.zero_grad(set_to_none=True); loss.backward(); optim.step(); record['updates']+=1
                if record['updates']%8==0: save(f'train {seed} {arm}')
            record['final_probe']=probe(net.eval()); save(f'evaluate {seed} {arm}')
            stats,byrepo[arm]=q.evaluate(net,eb,ep,short); assert math.isfinite(stats['arg_bpb']); record.update(stats)
            for j,old in enumerate(prior['seeds'][str(seed)]['per_repo']):
                rr=byrepo[arm][j]; assert (held[j],rr['targets'],rr['arg_raw_bytes'])==(old['held_native_index'],old['targets'],old['raw_bytes'])
            save(f'complete {seed} {arm}')
        assert audit['checked_batches']==192 and min(audit['short_mass_gain'].values())>0; pair['audit']=audit
        pair['per_repo'],sm=q.breakdown(held,byrepo['control'],byrepo['boost']); pair['repo_summary']=sm
        ctl,tx=(pair['arms'][a] for a in ('control','boost')); pair['delta_arg_bpb']=tx['arg_bpb']-ctl['arg_bpb']; pair['adequate_support']=ctl['arg']['targets']>=512 and sm['bearing']>=8 and pair['train_argument_targets']>=1024
        save(f'pair complete {seed}')
    pairs=list(result['seeds'].values()); ds=[r['delta_arg_bpb'] for r in pairs]; result.update(mean_delta_arg_bpb=sum(ds)/2,mean_equal_repo_delta_bpb=sum(r['repo_summary']['macro_mean'] for r in pairs)/2,status='complete',decision='low support' if not all(r['adequate_support'] for r in pairs) else 'favorable' if max(ds)<0 else 'unfavorable' if min(ds)>0 else 'mixed'); save('finished')


if __name__=='__main__': main(*map(Path,sys.argv[1:]))
