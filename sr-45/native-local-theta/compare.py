"""Equal-step learning check on a replayed native-trainer CPU fixture (never packaged)."""
import gzip,json,math,os,shutil,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.append('/task')
from nanotb import score,bpb

here=Path(__file__).resolve().parent;root=here.parents[1]
ordinary=root/'sr-12/exp04-a15m-qwen3-winner';quarter=here.parent/'native-quarter-out/recipe'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
torch.set_num_threads(1)

def evaluate(m,fit,held):
    nll=[]; bits=[]; sizes=[]
    for t in fit:
        ids=m.tokenize(t); start=len(ids)//2; x=torch.tensor(ids[start:start+512]);assert len(x)==512
        nll.append(float(F.cross_entropy(m.logits(x[None])[0,:-1],x[1:])))
    early_bits=[];early_sizes=[]
    for t in held:
        args=score.tool_args_spans(t,score.tool_call_spans(t,score.assistant_spans(t)))
        ids=m.tokenize(t);offsets=np.asarray(m.token_offsets(t));mask=score.model_output_mask(t,offsets,args);early=score.model_output_mask(t,offsets,args[:4]);n=0;loss=0.;first=0.
        assert not mask[0] and m.detokenize(ids)==t and args
        for lo,hi,s,prepend in bpb.plan(len(ids),2048,None,ids[0]):
            ix=np.flatnonzero(mask[max(s,lo+1):hi])+max(s,lo+1)
            if len(ix):
                x=torch.tensor(ids[lo:hi]);z=m.logits(x[None])[0,ix-lo-1];ce=F.cross_entropy(z,x[ix-lo],reduction='none').double();loss+=ce.sum().item();first+=ce[early[ix]].sum().item();n+=len(ix)
        assert n==mask.sum();bits.append(loss/math.log(2));sizes.append(score.span_bytes(t,args));early_bits.append(first/math.log(2));early_sizes.append(score.span_bytes(t,args[:4]))
    return dict(fit_nll=np.mean(nll),held_bpb=sum(bits)/sum(sizes),session_bits=bits,session_bytes=sizes,early_bpb=sum(early_bits)/sum(early_sizes),late_bpb=(sum(bits)-sum(early_bits))/(sum(sizes)-sum(early_sizes)))

seed=int(sys.argv[1]);assert seed in (0,1)
with tempfile.TemporaryDirectory() as td:
    work=Path(td);data=work/'input';tr=data/'train';tr.mkdir(parents=True);(data/'tokenizer.json').symlink_to('/data/tokenizer/tokenizer.json')
    if seed==0:
        src=Path('/data/train');off=np.load(src/'offsets.npy',allow_pickle=False)[512:544]; base=int(off[0,0]);np.save(tr/'offsets.npy',off-base);np.memmap(src/'tokens.bin',np.uint32,'r')[base:off[-1,1]].tofile(tr/'tokens.bin')
        with gzip.open(src/'sessions.jsonl.gz','rb') as fi,gzip.open(tr/'sessions.jsonl.gz','wb') as fo:
            for _ in range(512):next(fi)
            train=[];held=[]
            for _ in off:
                line=next(fi);fo.write(line);train.append(json.loads(line))
            for line in fi:
                row=json.loads(line);t=row['text'];sp=score.tool_args_spans(t,score.tool_call_spans(t,score.assistant_spans(t)))
                if len(sp)>=4 and row.get('repo_key') and row['repo_key'] not in {v.get('repo_key') for v in train+held}:held.append(row)
                if len(held)==12:break
        assert len({r['id'] for r in train+held})==44
        base_idx=512
    else:
        src=Path('/data/train'); old=set();oldheld=set();block=[];held=[];train=[]
        with gzip.open(src/'sessions.jsonl.gz','rb') as fi,gzip.open(tr/'sessions.jsonl.gz','wb') as fo:
            for j,line in enumerate(fi):
                if j<512:continue
                row=json.loads(line);k=row.get('repo_key');t=row['text']
                if j<544:old.add(k);continue
                if len(oldheld)<12:
                    if k and k not in old|oldheld and len(score.tool_args_spans(t,score.tool_call_spans(t,score.assistant_spans(t))))>=4:oldheld.add(k)
                    continue
                if j<1000:continue
                if not train:
                    if not k or k in old|oldheld:block.clear();continue
                    block.append((line,row));
                    if len(block)==32:
                        base_idx=j-31; train=[r for _,r in block];fo.writelines(v for v,_ in block)
                    continue
                if k and k not in old|oldheld|{v.get('repo_key') for v in train+held} and len(score.tool_args_spans(t,score.tool_call_spans(t,score.assistant_spans(t))))>=4:held.append(row)
                if len(held)==12:break
        assert len(train)==32 and len(held)==12 and not ({r['repo_key'] for r in train+held}&(old|oldheld));print('fit start',base_idx,flush=True)
        off=np.load(src/'offsets.npy',allow_pickle=False)[base_idx:base_idx+32]; base=int(off[0,0]);np.save(tr/'offsets.npy',off-base);np.memmap(src/'tokens.bin',np.uint32,'r')[base:off[-1,1]].tofile(tr/'tokens.bin')
    results={};tokenizers=[]
    for label,r in [('control',ordinary),('short',ordinary)]:
        code=work/(label+'-code');code.mkdir();out=work/label
        for f in r.glob('*.py'):shutil.copy(f,code)
        path=code/'model.py'; model=path.read_text(); init='self.embed.weight.copy_(z / float(D))'; point='            blk.n1.fill_(1.0)';assert model.count(init)==model.count(point)==1
        scale=.25
        widths=[128,96,48,32,16]
        anchor='int(c["sliding_window_size"]) if self.is_sliding else 0';assert model.count(anchor)==1
        model=model.replace(anchor,f'{widths}[layer_idx % 6] if self.is_sliding else 0')
        if label=='short':
            table='        self.register_buffer("_rope_sin", sin, persistent=False)'
            select='        for blk in self.layers:\n            x = blk(x, cos, sin, cu_seqlens, mx)'
            assert model.count(table)==model.count(select)==1
            model=model.replace(table,table+'\n        lc, ls = rope_tables(max_ctx, int(self.c["head_dim"]), 128., torch.device("cpu"))\n        self.register_buffer("_local_cos", lc, persistent=False)\n        self.register_buffer("_local_sin", ls, persistent=False)')
            model=model.replace(select,'        lc, ls = self._local_cos[pos], self._local_sin[pos]\n        for blk in self.layers:\n            c, s = (lc, ls) if blk.is_sliding else (cos, sin)\n            x = blk(x, c, s, cu_seqlens, mx)')
        path.write_text(model.replace(init,'self.embed.weight.copy_(z * .02)').replace(point,f'            blk.o_proj.weight.mul_({scale})\n            blk.down_proj.weight.mul_(.25)\n'+point))
        p=code/'train.py';s=p.read_text();anchor='        opt.reset_from_model()\n';assert s.count(anchor)==1;p.write_text(s.replace(anchor,anchor+'        torch.save(model.state_dict(), os.path.join(args.out, "initial.pt"))\n'))
        anchor='            batch_cur = first_batch if step == 1 else loader.next(device)';s=p.read_text();assert s.count(anchor)==1
        p.write_text(s.replace(anchor,anchor+'\n            with open(os.path.join(args.out,"batch-hashes"),"a") as fh: print(__import__("hashlib").sha256(b"".join(t.detach().contiguous().numpy().tobytes() for t in batch_cur if torch.is_tensor(t))).hexdigest(),file=fh)'))
        cmd=[sys.executable,'-IB',str(p),'--data',str(data),'--out',str(out),'--seed',str(seed),'--max_steps','128','--seq_len','2048','--batch','1','--hidden','64','--inter','160','--layers','6','--heads','4','--kv_heads','2','--head_dim','16','--sliding_window_size','64','--target_vocab','1024','--tok_fit_docs','16','--tok_fit_slice_toks','512','--tok_fit_max_mb','4','--dir_pmi_rank','0','--dir_pmi_pairs','32768','--val_docs','1','--mtp_cap','64','--compile','0','--smem_ce','0','--log_every','16']
        t0=time.monotonic();subprocess.run(cmd,env=env,check=True);dt=time.monotonic()-t0
        m=score.load_model(str(code),str(out),torch.device('cpu'));rows={};fit=[v['text'] for v in train[:8]];hold=[v['text'] for v in held]
        rows['windows']=[b.window for b in m.model.layers];assert rows['windows']==widths+[0]
        rows['final']=evaluate(m,fit,hold);
        initial=work/(label+'-initial');initial.mkdir()
        for f in ('config.json','custom_tok.json'):(initial/f).symlink_to(out/f)
        (initial/'model.pt').symlink_to(out/'initial.pt');m=score.load_model(str(code),str(initial),torch.device('cpu'));rows['initial']=evaluate(m,fit,hold)
        cfg=json.loads((out/'config.json').read_text())['train_summary'];assert cfg['steps']==128 and cfg['total_tokens']==262144
        rows.update(steps=128,input_positions=262144,wall=dt,stages=cfg['stages']);results[label]=rows;tokenizers.append((out/'custom_tok.json').read_bytes())
    states=[torch.load(work/k/'initial.pt',weights_only=True) for k in ('control','short')];assert states[0].keys()==states[1].keys() and all(torch.equal(v,states[1][k]) for k,v in states[0].items())
    hashes=[(work/k/'batch-hashes').read_bytes() for k in ('control','short')];assert hashes[0]==hashes[1] and len(hashes[0].splitlines())==128 and tokenizers[0]==tokenizers[1]
    results['fit_start']=base_idx
    ref=json.loads((here.parent/('native-window-confirm' if seed else 'native-window-order')/'results.json').read_text())
    assert results['control']['final']==ref['descending']['final']
    paired={}
    for ka,kb in [('control','short')]:
        a,b=[results[k]['final'] for k in (ka,kb)];assert a['session_bytes']==b['session_bytes'];db=np.subtract(b['session_bits'],a['session_bits']);nb=np.array(a['session_bytes']);ix=np.random.default_rng(333).integers(len(nb),size=(10000,len(nb)))
        paired[kb+' minus '+ka]=dict(delta=db.sum()/nb.sum(),wins=int((db<0).sum()),interval=np.quantile(db[ix].sum(1)/nb[ix].sum(1),[.025,.975]).tolist())
    results['contrasts']=paired;print(paired,flush=True)
    with (here/f'results-{seed}.json').open('x') as f:json.dump(results,f,indent=2,allow_nan=False);f.write('\n')
