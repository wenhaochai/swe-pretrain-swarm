"""Evaluate the same S2 scratch trajectories on new training-corpus repositories."""
import inspect
import sys
from pathlib import Path
import hashlib
base_path=Path('/workspace/hydra-rescal46/run.py'); assert hashlib.sha256(base_path.read_bytes()).hexdigest()=='f94b00637f22823d0cfb9498f31248246004cc911ef23e6b8709b42d1e69b792'
base_text=base_path.read_text(); before,after=base_text.split("V,bos,eos,ids,w,val=s.load_train_panel_eos")
exec(compile(before,str(base_path),'exec'))
assert sys.flags.dont_write_bytecode and not sys.flags.optimize and len(os.sched_getaffinity(0))==1
seed=int(sys.argv[2]); arm=sys.argv[3]; assert seed in (46211,46212) and arm in ('unit','scaled','absent')
# Extend the scoring list only AFTER the tokenizer is fitted. All original panel repos,
# even ones contributing only tokenizer text or no complete fit windows, are excluded.
loader=inspect.getsource(s.load_train_panel_eos); mark='    decoder = SimpleNamespace'; assert loader.count(mark)==1
extra='''    original=set(repos); fresh=set(); n_scan=0
    with gzip.open('/data/train/sessions.jsonl.gz','rt',encoding='utf-8') as fh:
        eligible=(o for o in map(json.loads,fh) if len(o['text'])>=1024)
        for obj in islice(eligible,960,1600):
            n_scan+=1; repo=obj['repo'].strip().casefold()
            if not repo or repo in original or repo in fresh: continue
            text=obj['text']; calls=tool_call_spans(text,assistant_spans(text)); spans=[(a,b) for a,b in tool_args_spans(text,calls) if a<b]
            if not spans: continue
            lo=max(0,spans[0][0]-256); hi=min(len(text),lo+20480)
            docs.append((repo,text[lo:hi],[(a-lo,min(b,hi)-lo) for a,b in spans if a<hi])); fresh.add(repo)
            if len(fresh)==32: break
    assert len(fresh)==32 and original.isdisjoint(fresh)
    val_repos.update(fresh)
'''; end='    return vocab_sz'; assert loader.count(end)==1
loader=loader.replace(mark,extra+mark).replace(end,"    global transfer_packs, transfer_meta\n    transfer_packs={k:val_packs.pop(k) for k in sorted(fresh)}\n    transfer_meta=(len(original),n_scan)\n"+end); exec(compile(loader,str(f),'exec'),s.__dict__)
exec(compile('V,bos,eos,ids,w,val=s.load_train_panel_eos'+after.split('base=D/')[0],str(base_path),'exec'))
assert len(ordered)==14 and len(x)==1469 and not (set(val)&set(s.transfer_packs))
transfer=list(s.transfer_packs.values()); r.update(arm=arm,seed=seed,seeds=[seed],steps=256,old_repos_excluded=s.transfer_meta[0],transfer_rows_scanned=s.transfer_meta[1],transfer_repo_digest=hashlib.sha256(json.dumps(sorted(s.transfer_packs)).encode()).hexdigest(),transfer_bytes=[z[2] for z in transfer],transfer_targets=[int(z[1].sum()) for z in transfer],transfer_other=[int(((~z[1][1:])&(z[0][1:]!=eos)).sum()) for z in transfer]); save()
m=build(False,seed); m.use_hydramem=(arm!='absent'); opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,foreach=False); proj=m.memory.ngram_proj.weight
if arm!='absent':
    group=opt.param_groups[0]; group['params']=[v for v in group['params'] if v is not proj]; opt.add_param_group(dict(params=[proj],lr=.002*(1 if arm=='unit' else .5/math.sqrt(160))))
ref_path=(D/'hydra-memoryage46' if arm=='absent' else D/'hydra-projrate46')/f'{seed}-{arm}.json'; ref=json.loads(ref_path.read_bytes()); r['ref_sha']=sha(ref_path); sched=np.random.default_rng(seed).integers(0,len(x),size=(256,B))
@torch.inference_mode()
def evaluate(panel):
    v={'arg_bits':[],'other_bits':[]}
    for seq,mask,_ in panel:
        xi=torch.from_numpy(seq)[None]; target=xi[:,1:]; am=torch.from_numpy(mask[1:]); om=(~am)&(target[0]!=eos); z=logits(m,xi[:,:-1]); bits=F.cross_entropy(z.transpose(1,2),target,reduction='none')[0].double()/math.log(2)
        for key,sel in [('arg_bits',am),('other_bits',om)]: v[key].append(float(bits[sel].sum()))
    return v
for step,batch in enumerate(sched,1):
    m.train(); loss=F.cross_entropy(logits(m,x[batch]).transpose(1,2),y[batch],reduction='none'); weights=weight[batch]; opt.zero_grad(); ((weights*loss).sum()/weights.sum()).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if step not in (32,96,256): continue
    key=str(step); m.eval(); historical=evaluate(ordered); expected=ref['runs'][key]; assert historical==(expected['native'] if arm=='absent' else expected)
    r['runs'][key]=dict(original=historical,transfer=evaluate(transfer)); save(); print(seed,arm,step,'exact replay',sum(r['runs'][key]['transfer']['arg_bits'])/sum(r['transfer_bytes']),flush=True)
assert not s._DEV_EVENTS; r['seconds']=time.monotonic()-t0; save()
