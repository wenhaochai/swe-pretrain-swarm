"""Time warm epoch-zero full pack calls on the TRAIN fixture, outside scored fits."""
import ast,inspect,json,sys,time
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here));import repeat as R
S=R.S;out=Path(sys.argv[1]).resolve();src=out/'src';sys.path[:0]=[str(src),'/task'];import train
raw=train.pack_epoch_sharded_bins;sig=inspect.signature(raw);three=train.choose_argument_window;two_src=S.sources['selector']/'train.py';node=next(n for n in ast.parse(two_src.read_text()).body if getattr(n,'name',None)=='choose_argument_window');ns={'np':np};exec(compile(ast.Module([node],[]),str(two_src),'exec'),ns);fns={'two':ns['choose_argument_window'],'three':three}

def capture(*args,**kw):
    bound=sig.bind(*args,**kw);bound.apply_defaults();v=dict(bound.arguments);assert v['one_win_per_sess'] and v['choice'] is not None;v.update(epoch=0,layer_windows=[-1 if j%6==3 else 1024 for j in range(18)])
    def plan(mode):
        train.choose_argument_window=fns[mode];result=[];start=time.perf_counter_ns();cpu=time.thread_time_ns()
        for t in (16384,32768):result.append(raw(**dict(v,T=t,ctx_warmup=t//4)))
        return result,[(time.perf_counter_ns()-start)/1e6,(time.thread_time_ns()-cpu)/1e6]
    prev={};times={'two':[],'three':[]}
    for m in times:prev[m]=plan(m)[0]
    diff=[]
    for (a,sa,ca),(b,sb,cb) in zip(prev['two'],prev['three']):
        assert sa==sb and np.array_equal(ca,cb) and len(a)==len(b);assert all([(d,h-l) for d,l,h,_ in x]==[(d,h-l) for d,l,h,_ in y] for x,y in zip(a,b));diff.append([len(a),sum(x!=y for x,y in zip(a,b))])
    for m in ['two','three','three','two']*4:
        got,dt=plan(m);times[m].append(dt)
        for (a,sa,ca),(b,sb,cb) in zip(got,prev[m]):assert a==b and sa==sb and np.array_equal(ca,cb)
    med={m:np.median(x,axis=0).tolist() for m,x in times.items()};S.save(out/'cost.json',dict(samples_wall_cpu_ms=times,median=med,bins_and_changed=diff));print('combined plan ms (wall,thread CPU):',med,'bins and changed',diff,flush=True);raise SystemExit(0)

assert S.sha(src/'train.py')==R.trainer;train.pack_epoch_sharded_bins=capture;flags='--seed 8 --seq_len 256 --batch 2 --max_steps 128 --target_vocab 512 --tok_fit_docs 16 --tok_fit_slice_toks 1024 --layers 6 --hidden 64 --mlp_dim 96 --heads 4 --kv_heads 2 --head_dim 16 --rope_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --compile 0 --preflight 0 --holdout_docs 4 --extra_enable 0';sys.argv=[str(src/'train.py'),'--data',str(S.data),'--out',str(out/'cost-setup'),*flags.split()];train.main()
