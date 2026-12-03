"""Create local instrumented training source from the hash-pinned selector."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def run(out,fixture):
    assert sha(fixture/'train'/'offsets.npy')=='de4a8fbff88211bd47ebd9c76a7d8c538c80d3fc2b8b416d902116b3216adf4f' and sha(fixture/'train'/'tokens.bin')=='f98683e160666018b8a76c16c938f0f6779366befbef8626cf9fbbbdc9898172'
    out.mkdir();src=out/'src';src.mkdir();dst=out/'fit';dst.mkdir();stock=here.parent/'inkling2-unloop24-args8-60m'/'recipe'
    for f in stock.iterdir():
        if f.is_file():shutil.copyfile(f,src/f.name)
    for f in (here.parent/'two-window-args'/'pick.py',here/'audit.py'):shutil.copyfile(f,src/f.name)
    assert sha(src/'pick.py')=='dd8502c08e115b02e023d966a80b8b70b0c15ee35daa3ec8f320a32b440aa69d'
    subprocess.run(['git','apply','-p1',str(here.parent/'two-window-rep96'/'trainer.patch')],cwd=src,check=True)
    p=src/'train.py';assert sha(p)=='8c3963a6091267aa781b8ddfb842167df18e1b58b01ba17082951530a880105e';text=p.read_text()
    for old,new in [
        ("                print(f'[window] epoch={epoch} changed={int(w!=stock_w)}',flush=True)",''),
        ('def pack_fn(T_stage: int, ep: int):','def raw_pack(T_stage, ep, choice, warmup, windows):'),
        ('cw = min(int(args.ctx_warmup), T_stage // 4)','cw = min(warmup, T_stage // 4)'),
        ('layer_windows=logical_windows, choice=(cats_mmap,toks,ctok.eos_id),','layer_windows=windows, choice=(cats_mmap,toks,ctok.eos_id) if choice else None,'),
        ('        epoch_cache = {}','''        import audit
        def pack_fn(T,ep):
            ref=raw_pack(T,ep,False,args.ctx_warmup,logical_windows)
            actual=raw_pack(T,ep,True,args.ctx_warmup,logical_windows)
            flags=audit.diff(ref,actual)
            # Annotate this cache entry only; loader reads after _load_epoch.
            FLAGS[(T,ep)]=flags
            return actual
        global FLAGS
        FLAGS={}
        assert not meta_err and len(offs)==96
        audit.benchmark(lambda T,choice:raw_pack(T,0,choice,128,([1024]*5+[-1])*4),build_serpentine_workmatched_perm,args.work_match_block,args.seed,args.out)
        epoch_cache = {}'''),
        ('item = (slot_idx, cu_len, mx)','item = (slot_idx, cu_len, mx, int(FLAGS[(T,ep)][self._perm[base:base+self.bl]].sum()))'),
        ('slot_idx, cu_len, mx = item','slot_idx, cu_len, mx, self.last_changed = item'),
        ('            go = clock.stop()', '''            print(f'[consumed] step={step} alt={loader.last_changed} rows={loader.bl}',flush=True)
            go = clock.stop()''')]:
        assert text.count(old)==1,old;text=text.replace(old,new)
    compile(text,str(p),'exec');p.write_text(text)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',NANOTB_TRAIN_SECONDS='5400')
    flags='--seed 6 --seq_len 256 --batch 2 --max_steps 64 --target_vocab 8192 --tok_fit_docs 64 --tok_fit_slice_toks 4096 --layers 6 --hidden 48 --mlp_dim 64 --heads 3 --kv_heads 1 --head_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --prog_3stage 0 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --smem_ce 0 --compile 0 --preflight 0 --holdout_docs 4 --swa_k 0 --log_every 8 --step_wall_cap 5400'
    with (dst/'train.log').open('x') as f:subprocess.run([sys.executable,'-IB',str(p),'--data',str(fixture),'--out',str(dst),*flags.split()],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
    import re
    rows=[tuple(map(int,m)) for m in re.findall(r'^\[consumed\] step=(\d+) alt=(\d+) rows=(\d+)$',(dst/'train.log').read_text(),re.M)];assert [s for s,_,_ in rows]==list(range(1,65)) and all(0<=c<=n==2 for _,c,n in rows);assert json.loads((dst/'config.json').read_text())['train_summary']['steps']==64
    result=dict(updates=64,changed_updates=sum(c>0 for _,c,_ in rows),rows=128,changed_rows=sum(c for _,c,_ in rows),planner=json.loads((dst/'planner.json').read_text()));(out/'result.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':run(*(Path(x).resolve() for x in sys.argv[1:]))
