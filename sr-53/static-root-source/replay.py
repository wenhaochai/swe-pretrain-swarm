"""Harness-only source load audit and fresh-process measurement of peer setup."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

if sys.argv[1] in ('rank','peer'):
    mode,recipe,arm,fixture,work = sys.argv[1:6]; work = Path(work); root = work/arm
    sys.path.insert(0,recipe)
    import train
    import resource
    import weakref
    from types import SimpleNamespace
    counts = [0,0]; refs=[]
    load, decoder = train.load_source_tokens, train.SourceDecoder
    def counted_load(*a):
        counts[0] += 1; values = load(*a); refs.extend(map(weakref.ref,values)); return values
    def counted_decoder(*a):
        counts[1] += 1; value = decoder(*a); refs.append(weakref.ref(value)); return value
    train.load_source_tokens, train.SourceDecoder = counted_load,counted_decoder
    rank = int(os.getenv('RANK',1)); wanted = int(arm=='A' or rank==0)
    def audit():
        assert counts == [wanted]*2 and all((r() is not None)==(arm=='A') for r in refs), (counts,refs)
    if mode=='peer':
        args = SimpleNamespace(data=fixture,out=str(root)); packet = json.loads((root/'packet.json').read_text()); packet.update(ts=time.time(),token=[None,None]); (root/'_setup_ready.json').write_text(json.dumps(packet)); base=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        start=time.perf_counter(); ct=time.process_time(); obj=train.run_pre_cuda_fused_setup(args,1,8,time.time()); cpu=time.process_time()-ct; wall=time.perf_counter()-start
        audit(); print(json.dumps(dict(wall=wall,cpu=cpu,peak_growth_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss-base,loads=counts))); sys.exit()
    orig = train.run_pre_cuda_fused_setup
    def setup(*a):
        obj=orig(*a); audit(); print('source loads',rank,counts,flush=True)
        if rank==0:
            packet = dict(obj[-1]); snap=root/'maps'; shutil.copytree(packet['tmp_dir'],snap); packet['tmp_dir']=str(snap); (root/'packet.json').write_text(json.dumps(packet))
        return obj
    train.run_pre_cuda_fused_setup = setup
    sys.argv=['train.py','--data',fixture,'--out',str(root),*sys.argv[6:]]; train.main()
else:
    a,b,fixture,work = sys.argv[1:]; work=Path(work); work.mkdir(exist_ok=False)
    flags='--seed 5397 --max_steps 6 --batch 2 --seq_len 512 --hidden 64 --layers 2 --mlp_dim 128 --heads 2 --kv_heads 2 --head_dim 32 --target_vocab 1024 --tok_fit_docs 12 --tok_fit_slice_toks 256 --tok_fit_max_mb 4 --compile 0 --ce_chunk 256 --log_every 1 --ema_enable 1 --ema_start 0 --ctx_warmup 2 --orphan_prefix 64'.split()
    for arm,recipe in zip('AB',(a,b)):
        root=work/arm; root.mkdir(); ps=[]
        with socket.socket() as sock: sock.bind(('127.0.0.1',0)); port=str(sock.getsockname()[1])
        try:
            for rank in range(2):
                env=dict(os.environ,RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',MASTER_ADDR='127.0.0.1',MASTER_PORT=port,GLOO_SOCKET_IFNAME='lo')
                with (root/f'rank{rank}.log').open('w') as log: ps.append(subprocess.Popen([sys.executable,'-IB',__file__,'rank',recipe,arm,fixture,str(work),*flags],env=env,stdout=log,stderr=subprocess.STDOUT))
            assert [p.wait(timeout=180) for p in ps]==[0,0], str(root)
        finally:
            for p in ps:
                if p.poll() is None: p.kill(); p.wait()
    snaps=[work/x/'maps' for x in 'AB']; assert sorted(p.name for p in snaps[0].iterdir())==sorted(p.name for p in snaps[1].iterdir()); assert all(p.read_bytes()==(snaps[1]/p.name).read_bytes() for p in snaps[0].iterdir())
    results=[]
    for order in ('AB','BA','BA','AB'):
        row={}
        for arm in order:
            output=subprocess.check_output([sys.executable,'-IB',__file__,'peer',a if arm=='A' else b,arm,fixture,str(work)],text=True); row[arm]=json.loads(output.splitlines()[-1]); print(arm,row[arm],flush=True)
        results.append(row)
    (work/'peer.json').write_text(json.dumps(results,indent=2)+'\n')
