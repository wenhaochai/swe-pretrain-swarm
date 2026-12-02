"""Eight-process CPU handoff (publisher plus seven fresh peers), not a distributed training timer."""
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace


def peer(idx,arm,train,data,out,ready,done):
    os.environ.update(RANK=str(idx),LOCAL_RANK=str(idx),WORLD_SIZE='8')
    args=SimpleNamespace(data=str(data),out=str(out)); ready.wait(120)
    start=time.perf_counter(); ready.wait(120); cpu=time.process_time()
    obj=train.run_pre_cuda_fused_setup(args,idx,8,time.time()); end=time.perf_counter(); elapsed=time.process_time()-cpu
    done.wait(180)  # do not hash arrays while another peer is still loading
    common=obj[:1]+obj[4:] if arm=='A' else obj
    path,tok,tag,*rest=common; arrays=rest[:6]; assert len(common)==13 and tok.vocab_size==32768
    digest=hashlib.sha256()
    for value in (path,tok.bos_id,tok.eos_id,tok.vocab_size,tag.conj_stats): digest.update(json.dumps(value,sort_keys=True).encode())
    for value in [*arrays,tag.phi_arr,tag.bij_lut,tag.canon_lut,tok.pb_lens]:
        digest.update(str((value.dtype,value.shape)).encode());digest.update(memoryview(value).cast('B'))
    for piece in tok.pb: digest.update(piece)
    (out/f'{idx}.json').write_text(json.dumps(dict(rank=idx,start=start,finish=end,cpu=elapsed,peer_wall=end-start,digest=digest.hexdigest())))


if sys.argv[1]=='cohort':
    recipe,data,fixture,out=map(Path,sys.argv[2:6]); arm=sys.argv[6];out.mkdir(exist_ok=False)
    sys.path.insert(0,str(recipe)); import train
    train.torch.set_num_threads(1)
    (out/'custom_tok.json').symlink_to(fixture/'custom_tok.json');packet=json.loads((fixture/'packet.json').read_text())
    token=[out.name,'0'];os.environ.update(TORCHELASTIC_RUN_ID=token[0],TORCHELASTIC_RESTART_COUNT=token[1]); packet.update(token=token,status='ready')
    ctx=mp.get_context('fork'); ready=ctx.Barrier(8); done=ctx.Barrier(7); ps=[]
    try:
        for r in range(1,8):
            p=ctx.Process(target=peer,args=(r,arm,train,data,out,ready,done));p.start();ps.append(p)
        ready.wait(120); ready.wait(120); time.sleep(.09);packet['ts']=time.time(); published=time.perf_counter();train._publish_setup_packet(str(out/'_setup_ready.json'),packet)
        for p in ps:p.join(200);assert p.exitcode==0,(p.pid,p.exitcode)
    finally:
        for p in ps:
            if p.is_alive():p.kill();p.join()
    rows=[json.loads((out/f'{i}.json').read_text()) for i in range(1,8)];assert len({r['digest'] for r in rows})==1
    assert max(r['start'] for r in rows)<published  # seven simultaneous waiters, not serial peer launches
    (out/'result.json').write_text(json.dumps(dict(arm=arm,slowest=max(r['finish'] for r in rows)-published,cpu_sum=sum(r['cpu'] for r in rows),peers=[dict(rank=r['rank'],after_publish=r['finish']-published,cpu=r['cpu']) for r in rows],digest=rows[0]['digest'])))
else:
    base,new,data,fixture,work=map(Path,sys.argv[1:]);work.mkdir(exist_ok=False);results=[]
    for i,arm in enumerate('ABBAABBA'):
        out=work/f'{i}-{arm}';subprocess.run([sys.executable,'-IB',__file__,'cohort',base if arm=='A' else new,data,fixture,out,arm],check=True)
        row=json.loads((out/'result.json').read_text());results.append(row);print(arm,row['slowest'],row['cpu_sum'],flush=True)
    assert len({r['digest'] for r in results})==1
    (work/'results.json').write_text(json.dumps(results,indent=2)+'\n')
