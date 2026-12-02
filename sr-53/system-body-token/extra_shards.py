"""One independent gzip stream per task; compatible with _fused_worker_merge."""
import itertools
from pathlib import Path
from extra_pack import records,pack


def write_shard(task,ctok,tagger,hashes):
    wid,path,limit,dest=task
    meta=[]
    with (Path(dest)/f'tok_{wid}.u16').open('xb') as ft,(Path(dest)/f'cat_{wid}.u8').open('xb') as fc:
        for rec in itertools.islice(records(path),limit):
            ids,cats,(ph,sh)=pack(rec['text'],ctok,tagger,hashes)
            ft.write(memoryview(ids));fc.write(memoryview(cats))
            meta.append((len(ids),int(ph),int(sh),rec['id'],rec['repo_key']))
    return wid,meta
