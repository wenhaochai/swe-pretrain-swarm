"""Deterministic source-only position-scan archive. Verify without extracting or importing."""
import gzip
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tarfile

HERE=Path(__file__).resolve().parent
BASE='e0dcf480:sr-54/static-scan-replay/recipe'
CONTROL='b16c18d1:sr-53/macro-static-trunk/recipe'
NAMES=('cuda_kernels.py','model.py','optim_zero1.py','train.py','triton_kernels.py','trunk_eval.py')


def sources():
    def git(*args): return subprocess.check_output(['git','-C',str(HERE),*args])
    assert tuple(git('ls-tree','--full-tree','--name-only',BASE).decode().splitlines())==NAMES
    import ast
    source={name:git('show',BASE+'/'+name) for name in NAMES}
    control={name:git('show',CONTROL+'/'+name) for name in NAMES}
    assert [n for n in NAMES if source[n]!=control[n]]==['model.py']
    def outside(blob):
        lines=blob.splitlines(keepends=True)
        fn,=[n for n in ast.parse(blob).body if getattr(n,'name','')=='doc_boundaries_and_pos_np']
        return lines[:fn.lineno-1]+lines[fn.end_lineno:]
    assert outside(source['model.py'])==outside(control['model.py'])
    return source


def check(path,source):
    assert path.stat().st_size<=64*1024**2
    with tarfile.open(path,'r:gz') as t:
        members=t.getmembers(); assert [m.name for m in members]==list(source)
        for m in members:
            assert m.isreg() and m.size==len(source[m.name]) and t.extractfile(m).read()==source[m.name]
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(mode,path):
    source=sources()
    if mode=='build':
        with path.open('xb') as f, gzip.GzipFile(fileobj=f,filename='',mode='wb',mtime=0) as g, tarfile.open(fileobj=g,mode='w|',format=tarfile.USTAR_FORMAT) as t:
            for name,data in source.items():
                m=tarfile.TarInfo(name); m.size=len(data); t.addfile(m,io.BytesIO(data))
    elif mode!='check': raise ValueError(mode)
    print(check(path,source),path.stat().st_size)


if __name__=='__main__': main(sys.argv[1],Path(sys.argv[2]))
