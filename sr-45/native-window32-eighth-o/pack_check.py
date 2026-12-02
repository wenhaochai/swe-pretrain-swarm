"""Pack only reviewed source files to a new archive. Verify contents without extraction."""
import hashlib,json,os,shutil,subprocess,sys,tarfile,tempfile
from pathlib import Path

names=sorted(('count_init.py','cuda_kernels.py','fast_prep.py','model.py','optim_zero1.py','ordered_mix.py','train.py'))
here=Path(__file__).resolve().parent;source=here/'recipe';out=Path(sys.argv[1]).resolve()
assert not out.exists() and not out.is_symlink()
digests={}
with tempfile.TemporaryDirectory() as td:
    clean=Path(td)/'src';clean.mkdir()
    for name in names:
        f=source/name;assert not f.is_symlink() and f.is_file();shutil.copyfile(f,clean/name);digests[name]=hashlib.sha256(f.read_bytes()).hexdigest()
    package=Path(td)/'candidate.tar.gz'
    subprocess.run([sys.executable,'-I','/task/helpers/pack.py',str(clean),str(package)],check=True)
    with tarfile.open(package,'r:gz') as tf:
        members=tf.getmembers();assert [m.name for m in members]==names and all(m.isfile() for m in members)
        for m in members:assert hashlib.sha256(tf.extractfile(m).read()).hexdigest()==digests[m.name],m.name
    assert package.stat().st_size < 64*1024**2
    with out.open('xb') as dst,package.open('rb') as src:shutil.copyfileobj(src,dst)
print(json.dumps(dict(bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),members=digests),indent=2))
