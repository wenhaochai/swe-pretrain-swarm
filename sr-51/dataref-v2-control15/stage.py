"""Capture installed v2 and verify a deterministic source-only 900s archive."""
import gzip, hashlib, io, json, tarfile
from pathlib import Path
root=Path(__file__).resolve().parent;src=Path('/opt/start/data_ref');dst=root/'recipe'
assert 'Data track reference v2' in (src/'DATA_TRACK.md').read_text() and json.loads((src/'budget.json').read_bytes())=={'test_time_adaptation':False}
names='cuda_kernels.py eval_utils.py extra_stream.py inkling_attn_fused.py inkling_attnres_v2.py inkling_ckpt.py inkling_sconv.py inkling_static_sconv.py lexical.py model.py optim_zero1.py source_bytes.py train.py'.split();assert sorted(p.name for p in src.glob('*.py'))==sorted(names) and not list(dst.iterdir())
files={n:(src/n).read_bytes() for n in names};files['budget.json']=b'{"seconds":900,"test_time_adaptation":false}\n';sha=lambda b:hashlib.sha256(b).hexdigest();buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w',format=tarfile.USTAR_FORMAT) as t:
    for n,b in sorted(files.items()):
        with (dst/n).open('xb') as f:f.write(b)
        m=tarfile.TarInfo(n);m.size=len(b);m.mode=0o644;t.addfile(m,io.BytesIO(b))
archive=root/'control15.tar.gz'
with archive.open('xb') as f:f.write(gzip.compress(buf.getvalue(),mtime=0))
with tarfile.open(archive,'r:gz') as t:
    assert t.getnames()==sorted(files)
    for m in t:
        assert m.isfile() and t.extractfile(m).read()==files[m.name]==(dst/m.name).read_bytes()
for n in names:assert files[n]==(src/n).read_bytes()
assert archive.stat().st_size<=64*1024**2
for n,obj in [('source-hashes.json',{k:sha(files[k]) for k in names}),('pack.json',dict(sha256=sha(archive.read_bytes()),bytes=archive.stat().st_size,members=len(files),reference='data_ref v2'))]:
    with (root/n).open('x') as f:json.dump(obj,f,sort_keys=True,indent=2);f.write('\n')
print((root/'pack.json').read_text())
