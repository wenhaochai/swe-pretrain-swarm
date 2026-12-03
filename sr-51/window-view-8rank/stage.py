"""Stage an explicitly enabled source-only recipe and audit every packed byte."""
import json,subprocess,sys,tarfile
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'window-view-integration'))
from build import build,files,parent,sha

def stage(out):
    assert sha(here.parent/'window-view-integration'/'build.py')=='dd83443cf03329424e5d9af9891337980b06e2a5e124f053aab75aacc8578e76';out.mkdir();src=out/'recipe';build(src)
    p=src/'train.py';assert sha(p)=='fbeed2c5f4c9cabc948c57335512ba9465505fcec9c0985e74b6a35fb8fafc0b';old='ap.add_argument("--two_window_args", type=int, choices=(0, 1), default=0)';new=old.replace('default=0','default=1');text=p.read_text();assert text.count(old)==1;p.write_text(text.replace(old,new));assert all(sha(src/n)==sha(parent/n) for n in files if n!='train.py');assert json.loads((src/'budget.json').read_bytes())=={'seconds':3600,'test_time_adaptation':False}
    archive=out/'window-view-60m.tar.gz';r=json.loads(subprocess.check_output([sys.executable,'-IB','/task/helpers/pack.py',str(src),str(archive)]));assert r['files']==len(files)==12 and r['bytes']==archive.stat().st_size<64*1024**2 and r['submission_sha256']==sha(archive)
    with tarfile.open(archive,'r:gz') as t:
        assert sorted(t.getnames())==sorted(files)
        for m in t.getmembers():assert m.isfile() and t.extractfile(m).read()==(src/m.name).read_bytes()
    manifest=dict(files={n:sha(src/n) for n in files},archive=sha(archive),bytes=r['bytes']);(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(r),flush=True)
if __name__=='__main__':stage(Path(sys.argv[1]).resolve())
