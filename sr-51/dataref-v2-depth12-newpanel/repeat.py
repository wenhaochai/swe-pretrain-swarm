"""Change only the depth12 screen's TRAIN panel, not its fit or scoring logic."""
import gzip,json,runpy,sys
from pathlib import Path
base=Path(__file__).resolve().parents[1];parent=base/'dataref-v2-window-depth12';sys.path.insert(0,str(parent));import depth as D
S=D.S;ref=Path('/tmp/sr51-dataref-newpanel-v1');assert S.sha(parent/'depth.py')=='5cb71cfd5e6c75af07dbfc8a6e7d936f202c8740f131ab79368fa66416885b0b'
def keys(data):
    with gzip.open(data/'train'/'sessions.jsonl.gz','rb') as f:return [json.loads(line)['repo_key'] for line in f]
if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve();D.V.verify();assert S.sha(ref/'panel.json')=='1b0d95c358deffa21785a9a2d6cea4fa065b6908e99f82f6f9f53516fdfe6619' and S.sha(ref/'provenance.json')=='299dde7cafe6ebfd4f745c0d4002ebec8e82b500111a852626e0c55d55da064f';panel=S.load(ref/'panel.json')
    if cmd=='prepare':
        out.mkdir();S.prepare(out/'parent-check');pr=S.load(ref/'provenance.json');assert all(S.sha(ref/'data'/'train'/n)==h for n,h in pr['files'].items());old=set(keys(S.data))|set(S.load(S.panel)['repo_keys']);fit=keys(ref/'data');held=panel['repo_keys'];assert len(set(fit))==len(fit)==96 and len(set(held))==len(panel['ids'])==48 and not set(fit)&set(held) and not old&(set(fit)|set(held));S.save(out/'panel.json',panel)
    elif cmd in ('work','report'):
        assert S.load(out/'panel.json')==panel;S.data=ref/'data';runpy.run_path(str(parent/'depth.py'),run_name='__main__')
    else:raise ValueError(cmd)
