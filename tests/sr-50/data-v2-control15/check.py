"""Run offline with python -I check.py <submission dir>; write checked JSON to stdout."""
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from unittest.mock import patch


def sha(b):
    return hashlib.sha256(b).hexdigest()


def probe(src):
    sys.path.insert(0, str(src))
    import torch
    import train
    import inkling_attn_fused as att
    for p in sorted(src.glob('*.py')):
        compile(p.read_bytes(), p.name, 'exec')
        assert Path(importlib.import_module(p.stem).__file__).resolve() == p
    sys.argv = ['train.py', '--data', '/unused', '--out', '/unused']
    args = vars(train.parse())
    assert (args['layers'], args['hidden'], args['mlp_dim'], args['heads'], args['kv_heads'], args['loop_passes'], args['full_attn_every'], args['full_attn_offset'], args['target_vocab']) == (12,1024,3072,16,4,1,6,3,32768)
    assert att.InklingAttnFused.SPLIT_FAR and att.InklingAttnFused.BIAS_MODE == 'hyb'
    with patch.dict(os.environ, NANOTB_MODE='speedrun', NANOTB_TRAIN_SECONDS='900'):
        assert train.clock.budget_seconds() == 900
    with torch.inference_mode():
        a, b = torch.zeros(1), torch.zeros(1)
        try:
            _ = a._version
        except RuntimeError as exc:
            assert 'version counter' in str(exc)
        else:
            raise AssertionError('expected versionless tensor')
        att._ensure_bounds_owner(a, b)
        assert att._BOUNDS_OWNER[2:] == (-2,-2)
        att._BOUNDS_CACHE['probe'] = True
        att._ensure_bounds_owner(a, b)
        assert att._BOUNDS_CACHE['probe']
        att._ensure_bounds_owner(a.clone(), b)
        assert not att._BOUNDS_CACHE
    a, b = torch.zeros(1), torch.zeros(1)
    att._ensure_bounds_owner(a,b)
    att._BOUNDS_CACHE['probe'] = True
    a.add_(1)
    att._ensure_bounds_owner(a,b)
    assert not att._BOUNDS_CACHE and att._BOUNDS_OWNER[2:] == (a._version,b._version)
    with patch.object(att, '_attn_fwd', return_value=('direct',)) as direct, patch.object(att.InklingAttnFused, 'apply', return_value='autograd') as apply:
        for ctx in (torch.no_grad(), torch.inference_mode()):
            with ctx:
                assert att.inkling_attn_fused(*([None]*11)) == 'direct'
        with torch.enable_grad():
            assert att.inkling_attn_fused(*([None]*11)) == 'autograd'
        assert direct.call_count == 2 and apply.call_count == 1
    return args


def check(src):
    owner = Path('/opt/start/data_ref')
    names = sorted(['budget.json', *(p.name for p in owner.glob('*.py'))]); arc = src/'submission.tar.gz'
    assert len(names) == 14
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(arc) as tf:
        assert tf.getnames() == names
        members = {}
        for m in tf:
            assert m.isfile() and (m.uid,m.gid,m.mtime,m.mode) == (0,0,0,0o644)
            x = tf.extractfile(m).read(); y = (owner/m.name).read_bytes(); assert x == (src/m.name).read_bytes()
            if m.name == 'train.py':
                old = b'"--target_train_wall", type=float, default=3490.0'; assert y.count(old) == 1 and x == y.replace(old,old.replace(b'3490',b'835'))
            elif m.name == 'budget.json':
                assert json.loads(y) == {'test_time_adaptation':False} and json.loads(x) == {**json.loads(y),'seconds':900}
            else:
                assert x == y
            members[m.name] = {'owner_sha256':sha(y),'archive_sha256':sha(x),'archive_bytes':len(x)}
            (Path(tmp)/m.name).write_bytes(x)
        rebuilt = subprocess.check_output(['tar','--format=ustar','--owner=0','--group=0','--numeric-owner','--mtime=@0','--mode=0644','-C',tmp,'-cf','-',*names]); assert subprocess.check_output(['gzip','-n','-9'],input=rebuilt) == arc.read_bytes()
        args = [json.loads(subprocess.check_output([sys.executable,'-I','-B',__file__,'probe',str(p)])) for p in (owner,Path(tmp))]
    diff = {k:[v,args[1][k]] for k,v in args[0].items() if v != args[1][k]}; assert args[0].keys()==args[1].keys() and diff == {'target_train_wall':[3490.,835.]}
    assert args[1]['post_reserve_s']==28
    return dict(archive_sha256=sha(arc.read_bytes()),archive_bytes=arc.stat().st_size,members=members,owner_dir=str(owner),guidance_sha256={str(p):sha(p.read_bytes()) for p in [owner/'README.md',owner/'DATA_TRACK.md',Path('/task_live/README.md'),Path('/task_live/ANNOUNCEMENTS.md'),Path('/task/nanotb/clock.py')]},deterministic_rebuild='byte-identical',setting_count=len(args[0]),setting_diff=diff,parsed_archive_settings=args[1],checks='All 13 modules compile and import from the intended source in isolated owner and extracted-archive processes. Model config and hyb/split-far assertions pass.',inference_fix='inkling_attn_fused.py:221-233, 496-502, 528-533: CPU versionless tensor identity reuse and replacement pass, regular in-place mutation invalidates cache; patched dispatch proves inference_mode/no_grad bypass Apply and grad-enabled selects it. No GPU kernel or model evaluation run.')

if __name__ == '__main__':
    print(json.dumps(probe(Path(sys.argv[2]).resolve()) if sys.argv[1]=='probe' else check(Path(sys.argv[1]).resolve()),indent=2))
