"""Run the frozen sparse estimator on new ranks, excluding both original repo sets and text hashes."""
import gc, hashlib, json, sys, tempfile
from pathlib import Path

base = Path(__file__).resolve().parent.parent / 'data-v2-crop-held-bigram'
src = (base/'held.py').read_bytes()
ref = (base/'checked.json').read_bytes()
assert hashlib.sha256(src).hexdigest() == 'eb9b4e2897c83264d71ec2ccd7f9468cb95b3c774252d650865526a52f08b891'
assert hashlib.sha256(ref).hexdigest() == '0262324aef9440b9bd591f79ba4cd219e7681c5ce09ed3338eb6f41afb8c9288'
dest = Path(sys.argv[3]); assert not dest.exists()
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/'original.json'; sys.argv[3] = str(path)
    ctx = {}; exec(compile(src,'held.py','exec'),ctx)
    assert json.loads(path.read_text()) == json.loads(ref)
    banned = ctx['tr_repos'] | ctx['he_repos']; hashes = ctx['unique'].copy(); del ctx; gc.collect()
    s = src.decode(); hook = '                if h in unique:'
    assert s.count(hook)==1 and s.count('for rank in (0,7):')==1
    s = s.replace('for rank in (0,7):','for rank in (1,6):').replace(hook,"                if repo in banned:stats['old_repo']+=1;continue\n                if h in hashes:stats['old_text']+=1;continue\n"+hook)
    path = Path(tmp)/'new.json'; sys.argv[3] = str(path); ctx = dict(banned=banned,hashes=hashes)
    exec(compile(s,'held-repeat.py','exec'),ctx)
    assert not (ctx['tr_repos']|ctx['he_repos']) & banned and not ctx['unique'] & hashes
    result = json.loads(path.read_text()); result.update(original_reproduced=True, original_fit_eval_repos_excluded=len(banned), original_text_hashes_excluded=len(hashes))
with dest.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
print(json.dumps(result))
