"""Never import code from the bundle. Exercise explicit and unknown call shapes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from check_calls import check


def test():
    lib='''def f(a, /, b=0, *, scale): pass
def g(a, *rest, **kw): pass
@opaque
def wrapped(a): pass
'''
    app='''import lib as L
from lib import f as inner
L.f(1, scale=2)
inner(1, scale=2)
L.f(1, sclae=2)
L.f(1,2,b=3,scale=2)
L.f(a=1,scale=2)
L.f(1)
L.g(1,2,surprise=3)
L.f(*args,scale=2)
L.f(1,**kwargs)
L.wrapped(1)
'''
    rows=check({'lib.py':lib,'app.py':app}); assert [r['status'] for r in rows]==['bound','bound','mismatch','mismatch','mismatch','mismatch','bound','unpacked','unpacked','not_plain_definition']
    assert 'sclae' in rows[2]['unexpected']
    shadowed=check({'lib.py':lib,'app.py':app+'\ndef other(L): return L.f()\n'});assert all(r['status']=='ambiguous' for r in shadowed if r['line']!=4)
    return len(rows)


if __name__=='__main__': print(test(),'explicit test sites; shadowing test passed')
