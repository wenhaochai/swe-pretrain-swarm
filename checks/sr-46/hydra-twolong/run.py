"""Count older-witness recoveries at constant 20% total conflict copy mass."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
PRIOR = Path('/workspace/hydra-conflictlong46')

def witnesses(row, eos):
    """Use suffix end indices, storing indices rather than successor tokens."""
    row = list(map(int, row)); ends = {}; start = 0
    for i, token in enumerate(row):
        if token == eos:
            ends.clear(); start = i+1
            yield -1, -1, 0
            continue
        for k in (2, 4, 8):
            if i-start >= k:
                key = tuple(row[i-k:i]); last = ends.get(key, (-1,-1))[0]
                ends[key] = (i-1,last)
        for k in (8, 4, 2):
            if i-start+1 >= k and (pair := ends.get(tuple(row[i-k+1:i+1]))) is not None:
                last, older = pair
                assert start <= last < i and older < last
                yield row[last+1], row[older+1] if older >= 0 else -1, k
                break
        else:
            yield -1, -1, 0


def main():
    assert sys.flags.isolated and not sys.flags.optimize
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(PRIOR/'run.py') == 'f4b10e00fd8674ebb086b2d502f56631300cd031483b28f6545ec9f26a6f8964'
    assert sha(PRIOR/'results.json') == 'c9ee1fa8a320375967611af3e87ad2dfd8509bfcd0afbde465a5d895de0e85e8'
    env = {'__file__': __file__}; exec((PRIOR/'run.py').read_text().split('\nout=[]\n')[0], env)
    docs, tok, score, plan, eos = [env[k] for k in ('docs','tok','score','bpb','eos')]
    ref = json.loads((PRIOR/'results.json').read_bytes()); records = []
    for (text,a,c,g,ab), prior in zip(docs, ref['docs'], strict=True):
        ids = np.asarray(tok.encode(text)); assert tok.decode(ids.tolist()) == text
        off = env['decode'](env['types'].SimpleNamespace(detokenize=tok.decode), ids.tolist(), text)
        assert off is not None
        arg = np.logical_and.reduce([score.model_output_mask(text,off,s) for s in (a,c,g)])
        touched = np.zeros(len(ids),bool); windows = plan.plan(len(ids),32768,None,ids[0]); cells = {b:np.zeros(3,int) for b in ('arg','other')}
        for lo,hi,st,prepend in windows:
            assert not prepend; st = max(st,lo+1); row = ids[lo:hi-1]; cut = st-lo-1
            newest, older, order = np.asarray(list(witnesses(row,eos))).T
            last, k, group = np.asarray(list(env['ref']['choices'](row,eos))).T
            conflict = (older >= 0) & (newest != older)
            assert np.array_equal(newest,last) and np.array_equal(k,order) and np.array_equal(conflict,group==3)
            assert not touched[st:hi].any(); touched[st:hi] = True
            target = ids[st:hi]; newest = newest[cut:]; older = older[cut:]
            for b, subset in [('arg',arg[st:hi]),('other',~arg[st:hi] & (target!=eos))]:
                sel = subset & conflict[cut:]; cells[b] += [(sel & (target==newest)).sum(), (sel & (target==older)).sum(), (sel & (target!=newest) & (target!=older)).sum()]
        assert touched[1:].all() and not touched[0] and ab == prior['bytes'] and len(windows) == prior['windows']
        for b, counts in cells.items():
            assert [counts.sum(),counts[0]] == prior[b][3]
        records.append(dict(arg_bytes=ab,other_targets=sum(n for n,h in prior['other']),windows=len(windows),**{b:c.tolist() for b,c in cells.items()}))
    (ROOT/'counts.json').write_text(json.dumps(dict(source_sha=sha(Path(__file__)),docs=records),indent=2)+'\n')
    print('24 full sessions complete')

if __name__ == '__main__': main()
