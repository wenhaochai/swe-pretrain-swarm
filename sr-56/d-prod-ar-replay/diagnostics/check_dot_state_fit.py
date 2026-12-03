"""Verify state-fit coverage, without requiring treatments to agree with stock."""
import json
import math
from pathlib import Path
import sys


def check(path,late=False):
    rows=Path(path).read_text().splitlines()
    final,=[json.loads(s.removeprefix('[state-fit] ')) for s in rows if s.startswith('[state-fit] ')]
    arms=[json.loads(s.removeprefix('[state-arm] ')) for s in rows if s.startswith('[state-arm] ')]
    assert arms==final['arms'] and [a['pick'] for a in arms]==(['gather','gather-late'] if late else ['mask','gather'])
    if late:
        anchor=json.loads(Path(__file__).with_name('one_dot_state_fit_results.json').read_text())
        assert final['stock']==anchor['stock'] and arms[0]==anchor['arms'][1]
        for a,b in zip(arms[0]['states'],arms[1]['states'],strict=True):
            assert all(a[k]==b[k] for k in ('kind','step','named','present','elements','missing'))
    stock=final['stock']; assert stock['treatment']=='stock' and not stock['mix_calls']
    assert stock['fit_nll']==[5.979236602783203,6.156036853790283,5.784152030944824]
    assert stock['held_train_bpb']==[8.572270057718585,8.115463982189018,8.301598313380318,7.807208650548643]
    events=[('params',0),*((k,i) for i in (1,2,3) for k in ('grads','params'))]
    for a in arms:
        f=a['fit']; assert f['probe_arg_bytes']==stock['probe_arg_bytes']==225
        assert f['treatment']=='one-only' and f['mix_calls']=={'one':99,'stock-three':9}
        assert len(f['fit_nll'])==3 and len(f['held_train_bpb'])==4 and all(map(math.isfinite,f['fit_nll']+f['held_train_bpb']))
        states=a['states']; assert [(s['kind'],s['step']) for s in states]==events
        for s in states:
            assert 0<s['present']<=s['named']==states[0]['named'] and not s['missing']
            if s['kind']=='params': assert s['present']==s['named'] and s['elements']==states[0]['elements']
            assert 0<=s['changed']<=s['elements'] and 0<=len(s['unequal'])<=s['bitwise_unequal_tensors']<=s['present']
            assert math.isfinite(s['max_abs']) and s['max_abs']>=0 and (s['changed']==0)==(s['max_abs']==0)==(not s['unequal'])
        assert states[0]['bitwise_unequal_tensors']==0
    return final


if __name__=='__main__':
    assert sys.argv[2:] in ([],['--late-query'])
    print(json.dumps(check(sys.argv[1],late=bool(sys.argv[2:])),indent=1))
