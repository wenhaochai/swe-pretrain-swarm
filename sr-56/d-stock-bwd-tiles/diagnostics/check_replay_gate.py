"""Validate the admission rule, not any GPU timing, on an actual Gloo replay JSON."""
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'job'))
from replay import summarize


def main(path):
    rows=json.loads(Path(path).read_text()); original=summarize(rows,1024)
    assert original['parity_ok'] and original['max_loss_gap']==original['max_train_arg_bpb_gap']==0
    for key in ('losses','train_arg_bpb'):
        data=deepcopy(rows)
        for i,offset in ((2,.004),(3,-.004)):
            if key=='losses': data[i][key][4]+=offset
            else: data[i][key]+=offset
        result=summarize(data,1024); gap=result['max_loss_gap' if key=='losses' else 'max_train_arg_bpb_gap']
        assert not result['parity_ok'] and abs(gap-.008)<1e-12
        print(key, 'reverse pair rejects',gap)
    for key in ('checkpoint','arg_bytes'):
        data=deepcopy(rows);data[3][key] = not data[3][key] if key=='checkpoint' else data[3][key]+1
        try: summarize(data,1024)
        except ValueError as e: assert 'unmatched' in str(e)
        else: raise AssertionError(key)
        print(key,'mismatch rejected')
    print('actual eight-rank Gloo parity preserved')


if __name__=='__main__': main(sys.argv[1])
