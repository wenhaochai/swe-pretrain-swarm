"""Read one run's raw stdout; report scheduled-slot timings, not separate BPBs."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling-ce-pilot'))
from read_timing_tail import readout


def summarize(lines,control=False):
    labels={'four':'reference','eight':'indexed'};adapted=[]
    for line in lines:
        try:r=json.loads(line)
        except ValueError:continue
        if not isinstance(r,dict) or not {'arm','dkv_warps'}.intersection(r):continue
        if not {'arm','dkv_warps','step','step_s','loss'}<=r.keys():raise ValueError('incomplete dKV step record')
        arm=r['arm'];warp=r['dkv_warps']
        if arm not in labels or type(warp)!=int or warp!=(4 if control or arm=='four' else 8):raise ValueError('unexpected warp routing')
        adapted.append(json.dumps(dict(r,arm=labels[arm])))
    x=readout(adapted);reverse={v:k for k,v in labels.items()}
    def slots(d):return {reverse[k]:v for k,v in d.items()}
    return dict(mode='all-four-control' if control else 'mixed',complete_cycle_starts=x['complete_cycle_starts'],visible_steps=x['visible_steps'],excluded_steps=x['excluded_steps'],slot_seconds=[slots(d) for d in x['cycle_seconds']],slot_steps_per_elapsed_second=slots(x['elapsed_steps_per_second']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stdout',type=Path);p.add_argument('--control',action='store_true');a=p.parse_args()
    with a.stdout.open() as f:print(json.dumps(summarize(f,a.control)))
