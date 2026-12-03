"""Repeat auxiliary coverage with nonoverlapping native session IDs and ranks 4..7."""
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('coverage',HERE.parent/'data-v2-mtp-coverage/run.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)

def main():
    n,e,groups,cap=p.panel(range(4,8),seed=4949,exclude_seed=4917);old=json.loads((p.HERE/'results.json').read_text());check=json.loads((HERE.parent/'data-v2-padding-metadata/results.json').read_text());geom=json.loads((HERE.parent/'data-v2-critical-area/results.json').read_text());assert n['rows']==geom['rows'][0]['bins'] and cap==old['cap']
    for g,ref in zip(groups,check['rows'],strict=True):assert (g['rank'],g['worker'],g['counts']['args'])==(ref['rank'],ref['worker'],ref['counts']['args'])
    def ratios(n,e):return {k:(e[k]/e['rows'])/(n[k]/n['rows']) for k in ('h2_eligible','h2_selected','h3_eligible','h3_selected')}
    fresh=ratios(n,e);previous=ratios(old['native'],old['extra']);print(json.dumps(dict(native=n,extra=e,groups=groups,cap=cap,extra_to_native_per_row=fresh,previous=previous,same_direction={k:(fresh[k]-1)*(previous[k]-1)>0 for k in fresh},scope='Two nonoverlapping uniform native TRAIN session samples; extra rank/worker prefixes from same source files, not repo-disjoint. Checks class counts during active auxiliary objective, not loss, primary CE, realized train mix or BPB.'),indent=2))

if __name__=='__main__':main()
