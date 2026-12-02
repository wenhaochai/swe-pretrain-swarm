import copy
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from validate import scorecard


def main(path):
    x=json.loads(Path(path).read_bytes()); sha='2eeb48ea6fe4f748d5b7274fe0b6882a911a5387d2b5022821bf5ddc70b5e27b'
    assert scorecard(x,1,sha)['dev_bpb_tool_args']==0.15151558867869966
    for path,v in [('state','running'),('job',0),('returned.submission_sha256','0'*64),('returned.seeds.0.stateless_check',None),('returned.seeds.0.offsets_check',False),('returned.seeds.0.dev_access',['bad']),('returned.seeds.0.test_time_adaptation',True),('returned.seeds.0.exit_code',False),('returned.score_seconds',float('nan')),('returned.dev_bpb_tool_args',.099),('returned.reached',True),('returned.over_budget',True)]:
        bad=copy.deepcopy(x); parent=bad; *keys,last=path.split('.')
        for k in keys: parent=parent[k]
        if v is None: del parent[last]
        else: parent[last]=v
        try: scorecard(bad,1,sha)
        except (ValueError,KeyError): continue
        raise AssertionError(path)
    print('job 1 reproduced; 12 corrupted or incomplete receipts rejected')


if __name__=='__main__': main(sys.argv[1])
