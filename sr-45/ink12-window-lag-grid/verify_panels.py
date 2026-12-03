import json
from pathlib import Path
import sys

out, win, lag = map(Path,sys.argv[1:])
for panel in ['original','transfer']:
    j,w,l = [json.loads((p/(panel+'.json')).read_text()) for p in (out,win,lag)]
    for k in ['panel_sha256','repos','arg_bytes'] + (['skipped_repos','skipped_panel_sha256'] if panel=='transfer' else []):
        assert j[k]==w[k]==l[k], k
    for i,ref,n in [(0,w,0),(2,w,1),(2,l,0),(3,l,1)]:
        assert (j['arms'][i],j['bpb'][i])==(ref['arms'][n],ref['bpb'][n]),panel
    a,b,c,d=j['bpb']; assert abs(j['wide_minus_short']['delta']-((d-c)-(b-a)))<1e-12
    print(panel,'three frozen arms and interaction verified')
