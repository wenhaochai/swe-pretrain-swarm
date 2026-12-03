import json, sys
from pathlib import Path
rows=[]
for f in sys.argv[1:]:
    r=json.loads(Path(f).read_text()); a,b=[r['arms'][k] for k in ('select','squeeze')]
    for key in ('loss','live','pema','live_hash','pema_hash','head_hash','pema_head_hash'): assert a[key]==b[key],key
    assert len(a['loss'])==64 and r['initial_logit_max_abs_delta']==0 and len(set(r['batch_stream_sha256'].values()))==1
    rows.append(dict(seed=r['seed'],exact=True,single_query_calls=r['single_query_calls'],live=a['live']['bpb'],pema=a['pema']['bpb'],select_s=a['train_seconds'],squeeze_s=b['train_seconds']))
assert [x['seed'] for x in rows]==[707,808]
print(json.dumps(rows,indent=2))
