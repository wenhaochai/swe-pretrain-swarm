"""Independent local scorer check; not a replacement for the owner's preflight result."""
import json
import math
from pathlib import Path
import sys
import torch
sys.path.insert(0, '/task')
from nanotb import score

code, checkpoint, out = map(Path,sys.argv[1:]); out.mkdir(exist_ok=False)
args = ['{"path": "a.py"}', '{"path": "é.py", "line": 2}']
sessions = out/'probe.jsonl'; rows=[]
for i,a in enumerate(args):
    txt='<|start_header_id|>assistant<|end_header_id|>\n<tool_call>\n{"name": "inspect", "arguments": '+a+'}\n</tool_call><|eot_id|>'
    rows.append(dict(id=str(i),text=txt))
sessions.write_text(''.join(json.dumps(row)+'\n' for row in rows))
# Let the installed scorer control model-loading mode; exercise inference on logits separately below.
r=score.run(str(code),str(checkpoint),str(sessions),str(out/'score.json'),gpus=0,max_window=32768)
assert r['sessions']==2 and r['bytes_tool_args']==sum(len(a.encode()) for a in args) and math.isfinite(r['bpb_tool_args'])
assert all(r[k] for k in ('roundtrip_check','offsets_check','causal_check'))
m=score.load_model(str(code),str(checkpoint),'cpu').eval()
a,b=[torch.tensor([m.tokenize(row['text'])],dtype=torch.long) for row in rows]
with torch.inference_mode():
    orig=m.logits(a).float().clone(); m.logits(b); replay=m.logits(a).float().clone()
assert orig.isfinite().all() and torch.equal(orig,replay)
print('Installed scorer: roundtrip, offsets, causal, finite and exact inference replay passed;',r['bytes_tool_args'],'synthetic argument bytes.')
