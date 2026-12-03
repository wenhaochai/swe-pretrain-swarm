import json
from pathlib import Path
import sys
import torch

out, control = map(Path, sys.argv[1:3])

def state(path):
    return torch.load(path / 'model.pt', map_location='cpu', weights_only=True)

raw, old, plain, norm = map(state, (out/'raw', control, out/'plain', out/'norm'))
assert raw.keys() == old.keys() == plain.keys() == norm.keys()
assert all(torch.equal(raw[k], old[k]) for k in raw), 'Raw trajectory did not reproduce'
assert any(not torch.equal(raw[k], plain[k]) for k in raw)
assert any(not torch.equal(plain[k], norm[k]) for k in raw)
for k in raw:
    if raw[k].ndim == 2 and k != 'embed.weight' and plain[k].norm() > 1e-12 and raw[k].norm() > 0:
        torch.testing.assert_close(norm[k].norm(), raw[k].norm())
    else:
        assert torch.equal(plain[k], norm[k]), k
swa = json.loads((out/'selected/config.json').read_text())['train_summary']['swa']
assert 2 <= swa['n_snaps'] <= 9 and swa['winner'] == 'raw_final', swa
print(f"Matched {len(raw)} raw tensors; {swa['n_snaps']} averaged states including final")
if len(sys.argv) == 4:
    for panel in ['original', 'transfer']:
        j, ref = [json.loads((d/(panel+'.json')).read_text()) for d in [out, Path(sys.argv[3])]]
        for key in ['repos','arg_bytes','panel_sha256'] + (['skipped_panel_sha256','skipped_repos'] if panel=='transfer' else []):
            assert j[key] == ref[key], key
        assert j['bpb'][0] == ref['bpb'][ref['arms'].index(str(control))], panel
        print(panel, 'matched panel and frozen native BPB')
