"""Check exported configs, training signatures, frozen scores and panel identities."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ink12-narrow-residual-60m/checks'))
from verify_group96 import signature
from verify_group_panels import PANELS

mode = sys.argv[1]
out, native, prior = map(Path, sys.argv[2:])
arms = [out / 'drop', native, prior / 'drop']
assert len(set(arms)) == 3
if mode == 'fit':
    signatures = [signature(a, 3, 112) for a in arms]
    for s, p in zip(signatures, (.05, 0, 0)):
        assert s[0].pop('emb_drop') == p
    assert signatures[0] == signatures[1] == signatures[2]
    assert 'drop=(emb=0.0,head=0.05)' in (prior / 'drop.log').read_text()
    print('All three fit signatures matched except expected embedding dropout')
else:
    assert mode == 'panels'
    for name, (size, digest) in PANELS.items():
        new, old = [json.loads((d / (name + '.json')).read_text()) for d in (out, prior)]
        assert new['arms'] == list(map(str, arms)) and old['arms'] == new['arms'][1:]
        assert new['bpb'][1:] == old['bpb']
        for j in (new, old):
            assert (j['repos'], j['arg_bytes'], j['panel_sha256']) == (32, size, digest)
            if name == 'transfer':
                assert (j['skipped_repos'], j['skipped_panel_sha256']) == (32, PANELS['original'][1])
        print(name, 'both frozen BPBs reproduced')
