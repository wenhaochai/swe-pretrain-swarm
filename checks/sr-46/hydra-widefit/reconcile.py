"""Compare complete replay to the interrupted attempt's already committed inputs and partial score files."""
from pathlib import Path
import hashlib, json, sys
D=Path(__file__).resolve().parent
assert sys.flags.isolated and not sys.flags.optimize
manifest=json.loads((D/'surviving_manifest.json').read_bytes()); assert len(manifest)==22
for name,digest in manifest.items():
    assert hashlib.sha256((D/name).read_bytes()).hexdigest()==digest,name
print('Exact SHA-256 replay of selection, exposure, all 8 saved ages, and 12 previously surviving whole-session repo score files.')
