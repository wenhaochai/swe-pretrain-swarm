"""Build the instrumented parent trainer, then broaden eligibility only in the existing slice."""
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1]); parent = Path(__file__).resolve().parents[1] / 'dataref-prefix-15m'
subprocess.run([sys.executable, '-I', str(parent / 'local_fit.py'), str(root)], check=True)
source = root / 'partial/train.py'
old = '''                args_mask = (tags == 6) | (tags == 7)
                elig_tgt[region] = args_mask
                np.copyto(cats[region], tags, where=args_mask)'''
new = '''                elig_tgt[region] = True
                cats[region] = tags'''
text = source.read_text(); assert text.count(old) == 1
source.write_text(text.replace(old, new))
