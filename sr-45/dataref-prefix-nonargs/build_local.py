"""Build the local-only complementary prefix mask and paired panel scorer."""
from pathlib import Path
import subprocess
import sys

out, scorer = map(Path, sys.argv[1:]); parent = Path(__file__).resolve().parents[1] / 'dataref-prefix-15m'
subprocess.run([sys.executable, '-I', str(parent/'local_fit.py'), str(out)], check=True)
f = out/'partial/train.py'; text = f.read_text(); a = 'args_mask = (tags == 6) | (tags == 7)'
assert text.count(a) == 1
f.write_text(text.replace(a, 'args_mask = (tags != 6) & (tags != 7)'))
text = scorer.read_text(); a = 'effects=[]\n'; assert text.count(a) == 1
(out/'panel.py').write_text(text.replace(a, '''assert len(a.arms) == 4
native, args_only, nonargs, all_labels = bt.T
effects = [('nonargs_alone', nonargs-native), ('nonargs_with_args', all_labels-args_only),
           ('interaction', (all_labels-args_only)-(nonargs-native))]
'''))
