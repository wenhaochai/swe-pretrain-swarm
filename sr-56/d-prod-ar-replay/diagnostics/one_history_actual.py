"""Use the ordered forward with the actual experimental backward and unchanged query reduction."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_padded_vjp import ar,torch,patch,probe
from one_history_kernel import _ar1_history_bwd


if __name__=='__main__':
    torch.set_num_threads(1)
    with patch.object(ar,'_ar1_bwd_kernel',_ar1_history_bwd):
        for row in json.loads(Path(__file__).with_name('one_ordered_dot_results.json').read_text())['cases']:
            probe(row['depth'],[row['scale']],ordered=True)
