"""Fit the patched single-query kernel with its actual saved state and VJP."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import mix_only_fit as m
from one_padded_kernel import _ar1_padded_fwd


if __name__=='__main__':
    kernel=_ar1_padded_fwd; treatment='single-query-padded-div'
    if '--ordered-dot' in sys.argv:
        from one_padded_vjp import OrderedDot
        kernel=OrderedDot(); treatment='single-query-ordered-dot'
    with patch.object(m.f.ar,'_ar1_fwd_kernel',kernel): row=m.measure('one-only')
    row['treatment']=treatment; print('[padded-fit] '+json.dumps(row),flush=True)
