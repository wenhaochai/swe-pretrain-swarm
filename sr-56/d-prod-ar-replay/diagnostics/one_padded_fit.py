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
    with patch.object(m.f.ar,'_ar1_fwd_kernel',kernel):
        if '--query-tiles' in sys.argv:
            from one_query_actual import treatment as tile_treatment
            assert '--ordered-dot' in sys.argv and '--history-bwd' not in sys.argv
            treatment='single-query-row-first-tiles'
            partial=2 if '--partial' in sys.argv else 0
            if partial: treatment+='-factored-partial'
            with tile_treatment(True,partial): row=m.measure('one-only')
        elif '--history-bwd' in sys.argv:
            from one_history_kernel import _ar1_history_bwd
            assert '--ordered-dot' in sys.argv
            treatment='single-query-ordered-history-bwd'
            with patch.object(m.f.ar,'_ar1_bwd_kernel',_ar1_history_bwd): row=m.measure('one-only')
        else: row=m.measure('one-only')
    row['treatment']=treatment; print('[padded-fit] '+json.dumps(row),flush=True)
