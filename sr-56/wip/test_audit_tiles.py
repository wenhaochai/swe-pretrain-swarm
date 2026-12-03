"""Synthetic controls only. Run with python3 -IB test_audit_tiles.py."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_tiles import audit

op='[tiles-op] output_abs=0.0 state_grad_abs=0.0 query_grad_relL2=1e-7'
admits=['[tiles-admit] ckpt=0 split=1 tiles=16 peak_alloc_gib=64.000 oom=0 fatal=0']+[
    f'[tiles-admit] ckpt=1 split=1 tiles={t} peak_alloc_gib=58.000 oom=0 fatal=0' for t in (16,4)]
rows=[dict(tiles=t,checkpoint=True,arg_bytes=20,peak_gib=63.,ms=[1300.]*3+[ms]*8,losses=[4.]*11,train_arg_bpb=5.) for t,ms in zip((16,4,4,16),(100.,80.,90.,110.))]
def text(prefix,rs): return '\n'.join([*prefix,*('[stock_bwd] '+json.dumps(r) for r in rs)])
def rejects(log):
    try: audit(log)
    except ValueError: return
    raise AssertionError('invalid evidence accepted')
prefix=[*admits,op]; log=text(prefix,rows); ok=audit(log)
assert ok['positive_comparison_in_returned_log'] and ok['median_ms']==[100,80,90,110] and ok['admitted_policy']==(1,1)
for pre in (admits,[op], [admits[0],admits[-1],op], [*admits,op.replace('1e-7','nan')]):
    assert not audit(text(pre,rows))['positive_comparison_in_returned_log']
assert not audit(text(prefix,[*rows[:3],dict(rows[3],ms=[85.]*11)]))['positive_comparison_in_returned_log']
assert not audit(text(prefix,[rows[0],dict(rows[1],losses=[4.004]*11),dict(rows[2],losses=[3.996]*11),rows[3]]))['positive_comparison_in_returned_log']
rejects(text(prefix,rows[:-1])); rejects(text(prefix,[*rows[:3],dict(rows[3],ms=[float('nan')]*11)]))
summary=dict(order=[16,4,4,16],steady_ms=ok['median_ms'],ratios_by_order=ok['stock_over_short'],max_loss_gap=0.,max_train_arg_bpb_gap=0.,parity_ok=True,peak_gib=[63.]*4)
assert audit(log+'\n[replay_summary] '+json.dumps(summary))==ok
rejects(log+'\n[replay_summary] '+json.dumps(dict(summary,ratios_by_order=[1.5,1.5])))
print('PASS fallback, warmups, missing gates, NaN, reverse timing, opposite loss drift, truncated rows, summary cross-check')
