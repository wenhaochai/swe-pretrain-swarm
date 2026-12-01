from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import audit, METRICS


def row(i):
    return dict(n=i, source=dict(run='r',job=i,digest=str(i)), files_sha256={'train.py':'a'*64},
                numbers=dict(ok=True,roundtrip_check=True,offsets_check=True,causal_check=True,
                             stateless_check=True,mode='speedrun',**dict.fromkeys(METRICS,1.0)))


class AuditTest(unittest.TestCase):
    def test_distinct_run_job_not_collector_ids(self):
        a,b=row(1),row(2); mirror=deepcopy(a); mirror['n']=3
        out=audit([a,mirror,b]); self.assertEqual(out['extra_same_job_rows'],1)
        self.assertEqual(out['repeated_groups'][0]['ids'],[1,2])

    def test_conflict_excluded(self):
        a,b=row(1),row(1); b['numbers']['total_seconds']=4.
        out=audit([a,b,row(2)]); self.assertEqual((out['eligible'],out['conflicting_jobs']),(1,1))
        self.assertFalse(out['repeated_groups'])

    def test_missing_guard_is_not_current_regime(self):
        a,b=row(1),row(2); del a['numbers']['stateless_check']
        self.assertFalse(audit([a,b])['repeated_groups'])
        del a['numbers']['offsets_check']; self.assertEqual(audit([a,b])['eligible'],1)

    def test_file_and_budget_changes_split_group(self):
        a,b,c=row(1),row(2),row(3); b['files_sha256']['budget.json']='b'*64
        c['numbers']['budget_seconds']=9000
        self.assertFalse(audit([a,b,c])['repeated_groups'])


if __name__=='__main__': unittest.main()
