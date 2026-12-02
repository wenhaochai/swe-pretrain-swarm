"""Test official-result handling with invented job IDs and synthetic metrics."""
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hour_readout import DIGESTS, compare


def row(arm, job, **nums):
    n = dict(mode='speedrun', budget_declared=True, budget_seconds=3600, steps=7, ok=True,
             test_time_adaptation=False, killed=False, over_budget=False, train_wall_seconds=3000,
             score_seconds=100, total_seconds=3100, dev_bpb_tool_args=.23, roundtrip_check=True,
             offsets_check=True, stateless_check=True, causal_check=True)
    return dict(kind='auto_train', agent='sr-51', id='fake', source=dict(grant='train', job=job,
                digest='sha256:'+DIGESTS[arm]), numbers=dict(n, **nums))


class Hour(unittest.TestCase):
    def test_pair(self):
        rows = [row('control', 81), row('args8', 94, dev_bpb_tool_args=.22)]
        self.assertAlmostEqual(compare(rows, 81, 94)['args8_minus_control_bpb'], -.01)
        with self.assertRaises(ValueError): compare(rows, 81, 81)

    def test_identity(self):
        r = row('control', 81)
        for rows, job, state in [([r], None, 'no_job_provided'), ([r], 94, 'pending_index'),
                ([dict(r, agent='sr-46')], 81, 'pending_index'), ([r,r], 81, 'ambiguous'),
                ([row('args8', 81)], 81, 'identity_mismatch')]:
            out = compare(rows, job)
            self.assertEqual(out['control']['state'], state); self.assertNotIn('args8_minus_control_bpb', out)

    def test_gate(self):
        for nums, state in [({'killed':True}, 'invalid'), ({'stateless_check':None}, 'invalid'),
                ({'test_time_adaptation':True}, 'invalid'), ({'steps':True}, 'invalid'),
                ({'dev_bpb_tool_args':float('nan')}, 'invalid'), ({'total_seconds':3000}, 'invalid'),
                ({'budget_declared':False}, 'invalid'), ({'over_budget':True}, 'over_budget'),
                ({'total_seconds':3600.1,'score_seconds':600.1}, 'over_budget')]:
            with self.subTest(nums=nums):
                out = compare([row('control', 81, **nums), row('args8', 94)], 81, 94)
                self.assertEqual(out['control']['state'], state); self.assertNotIn('args8_minus_control_bpb', out)
                json.dumps(out, allow_nan=False)


if __name__ == '__main__': unittest.main()
