"""Exercise handoff decisions without any sandbox RPC."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from after_control import DIGESTS, next_action
from check_hour_readout import row


class Decision(unittest.TestCase):
    def test_states(self):
        r = dict(ok=True,submission_sha256=DIGESTS['control'],dev_bpb_tool_args=.23)
        s = dict(kind='status',job=81,state='completed',returned=r)
        record = row('control',81)
        for change, records, expected in [({'state':'queued'}, [], 'wait'), ({'state':'running'}, [], 'wait'),
                ({'job':83},[record],'inspect'), ({},[], 'wait_index'), ({},[record,record],'inspect'),
                ({'returned':dict(r,ok=False)},[record],'inspect'), ({},[row('control',81,over_budget=True)],'inspect'),
                ({},[row('control',81,causal_check=False)],'inspect'), ({},[row('args8',81)],'inspect'),
                ({},[record],'launch'), ({'returned':dict(r,dev_bpb_tool_args=.1)},[row('control',81,dev_bpb_tool_args=.1)],'stop_target')]:
            with self.subTest(expected=expected): self.assertEqual(next_action(dict(s,**change),records,81),expected)


if __name__ == '__main__': unittest.main()
