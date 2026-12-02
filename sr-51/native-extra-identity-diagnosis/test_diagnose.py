"""Synthetic, in-memory only. No corpus, training, watcher or discovery imports."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnose as d
from identity import Audit, sha

OP, CL = d.TEMPLATES['issue_xml']
BODY = ' '.join(f'w{i}' for i in range(38))
SUFFIX = ('\nreference ' + OP + ' here') * 3


def row(prompt, **changes):
    return dict({'repo': 'o/r', 'id': 'sample/1', 'instance_id': 'item/1',
                 'resolved': 1, 'text': d.USER + prompt + d.END}, **changes)


def block(body):
    return '\n' + OP + '\n' + body + '\n' + CL + '\n'


class TestDiagnosis(unittest.TestCase):
    def test_shadow_is_deny_only_and_preserves_actual_keys(self):
        prompt = block(BODY) + SUFFIX
        held = row(prompt)
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            d.signature(held)
        keys = d.held_exclusion_keys(held)
        normal = d.signature(row(block(BODY)))
        self.assertEqual({k for k in keys if k[0] not in {'prompt', 'text'}},
                         {k for k in normal if k[0] not in {'prompt', 'text'}})
        self.assertIn(('text', sha(held['text'].encode())), keys)
        self.assertIn(('prompt', sha(d.words(prompt).encode())), keys)
        self.assertEqual(sum(k == 'span32' for k, _ in keys), 7)
        self.assertEqual(sum(k == 'issue' for k, _ in keys), 1)

    def test_frozen_admission_does_not_gain_any_path(self):
        audit = Audit(dict(eval_ids=list(range(48)), repo_keys=[f'r{i}' for i in range(48)], legacy_ids=[]))
        bad = row(block(BODY) + SUFFIX)
        audit.deny = set()
        self.assertIsNone(audit.accepts(bad))
        audit.deny = d.held_exclusion_keys(bad)
        op, cl = d.TEMPLATES['issue']
        def donor(s):
            return row(op + ' ' + s + ' ' + cl, repo='other', id='new', instance_id='other')
        self.assertIsNone(audit.accepts(bad))
        self.assertIsNone(audit.accepts(donor(BODY.upper())))
        self.assertIsNone(audit.accepts(donor('prefix ' + ' '.join(BODY.split()[2:34]))))
        self.assertIsNotNone(audit.accepts(donor('unrelated synthetic body')))

    def test_fail_closed(self):
        good = block(BODY) + SUFFIX
        cases = [block('!!!') + SUFFIX, OP + BODY + CL + SUFFIX,
                 block(BODY) + SUFFIX + CL, block(BODY) + block(BODY) + SUFFIX,
                 block(BODY) + SUFFIX.replace('reference ', ''), block(BODY) + SUFFIX[:-5],
                 block(BODY + OP) + SUFFIX, good + d.TEMPLATES['pr_xml'][1],
                 good + d.TEMPLATES['issue'][0], good + d.USER,
                 block(BODY), good.replace(CL, ''), good + OP]
        for prompt in cases:
            with self.subTest(case=cases.index(prompt)), self.assertRaises(ValueError):
                d.held_exclusion_keys(row(prompt))
        for changes in [{'id': ''}, {'split': 'dev'}, {'repo_key': 'conflict'},
                        {'task_id': []}, {'text': d.USER + good}]:
            with self.assertRaises(ValueError):
                d.held_exclusion_keys(row(good, **changes))

    def test_ignore_later_turns(self):
        r = row(block(BODY) + SUFFIX)
        later = dict(r, text=r['text'] + d.USER + block('another issue') + d.END)
        keys = d.held_exclusion_keys(r)
        self.assertEqual({k for k in keys if k[0] != 'text'},
                         {k for k in d.held_exclusion_keys(later) if k[0] != 'text'})


if __name__ == '__main__':
    unittest.main()
