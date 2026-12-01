"""Synthetic CPU-only regression tests for edit_rules."""
import os
import tempfile
import unittest

import numpy as np

from edit_rules import RuleBook, RuleMiner


class RuleTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = os.path.join(d.name, 'rules.bin')
        self.c = np.arange(64)
        self.c[30:40] = 64
        self.c[40:45] = 65
        self.m = RuleMiner(self.c)

    def book(self):
        self.m.finish(self.path)
        return RuleBook(self.path, self.c)

    def test_independent_repos_only(self):
        for _ in range(50):
            self.m.add([1, 4, 2], [1, 5, 2], 'same')
        self.assertEqual(self.book().proposals([1, 4, 2]), [])
        self.m.add([1, 4, 2], [1, 5, 2], 'other')
        book = self.book()
        self.assertEqual([p[:3] for p in book.proposals([9, 1, 4, 2])], [(2, 3, (5,))])
        for negative in ([1, 6, 2], [9, 4, 2], [1, 4, 9]):
            self.assertFalse(book.proposals(negative))

    def test_rebinding_equality_class_and_boundaries(self):
        # Duplicate the earlier name, but only in this repeated-name context.
        # The copied name is beyond radius 1; the immediate left flank is 7.
        for r, name in enumerate((30, 31, 30, 31)):
            self.m.add([name, name, 7], [name, name, 7, name], r)
        book = self.book()
        self.assertEqual([p[:3] for p in book.proposals([35, 35, 7])], [(3, 3, (35,))])
        for negative in ([35, 36, 7], [41, 41, 7], [35, 35, 6], [35, 35, 7, 9]):
            self.assertFalse(book.proposals(negative))

    def test_deletion_and_start_insertion(self):
        for r in (1, 2):
            self.m.add([2, 3, 4], [2, 4], r)
            self.m.add([6], [5, 6], r)
        book = self.book()
        self.assertEqual(book.proposals([2, 3, 4])[0][:3], (1, 2, ()))
        self.assertEqual(book.proposals([6])[0][:3], (0, 0, (5,)))
        self.assertFalse(book.proposals([9, 6]))

    def test_limits_and_signature(self):
        for r in (1, 2):
            self.m.add([8]*9000, [], r)
            self.m.add([2]*500, [3]*500, r)
            self.m.add([4, 4, 4], [4, 5, 4], r)
        book = self.book()
        self.assertFalse(book.proposals([8]*9000))
        ops = book.proposals(np.full(8192, 4))
        self.assertEqual(len(ops), 1500)
        self.assertEqual(len(set(p[:3] for p in ops)), len(ops))
        with self.assertRaises(ValueError):
            RuleBook(self.path, np.arange(64))


if __name__ == '__main__':
    unittest.main()
