"""Unit and replay verification tests for tests/sr-50/data-v2-escape-census/census.py."""
import bisect
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census as C  # noqa: E402


class TestEscapeCensus(unittest.TestCase):
    def test_weighted_interval_dp_edge_cases(self):
        # Hit ending right at span_len (hi), plus overlapping weaker/stronger alternatives.
        self.assertEqual(C.max_weighted_intervals(0, [(0, 0, 5)]), 0)
        self.assertEqual(C.max_weighted_intervals(10, [(2, 5, 2), (5, 10, 3)]), 5)
        self.assertEqual(C.max_weighted_intervals(10, [(0, 10, 4), (2, 5, 2), (5, 10, 3)]), 5)
        self.assertEqual(C.max_weighted_intervals(10, [(0, 10, 6), (2, 5, 2), (5, 10, 3)]), 6)
        # Early hit followed by trailing non-matching tail up to span_len.
        self.assertEqual(C.max_weighted_intervals(12, [(1, 4, 3)]), 3)

    def test_structural_partition_synthetic(self):
        # Synthetic turn bytes with 2 pretoken chunks: rb"abc(" (tokens rb"ab", rb"c(")
        # and rb'\"xy' (tokens rb'\"', rb"x", rb"y").
        parts = [rb"ab", rb"c(", rb'\"', rb"x", rb"y"]
        chunks = [rb"abc(", rb'\"xy']
        raw = b"".join(parts)
        te = C.ends(parts)
        pe = C.ends(chunks)
        ix = {b: i for i, b in enumerate(te)}
        trie = C.build_trie([
            rb"a",      # [0,1) strictly inside single token rb"ab" -> inside_single_token
            rb"bc",     # [1,3) inside chunk 0 across rb"ab"+rb"c(" unaligned -> inside_chunk_multi_token_unaligned
            rb'(\"' ,   # [3,6) crosses chunk boundary at 4 -> cross_chunk
            rb'\"xy',   # [4,8) aligned across 3 tokens (rb'\"', rb"x", rb"y") inside chunk 1 -> aligned (gain=2)
            rb"xy",     # [6,8) aligned across 2 tokens (rb"x", rb"y") inside chunk 1 -> aligned (gain=1)
        ])
        counts, _ = C.classify_span_hits(raw, 0, len(raw), te, pe, ix, trie)
        self.assertEqual(counts["hits"], 5)
        self.assertEqual(counts["inside_single_token"], 1)
        self.assertEqual(counts["inside_chunk_multi_token_unaligned"], 1)
        self.assertEqual(counts["cross_chunk"], 1)
        self.assertEqual(counts["inside_chunk_aligned"], 2)
        # Overlapping aligned intervals [4,7) weight 2 vs [5,7) weight 1 -> max is 2
        self.assertEqual(counts["direct_savings_oracle"], 2)
        self.assertEqual(counts["cross_chunk_nonoverlap"], 1)

    def test_last_byte_token_count_matches_tagger_rule(self):
        parts = [b"\n", b"<tool_call>", b'{"name":"bash","arguments":', b'{"cmd":', b' "ls"}', b"}", b"</tool_call>"]
        te = C.ends(parts)
        lens = np.array([len(p) for p in parts], dtype=np.int64)
        last_b = np.cumsum(lens) - 1
        raw = b"".join(parts)
        m = C.ARGS.search(raw)
        self.assertIsNotNone(m)
        lo, hi = m.span(1)
        expected = int(np.sum((last_b >= lo) & (last_b < hi)))
        got = bisect.bisect_right(te, hi) - bisect.bisect_right(te, lo)
        self.assertEqual(got, expected)

    def test_checked_json_matches_small_slice_invariants(self):
        tok_path = Path("/tmp/argweight50-scratch/tok.json")
        res = C.scan(tok_path, stop=64, step=8)
        hp = res["hit_partition"]
        self.assertEqual(res["sample"]["docs"], 8)
        self.assertEqual(
            hp["inside_single_token"]
            + hp["inside_chunk_multi_token_unaligned"]
            + hp["inside_chunk_aligned"]
            + hp["cross_chunk"],
            hp["hits"],
        )
        checked = json.loads((HERE / "checked.json").read_text())
        hp_full = checked["hit_partition"]
        self.assertEqual(
            hp_full["inside_single_token"]
            + hp_full["inside_chunk_multi_token_unaligned"]
            + hp_full["inside_chunk_aligned"]
            + hp_full["cross_chunk"],
            hp_full["hits"],
        )


if __name__ == "__main__":
    unittest.main()
