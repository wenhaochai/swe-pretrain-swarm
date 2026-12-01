"""Sequence equivalence and consumption order; run with python3 -IB."""
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'full-role-setup/recipe'))
from fit_chunks import iter_fit_chunks


def materialized(texts, specials, spans):
    chunks = []
    for s in texts:
        sc = s
        for st in specials:
            if st in sc:
                sc = sc.replace(st, '\n')
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in spans:
        chunks.append(span)
    return chunks


class FitChunksTest(unittest.TestCase):
    def test_split_after_replacing_by_character_not_byte(self):
        x = '🐍' * 4095
        self.assertEqual(list(iter_fit_chunks(['', x + '<tok>é', 'a'*4096], ['<tok>'], [])),
                         [x + '\n', 'é', 'a'*4096])

    def test_sequential_overlap_and_newline(self):
        # Removal of 'ab' both defeats the longer match and creates a later match.
        self.assertEqual(list(iter_fit_chunks(['abcXabc'], ['ab', 'abc', '\ncX'], [])), ['\n\nc'])
        self.assertEqual(list(iter_fit_chunks(['abcXabc'], ['abc', 'ab', '\ncX'], [])), ['\nX\n'])

    def test_raw_tail_is_not_split_or_cleaned_or_filtered(self):
        span = '<tool_call>' + 'x' * 8193 + '</tool_call>'
        spans = [span, '', span]
        self.assertEqual(list(iter_fit_chunks(['A', 'A'], ['<tool_call>'], spans)), ['A','A',*spans])
        self.assertEqual(list(iter_fit_chunks([], [], spans)), spans)

    def test_does_not_read_ahead_to_next_text_or_spans(self):
        events = []
        def source(tag, values):
            for value in values:
                events.append(tag)
                yield value
        stream = iter_fit_chunks(source('text', ['a'*4097,'b']), (), source('span', ['x']))
        self.assertEqual(events, [])
        self.assertEqual(next(stream), 'a'*4096)
        self.assertEqual(next(stream), 'a')
        self.assertEqual(events, ['text'])
        self.assertEqual(next(stream), 'b')
        self.assertEqual(events, ['text', 'text'])
        self.assertEqual(list(stream), ['x'])

    def test_ordered_oracle(self):
        rng = random.Random(104)
        for n in (0, 1, 4095, 4096, 4097, 8192, 8193):
            texts = [''.join(rng.choices('aé猫🦆\n', k=n)), '', 'aaa猫é']
            for specials in ([], ['é','é猫','\n猫'], ['aaa','aa','é'], ['']):
                spans = ['é猫','raw\n','raw\n']
                self.assertEqual(list(iter_fit_chunks(texts, specials, spans)),
                                 materialized(texts, specials, spans))


if __name__ == '__main__':
    unittest.main()
