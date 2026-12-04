"""Unit and contract tests for sr-50/data-v2-quote-slash."""
import gzip
import hashlib
import itertools
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Regex, pre_tokenizers

HERE = Path(__file__).resolve().parents[3] / "sr-50" / "data-v2-quote-slash"
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/task")
import probe as P  # noqa: E402
from nanotb import appl  # noqa: E402


class _DetokAdapter:
    def __init__(self, tok):
        self.detokenize = tok.decode


class TestQuoteSlash(unittest.TestCase):
    def test_repo_split_is_strictly_disjoint(self):
        fit_repos, eval_repos = set(), set()
        with gzip.open("/data/train/sessions.jsonl.gz", "rb") as f:
            for line in itertools.islice(f, 3, 1024, 8):
                d = json.loads(line)
                repo = d.get("repo_key") or d.get("repo")
                is_fit = hashlib.sha256(repo.encode()).digest()[0] % 3 != 0
                (fit_repos if is_fit else eval_repos).add(repo)
        self.assertEqual(len(fit_repos), 71)
        self.assertEqual(len(eval_repos), 27)
        self.assertTrue(fit_repos.isdisjoint(eval_repos))

    def test_quote_slash_boundary_and_scorer_offsets(self):
        ctrl = P.M.CopyTikTok.load("/tmp/argweight50-scratch/tok.json")
        trt = P.M.CopyTikTok(
            P.PREFIX + ctrl.pat_str,
            ctrl.mergeable_ranks,
            ctrl.special_tokens,
            ctrl.vocab_size,
            ctrl.bos_id,
            ctrl.eos_id,
            ctrl.system_bodies,
        )
        text = '{"path": "/testbed/django/db/models/query.py", "url": "http://x", "rel": "./a.py"}'
        c_pieces = [ctrl.pb[i] for i in ctrl.encode(text)]
        t_pieces = [trt.pb[i] for i in trt.encode(text)]
        self.assertIn(b' "/', c_pieces)
        self.assertNotIn(b' "/', t_pieces)
        self.assertIn(b'/testbed', t_pieces)
        self.assertEqual(trt.decode(trt.encode(text)), text)

        ids = trt.encode(text)
        offs_tok = np.asarray(trt.token_offsets(text), dtype=np.int64)
        offs_sc = appl.decode_offsets(_DetokAdapter(trt), ids, text)
        self.assertIsNotNone(offs_sc)
        self.assertTrue(np.array_equal(offs_tok, offs_sc))

        # Verify HuggingFace tokenizers.Regex accepts the lookahead pattern identically on ASCII JSON
        pt = pre_tokenizers.Split(Regex(P.PREFIX + ctrl.pat_str), behavior="isolated", invert=False)
        hf_chunks = [s.encode("utf-8") for s, _ in pt.pre_tokenize_str(text)]
        self.assertEqual(b"".join(hf_chunks), text.encode("utf-8"))
        # Every pretoken chunk boundary must also be a token boundary
        te = set(np.cumsum([0] + [len(trt.pb[i]) for i in ids]).tolist())
        pe = np.cumsum([0] + [len(c) for c in hf_chunks]).tolist()
        self.assertTrue(all(b in te for b in pe))

    def test_recorded_json_artifacts(self):
        checked = json.loads((HERE / "checked.json").read_text())
        refit = json.loads((HERE / "refit.json").read_text())
        self.assertEqual(checked["fit_repos"], 71)
        self.assertEqual(checked["eval_repos"], 27)
        self.assertEqual(checked["control"]["arg_tokens"], checked["quote_slash"]["arg_tokens"])
        self.assertLess(
            checked["quote_slash"]["static_bigram_arg_bpb"],
            checked["control"]["static_bigram_arg_bpb"],
        )
        self.assertEqual(refit["control"]["bytes"], checked["eval_arg_bytes"])
        self.assertEqual(refit["quote_slash"]["bytes"], checked["eval_arg_bytes"])
        self.assertLess(
            refit["quote_slash"]["static_bigram_arg_bpb"],
            refit["control"]["static_bigram_arg_bpb"],
        )


if __name__ == "__main__":
    unittest.main()
