"""CPU-only occurrence-weighted census of missing RFC-8259 escaped BPE partners on /data/train."""
import bisect
import gzip
import hashlib
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

import regex

REF = Path("/opt/start/data_ref")
MODEL_SHA256 = "45ddb48bb88df1936218d9837157cab838a7b3ec556167609c84c1a614cb10fd"
REPLAY_TOK_SHA256 = "2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937"

assert hashlib.sha256((REF / "model.py").read_bytes()).hexdigest() == MODEL_SHA256
sys.path.insert(0, str(REF))
import model as M  # noqa: E402

TURN = re.compile(r"<\|start_header_id\|>assistant<\|end_header_id\|>(.*?)(?:<\|eot_id\|>|\Z)", re.S)
ARGS = re.compile(rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>', re.S)


def ends(parts):
    return [0, *itertools.accumulate(map(len, parts))]


def max_weighted_intervals(span_len: int, intervals: list[tuple[int, int, int]]) -> int:
    """Exact maximum total weight of pairwise non-overlapping [rel_a, rel_j) intervals in [0, span_len]."""
    if span_len <= 0 or not intervals:
        return 0
    by_start: dict[int, list[tuple[int, int]]] = {}
    for rel_a, rel_j, w in intervals:
        if 0 <= rel_a < rel_j <= span_len and w > 0:
            by_start.setdefault(rel_a, []).append((rel_j, w))
    best = [0] * (span_len + 1)
    for r in range(span_len):
        if r > 0 and best[r] < best[r - 1]:
            best[r] = best[r - 1]
        for rel_j, w in by_start.get(r, ()):
            cand = best[r] + w
            if cand > best[rel_j]:
                best[rel_j] = cand
    if best[span_len] < best[span_len - 1]:
        best[span_len] = best[span_len - 1]
    return best[span_len]


def build_trie(byte_seqs) -> dict:
    trie: dict = {}
    for b in byte_seqs:
        if not b:
            continue
        node = trie
        for c in b:
            node = node.setdefault(c, {})
        node[None] = True
    return trie


def classify_span_hits(
    raw: bytes,
    lo: int,
    hi: int,
    te: list[int],
    pe: list[int],
    ix: dict[int, int],
    trie: dict,
):
    """Classify all trie matches inside raw[lo:hi] into 4 disjoint structural buckets."""
    counts = Counter()
    by_bucket_types = {
        "inside_single_token": Counter(),
        "inside_chunk_multi_token_unaligned": Counter(),
        "inside_chunk_aligned": Counter(),
        "cross_chunk": Counter(),
    }
    aligned_intervals: list[tuple[int, int, int]] = []
    cross_intervals: list[tuple[int, int, int]] = []

    for a in range(lo, hi):
        node = trie
        j = a
        chunk_end = pe[bisect.bisect_right(pe, a)]
        tok_end = te[bisect.bisect_right(te, a)]
        while j < hi and (node := node.get(raw[j])) is not None:
            j += 1
            if None not in node:
                continue
            sub = raw[a:j]
            counts["hits"] += 1
            if chunk_end < j:
                counts["cross_chunk"] += 1
                by_bucket_types["cross_chunk"][sub] += 1
                cross_intervals.append((a - lo, j - lo, 1))
            elif a in ix and j in ix:
                gain = ix[j] - ix[a] - 1
                assert gain > 0, f"aligned missing piece must span >=2 native tokens, got {gain}"
                counts["inside_chunk_aligned"] += 1
                by_bucket_types["inside_chunk_aligned"][sub] += 1
                aligned_intervals.append((a - lo, j - lo, gain))
            elif tok_end >= j:
                counts["inside_single_token"] += 1
                by_bucket_types["inside_single_token"][sub] += 1
            else:
                counts["inside_chunk_multi_token_unaligned"] += 1
                by_bucket_types["inside_chunk_multi_token_unaligned"][sub] += 1

    span_len = hi - lo
    counts["direct_savings_oracle"] = max_weighted_intervals(span_len, aligned_intervals)
    counts["cross_chunk_nonoverlap"] = max_weighted_intervals(span_len, cross_intervals)
    return counts, by_bucket_types


def scan(
    tok_path: Path,
    sessions_gz: Path = Path("/data/train/sessions.jsonl.gz"),
    stop: int = 512,
    step: int = 8,
) -> dict:
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    assert tok_sha == REPLAY_TOK_SHA256, f"unexpected tokenizer sha256: {tok_sha}"
    tok = M.CopyTikTok.load(str(tok_path))

    escapable = {b for b in tok.mergeable_ranks if M.rfc8259_escape_bytes(b) != b}
    missing = {M.rfc8259_escape_bytes(b) for b in escapable} - tok.mergeable_ranks.keys()
    trie = build_trie(missing)

    pre = regex.compile(tok.pat_str)
    special = re.compile("(" + "|".join(map(re.escape, sorted(tok.special_tokens, key=len, reverse=True))) + ")")

    total = Counter()
    bucket_types = {
        "inside_single_token": Counter(),
        "inside_chunk_multi_token_unaligned": Counter(),
        "inside_chunk_aligned": Counter(),
        "cross_chunk": Counter(),
    }
    observed_types: set[bytes] = set()

    with gzip.open(sessions_gz, "rb") as f:
        for line in itertools.islice(f, 0, stop, step):
            total["docs"] += 1
            doc_text = json.loads(line)["text"]
            for turn in TURN.finditer(doc_text):
                text = turn[1]
                raw = text.encode("utf-8")
                pos = int(raw.startswith(b"\n"))
                if raw.startswith(b"<think>", pos):
                    end = raw.find(b"</think>", pos)
                    pos = len(raw) if end < 0 else end + 8
                spans = [m.span(1) for m in ARGS.finditer(raw, pos)]
                if not spans:
                    continue

                parts = [tok.pb[i] for i in tok.encode(text)]
                assert all(len(p) > 0 for p in parts)
                chunks = []
                for s in special.split(text):
                    if not s:
                        continue
                    chunks.extend(
                        [s.encode("utf-8")]
                        if s in tok.special_tokens
                        else [m[0].encode("utf-8") for m in pre.finditer(s)]
                    )
                assert b"".join(parts) == b"".join(chunks) == raw
                te = ends(parts)
                pe = ends(chunks)
                ix = {b: i for i, b in enumerate(te)}
                assert all(p in ix for p in pe)

                for lo, hi in spans:
                    total["arguments"] += 1
                    total["bytes"] += hi - lo
                    n_tok_span = bisect.bisect_right(te, hi) - bisect.bisect_right(te, lo)
                    total["tokens_last_byte"] += n_tok_span
                    c_span, b_types = classify_span_hits(raw, lo, hi, te, pe, ix, trie)
                    total.update(c_span)
                    for k, ctr in b_types.items():
                        bucket_types[k].update(ctr)
                        observed_types.update(ctr.keys())

    assert (
        total["inside_single_token"]
        + total["inside_chunk_multi_token_unaligned"]
        + total["inside_chunk_aligned"]
        + total["cross_chunk"]
        == total["hits"]
    )
    tok_count = total["tokens_last_byte"]
    return {
        "sample": {"sessions_gz": str(sessions_gz), "start": 0, "stop": stop, "step": step, "docs": total["docs"]},
        "pins": {"model_py_sha256": MODEL_SHA256, "replay_tok_sha256": tok_sha},
        "vocab": {
            "vocab_size": tok.vocab_size,
            "mergeable_pieces": len(tok.mergeable_ranks),
            "escapable_pieces": len(escapable),
            "missing_escaped_types": len(missing),
            "observed_missing_types_in_args": len(observed_types),
        },
        "arg_totals": {
            "arguments": total["arguments"],
            "bytes": total["bytes"],
            "tokens_last_byte": tok_count,
            "bytes_per_token": round(total["bytes"] / tok_count, 6) if tok_count else 0.0,
        },
        "hit_partition": {
            "hits": total["hits"],
            "inside_single_token": total["inside_single_token"],
            "inside_chunk_multi_token_unaligned": total["inside_chunk_multi_token_unaligned"],
            "inside_chunk_aligned": total["inside_chunk_aligned"],
            "cross_chunk": total["cross_chunk"],
        },
        "token_bounds": {
            "direct_savings_oracle": total["direct_savings_oracle"],
            "direct_savings_frac_of_arg_tokens": round(total["direct_savings_oracle"] / tok_count, 8) if tok_count else 0.0,
            "cross_chunk_nonoverlap": total["cross_chunk_nonoverlap"],
            "cross_chunk_nonoverlap_frac_of_arg_tokens": round(total["cross_chunk_nonoverlap"] / tok_count, 8) if tok_count else 0.0,
        },
        "top_types": {
            k: [[b.decode("latin1"), int(n)] for b, n in ctr.most_common(10)]
            for k, ctr in bucket_types.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(scan(Path(sys.argv[1])), sort_keys=True, indent=2))
