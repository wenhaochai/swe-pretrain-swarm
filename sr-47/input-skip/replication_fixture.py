"""Build a local-only second panel from the train stream. Never package its outputs."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.append('/task')
from nanotb import score


def build(source, tokenizer, original_panel, out):
    original_ids = [json.loads(line)['id'] for line in original_panel.read_text().splitlines()]
    tok = Tokenizer.from_file(str(tokenizer))
    train = out / 'input/train'
    panel = out / 'full-eval'
    train.mkdir(parents=True)
    panel.mkdir()
    offsets, end, repos, ids = [], 0, set(), set()
    with gzip.open(source, 'rb') as stream, (train / 'tokens.bin').open('xb') as raw, (panel / 'sessions.jsonl').open('x') as held:
        for line in stream:
            row = json.loads(line)
            repo, sid, text = row['repo_key'], row['id'], row['text']
            if repo in repos or sid in ids:
                continue
            candidates = []
            for m in score.ASST_RE.finditer(text):
                if 80 <= len(m[0]) <= 2200:
                    excerpt = text[max(0, m.start()-350):m.end()+140]
                    spans = score.tool_args_spans(excerpt, score.tool_call_spans(excerpt, score.assistant_spans(excerpt)))
                    if score.span_bytes(excerpt, spans) >= 32:
                        candidates.append(excerpt)
            if not candidates:
                continue
            repos.add(repo)
            ids.add(sid)
            n = len(ids)
            if n <= 48:
                if n % 6 == 0:
                    assert sid == original_ids[n//6-1]
                continue
            if n % 6 == 0:
                held.write(json.dumps({'id': sid, 'text': text}) + '\n')
            else:
                h = int.from_bytes(hashlib.sha256(sid.encode()).digest()[:4], 'little')
                excerpt = candidates[h % len(candidates)]
                tokens = tok.encode(excerpt, add_special_tokens=False).ids
                assert tok.decode(tokens, skip_special_tokens=False) == excerpt
                raw.write(np.array(tokens, dtype=np.uint32).tobytes())
                offsets.append((end, end + len(tokens)))
                end += len(tokens)
            if n == 96:
                break
    assert len(original_ids) == 8 and len(ids) == len(repos) == 96 and len(offsets) == 40
    np.save(train / 'offsets.npy', np.array(offsets, dtype=np.int64))


if __name__ == '__main__':
    build(*map(Path, sys.argv[1:]))
