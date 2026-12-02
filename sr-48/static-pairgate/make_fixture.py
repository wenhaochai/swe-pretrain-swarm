"""Build a small TRAIN-only sandbox for end-to-end checks. Not part of either payload."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer


def main(dest):
    dest.mkdir(exist_ok=False)
    split = dest / 'train'
    split.mkdir()
    source = Path('/data/train')
    tokenizer = Path('/data/tokenizer/tokenizer.json')
    (dest/'tokenizer.json').symlink_to(tokenizer)
    (dest/'tokenizer').mkdir()
    (dest/'tokenizer'/'tokenizer.json').symlink_to(tokenizer)
    tok = Tokenizer.from_file(str(tokenizer))
    # Keep tool use and ordinary code along with context. Each fixture document is
    # a new excerpt, not a representation of the frequency of calls in the split.
    offsets = []
    n = 0
    with gzip.open(source/'sessions.jsonl.gz','rt') as records, gzip.open(split/'sessions.jsonl.gz','wt') as out, (split/'tokens.bin').open('xb') as raw:
        for line in records:
            rec = json.loads(line)
            text = rec['text']
            at = text.find('<tool_call>')
            if at < 0:
                continue
            text = text[max(0,at-384):at+2400]
            ids = [128000, *tok.encode(text,add_special_tokens=False).ids, 128001]
            np.asarray(ids,dtype=np.uint32).tofile(raw)
            offsets.append([n, n+len(ids)])
            n += len(ids)
            rec['text'] = text
            out.write(json.dumps(rec)+'\n')
            if len(offsets)==96:
                break
    assert len(offsets)==96 and n>16000
    np.save(split/'offsets.npy',np.asarray(offsets,dtype=np.int64))
    print(f'TRAIN-only smoke fixture: {len(offsets)} excerpts, {n} native tokens')


if __name__=='__main__':
    main(Path(sys.argv[1]))
