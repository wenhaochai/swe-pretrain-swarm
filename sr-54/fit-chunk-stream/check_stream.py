"""Hash both actual seed-0 fitter input sequences, stopping just before Rust BPE."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BASE, HERE, RECIPE


def trace(recipe):
    sys.path[:0] = [str(recipe), str(RECIPE), '/task']
    import train
    from tokenizers import Tokenizer

    class Captured(Exception):
        pass

    def intercept(tok, chunks, *, trainer):
        digest = hashlib.sha256()
        count = size = 0
        for chunk in chunks:
            data = chunk.encode('utf-8')
            digest.update(len(data).to_bytes(8, 'little'))
            digest.update(data)
            count += 1; size += len(data)
        raise Captured(dict(chunks=count, utf8_bytes=size, framed_sha256=digest.hexdigest()))

    with patch.object(Tokenizer, 'train_from_iterator', intercept):
        try:
            train.fit_copy_tokenizer(*train.load_source_tokens('/data/train'),
                                     train.SourceDecoder('/data/tokenizer/tokenizer.json'),
                                     32768, 2800, 0, slice_toks=4096, max_mb=48, tc_frac=.10)
        except Captured as result:
            print('TRACE', json.dumps(result.args[0]))
        else:
            raise RuntimeError('fitter interception failed')


def compare():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base / 'train.py').write_bytes(subprocess.check_output([
            'git', '-C', str(HERE), 'show', BASE + ':sr-54/full-role-setup/recipe/train.py']))
        results = []
        for recipe in (base, RECIPE):
            out = subprocess.check_output([sys.executable, '-IB', __file__, str(recipe)], text=True,
                                          env=dict(os.environ, TOKENIZERS_PARALLELISM='false',
                                                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
            trace_row, = [json.loads(s[6:]) for s in out.splitlines() if s.startswith('TRACE ')]
            results.append(trace_row)
        if results[0] != results[1] or not results[0]['chunks']:
            raise ValueError(('stream mismatch', results))
        print(json.dumps(results[0]))


if __name__ == '__main__':
    compare() if len(sys.argv) == 1 else trace(Path(sys.argv[1]))
