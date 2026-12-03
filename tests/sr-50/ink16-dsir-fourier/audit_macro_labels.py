"""Train-only audit of macro-aware tokenization and base tags (before extra-data rewrites)."""
from collections import Counter
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.dont_write_bytecode = True
recipe = Path(__file__).resolve().parents[3] / 'sr-50/ink16-dsir-fourier'
sys.path[:0] = [str(recipe), '/task']
import train as T
from nanotb import score
from nanotb.appl import decode_offsets


def audit(path):
    tok = T.M.CopyTikTok.load(str(path)); tagger = T.ToolArgsTokenTagger(tok)
    assert tok.system_macros and tagger.enabled
    groups = {}; seen = set(); macro_ids = list(tok.system_macros.values())
    for group, sub, begin in [('primary', 'sessions.jsonl.gz', 26), ('extra_a', 'extra/a/sessions.jsonl.gz', 16)]:
        c = Counter()
        with gzip.open(Path('/data/train')/sub, 'rt') as f:
            for line in islice(f, begin, begin+16):
                doc = json.loads(line); text = doc['text']; assert doc['id'] not in seen; seen.add(doc['id'])
                ids = tok.encode(text); arr = tok.encode_np(text); assert np.array_equal(arr, ids) and tok.decode(ids) == text
                off = decode_offsets(SimpleNamespace(detokenize=tok.decode),ids,text); assert off is not None
                calls = score.tool_call_spans(text,score.assistant_spans(text)); spans = score.tool_args_spans(text,calls)
                judge = score.model_output_mask(text,off,spans); macros = np.isin(arr,macro_ids)
                def args(demote): return np.isin(tagger.tag_session_slice(arr,0,len(arr),demote_empty_args=demote),[6,7])
                base = args(False); dem = args(True)
                nonempty = [(a,b) for a,b in spans if text[a:b][1:-1].strip()]
                expected_dem = score.model_output_mask(text,off,nonempty)
                c.update(sessions=1,tokens=len(ids),macro_tokens=int(macros.sum()),macro_sessions=int(macros.any()),
                         macro_in_args=int((macros & judge).sum()),argument_bytes=score.span_bytes(text,spans),
                         arg_tokens=int(judge.sum()),empty_spans=len(spans)-len(nonempty),base_extra=int((base & ~judge).sum()),
                         base_missing=int((judge & ~base).sum()),demote_extra=int((dem & ~expected_dem).sum()),
                         demote_missing=int((expected_dem & ~dem).sum()),demoted_arg_tokens=int((base & ~dem).sum()))
        assert c['sessions']==16 and c['arg_tokens']>0; groups[group]=dict(c)
    return dict(vocab=tok.vocab_size,system_macros=len(macro_ids),tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scope='Preflight tokenizer, whole disjoint train rows only. Both demotion settings tested; before extra normalization/rewrite, packing or sampling. Not dev BPB.', groups=groups)


if __name__=='__main__': print(json.dumps(audit(Path(sys.argv[1])),indent=2))
