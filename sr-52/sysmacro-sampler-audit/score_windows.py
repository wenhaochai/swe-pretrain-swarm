"""Paired score-window work and visible source bytes on train sessions. No LM calls."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inkling2-unloop24-sysmacro-60m' / 'recipe'))
sys.path.insert(0, '/task')
from nanotb.appl import decode_offsets
from nanotb.bpb import plan, SPEEDRUN_MAX_WINDOW
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask
import model as M
import train as T


def profile(tok, text, spans):
    ids = np.array(tok.encode(text))
    assert tok.decode(ids) == text
    off = decode_offsets(SimpleNamespace(detokenize=tok.decode), ids.tolist(), text)
    assert off is not None
    mask = np.logical_and.reduce([model_output_mask(text, off, part) for part in spans])
    mask[0] = False
    at = np.flatnonzero(mask)
    byte = np.cumsum(np.r_[0, tok.pb_lens[ids]], dtype=np.int64)
    assert byte[-1] == len(text.encode())
    pieces, nforward = [], 0
    windows = plan(len(ids), SPEEDRUN_MAX_WINDOW, None, ids[0])
    for lo, hi, start, prepend in windows:
        assert not prepend
        nforward += hi-lo
        pieces.append(np.repeat(byte[lo], np.searchsorted(at,hi)-np.searchsorted(at,start)))
    return np.array([len(ids),len(windows),nforward]), byte[at], ids[at], np.concatenate(pieces)


def main():
    src, offsets = T.load_source_tokens('/data/train')
    dec = T.SourceDecoder('/data/tokenizer/tokenizer.json')
    ix = np.random.default_rng(5221).choice(len(offsets), 224, replace=False)
    macro = T.fit_copy_tokenizer(src, offsets[ix[:128]], dec, 32768, 128, 0)
    plain = M.CopyTikTok(macro.pat_str, macro.mergeable_ranks, macro.special_tokens,
                         macro.vocab_size, macro.bos_id, macro.eos_id)
    a = np.zeros(3, dtype=np.int64); b = a.copy()
    deltas = []; fewer = equal = hits = 0
    for i in ix[128:]:
        text, bos, eos = dec.decode_body(src,*map(int,offsets[i]))
        text = ('<|begin_of_text|>' if bos else '') + text + ('<|end_of_text|>' if eos else '')
        reply = assistant_spans(text); calls = tool_call_spans(text,reply)
        spans = [reply,calls,tool_args_spans(text,calls)]
        x, pos, ids, start = profile(plain,text,spans)
        y, pos2, ids2, start2 = profile(macro,text,spans)
        assert np.array_equal(pos,pos2) and np.array_equal(ids,ids2)
        assert np.all(y <= x)
        a += x; b += y; fewer += int(y[1]<x[1]); equal += int(y[1]==x[1]); hits += int(y[0]<x[0])
        # For the same source target, context byte gain equals plain start minus macro start.
        deltas.append(start-start2)
    d = np.concatenate(deltas)
    print('sessions',len(ix)-128,'compressed',hits,'fewer_windows',fewer,'equal_windows',equal)
    print('tokens windows forwarded_positions', a.tolist(), b.tolist())
    print('arg_targets',len(d),'more_same_less_source_context',[(d>0).sum().item(),(d==0).sum().item(),(d<0).sum().item()],
          'mean_byte_delta',round(d.mean(),2),'median_delta',np.median(d))


if __name__ == '__main__':
    main()
