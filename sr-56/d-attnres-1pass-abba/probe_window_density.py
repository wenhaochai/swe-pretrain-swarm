"""Expected train argument exposure under same-session crops; no samples or tables are saved."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from probe_native_windows import (Codec, assistant_spans, decode_offsets, model_output_mask,
                                  tool_args_spans, tool_call_spans)


def exposure(mask, width):
    # All legal starts, no padding. The first token in a crop is context only.
    n = len(mask)
    w = min(n,width)
    assert w >= 2
    cs = np.r_[0,np.cumsum(mask, dtype=np.int64)]
    counts = cs[w:] - cs[1:n-w+2]
    anchors = np.flatnonzero(mask)
    natural = float(counts.mean())
    targeted = float(counts[np.clip(anchors-w//2,0,n-w)].mean()) if len(anchors) else natural
    return (w-1,natural,targeted,int(counts.max()),int(n>w))


def main():
    codec = Codec(); seen = set()
    widths = (256,4096,32768)
    results = {w:[] for w in widths}
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as stream:
        for line in stream:
            row = json.loads(line); repo = row.get('repo_key') or row.get('repo')
            if not repo or repo in seen:
                continue
            text = row['text']; ids = codec.tok.encode(text,add_special_tokens=False).ids
            if len(ids)<2:
                continue
            off = decode_offsets(codec,ids,text)
            assert off is not None
            spans = tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
            mask = model_output_mask(text,off,spans)
            for w in widths:
                results[w].append(exposure(mask,w))
            seen.add(repo)
            if len(seen)==64:
                break
    assert len(seen)==64
    for w,rows in results.items():
        arr = np.asarray(rows)
        for subset, panel in [('all',arr),('longer_than_window',arr[arr[:,4]==1])]:
            if not len(panel):
                continue
            targets,nat,anchor,best,_ = panel.sum(axis=0)
            print(json.dumps(dict(width=w,subset=subset,repos=len(panel),predictable_tokens=int(targets),
                                  uniform=nat/targets,anchor=anchor/targets,oracle=best/targets,
                                  anchor_wins=int(np.count_nonzero(panel[:,2]>panel[:,1]+1e-9)))),flush=True)


if __name__=='__main__':
    main()
