"""Pack extra JSONL records under the one outer BOS/EOS convention, one at a time."""
import gzip,json
import numpy as np

BOS='<|begin_of_text|>';EOS='<|end_of_text|>'

def records(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)

def pack(text,ctok,tagger,hashes):
    # One literal outer marker, if supplied, already accounts for that boundary.
    # Keep existing markers visible to _split_system, including repeated markers.
    prefix,rest=ctok._split_system(text)
    tail=ctok._enc.encode_to_numpy(rest,allowed_special='all') if rest else ()
    start=int(not text.startswith(BOS));end=int(not text.endswith(EOS));mid=start+len(prefix);stop=mid+len(tail)
    ids=np.empty(stop+end,dtype=np.uint16)
    if start:ids[0]=ctok.bos_id
    ids[start:mid]=prefix;ids[mid:stop]=tail
    if end:ids[stop]=ctok.eos_id
    cats=tagger.tag_session_slice(ids[:-1].astype(np.int64),0,len(ids))
    return ids,cats,hashes(ids,tagger)
