"""Secondary screen: refit both vocabularies on identical text from bigram-fit repos only."""
import gzip
import hashlib
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Regex, Tokenizer, models, pre_tokenizers, trainers
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import M, PREFIX, evaluate
import train as T


def fit(pat, texts):
    special = list(T.CANONICAL_SPECIALS)
    # No macros in either arm; secondary fit isolates segmentation with common 4K-character chunks.
    def chunks():
        for text in texts:
            for marker in special:
                text = text.replace(marker, '\n')
            for j in range(0, len(text), 4096):
                yield text[j:j+4096]
    hf = Tokenizer(models.BPE())
    hf.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pat),behavior='isolated'),pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)])
    hf.train_from_iterator(chunks(),trainer=trainers.BpeTrainer(vocab_size=32768-len(special),min_frequency=2,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
    u = T._bytes_to_unicode(); ranks = {bytes([i]):i for i in range(256)}
    for merge in json.loads(hf.to_str())['model']['merges']:
        a,b = merge if isinstance(merge,list) else merge.split(' ')
        piece=bytes(u[c] for c in a+b)
        if piece not in ranks: ranks[piece]=len(ranks)
    sp={s:len(ranks)+i for i,s in enumerate(special)}
    assert len(ranks)+len(sp)==32768
    return M.CopyTikTok(pat,ranks,sp,32768,sp['<|begin_of_text|>'],sp['<|end_of_text|>'])


def main():
    docs=[]
    with gzip.open('/data/train/sessions.jsonl.gz','rb') as f:
        for line in itertools.islice(f,3,1024,8):
            d=json.loads(line); repo=d.get('repo_key') or d['repo']; assert repo
            docs.append((hashlib.sha256(repo.encode()).digest()[0]%3 != 0,repo,d['text']))
    fits=[s for f,r,s in docs if f]; summary={}; results=[]
    for name,pat in [('control',M.ISO_HOMO_COPY_BPE_PAT),('quote_slash',PREFIX+M.ISO_HOMO_COPY_BPE_PAT)]:
        rows=evaluate(fit(pat,fits),docs); results.append(rows)
        summary[name]=dict(bytes=sum(r[1] for r in rows),arg_tokens=sum(r[2] for r in rows),all_tokens=sum(r[3] for r in rows),static_bigram_arg_bpb=sum(r[-1] for r in rows)/sum(r[1] for r in rows))
    change=Counter()
    for a,b in zip(*results,strict=True):
        assert a[:2]==b[:2]; change[a[0]]+=b[-1]-a[-1]
    summary['repo_wins']=sum(v<0 for v in change.values());print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
