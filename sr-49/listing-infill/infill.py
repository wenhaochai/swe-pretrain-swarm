"""Denoising edit episodes made from numbered file views, only in train.py."""
import json
import random
import re

import numpy as np

_HEADER = '<|start_header_id|>{}<|end_header_id|>\n'
_EOT = '<|eot_id|>'
_RESPONSE = re.compile(r'<tool_response>([^\n]{1,512})\n((?:[ ]*\d+\t[^\n]*\n){7,})')
_PATH = re.compile(r'(/[^\s`:\n]+)')
_ID = re.compile(r'\b[A-Za-z_][A-Za-z_0-9]+\b')
_LINE = re.compile(r'^ *(\d+)\t(.*)$')


def episodes(text, rng, cap=5):
    if 'str_replace_editor' not in text:
        return []
    matches = list(_RESPONSE.finditer(text))
    rng.shuffle(matches)
    result = []
    for m in matches:
        if len(result) == cap:
            break
        paths = _PATH.findall(m[1]); rows = m[2].split('\n')[:-1]
        if not paths or len(rows) < 8:
            continue
        # A local slice bounds preprocessing even for very large file views.
        start = rng.randrange(max(1, len(rows)-70)); rows = rows[start:start+70]
        rows = [_LINE.fullmatch(r) for r in rows]
        if any(r is None for r in rows):
            continue
        num = int(rows[0][1]); lines = [r[2] for r in rows]
        if any(int(r[1]) != num+i or len(r[2]) > 500 for i,r in enumerate(rows)):
            continue
        core = rng.randint(1, min(5,len(rows)-5))
        i = rng.randint(2,len(lines)-core-2); j=i+core
        source = lines[i:j]; mid = '\n'.join(source)
        if len(mid.strip()) < 6:
            continue
        left = lines[max(0,i-rng.randint(1,4)):i]; right = lines[j:j+rng.randint(1,4)]
        bad = []
        if rng.random() < .6:
            ids = sorted(set(_ID.findall(mid))); others = sorted(set(_ID.findall('\n'.join(lines))) - set(ids))
            if ids and others:
                a = rng.choice(ids); b = rng.choice(others)
                bad = re.sub(r'\b'+a+r'\b', b, mid).split('\n')
        old = '\n'.join(left+bad+right); new = '\n'.join(left+source+right)
        changed = lines[:i]+bad+lines[j:]
        if not old.strip() or changed.count('') == len(changed) or '\n'.join(changed).count(old) != 1:
            continue
        path = paths[0]
        listing = '\n'.join(f'{num+k:6d}\t{line}' for k,line in enumerate(changed))
        view = {'command':'view', 'path':path}; edit = {'command':'str_replace','path':path,'old_str':old,'new_str':new}
        def call(args):
            return _HEADER.format('assistant')+'<tool_call>\n'+json.dumps({'name':'str_replace_editor','arguments':args},ensure_ascii=False)+'\n</tool_call>'+_EOT
        episode=(call(view)+_HEADER.format('tool')+'<tool_response>'+m[1]+'\n'+listing+'</tool_response>'+_EOT+call(edit))
        result.append(episode)
    return result


class Bank:
    def __init__(self):
        self.parts = []
        self.n_targets = 0
        self.n_tokens = 0

    def add(self, doc, encoded, tok):
        if len(encoded) > 4094:
            return
        ids = np.asarray([tok.bos_id, *encoded, tok.eos_id], np.uint16)
        self.parts.append((doc, ids))

    def finalize(self, excluded, tagger):
        self.ready = []
        for doc, ids in self.parts:
            if doc in excluded: continue
            labels = tagger.tag_session_slice(ids[:-1],0,len(ids))
            self.n_targets += int(np.count_nonzero((labels==6)|(labels==7)))
            self.n_tokens += len(ids)
            self.ready.append((ids,labels))
        del self.parts

    def sample(self, length, rng, bos, eos):
        ids=np.full(length,bos,np.int64); cats=np.zeros(length,np.uint8); elig=np.zeros(length,bool)
        p=0
        while p<length:
            x,c=self.ready[rng.randrange(len(self.ready))]; n=min(len(x),length-p)
            ids[p:p+n]=x[:n]; cats[p:p+n]=c[:n]; elig[p:p+n]=True; p+=n
        return ids,cats,elig


def collect(bank, docs, texts, tok, seed, threads):
    indices=[]; spans=[]
    for d,s in zip(docs,texts):
        for e in episodes(s, random.Random((int(d)<<32)^int(seed))):
            indices.append(int(d)); spans.append(e)
    if spans:
        for d, ids in zip(indices,tok.encode_batch(spans,num_threads=threads)):
            bank.add(d,ids,tok)
