"""Prefix-only retrieval over ordinary history and escaped, completed spans."""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER = re.compile(r'(?m)^ {0,8}[0-9]{1,7}\t')
UNIX_PREFIX = re.compile(r'(?m)^(?:[^\s:]{1,120}:[0-9]{1,7}:|[0-9]{1,7}:|[+-](?![+-]{2}))')


def candidates(ids, tok):
    """Return query positions, candidate ids, match features. Strictly causal, <eos>-isolated, no cross-window state."""
    raw = list(map(int, ids))
    streams = [raw]
    closed = [-1]
    starts = tok.special_tokens
    eos_id = int(getattr(tok, 'eos_id', starts.get('<|endoftext|>', -1)))
    response = starts.get('<tool_response>', -1); endresp = starts.get('</tool_response>', -1)
    think = starts.get('<think>', -1); endthink = starts.get('</think>', -1)
    call = starts.get('<tool_call>', -1); endcall = starts.get('</tool_call>', -1)
    # Llama-3 + ChatML pure user-turn delimiters (contains issue description, tracebacks, file paths, code snippets)
    start_hdr = starts.get('<|start_header_id|>', -1)
    end_hdr = starts.get('<|end_header_id|>', -1)
    eot_id = starts.get('<|eot_id|>', -1)
    im_start = starts.get('<|im_start|>', -1)
    im_end = starts.get('<|im_end|>', -1)
    if call < 0:
        return np.empty(0, np.int64), np.empty((0, K), np.int64), np.empty((0, K, NF), np.float32)
    # Bound list lengths *per key*, not by total session length (t1 + t2 + t3; defer deque alloc until 2nd hit).
    tables = [[{}, {}, {}], [{}, {}, {}]]
    _deque = collections.deque
    def add(seqno, j, min_j=0):
        s = streams[seqno]; t1, t2, t3 = tables[int(seqno != 0)]
        val = (seqno, j)
        key = s[j-1]
        q = t1.get(key)
        if q is None:
            t1[key] = (val,)
        elif type(q) is tuple:
            d = _deque(q, maxlen=12); d.append(val); t1[key] = d
        else:
            q.append(val)
        if j >= min_j + 2:
            key2 = (s[j-2], key)
            q = t2.get(key2)
            if q is None:
                t2[key2] = (val,)
            elif type(q) is tuple:
                d = _deque(q, maxlen=16); d.append(val); t2[key2] = d
            else:
                q.append(val)
        if j >= min_j + 3:
            key3 = (s[j-3], s[j-2], key)
            q = t3.get(key3)
            if q is None:
                t3[key3] = (val,)
            elif type(q) is tuple:
                d = _deque(q, maxlen=30); d.append(val); t3[key3] = d
            else:
                q.append(val)
    def render(lo, hi):
        if hi <= lo: return
        if hi - lo > 16384:
            lo = hi - 16384
        text = tok.decode(raw[lo:hi])
        stripped = GUTTER.sub('', text)
        unix_s = UNIX_PREFIX.sub('', stripped)
        variants = [text]
        if stripped != text:
            variants.append(stripped)
        if unix_s != stripped and unix_s != text:
            variants.append(unix_s)
        seen_z = set()
        for s in variants:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text or z in seen_z:
                continue
            seen_z.add(z)
            src = tok.encode(z); no = len(streams); streams.append(src); closed.append(hi)
            for j in range(1, len(src)): add(no, j)
    in_call = False; lo = 0; last_field = 0; tail = b''
    qpos, cands, feats = [], [], []
    span_start = None
    doc_start = 0
    in_hdr = False; hdr_buf = b''
    user_start = None; user_saw_resp = False
    im_hdr = False; im_buf = b''
    for i, tid in enumerate(raw):
        if i > doc_start:
            add(0, i, doc_start)  # the continuation at i is known now; never insert i+1
        if tid == eos_id:
            tables = [[{}, {}, {}], [{}, {}, {}]]
            in_call = False; lo = i + 1; last_field = 0; tail = b''; span_start = None; doc_start = i + 1
            in_hdr = False; hdr_buf = b''; user_start = None; user_saw_resp = False; im_hdr = False; im_buf = b''
            continue
        # Llama-3 user turn tracking: <|start_header_id|>user<|end_header_id|> ... <|eot_id|>
        if start_hdr >= 0:
            if tid == start_hdr:
                in_hdr = True; hdr_buf = b''
            elif in_hdr:
                if tid == end_hdr:
                    in_hdr = False
                    if hdr_buf.strip() == b'user':
                        user_start = i + 1; user_saw_resp = False
                    else:
                        user_start = None
                else:
                    hdr_buf = (hdr_buf + tok.pb[tid])[:24]
            elif tid == eot_id and user_start is not None:
                if not user_saw_resp:
                    render(user_start, i)
                user_start = None; user_saw_resp = False
        # ChatML fallback: <|im_start|>user\n ... <|im_end|>
        if im_start >= 0:
            if tid == im_start:
                im_hdr = True; im_buf = b''
            elif im_hdr:
                im_buf = (im_buf + tok.pb[tid])[:24]
                if b'\n' in im_buf:
                    im_hdr = False
                    if im_buf.split(b'\n', 1)[0].strip() == b'user':
                        user_start = i + 1; user_saw_resp = False
                    else:
                        user_start = None
            elif tid == im_end and user_start is not None:
                if not user_saw_resp:
                    render(user_start, i)
                user_start = None; user_saw_resp = False
        if tid == response or tid == think:
            span_start = i+1
            if tid == response and user_start is not None:
                user_saw_resp = True
        if tid == endresp or tid == endthink:
            render(doc_start if span_start is None else span_start, i); span_start = None
        if tid == call: in_call = True; lo = i; last_field = 0; tail = b''
        if tid == endcall: in_call = False
        if not in_call: continue
        tail = (tail + tok.pb[tid])[-48:]
        for f, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'),1):
            if key in tail: last_field = f
        best = {}
        k2 = (raw[i-1], tid) if i >= doc_start + 1 else None
        k3 = (raw[i-2], raw[i-1], tid) if i >= doc_start + 2 else None
        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            for q in (t3.get(k3, ()) if k3 is not None else (), t2.get(k2, ()) if k2 is not None else (), t1.get(tid, ())):
                for no,j in reversed(q):
                    if (no,j) in seen: continue
                    seen.add((no,j)); s=streams[no]; n=1
                    limit=min(120, i - doc_start + 1, j - (doc_start if no == 0 else 0))
                    while n < limit and s[j-1-n] == raw[i-n]: n+=1
                    age = i - (closed[no] if no else j)
                    nxt=s[j]; score=math.log1p(n) - .025*math.log1p(age)
                    if nxt not in best: best[nxt] = [(-9.,0,0),(-9.,0,0),0,0]
                    entry=best[nxt]; entry[2+role]+=1
                    if score>entry[role][0]: entry[role]=(score,n,age)
        if not best: continue
        ordered=sorted(best, key=lambda x:max(best[x][0][0],best[x][1][0]), reverse=True)[:K]
        ii=[0]*K; ff=np.zeros((K,NF), dtype=np.float32)
        for k,t in enumerate(ordered):
            r,e,rc,ec=best[t]; ii[k]=t
            ff[k]=[1., math.log1p(r[1]), math.log1p(e[1]), math.log1p(rc), math.log1p(ec),
                   math.log1p(r[2])/10., math.log1p(e[2])/10., math.log1p(len(best))/3.,
                   min(1.,math.log1p(i-lo)/6.), *[float(last_field==v) for v in range(1,6)]]
        qpos.append(i); cands.append(ii); feats.append(ff)
    return np.asarray(qpos,np.int64),np.asarray(cands,np.int64).reshape(-1,K),np.asarray(feats,np.float32).reshape(-1,K,NF)


class Bonus(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net=torch.nn.Sequential(torch.nn.Linear(NF+2,32), torch.nn.SiLU(), torch.nn.Linear(32,1))
        torch.nn.init.zeros_(self.net[-1].weight); torch.nn.init.constant_(self.net[-1].bias,-4.)
        self.rival_w = torch.nn.Parameter(torch.zeros(()))
    def forward(self,f):
        valid = f[:,:,0] != 0
        own = torch.maximum(f[:,:,1], f[:,:,2])
        masked_own = own.masked_fill(~valid, -1e9)
        top2_val, top2_idx = torch.topk(masked_own, k=2, dim=1)
        is_top1 = torch.arange(f.shape[1], device=f.device).unsqueeze(0) == top2_idx[:, :1]
        rival = torch.where(is_top1, top2_val[:, 1:2], top2_val[:, :1])
        n_valid = valid.sum(dim=1, keepdim=True)
        margin = torch.where(valid & (n_valid >= 2), own - rival, torch.zeros_like(own))
        b=self.net(f).squeeze(-1)+1.5*own+self.rival_w*margin
        return b.clamp(-20,12).masked_fill(~valid,-80.)


def enrich(logits,c,f):
    lse=torch.logsumexp(logits,dim=-1,keepdim=True)
    lp=logits.gather(1,c)-lse
    ff=torch.cat([f, (lp.clamp(min=-24)/6)[:,:,None], ((logits.max(1,keepdim=True).values-lse)/3)[:,None,:].expand(-1,K,-1)],2)
    return ff,lse,lp


def apply_bonus(ids, tok, logits, net):
    pos, cc, ff=candidates(ids,tok)
    for n in range(0,len(pos),512):
        sl=slice(n,n+512); z=torch.as_tensor(pos[sl],device=logits.device); c=torch.as_tensor(cc[sl],device=logits.device)
        f=torch.as_tensor(ff[sl],device=logits.device); rows=logits.index_select(0,z)
        f,lse,lp=enrich(rows,c,f); b=net(f)
        good=f[:,:,0]!=0
        r,k=torch.where(good)
        logits[z[r],c[r,k]]=lse[r,0]+torch.logaddexp(lp[r,k],b[r,k])
    return logits
