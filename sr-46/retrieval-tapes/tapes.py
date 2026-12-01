"""Construct a query-specific prefix at the opening of each tool call.

The context selector sees text only through the opening tag. It never reads the
arguments, or even their length. Output rows are in source order.
"""
import numpy as np


class CallTapes:
    def __init__(self, tok):
        tid = tok.token_to_id
        self.enter = tid('<tool_call>'); self.leave = tid('</tool_call>')
        self.eot = tid('<|eot_id|>'); self.eos = tok.eos_id
        self.bos = tok.bos_id; self.div = tid('<|eom_id|>')
        self.user = np.asarray(tok.encode('<|start_header_id|>user<|end_header_id|>'))
        self.word = np.array([len(b.strip()) >= 2 and any(65 <= c <= 90 or 97 <= c <= 122 or c == 95 for c in b) for b in tok.pb])

    def calls(self,x):
        starts=np.flatnonzero(x==self.enter); ends=np.flatnonzero((x==self.leave)|(x==self.eot)|(x==self.eos))
        for n,s in enumerate(starts):
            i=ends.searchsorted(s+1)
            # Retrieve suffix only for the separate target buffer. Context never depends on e.
            e=int(ends[i]) if i<len(ends) else len(x)
            if n+1<len(starts): e=min(e,int(starts[n+1]))
            yield int(s),e

    def select(self, prefix):
        # Last token of prefix is the opening tag. Every candidate belongs to this prefix.
        z=prefix[:-1]; n=len(z); loc=np.arange(n)
        if n<=384: return loc
        keep=np.zeros(n,dtype=bool)
        keep[-256:]=True
        # Favor the issue title and task description if visible in this judge window.
        uh=self.user
        starts=np.flatnonzero(z==uh[-1]); starts=starts[starts>=len(uh)-1]
        if len(starts):
            matches=(z[starts[:,None]+np.arange(1-len(uh),1)]==uh).all(1)
            found=starts[matches]
            if len(found):
                s=int(found[0])+1; keep[s:s+96]=True
        en=np.flatnonzero(z==self.enter); ex=np.flatnonzero(z==self.leave)
        for s in en[-4:]:
            e=ex.searchsorted(s); e=int(ex[e])+1 if e<len(ex) else n
            keep[s:min(e,s+48)] = True
            if e-s>48: keep[max(s+48,e-16):e]=True
        # Rank complete historical chunks by rarity-weighted overlap with recent thinking.
        block=96; blocks=(n-256)//block
        if blocks:
            c=z[:blocks*block].reshape(-1,block)
            tokens=z[-192:]; vocab=len(self.word)
            freq=np.bincount(z,minlength=vocab)
            weight=np.zeros(vocab,dtype=np.float32)
            q=np.unique(tokens[self.word[tokens]])
            weight[q]=np.log1p(n/(1.+freq[q]))**2 / np.sqrt(1.+freq[q])
            score=weight[c].sum(1) * (1. + .3*np.arange(blocks)/blocks)
            for b in np.argsort(score,kind='stable')[-2:]:
                if score[b]>0: keep[b*block:(b+1)*block]=True
        return loc[keep]

    def tape(self,x,s):
        a=max(0,s-24576); z=x[a:s+1]
        sel=self.select(z)+a
        pieces=[[self.bos]]
        if len(sel):
            for idx in np.split(sel,np.flatnonzero(np.diff(sel)>1)+1):
                pieces.extend(([self.div],x[idx]))
        return np.concatenate(pieces).astype(x.dtype)

    def render(self,x):
        for s,e in self.calls(x):
            prefix=self.tape(x,s)
            # Split very long calls into anchored blocks; support arbitrarily long sequences.
            for a in range(s,e,1536):
                lo=max(s,a-768)
                past=x[lo:a]; tail=x[a:min(e,a+1536)]
                context=np.concatenate([prefix,past]); buf=np.concatenate([context,tail,[self.eos]]).astype(x.dtype)
                yield buf, len(context), a, len(tail)
