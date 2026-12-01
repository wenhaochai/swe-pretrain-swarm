"""Online band-free Viterbi edit cursor over the previous instances of a field.

A candidate source is installed only *after* its string closes. Source vectors
are bounded by the window; they are forgotten between invocations of logits.
"""
import collections
import json
import math

import numpy as np


class Cursor:
    """State j = next source token to emit. Update only from the observed token."""
    def __init__(self, tokens):
        self.s = np.asarray(tokens,dtype=np.int64)
        self.p = np.full(len(tokens)+1,-9.,dtype=np.float32); self.p[0]=0.
        self.t = 0; self.peak = -1.

    def advance(self, token):
        old=self.p
        # Fixed relative scores, not probabilities; final conditional emission
        # probabilities are learned on train. Insertion leaves cursor unchanged.
        best=old-1.6
        best[1:]=np.maximum(best[1:],old[:-1]+np.where(self.s==token,2.,-1.35))
        # Affine deletion penalty: max_{k<j} arrival[k] - open - extension*(j-k).
        # Doubling scan has no large position-dependent floating point offsets.
        delet=best.copy(); stride=1
        while stride<len(best):
            delet[stride:]=np.maximum(delet[stride:],delet[:-stride]-.25*stride)
            stride*=2
        best=np.maximum(best,delet-1.1)
        peak=float(np.max(best)); self.peak=.8*self.peak+.2*peak
        self.p=np.maximum(best-peak,-8.)
        self.t+=1

    def predict(self):
        n=len(self.s)
        if not n: return []
        k=min(5,n); inds=np.argpartition(self.p[:-1],n-k)[-k:]; out={}
        for j in inds:
            t=int(self.s[j]); score=float(self.p[j]); old=out.get(t)
            if old is None or score>old:out[t]=score
        return [(t,v,self.peak) for t,v in out.items()]


class EditTracker:
    def __init__(self):
        self.history=collections.defaultdict(lambda:collections.deque(maxlen=4))
        self.start_call()

    def start_call(self):
        self.string=False; self.escape=False; self.buf=bytearray(); self.pending=None
        self.colon=False; self.valuekey=None; self.values=collections.defaultdict(list)
        self.active=[]; self.partial=False

    def token(self,t,bs):
        was_inside=self.string and self.valuekey is not None
        boundary=False
        for ch in bs:
            if self.string:
                if ch==34 and not self.escape:
                    self.string=False
                    if self.valuekey is not None:
                        seq=self.values[self.valuekey]; h=self.history[self.valuekey]
                        if seq and (not h or h[-1]!=seq): h.append(list(seq))
                        self.values[self.valuekey]=[];self.pending=None
                    else:
                        self.pending=bytes(self.buf) if len(self.buf)<=80 else None
                    self.valuekey=None;self.colon=False;self.active=[];boundary=True
                else:
                    if self.valuekey is None and len(self.buf)<81:self.buf.append(ch)
                    self.escape = not self.escape if ch==92 else False
            else:
                if ch==34:
                    key=self.pending if self.colon else None
                    self.string=True;self.escape=False;self.buf.clear();self.valuekey=key
                    self.pending=None;self.colon=False;boundary=True
                    if key is not None:
                        self.values[key]=[]; self.active=[]
                        keys=([b'old_str',key] if key==b'new_str' else [key])
                        for src_key in keys:
                            for age,seq in enumerate(reversed(self.history[src_key])):
                                if age>=2 or sum(len(c.s) for c,_,_ in self.active)>10000:break
                                self.active.append((Cursor(seq),int(src_key!=key),age))
                elif ch==58 and self.pending is not None:self.colon=True
                elif ch not in b' \t\r\n':self.pending=None;self.colon=False
        if self.string and self.valuekey is not None:
            if was_inside and not boundary:
                self.values[self.valuekey].append(t)
                for c,_,_ in self.active:c.advance(t)
            elif boundary and bs[-1:]!=b'"':
                # Opening quote fused to part of first token: the historical
                # record also omits this boundary token; do not advance.
                pass
            out={}
            for c,old,age in self.active:
                for token,delta,trust in c.predict():
                    # Use age to break ties, preserve the measured score/trust.
                    confidence=delta+trust-.4*age
                    if token not in out or out[token][0]<confidence:
                        out[token]=(confidence,1.,max(-8.,delta)/4.,trust/2.,float(old),float(age==0))
            return out
        return {}
