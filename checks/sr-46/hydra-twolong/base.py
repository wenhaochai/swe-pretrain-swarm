"""Causal count-base probabilities for the *next* target. State is private to one input row."""
import math
from collections import Counter

def scores(row, targets, eos, vocab):
    # Consume observed input first, compute the observed next-target probability without
    # inserting that target. Seeing a target only in a scoring query must not change state.
    freq=Counter(); total=0; den=Counter(); hit=Counter(); tail=()
    for x,y in zip(row,targets,strict=True):
        x,y=int(x),int(y)
        if x==eos:
            freq.clear(); total=0; den.clear(); hit.clear(); tail=()
            yield 1/vocab,1/vocab; continue
        for k in (1,2,4,8):
            if len(tail)>=k:
                ctx=tail[-k:]; den[ctx]+=1; hit[(ctx,x)]+=1
        tail=(tail+(x,))[-8:]; freq[x]+=1; total+=1
        uni=(freq[y]+1/vocab)/(total+1); p=uni
        for k in (1,2,4,8):
            if len(tail)>=k:
                ctx=tail[-k:]; p=(hit[(ctx,y)]+4*p)/(den[ctx]+4)
        yield uni,p


def split_delta(p, group):
    if group==0: return math.log2((.8*p+.2)/(.8*p+.1))
    if group==1: return -math.log2(1+.125/p)
    return 0.
