"""Independent crop-coordinate, offset, mask and literal-byte checks; no model or losses."""
def audit_pack(t,hier,text,ss,pack):
    a,c,g=hier;lo=max(0,g[0][0]-256);hi=min(len(t),lo+20480);assert text==t[lo:hi]
    assert ss==[(max(u,lo)-lo,min(v,hi)-lo) for u,v in g if u<hi and lo<v];ids=ctok.encode(text);assert ctok.decode(ids)==text
    off=decode_offsets(decoder,ids,text); lefts,ends=off.T;assert (ends>=lefts).all() and ends[-1]==len(text)
    # Full-text character intervals, independently intersected, not parsing a severed render.
    def membership(intervals):
        v=np.zeros(len(text),bool)
        for u,w in intervals:
            if w>lo and u<hi:v[max(u-lo,0):min(w,hi)-lo]=True
        return v[np.maximum(ends-1,0)] & (ends>lefts)
    mask=membership(a)&membership(c)&membership(g);historic=model_output_mask(text,off,ss);assert np.array_equal(mask,historic)
    skips=[];d=dict(char_start=lo,char_stop=hi,crop_tokens=len(ids),skips=skips)
    for st in range(0,len(ids),1023):
        en=min(st+1023,len(ids));
        if (st>0 and lefts[st]<ends[st-1]) or (en<len(ids) and lefts[en]<ends[en-1]):skips.append('unicode_seam');continue
        if not mask[st+1:en].any():skips.append('no_shifted_arg');continue
        if lefts[st+1]<ends[st]:skips.append('context_shared_character');continue
        l=int(lo+ends[st]);h=int(lo+ends[en-1]);nb=sum(len(t[max(u,l):min(v,h)].encode('utf8')) for u,v in g if u<h and v>l)
        seq,m,n=pack;assert np.array_equal(seq,ids[st:en]+[eos_id]) and np.array_equal(m,np.r_[False,mask[st+1:en],False]) and n==nb>0 and not m[seq==eos_id].any();d.update(token_start=st,token_stop=en,byte_span_char_start=l,byte_span_char_stop=h,arg_bytes=nb,arg_targets=int(m.sum()),other_targets=int((~m[1:]&(seq[1:]!=eos_id)).sum()));break
    else:assert pack is None
    return d
