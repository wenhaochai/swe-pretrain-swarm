import numpy as np
from tokenizers import Tokenizer

def fixture(data, dest):
    dest.mkdir(); split=dest/'train'; split.mkdir(); (dest/'tokenizer.json').symlink_to(data/'tokenizer/tokenizer.json')
    tok=Tokenizer.from_file(str(dest/'tokenizer.json')); role=tok.encode('tool',add_special_tokens=False).ids; sh=tok.token_to_id('<|start_header_id|>')
    offs=np.load(data/'train/offsets.npy',allow_pickle=False); src=np.memmap(data/'train/tokens.bin',np.uint32,'r'); end=0; indices=[]
    with (split/'tokens.bin').open('wb') as f:
        for i in np.linspace(0,len(offs)-1,min(96,len(offs)),dtype=int):
            a,b=offs[i]; row=src[a:b]; c=next((int(p) for p in np.flatnonzero(row==sh) if row[p+1:p+1+len(role)].tolist()==role),0); part=row[max(0,c-1536):min(len(row),c+4096)]; part.tofile(f);indices.append((end,end+len(part)));end+=len(part)
    np.save(split/'offsets.npy',np.asarray(indices,np.int64));return end


