"""How many sampled held TRAIN argument targets actually move between gates?"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from panel import fixture, model, Tokenizer, torch, np, json

def describe_exposure(held,counts,tok):
    A=model.A; freq=A.layout(counts)[0]; lex=A.layout(counts,spellings=A.token_spellings(tok,len(counts)))[0]
    y=torch.cat([row[1:][sl] for windows in held for row,sl in windows]); tail=freq[y]>=A.SHORT
    before=(freq[y][tail]-A.SHORT)//A.BLOCK; after=(lex[y][tail]-A.SHORT)//A.BLOCK
    return dict(targets=len(y),tail=int(tail.sum()),moved_gate=int((after!=before).sum()),
                observed_tail_ids=int(torch.unique(y[tail]).numel()))

if __name__=='__main__':
    tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json'); tok.no_truncation()
    report=[]
    for panel in (0,1):
        fit,held=fixture(panel,np.random.default_rng(4805+panel),tok,128)
        counts=np.bincount(np.concatenate(fit),minlength=model.CONFIG['vocab'])
        report.append(describe_exposure(held,counts,tok))
    print(json.dumps(report,indent=2))
