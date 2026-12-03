"""Compare packed T32K argument bytes and primary weights across discovered extra subsets."""
from collections import Counter
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('mass',HERE.parent/'data-v2-primary-arg-mass/run.py');mass=importlib.util.module_from_spec(spec);spec.loader.exec_module(mass);t=mass.t


def collect_subset(a,info,tok,tag,sub,rank,nwins=12):
    es=t.ES;s=es.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,subsets=sub,discovered_info=info,target_T=a.seq_len,n_workers=1);sched={}
    def capture(*,args,**kwargs):
        i,sc=args;sched[i]=sc;return SimpleNamespace(start=lambda:None)
    with patch.object(es.threading,'Thread',capture):assert s.start()
    assert sched=={0:[sub]}
    T=a.seq_len;blen=np.asarray(tok.pb_lens,dtype=np.int64);wpre=mass.lut(a,.50);wend=mass.lut(a,a.extra_anneal_end);c=Counter()
    class Sink:
        maxlen=40
        def __len__(self):return 0
        def append(self,w):
            ids,cat_in,elig=w;assert len(ids)==len(cat_in)==len(elig)==T
            tgt,cat,ok=t.build_dense_targets(ids[None,:],cat_in[None,:],elig[None,:],tok.eos_id);yt=tgt[ok];ct=cat[ok].astype(np.int64);arg=np.isin(ct,[6,7]);wp=wpre[ct];we=wend[ct]
            c.update(rows=1,valid=int(ok.sum()),args=int(arg.sum()),copy_args=int((ct==7).sum()),arg_bytes=int(blen[yt[arg]].sum()),valid_bytes=int(blen[yt].sum()),pre_total_weight=float(wp.sum()),pre_arg_weight=float(wp[arg].sum()),end_total_weight=float(we.sum()),end_arg_weight=float(we[arg].sum()))
            if c['rows']==nwins:s._stop_evt.set()
    s._win_q=Sink();s._producer_loop(0,sched[0]);assert s.wins_produced==c['rows']==nwins
    c.update(docs_read=s.docs_read,docs_kept=s.docs_kept);return c


def summarize(c):
    d=dict(c);n=d['rows']
    return dict(**d,args_per_row=d['args']/n,arg_bytes_per_row=d['arg_bytes']/n,pre_arg_weight_per_row=d['pre_arg_weight']/n,pre_arg_weight_share=d['pre_arg_weight']/d['pre_total_weight'],end_arg_weight_share=d['end_arg_weight']/d['end_total_weight'],copy_fraction_of_args=d['copy_args']/d['args'],kept_per_read=d['docs_kept']/d['docs_read'],docs_read_per_row=d['docs_read']/n)


def main():
    with patch.object(sys,'argv',['train.py','--data','/data/train','--out','unused']):a=t.parse()
    root='/data/train';info=t.ES.auto_discover_subsets(root);subs=[sub for sub,_ in info['weights']];assert len(subs)>=2
    ids,offs=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,offs,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);panels={}
    for label,ranks in [('ranks_0_3',range(4)),('ranks_4_7',range(4,8))]:
        panels[label]={sub:summarize(sum((collect_subset(a,info,tok,tag,sub,r) for r in ranks),Counter())) for sub in subs}
    order0=sorted(subs,key=lambda s:panels['ranks_0_3'][s]['arg_bytes_per_row'],reverse=True)
    order1=sorted(subs,key=lambda s:panels['ranks_4_7'][s]['arg_bytes_per_row'],reverse=True)
    prev=json.loads((mass.HERE/'results.json').read_text())
    native_ref={k:prev[p]['native']['arg_bytes_per_row'] for k,p in [('ranks_0_3','panel0'),('ranks_4_7','panel1')]}
    print(json.dumps(dict(discovered_weights=dict(info['weights']),lang_sorted=sorted(info['lang_sorted']),strip_stub=sorted(info['strip_stub']),panels=panels,order_by_arg_bytes=dict(ranks_0_3=order0,ranks_4_7=order1,exact_match=order0==order1),native_panel_arg_bytes_per_row=native_ref,scope='TRAIN extra subsets discovered at runtime; two disjoint rank groups (0..3 vs 4..7, 12 packed T32K windows/rank/subset = 48 rows/subset/panel) from strided lines of same subset files, not repo-disjoint. Exact primary targets, UTF-8 piece bytes, and stock category weights; not loss or Dev BPB.'),indent=2))

if __name__=='__main__':main()
