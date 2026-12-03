"""Measure uncapped primary target weights and argument UTF-8 bytes on TRAIN."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('area',HERE.parent/'data-v2-row-area/run.py');area=importlib.util.module_from_spec(spec);spec.loader.exec_module(area);t=area.t


def lut(a,frac):
    anneal_min=a.anneal_min;dead=float(a.anneal_min_dead) if float(a.anneal_min_dead)>=0 else .25;src=max(.5,float(anneal_min))
    def interp(lo):
        if frac<=a.anneal_start:return 1.
        p=min(1.,max(0.,(frac-a.anneal_start)/max(1e-6,1.-a.anneal_start)))
        return 1.-(1.-lo)*p
    cal=min(1.,max(0.,(frac-a.stage2_end)/.20));af,ad,asrc=interp(anneal_min),interp(dead),interp(src)
    return np.array([ad*a.w_tool,af*a.w_sys,af*a.w_user,ad*a.w_think,af*a.w_reply,af*a.w_tc_shell,(1.-cal)*a.w_args_synth+cal*a.w_args,(1.-cal)*a.w_args_copy+cal*a.w_args,asrc*a.w_copy_src],dtype=np.float64)


def run_panel(a,native,extra,ranks,**kwargs):
    T=a.seq_len;tok,ids,cats,offs,hs,_=native.prepare(**kwargs);assert t.probe_corpus_adaptation(cats,offs,a)[1:]==(a.w_tc_shell,a.w_reply,a.anneal_min)
    bins=t.build_eval_aligned_bins(offs,T,one_win_per_sess=bool(a.one_win_per_sess),sess_hashes=hs,epoch=0,ctx_warmup=a.ctx_warmup,win_jitter=bool(a.win_jitter),adaptive_multi_win=bool(a.adaptive_multi_win));info=t.ES.auto_discover_subsets('/data/train');tag=t.ToolArgsTokenTagger(tok);blen=np.asarray(tok.pb_lens,dtype=np.int64);assert len(blen)>=tok.vocab_size
    luts={name:lut(a,frac) for name,frac in [('pre_anneal',.50),('extra_end',a.extra_anneal_end),('final',1.0)]}
    def row(v,c,e):
        tgt,cat,ok=t.build_dense_targets(v[None,:],c[None,:],e[None,:],tok.eos_id);yt=tgt[ok];ct=cat[ok].astype(np.int64);arg=np.isin(ct,[6,7]);synth=ct==6;copy=ct==7;ab=int(blen[yt[arg]].sum())
        assert ab==sum(len(tok.pb[int(i)]) for i in yt[arg])
        r=Counter(rows=1,valid=int(ok.sum()),args=int(arg.sum()),synth_args=int(synth.sum()),copy_args=int(copy.sum()),arg_bytes=ab,valid_bytes=int(blen[yt].sum()))
        for k,w in luts.items():
            wv=w[ct];r[k+'_total_weight']+=float(wv.sum());r[k+'_arg_weight']+=float(wv[arg].sum())
        return r
    nr=sum((row(*t.assemble_and_tag_bin_fast(ids,cats,b,T,tok.bos_id,tok.eos_id)) for b in bins),Counter());er=Counter()
    for rank in ranks:
        for w in range(2):
            g=Counter();obs=extra.measure(info,tok,tag,rank,T,w,lambda *xs:g.update(row(*xs)));assert obs['args']==g['args'] and obs['valid']==g['valid'];er.update(g)
    def view(c):
        d=dict(c);n=d['rows']
        for k in ('pre_anneal','extra_end','final'):d[k+'_arg_weight_share']=d[k+'_arg_weight']/d[k+'_total_weight'];d[k+'_arg_weight_per_row']=d[k+'_arg_weight']/n;d[k+'_total_weight_per_row']=d[k+'_total_weight']/n
        d['arg_bytes_per_row']=d['arg_bytes']/n;d['args_per_row']=d['args']/n;d['bytes_per_arg_token']=d['arg_bytes']/d['args'];d['copy_fraction_of_args']=d['copy_args']/d['args'];return d
    nv,ev=view(nr),view(er)
    ratio={k:ev[k]/nv[k] for k in ('args_per_row','arg_bytes_per_row','bytes_per_arg_token','pre_anneal_arg_weight_per_row','pre_anneal_total_weight_per_row','pre_anneal_arg_weight_share','extra_end_arg_weight_per_row','extra_end_arg_weight_share')}
    return dict(native=nv,extra=ev,extra_to_native=ratio)


def main():
    with patch.object(sys,'argv',['train.py','--data','/data/train','--out','unused']):a=t.parse()
    native=area.load('data-native-pack-modes');extra=area.load('data-extra-packed-density')
    a0=json.loads((HERE.parent/'data-v2-mtp-coverage/results.json').read_text());a1=json.loads((HERE.parent/'data-v2-mtp-replication/results.json').read_text())
    p0=run_panel(a,native,extra,range(4));p1=run_panel(a,native,extra,range(4,8),seed=4949,exclude_seed=4917)
    for got,ref in [(p0,a0),(p1,a1)]:assert (got['native']['rows'],got['native']['args'],got['extra']['rows'],got['extra']['args'])==(ref['native']['rows'],ref['native']['args'],ref['extra']['rows'],ref['extra']['args'])
    print(json.dumps(dict(panel0=p0,panel1=p1,same_direction={k:(p0['extra_to_native'][k]-1)*(p1['extra_to_native'][k]-1)>0 for k in p0['extra_to_native']},scope='Two nonoverlapping uniform native TRAIN session samples; extra prefixes from same source files, not repo-disjoint. Exact primary build_dense_targets, piece UTF-8 byte lengths, and stock run_step category weights at fixed t_frac checkpoints. Primary CE has no 3072 cap; does not measure loss, gradient norms, realized streaming mix, or Dev BPB.'),indent=2))

if __name__=='__main__':main()
