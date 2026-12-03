"""Cross primary and extra prefix blocks through the original data_ref discovery logic."""
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('extra',HERE.parent/'data-ref-v1-15m/recipe/extra_stream.py')
es=importlib.util.module_from_spec(spec);spec.loader.exec_module(es)
ROOT=Path('/data/train');K=4


def brief(info):
    return dict(weights=dict(info['weights']),lang_sorted=sorted(info['lang_sorted']),strip_stub=sorted(info['strip_stub']),filters=[info[k] for k in ('require_res1','require_think','require_tool_call')])


def distance(a,b):
    a=a['weights'];b=b['weights'];sa=sum(a.values());sb=sum(b.values());assert sa and sb
    keys=a.keys()|b.keys()
    return dict(jaccard=len(a.keys()&b.keys())/len(keys),tv=.5*sum(abs(a.get(k,0)/sa-b.get(k,0)/sb) for k in sorted(keys)))


def main():
    baseline=brief(es.auto_discover_subsets(str(ROOT)));raw_sample=es._sample_gz_lines;cache={};cells={}
    for i in range(K):
        for j in range(K):
            def sample(path,n):
                if path not in cache:
                    cache[path]=raw_sample(path,K*n);assert len(cache[path])==K*n,path
                block=i if Path(path).parent==ROOT else j
                return cache[path][block*n:(block+1)*n]
            with patch.object(es,'_sample_gz_lines',sample):
                cells[i,j]=brief(es.auto_discover_subsets(str(ROOT)))
    assert cells[0,0]==baseline
    def summarize(pairs):
        ds=[distance(cells[a],cells[b]) for a,b in pairs];return dict(pairs=len(ds),mean_tv=sum(d['tv'] for d in ds)/len(ds),max_tv=max(d['tv'] for d in ds),min_jaccard=min(d['jaccard'] for d in ds))
    pairs=[(u,v) for u in range(K) for v in range(u+1,K)]
    axes={'primary_only':summarize([((u,j),(v,j)) for u,v in pairs for j in range(K)]),'extra_only':summarize([((i,u),(i,v)) for u,v in pairs for i in range(K)])}
    result=dict(axes=axes,cells={f'{i},{j}':v for (i,j),v in cells.items()},primary_rows=48*K,extra_rows_per_source=24*K,extra_sources_scanned=len(cache)-1,scope='Adjacent early file blocks, not independent random corpus samples. Normalized schedule weights only, not realized producer or GPU mixture.')
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(axes,flush=True)

if __name__=='__main__':main()
