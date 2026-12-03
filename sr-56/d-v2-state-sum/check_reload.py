"""Two private CPU reloads of a fresh, synthetic reduced checkpoint. No corpus or saved probe artifacts."""
import json
from pathlib import Path
import sys
import tempfile

root=Path(__file__).resolve().parent/'job'
sys.path[:0]=[str(root),'/task']
import torch
import model
from nanotb.score import load_model, worker
from tokenizers import Tokenizer, decoders, models


def worker_fixture(p):
    tok=Tokenizer(models.BPE({chr(i):i for i in range(128)},[]))
    tok.decoder=decoders.Fuse(); tok.save(str(p/'tokenizer.json'))
    arg='{"color": "green"}'
    text='<|start_header_id|>assistant<|end_header_id|>\n<tool_call>\n{"name": "paint", "arguments": '+arg+'}\n</tool_call><|eot_id|>'
    path=p/'synthetic.jsonl'; path.write_text(json.dumps(dict(id='synthetic',text=text))+'\n')
    report=worker(str(root),str(p),str(path),0,1,None,device=torch.device('cpu'),max_window=48,stateless=True)
    assert report['sessions']==1 and report['tokens']==len(text) and report['bytes_args']==len(arg.encode())
    assert not report['roundtrip_failures'] and not report['offset_failures']
    assert report['causal']['checks'] and report['causal']['ok']
    assert not report['stateless']['skipped'] and report['stateless']['ok']
    return dict(tokens=report['tokens'],arg_bytes=report['bytes_args'],causal_max=report['causal']['max_diff'],
                stateless_max=report['stateless']['max_diff'])


def run():
    torch.set_num_threads(1); torch.manual_seed(5657)
    c=dict(model.CONFIG,vocab=128,bos_id=126,eos_id=127,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,
           rel_extent=16,sliding_window_size=16,seq_len=64)
    assert c['layers']==12 and Path(model.__file__).resolve()==root/'model.py'
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); (p/'config.json').write_text(json.dumps(dict(model=c)))
        net=model.Inkling2Mini(c); net.init_weights(5657); torch.save(net.state_dict(),p/'model.pt'); del net
        ids=torch.arange(1,25)[None,:]; other=ids.clone(); other[:,13:]+=37
        def test(load_inside):
            if not load_inside: m=load_model(str(root),tmp,'cpu')
            with torch.inference_mode():
                if load_inside: m=load_model(str(root),tmp,'cpu')
                m.eval(); a=m.logits(ids); b=m.logits(other); again=m.logits(ids)
                assert a.shape==(1,24,128) and torch.isfinite(a).all() and torch.equal(a,again) and torch.equal(a[:,:13],b[:,:13])
                assert not torch.equal(a[:,13:],b[:,13:]); return a.clone()
        worker_result=worker_fixture(p)
        baseline=test(False); result={'worker':worker_result,'load_outside':True}
        try:
            alt=test(True)
        except RuntimeError as exc:
            if 'Inference tensors do not track version counter' not in str(exc): raise
            result.update(load_inside=False,error=str(exc))
        else:
            assert torch.equal(alt,baseline); result.update(load_inside=True)
        print(json.dumps(result))


if __name__=='__main__': run()
