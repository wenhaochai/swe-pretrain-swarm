"""Test grouped vs dense slope fitting on actual scratch-model logits."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'inkling2-output-length-bias')]
from grouped import LengthFit
from probe_length import S, targets, bpb, torch, fit


def compare(x,y,pb,scale):
    a=LengthFit(pb); start=perf_counter()
    for i in range(0,len(y),64): a.add(x[i:i+64],y[i:i+64],scale)
    slope=a.solve(); tg=perf_counter()-start
    b=LengthFit(pb); b.add(x,y,scale); assert abs(b.solve()-slope)<=1e-6
    start=perf_counter(); ref=fit(x*scale,a.feature,y,-1.,1.); td=perf_counter()-start
    assert abs(ref-slope)<=1e-6,(ref,slope)
    return a,slope,ref,tg,td


def run(seed):
    x=torch.tensor([[10000.,-10000.,0.],[-10000.,0.,10000.]],dtype=torch.float64)
    compare(x,torch.tensor([1,1]),torch.tensor([0,1,3]),1.)
    data=S.build_windows(independent_panel=True)
    def report(net,data):
        net.eval(); pb=data['pb_lens']; x,y,_=targets(net,data['cal'],pb)
        scale=fit(0.,x,y,.5,2.); a,s,ref,tg,td=compare(x,y,pb,scale)
        z,t,m=targets(net,data['test'],pb)
        grouped=bpb((z*scale+s*a.feature,t,m),1.); dense=bpb((z*scale+ref*a.feature,t,m),1.)
        assert abs(grouped-dense)<=1e-7
        print(f'seed={seed} scale={scale:.8f} slope={s:.8f} dense_slope={ref:.8f} groups={len(a.values)} cal_rows={len(y)} rows={len(t)} bytes={m} bpb={grouped:.8f} dense_bpb={dense:.8f} retained={a.retained_bytes()} dense_logits={x.numel()*x.element_size()} grouped_s={tg:.4f} dense_s={td:.4f}',flush=True)
    S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=(83,149),required=True)
    run(ap.parse_args().seed)
