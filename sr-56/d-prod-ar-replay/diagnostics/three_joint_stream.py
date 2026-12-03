"""Stream row-local scratch; contrast chunk-local and stock-sized query reductions."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from three_ordered_probe import ar,torch
from three_joint_kernel import _reduce_partial


def backward(ctx,dys,lane,cap,evidence):
    p,q,_,r,pr,_,*blocks=ctx.saved_tensors; assert ctx.nq==3 and not ctx.fuse_ln
    n,d=p.shape; k=len(blocks); assert 0<cap<n and cap%8==0
    bd=ar._pick_block_d(d); scale=d**-.5; opts=dict(num_warps=ar._pick_warps(bd))
    def tmp(*shape): return torch.empty(shape,dtype=torch.float32,device=p.device)
    vs=tmp(k+1,3,cap,d); cs=tmp(3,cap); dq=tmp(3,cap//8,d); group=tmp(3,d).zero_(); total=torch.zeros_like(group); chunked=torch.zeros_like(group)
    dp=torch.empty_like(p); db=[torch.empty_like(b) for b in blocks]; sep=torch.empty_like(dp); lengths=[]; ct=0
    for start in range(0,n,cap):
        length=min(cap,n-start); sl=slice(start,start+length); lengths.append(length); tiles=(length+7)//8
        inputs=ar._pad_block_ptrs([b[sl] for b in blocks],p[sl])
        # Poison stale rows and CTAs; no zero padding is needed on the ragged final launch.
        for v in (vs,cs,dq): v.fill_(float('nan'))
        for i in range(3):
            outputs=ar._pad_block_ptrs([v[i] for v in vs[1:]],vs[0,i]); g=dys[i][sl].contiguous()
            lane[(tiles,)](g,p[sl],q[i],p[sl],*inputs,r[sl],pr[i,sl],r[sl],vs[0,i],dq[i],cs[i],*outputs,
                           d,d,d,k+1,d,d,length,d,scale,NB=k,FUSE_LN=False,BLOCK_D=bd,ROWS_PER_CTA=8,
                           STATE_TILES=True,PARTIAL_MODE=2,**opts)
        # The grid size is the valid row count; the lane stride remains cap even on the last launch.
        for shared,dest in [(False,sep),(True,dp)]: _reduce_partial[(length,)](vs[0],cs,p[sl],r[sl],dest[sl],cap,d,k,bd,shared,**opts)
        for j,v in enumerate(vs[1:]): db[j][sl]=((v[0,:length]+v[1,:length])+v[2,:length]).to(db[j].dtype)
        chunked+=dq[:,:tiles].sum(1)
        for t in range(tiles):
            group+=dq[:,t]; ct+=1
            if ct%16==0: total+=group; group.zero_()
    if ct%16: total+=group
    evidence.update(separate=sep,chunk_query=(chunked*scale).to(q.dtype),lengths=lengths,
                    workspace_bytes=sum(x.numel()*x.element_size() for x in (vs,cs,dq,group,total,chunked)))
    return dp,(total*scale).to(q.dtype),None,None,None,*db
