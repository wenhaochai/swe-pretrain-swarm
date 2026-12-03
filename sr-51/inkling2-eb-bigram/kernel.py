"""SM90 fused sparse additive readout adapted from the stock asymmetric CE source.

Prototype only; no GPU speed or execution claim from offline compilation.
`source` is the parent kernel body; names below are checked for exact agreement.
Extra ABI parameters (after bias): left[N]:int64, labels[V,32]:int32, bonus[V,32]:float32.
Positive bonus slots are unique; zero slots may repeat and are never written.
"""


def build(source):
    def sub(old,new):
        nonlocal source
        if source.count(old)!=1:raise ValueError('unexpected donor kernel: '+old[:48])
        source=source.replace(old,new)
    sub('    const float* __restrict__ bias,','''    const float* __restrict__ bias,
    const int64_t* __restrict__ left,
    const int* __restrict__ labels,
    const float* __restrict__ bonuses,''')
    # Read the base probability of the patched tokens from the original logits.
    # The ordinary per-vector gradient pass stays unchanged, except for new LSE.
    sub('    const float lse = block_m + __logf(block_d);', '''    const float base_lse = block_m + __logf(block_d);
    __shared__ float es_lse, es_t, es_c;
    int eid = 0;
    float eb = 0.f, es = 0.f, ez = 0.f;
    if (warp_id == 0) {
        const int64_t off = left[row] * 32 + lane_id;
        eid = labels[off];
        eb = bonuses[off];
        float extra = 0.f;
        if (eb > 0.f) {
            float raw = __bfloat162float((eid < SMEM_ELEMS) ? smem[eid] : row_ptr[eid]);
            es = sig23(raw);
            ez = 23.f*es + bias[eid];
            extra = __expf(ez-base_lse)*expm1f(eb);
        }
        float bt = (eid == tgt_i) ? eb : 0.f;
        float bc = (eid == conj_i) ? eb : 0.f;
        #pragma unroll
        for (int off=16;off>0;off>>=1) {
            extra += __shfl_down_sync(0xffffffff,extra,off);
            bt += __shfl_down_sync(0xffffffff,bt,off);
            bc += __shfl_down_sync(0xffffffff,bc,off);
        }
        if (lane_id == 0) { es_lse = base_lse + log1pf(extra); es_t = bt; es_c = bc; }
    }
    __syncthreads();
    const float lse = es_lse;''')
    sub('float nll_t = lse - z23(z_t, bias[tgt_i]);','float nll_t = lse - z23(z_t, bias[tgt_i]) - es_t;')
    sub('(lse - z23(z_c, bias[conj_i]))','(lse - z23(z_c, bias[conj_i]) - es_c)')
    # Reconstruct corrected gradient in FP32, NOT by adding to rounded BF16.
    sub('            *reinterpret_cast<U4BF16*>(&row_ptr[idx]) = out_u;\n        }\n    }\n}', '''            *reinterpret_cast<U4BF16*>(&row_ptr[idx]) = out_u;
        }
    }
    __syncthreads();
    if (warp_id==0 && eb>0.f) {
        float g = scale*__expf(ez + eb - lse) - ((eid==tgt_i)?tgt_sub:0.f) - ((eid==conj_i)?conj_sub:0.f);
        row_ptr[eid] = __float2bfloat16_rn(g*(23.f/7.5f)*es*(1.f-es));
    }
}''')
    return source
