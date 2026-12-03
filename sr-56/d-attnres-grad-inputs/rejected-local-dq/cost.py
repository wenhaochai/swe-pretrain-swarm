"""Logical memory references, not transactions or measured HBM traffic. S2 per call/rank."""
from math import ceil
n,d,bn,nb = 32768,1024,8,4
for nq in (3,1):
    state_bytes_per_element = nb*2 + (2 if nq==3 else 4)
    # Two reads per state/partial and gout; one write per state/partial grad.
    main = n*d*(3*state_bytes_per_element + 2*4*nq)
    for t in (16,4):
        size = ceil(n/(bn*t))*nq*d*4
        stock, local = (2*t-1)*size,size
        print('NQ',nq,'TILES',t,'MiB: common state+G',main/2**20,'stock dQpart updates',stock/2**20,'local dQpart updates',local/2**20,'final reduction input (both)',size/2**20,'saved', (stock-local)/2**20,'saved percent of modeled stock total',round(100*(stock-local)/(main+stock+size),2))
