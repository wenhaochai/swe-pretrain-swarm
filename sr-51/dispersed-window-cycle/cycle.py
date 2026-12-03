"""Visit the same grid without always moving to the adjacent half-window."""
from functools import lru_cache
from math import gcd

@lru_cache(maxsize=4096)
def stride(n):
    # Integer approximation to 1/phi^2. Select the first coprime at or above it.
    k=max(1,(382*n+500)//1000)
    while gcd(k,n)!=1:k+=1
    return k

def test():
    for n in range(2,513):
        k=stride(n);start=12345%n;assert 1<=k<n and sorted((start+i*k)%n for i in range(n))==list(range(n))
    assert stride(13)==5
