from pathlib import Path
import csv,os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[key]='1'
from functools import lru_cache
import numpy as np
from scipy.special import ndtr,owens_t
from scipy.stats import norm
from math import sqrt
here=Path(__file__).resolve().parent
# CRA-OD score and noise routines by the same authors
@lru_cache(None)
def critical(n,kind):
    """Exact integer signed-score tails via packed generating polynomial."""
    i=np.arange(1,n+1)
    weights={'Sign':np.ones(n,int),'Wilcoxon':i,
             'NS':np.rint(100*norm.ppf(.5+i/(2*(n+1)))).astype(int)}[kind]
    bits=(n//8+1)*8
    poly=1
    for w in weights:
        poly+=poly<<(int(w)*bits)
    k=int(weights.sum())
    counts=poly.to_bytes((k+1)*(bits//8),'little')
    stride=bits//8
    total=0
    cut={}
    for j in range(k,-1,-1):
        total+=int.from_bytes(counts[stride*j:stride*(j+1)],'little')
        for den in (20,40):
            if total*den>(1<<n) and den not in cut:cut[den]=j+1
    assert total==1<<n and np.all(weights>0)
    return weights,cut

def test(x,kind):
    # positive-shift rejections at .05 and .025
    n=x.shape[1]
    assert n and np.all(x!=0.)
    if kind=='Sign':
        t=(x>0).sum(1)
    else:
        idx=np.argsort(abs(x),axis=1)
        pos=np.take_along_axis(x>0,idx,axis=1)
        assert np.all(np.diff(np.take_along_axis(abs(x),idx,axis=1),axis=1)>0)
        t=pos@critical(n,kind)[0]
    cut=critical(n,kind)[1]
    return t>=cut[20],t>=cut[40]

def ztest(x,var):
    return tuple(x>=norm.isf(1/d)*np.sqrt(var) for d in (20,40))
def noise(rng,law,n):
    """Use the same draw order and binary64 constants as the CRA-FI noise laws."""
    if law == "gaussian":
        return rng.normal(size=n)
    if law == "t5":
        return rng.standard_t(5,n)*np.sqrt(.6)
    if law == "exp":
        return rng.exponential(size=n)-1.
    if law != "skew_mix":
        raise ValueError(law)
    left = rng.random(n) < .85
    low, high = rng.normal(-.35,.6,n), rng.normal(1.98333333333333,.6,n)
    return np.where(left,low,high)/np.sqrt(.36+.85*.35**2+.15*1.98333333333333**2)

# CRA-AFI
M=448
z,w=norm.isf([.05,.025])
def bv(x,y,rho):
    # P(X<=x,Y<=y). Exact-zero cases via Owen's T special value.
    x,y,rho=np.broadcast_arrays(x,y,rho)
    s=np.sqrt(1-rho*rho)
    with np.errstate(divide='ignore',invalid='ignore'):
        v=(ndtr(x)+ndtr(y))*.5-owens_t(x,(y/x-rho)/s)-owens_t(y,(x/y-rho)/s)-.5*(x*y<0)
    v=np.where(x==0,.5*ndtr(y)+owens_t(y,rho/s),v)
    return np.where(y==0,.5*ndtr(x)+owens_t(x,rho/s),v)
def write(name,rows):
    with (here/name).open('w',newline='') as f:
        a=csv.DictWriter(f,fieldnames=rows[0]);a.writeheader();a.writerows(rows)

def gate(R,L,H,kind,extra):
    # Potential outcomes share innovations across the two inputs. In deployment
    # only the branch selected by pilot is observed. No truth reaches this function.
    n,r=R.shape;l=L.shape[1];h=H.shape[1];p=min(r,h)
    pilot=ztest(R.mean(1)-H.mean(1),1/r+1/h)[0] if kind=='Z' else test(R[:,:p]-H[:,:p],kind)[0]
    mask=np.full(n,7,dtype=int)
    if pilot.any():
        if kind=='Z':
            x,y,v=map(lambda A:A[pilot].mean(1),(R,L,H))
            q=ztest(y-v,1/l+1/h)[1];d=ztest(x-2*y+v,1/r+4/l+1/h)[1]
        else:
            k=min(l,h);m=min(r,l//2,h)
            q=test(L[pilot,:k]-H[pilot,:k],kind)[1]
            d=test(R[pilot,:m]+H[pilot,:m]-L[pilot,:2*m:2]-L[pilot,1:2*m:2],kind)[1]
        mask[pilot]=2*(~q)+4*(~d)
    if (~pilot).any():
        a=R[~pilot]
        online=np.column_stack((extra[~pilot],H[~pilot]))
        u=min(r,l+h)
        clear=ztest(.15-a.mean(1)+online.mean(1),1/r+1/(l+h))[1] if kind=='Z' else test(.15-a[:,:u]+online[:,:u],kind)[1]
        mask[~pilot]=np.where(clear,1,7)
    return mask,l*pilot
