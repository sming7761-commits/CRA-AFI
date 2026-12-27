"""Allocation certificates for arbitrary positive reference and online budgets.
Rates in nats per total reading. All locations are free, variances are one.
Finite computations are floating-point diagnostics, not interval proofs.
"""
from scipy.special import ndtr
import numpy as np

def packing(intervals, floors, width):
    # Minimal mass for simultaneous hitting of expanded closed intervals.
    # Increment the cumulative mass at each ordered right endpoint.
    points=[]
    for (lo,hi),p in sorted(zip(intervals,floors),key=lambda item:item[0][1]):
        if not (lo<=hi and 0<=p<=1 and width>=0):raise ValueError('invalid inputs')
        deficit=p-sum(m for x,m in points if x+width>=lo)
        if deficit>0:points.append((hi,deficit))
    return sum(m for x,m in points),points

def minimum(intervals,floors):
    if len(intervals)!=len(floors): raise ValueError('unequal lengths')
    gaps=sorted({0}|{max(0,l-h) for l,_ in intervals for _,h in intervals})
    for gap in gaps:
        mass,points=packing(intervals,floors,gap)
        if mass<=1+1e-12:return gap,points
    raise ArithmeticError('roundoff at boundary')

def distance2(r,T,j,target,rival,bounds):
    # Project out common translation, then minimize over a closed severity range.
    w=np.array([r,j,T-j],float)
    if min(w)<0 or r<=0 or T<=0:raise ValueError('invalid count')
    def center(x):return np.asarray(x)-np.average(x,weights=w)
    a,b=center(target),center(rival)
    v=w@(b*b)
    scale=np.clip((w@(a*b))/v,*bounds) if v else bounds[0]
    return max(0,w@((a-scale*b)**2))

def surplus_bound(r,T,K,contrasts,multipliers,weights,caps,floors,index):
    """Upper bound on indexed singleton power. Each contrast is target
    minus a fixed rival mean vector, in noise SDs. The rival must obey its cap.
    All targets but index use lower floors. Multipliers and weights positive."""
    delta=np.asarray(contrasts,float)**2
    m,w,e,p=map(lambda arr:np.asarray(arr,float),(multipliers,weights,caps,floors))
    if not 0<=K<=T or not np.all(m>0) or not np.all(w>0): raise ValueError()
    j=np.arange(T-K+1)[:,None]
    a,l,h=delta.T
    dist=np.sqrt(r*a+j*l+(T-K-j)*h+K*np.maximum(l,h))
    d=np.where(dist==0,1,dist)
    x=d/2-np.log(m)/d
    F=np.where(dist==0,np.maximum(0,1-m),ndtr(x)-m*ndtr(x-d))
    return ((F@w).max()+w@(m*e-p))/w[index]+p[index]

def bias_ceiling(r,T,k,a=.4,g=.15):
    # Interior tangent rival. For other amplitudes check domain first.
    n=T-k
    R=a/(1/r+4/k+1/n)
    if not .15<=R*(2/k+1/n)<=1: raise ValueError('infeasible rival')
    s=2*T/(r+T)
    return surplus_bound(r,T,k,[[-g*s,g*(1-s),g*(2-s)],[R/r,-2*R/k,R/n]],
        [352,3.86],[1,.1],[.00027436,.05],[.32125,0],1)

H=(0,0,0);B=(0,-1,-1);G=(0,-1,-2)
pairs=[(H,G,(.15,1)),((0,-.4,-.4),G,(.15,1)),((0,-.3,-.6),B,(.15,2))]
if __name__=='__main__':
    from fractions import Fraction as F
    I=[(x,x) for x in [0,F(4,9),F(1,3)]]
    for p,k in [(F(1,3),0),(F(2,5),F(1,9)),(F(3,5),F(4,9))]:
        result=minimum(I,[p]*3)
        print(p,result);assert result[0]==k
    for k in range(77,84): print(k,bias_ceiling(149,299,k))

