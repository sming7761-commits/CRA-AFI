"""CPU-only paired stress test. No fitting. Positive counts refer to singleton decisions."""
from screen import np, noise, gate, write, z,w
from scipy.stats import beta
from math import sqrt
N=2048
states=[('H',1,0,0),('Bmin',2,.15,.15),('B',2,.40,.40),('Gmin',4,.15,.30),('G',4,.30,.60)]
def rules(R,U,L,X):
    l=L.shape[1];h=U.shape[1];r=R.shape[1];T=h+l
    p=sqrt(1/r+1/h);t=sqrt(1/r+1/T);q=sqrt(1/h+1/l)
    d=sqrt(p*p+4/l);u=2-l/T
    P=R.mean(1)-U.mean(1);Q=L.mean(1)-U.mean(1)
    A=P-l/T*Q;D=P-2*Q;W=Q+u*q*q/d**2*D
    C=R.mean(1)-(U.sum(1)+X.sum(1))/T
    b=(A>.15)&(Q>z*q);g=(D>z*d)&(W>.03)
    def final(T0,Z0,B0,G0,H0):
        return np.where(P>T0,(~H0)*1+(~B0)*2+(~G0)*4,np.where(Z0<.15-w*t,1,7))
    yield 'joint84',final(.070,C,b,g,b|g)
    yield 'fixed84',final(.070,A,b,g,b|g)
    yield 'old84',final(z*p,C,b,D>w*d,np.ones_like(b))
    yield 'NS84',gate(R,L,U,'NS',X)[0]

def run():
    rows=[]
    for i,law in enumerate(['gaussian','t5','exp','skew_mix']):
        for j,(state,truth,lo,hi) in enumerate(states):
            seed=76183000+100*i+j
            rng=np.random.default_rng(seed)
            raw=np.vstack([noise(rng,law,448) for _ in range(N)])
            rr=raw[:,:149];uu=raw[:,149:364]-hi;ee=raw[:,364:]
            ref=None
            for method,s in rules(rr,uu,ee-lo,ee-hi):
                hit=s==truth
                if ref is None:ref=hit
                counts=np.bincount(s,minlength=8)
                ex=int(sum((s&truth)==0))
                wrong=int(counts[[1,2,4]].sum()-sum(hit))
                rows.append(dict(law=law,state=state,method=method,seed=seed,n=N,correct=int(hit.sum()),wrong=wrong,ambiguous=counts[[3,5,6,7]].sum(),empty=counts[0],excluded=ex,healthy=counts[1],joint_only=sum(ref&~hit),control_only=sum(hit&~ref),ex_lo=beta.ppf(.025,ex,N-ex+1) if ex else 0,ex_hi=beta.ppf(.975,ex+1,N-ex)))
                assert hit.sum()+wrong+counts[[3,5,6,7,0]].sum()==N
    write('stress.csv',rows)
if __name__=='__main__':run()

