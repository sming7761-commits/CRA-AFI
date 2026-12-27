"""Deterministic interval check of the Gaussian separation; no Monte Carlo."""
from mpmath import iv
iv.dps=32
I=iv.mpf
def Phi(x):
    if x < -8:return I([0,'1e-15']) # Mills bound
    if x > 8:return I(['0.999999999999999',1])
    t=x*x
    assert t<65
    # Phi(x)=1/2+x phi(x) sum_{n>=0} t^n/(2n+1)!!
    # At n=159, all following ratios are < 1/4.
    term=s=I(1)
    for n in range(1,160):
        term=term*t/(2*n+1)
        s=s+term
    return I('.5')+x*iv.exp(-t/2)/iv.sqrt(2*iv.pi)*(s+I([0,1])*term/3)
def pro(d,c):
    if d==0:return I(0)
    a=d/2-iv.log(c)/d
    return Phi(a)-c*Phi(a-d)
def quant(lo,hi,p):
    assert Phi(I(lo))<I(p)<Phi(I(hi))
    return I([lo,hi])
if __name__=='__main__':
    A=I('.15');B=I('.30');beta=I('.21');k=I('3.16');lam=I(320)
    vals=[pro(A*iv.sqrt(448-j),lam)+beta*pro(B*iv.sqrt(j),k) for j in range(449)]
    assert all(v<I('.34541') for v in vals)
    assert all(vals[j]<vals[57] for j in range(449) if j!=57)
    print('fixed maximum',57,vals[57])
    z=quant('1.64485362','1.64485363','.95')
    w=quant('1.95996398','1.95996399','.975')
    p=iv.sqrt(I(2)/149);t=iv.sqrt(I(1)/149+I(1)/299)
    q=iv.sqrt(I(1)/149+I(1)/150);d=iv.sqrt(p*p+I(4)/150)
    hmin=Phi(A/t-w)-Phi((A-w*t-z*p)/iv.sqrt(p*p-t*t))
    # D and P are independent under G because r=h.
    gmin=Phi(B/q-w)-Phi(z-2*B/p)-I('.025')*Phi((2*B-w*(d+2*q))/p)
    wrong=Phi(-A/t-w)
    print('lower H, lower G, upper false health',hmin,gmin,wrong)
    assert hmin>I('.32') and gmin>I('.73') and wrong<I('.00028')
    eps=(I('.32')+beta*(I('.73')-k*I('.05'))-I('.34541'))/lam
    print('fixed lower bound',eps)
    assert eps>I('.0002959')

