"""Interval certificates for simultaneous singleton power targets. CPU, no simulation."""
from certificate import I,iv,Phi,pro,quant
sqrt=iv.sqrt
r,T=I(149),I(299)
z=quant('1.64485362','1.64485363','.95')
w=quant('1.95996398453','1.95996398455','.975')
m,a,g=map(I,('.15','.40','.30'))
gate,cut=I('.070'),I('.030')

def converse(K,goal):
    l=I(K);h=T-l;s=2*T/(r+T)
    L,b,c=I(352),I('.1'),I('3.86')
    R=a/(1/r+1/h+4/l)
    rival=R*(2/l+1/h)
    assert m<rival<I(1)
    assert abs(-a+R/r+rival+2*R/l)<I("1e-26") and abs(-a+R/r+2*rival-R/h)<I("1e-26")
    vals=[]
    for j in range(300-K):
        dh=m*sqrt(r*s*s+(T-j)*(2-s)**2+j*(1-s)**2)
        db=R*sqrt(1/r+(h-j)/h**2+4*(l+j)/l**2)
        v=c*I('.05')+(pro(dh,L)+b*pro(db,c)+L*I('.00027436')-I('.32125'))/b
        assert v<I(goal)
        vals.append(v)
    print('width',K,'bias upper',max(vals,key=lambda x:float(x.b)))

def construct(K,goal):
    l=I(K);h=T-l;v=l/T;u=2-v
    p=sqrt(1/r+1/h);t=sqrt(1/r+1/T);q=sqrt(1/h+1/l)
    d=sqrt(p*p+4/l);s=t*q/d;b=u*q*q/d**2
    rho=(1/r-1/h)/d**2
    assert rho>0 and rho*z*d+2*cut>gate and m+v*z*q>gate
    assert 2*s>t and (m-w*t-2*m)/t<(cut-m)/s
    F=Phi((-m-w*t)/t)
    assert F<I('.00027436') and F<I('.05')*Phi((cut-m)/s)
    assert I('.05')*(Phi(-cut/s)+Phi(-m/t))<I('.05')
    def pdf(x):return iv.exp(-x*x/2)/sqrt(2*iv.pi)
    y=m/t-w;sd=sqrt(p*p-t*t);k=(gate-t*y)/sd
    assert y<0
    H=Phi(y)-pdf(y)*sd/t*(pdf(k)-k*Phi(-k))
    # Bias: subtract a rectangle containing simultaneous exclusions.
    B=Phi(a/d-z)*Phi((b*a-cut)/s)-I('.05')*Phi((a-z*d-u*z*q)/t)
    # Gain: bound simultaneous exclusions via Q slices and one tail.
    bins=[z*q+I('.01')*i for i in range(11)]
    def tail(x):return Phi((u*g-z*d-u*x)/t)
    loss=tail(bins[-1])
    for lo,hi in zip(bins,bins[1:]):
        loss+=(Phi((hi-g)/q)-Phi((lo-g)/q))*tail(lo)
    G=Phi(g/q-z)*Phi((u*g-m)/t)-loss
    print("width",K,"lower H B G",*(float(x.a) for x in (H,B,G)))
    assert H>I('.32125') and B>I(goal) and G>I('.73625')
    return tuple(float(x.a) for x in (H,B,G))
if __name__=='__main__':
    for K,goal in enumerate(['.480','.484','.487','.490','.493','.49688','.500'],78):
        construct(K,goal)
        converse(K-1,goal)

