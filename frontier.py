"""Continuous allocation certificate. Run python -B frontier.py (CPU, mpmath)."""
from certificate import I, iv, Phi, pro, quant

L, K, B, X = map(I, ('345','3.57','.217','.118'))
M=I(448)
A,G=I('.15'),I('.30')
def left(j):
    return pro(A*iv.sqrt(M-j),L)
def right(j):
    return B*pro(G*iv.sqrt(M*X**2+(1-2*X)*j),K)
def prove(cap):
    # Decreasing first term and increasing second term. All split points dyadic.
    stack=[(I(0),M,left(I(0)),right(M),0)]
    cells=0
    while stack:
        a,b,u,v,n=stack.pop()
        if u+v < cap:
            cells+=1
            continue
        if n>32:raise ArithmeticError((a,b,u+v))
        m=(a+b)/2
        stack.extend([(a,m,u,right(m),n+1),(m,b,left(m),v,n+1)])
    return cells
if __name__=='__main__':
    cap=I('.32')+B*(I('.6555')-K*I('.05'))-L*I('.00028')
    print('cap',cap, 'certified cells',prove(cap))
    z=quant('1.64485362','1.64485363','.95')
    w=quant('1.95996398','1.95996399','.975')
    p=iv.sqrt(I(2)/149);t=iv.sqrt(I(1)/149+I(1)/299)
    q=iv.sqrt(I(1)/149+I(1)/150);d=iv.sqrt(p*p+I(4)/150)
    h=Phi(A/t-w)-Phi((A-w*t-z*p)/iv.sqrt(p*p-t*t))
    v=Phi(G/q-w)-Phi(z-2*G/p)-I('.025')*Phi((2*G-w*(d+2*q))/p)
    f=Phi(-A/t-w)
    assert h>I('.32125') and v>I('.73625') and f<I('.00027436')
    print(h,v,f)
    for e in ['.00027436','.00028','.00030','.00032','.00033']:
        upper=K*I('.05')+(cap+L*I(e)-I('.32'))/B
        print(e,upper,v-upper)
        assert upper<I('.73625')

    # A change of budget with severities held fixed. The same support
    # weights suffice to exclude every preallocated 463-reading policy.
    print('matched powers: minimum open-loop false-health risk at 448',
          (I('.32125')+B*(I('.73625')-K*I('.05'))-cap)/L)
    M=I(463)
    budget_cap=I('.32125')+B*(I('.73625')-K*I('.05'))-L*I('.00027436')
    print('463 readings, certified cells',prove(budget_cap),'threshold',budget_cap)
