"""One-event lower bound for a continuous unit-variance counterexample."""
from certificate import I,iv,quant
t=iv.sqrt(I(1)/149+I(1)/299)
c=I('.15')-quant('1.95996398453','1.95996398455','.975')*t
delta=I('.001')
for b,p,bound,prob in [('.15','.00028','-.04789','.0531168'),('.30','.00008','-.07193','.0165957')]:
    p=I(p)
    d=iv.sqrt((1-delta**2/3)/(p*(1-p)))
    assert I(b)-d/221+2*delta<I('.070')
    assert I(b)-d/299+2*delta<I(bound)<c
    event=215*p*(1-p)**447
    assert event>I(prob)
    print(b,event)

