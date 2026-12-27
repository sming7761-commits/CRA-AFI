"""Final CPU study. Gaussian integrals, no fitting or Monte Carlo.
Run python -B final_study.py beside screen.py.
All error arguments are for independent unit Gaussian innovations.
"""
import csv
from screen import np, bv, norm, ndtr, z, w, write
from allocation import bias_ceiling, distance2,pairs
EPS=.00027436
Z=norm.isf(EPS)
# bv from screen uses Owen's T; complements may have roundoff at tiny probabilities.
def prob(r,T,l,kind,state='H',sev=0.,scale=1.):
    h=T-l; v=l/T; u=2-v
    p=np.sqrt(1/r+1/h); t=np.sqrt(1/r+1/T); q=np.sqrt(1/l+1/h)
    d=np.sqrt(p*p+4/l); s=t*q/d; b=u*q*q/d**2; rho=(1/r-1/h)/d**2
    m=.15*scale; cut=.03*scale; c=m-w*t
    gate=(.075 if kind=='ML' else .07)*scale
    a=sev if state=='B' else 0.;g=sev if state=='G' else 0.
    A=a+u*g; P=a+2*g; W=g+b*a
    assert c<m and np.all(z*q>cut) and np.all(z*d+u*z*q>m)
    # Marginal flags and their simultaneous occurrence, using Q and D.
    eB=ndtr((A-m)/t)*ndtr(g/q-z)
    eG=ndtr(a/d-z)*ndtr((W-cut)/s)
    both=bv(g/q-z,a/d-z,-u*q/d)
    if kind=='fixed':
        # Most powerful directional test against minimum gain, plus bias guard.
        f=m+s*norm.ppf(np.minimum(EPS,.05*ndtr((cut-m)/s)))
        assert np.all(f<=cut)
        clear=bv((c-A)/t,(f-W)/s,u*s/t)
    else:
        assert rho>0 and gate<m
        if rho*z*d+2*cut<gate:
            # Subtract the missed wedge on the D,W plane.
            nodes,weights=np.polynomial.legendre.leggauss(24)
            half=((gate-2*cut)/rho-z*d)/2
            for x,y in zip(nodes,weights):
                D=z*d+half*(x+1)
                eG=eG-y*half/d*norm.pdf((D-a)/d)*(ndtr(((gate-rho*D)/2-W)/s)-ndtr((cut-W)/s))
        else:assert rho*z*d+2*cut>=gate
        if kind=='matched':
            clear=bv((c-A)/t,(gate-P)/p,t/p)
        else:clear=bv((c-P)/t,(gate-P)/p,t/p)
    B=eG-both;G=eB-both
    correct={'H':clear,'B':B,'G':G}[state]
    wrong=clear+B+G-correct
    out=[correct,wrong,wrong+both,clear,1-clear-B-G-both,both]
    assert min(np.min(x) for x in out)>-1e-12
    return [np.maximum(x,0.) for x in out]

def summary(r,T,l,kind,scale=1.):
    return np.array([prob(r,T,l,kind,state,x*scale,scale)[i] for state,x,i in
       [('H',0,0),('B',.4,0),('G',.3,0),('G',.15,3),('B',.15,0)]])
def row(r,T,l,kind,scale=1.,mode='physical'):
    h,b,g,f,weak=summary(r,T,l,kind,scale)
    # Sufficient risk tests. The matched control is descriptive.
    m=.15*scale;t=np.sqrt(1/r+1/T);q=np.sqrt(1/l+1/(T-l));u=2-l/T
    s=t*q/np.sqrt(t*t+u*u*q*q);cut=.03*scale
    if kind in ('ML','joint'):
        assert 2*s>t and ndtr(-m/t-w)<.05*ndtr((cut-m)/s) and -m/t-w<(cut-m)/s
    valid=kind!='matched' and (kind=='fixed' or ndtr(-m/t-w)<=EPS)
    return dict(risk_bounds_met=valid,all_targets_met=bool(valid and h>=.32125 and b>=.5 and g>=.73625),M=r+T,r=r,mode=mode,scale=scale,method=kind,low=int(l),width=0 if kind in ('fixed','matched') else int(l),
        H=h,B=b,G=g,gain_false_health=f,weakB=weak,macro=(h+b+g)/3)
def run():
    rows=[]
    for M,r,l in [(224,75,42),(448,149,84),(896,298,168)]:
        T=M-r
        for mode,sc in [('physical',1.)]+([('local',np.sqrt(448/M))] if M!=448 else []):
            for kind in ['joint','ML','matched']: rows.append(row(r,T,l,kind,sc,mode))
            grid=np.arange(1,T)
            y=summary(r,T,grid,'fixed',sc)
            ids={'fixed_equal':y[:3].sum(0).argmax(),'fixed_minratio':np.min(y[:3]/np.array([.32125,.50,.73625])[:,None],axis=0).argmax(),'fixed_same':l-1}
            # T-optimal squared distances against a composite rival at each nominal fault.
            for label,pair in zip(['T_bias','T_gain'],pairs[1:]):
                ids[label]=int(np.argmax([distance2(r,T,j,*pair) for j in grid]))
            for name,i in ids.items():
                out=row(r,T,grid[i],'fixed',sc,mode);out['method']=name; rows.append(out)
            print(M,mode,[(v['method'],v['low'],*[round(float(v[k]),7) for k in ('H','B','G','gain_false_health','macro')]) for v in rows[-8:]])
    write('budgets.csv',rows)
    edges=[]
    for k in range(78,85):
        u=row(149,299,k,'joint')
        u['ceiling_one_less']=bias_ceiling(149,299,k-1)
        edges.append(u)
    write('edges.csv',edges)
    curves=[]
    for name,l,kind in [('joint',84,'joint'),('ML',84,'ML'),('matched',84,'matched')]+[(r['method'],r['low'],'fixed') for r in rows if r['M']==448 and (r['method'].startswith('fixed_') or r['method'].startswith('T_'))]:
        for state,mx in [('B',2.),('G',1.)]:
            x=np.linspace(.15,mx,round((mx-.15)*200)+1)
            values=prob(149,299,l,kind,state,x)
            for j,a in enumerate(x):
                curves.append(dict(method=name,low=l,state=state,severity=a,**{key:y[j] for key,y in zip(['correct','wrong','excluded','healthy','ambiguous','empty'],values)}))
    write('severity.csv',curves)
    # Local independent check by integrating over Q, including the ML gate wedge.
    from scipy.integrate import quad
    r,T,l=149,299,84
    h=T-l;u=2-l/T;t=np.sqrt(1/r+1/T);q=np.sqrt(1/l+1/h)
    d=np.sqrt(t*t+u*u*q*q);b=u*q*q/d**2
    for kind,gate in [('joint',.070),('ML',.075)]:
        for state,a,g in [('B',.4,0),('G',0,.3)]:
            def density(x):
                Q=g+q*x
                bound=max(z*d+u*Q,u*Q+(.03-Q)/b,gate-l/T*Q)
                if state=='B':return norm.pdf(x)*ndtr((a-bound)/t)
                return norm.pdf(x)*(ndtr((bound-u*g)/t)-ndtr((.15-u*g)/t))
            cutoff=z-g/q
            low,high=(-12,cutoff) if state=='B' else (cutoff,12)
            points=[((.03-b*z*d)-g)/q,((gate-z*d)/2-g)/q,((.03-b*gate)/(1-2*b)-g)/q]
            value=quad(density,low,high,points=points,epsabs=1e-12,epsrel=1e-12)[0]
            assert abs(value-prob(r,T,l,kind,state,a+g)[0])<1e-10
    print('Independent conditional integral passed.')
if __name__=='__main__':run()

