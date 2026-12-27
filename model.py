"""Analytic figure. Run with Python, NumPy and Matplotlib. No random draws."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
mpl.rcParams.update({'font.size':9.5,'pdf.fonttype':42,'svg.fonttype':'none','font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8c9ba8','axes.linewidth':.75,'xtick.major.size':3,'ytick.major.size':3,'text.color':'#18314a','axes.labelcolor':'#18314a','xtick.color':'#34475a','ytick.color':'#34475a'})
ink,H,B,G,F,grey='#19344e','#245fa4','#b84d2d','#007c71','#765397','#667b8b'
fig=plt.figure(figsize=(9,6.1))
def panel(x,y,w,h,letter,title):
 a=fig.add_axes([x,y,w,h])
 fig.text(x-.064,y+h+.046,letter,fontsize=14,weight='bold')
 fig.text(x-.028,y+h+.046,title,fontsize=11,weight='bold')
 return a
a=panel(.088,.633,.343,.28,'a','Mean response after subtraction')
p=panel(.565,.633,.403,.28,'b','Pilot contrast and input choice')
c=panel(.088,.106,.343,.326,'c','One switch, two allocations')
d=panel(.565,.106,.403,.326,'d','Low continuation: terminal sets')
# Equal amplitudes at low input. Continuous segments guide the eye.
for y,k,col,m in [([0,0,0],'Health',H,'o'),([0,-1,-1],'Bias',B,'s'),([0,-1,-2],'Gain loss',G,'^')]:
 a.plot([0,1,2],y,color=col,lw=2,ls='--' if col==G else '-',marker=m,ms=6,mec='white',mew=.6)
 a.text(2.11,y[-1],k,color=col,va='center',weight='bold',size=9)
a.scatter([1],[-1],s=160,facecolor='none',edgecolor=ink,lw=1.1,zorder=5)
a.annotate(r'$a=g$',xy=(.94,-1.1),xytext=(.32,-1.74),arrowprops=dict(arrowstyle='->',color=grey))
a.set(xlim=(-.12,2.98),ylim=(-2.27,.27),xticks=[0,1,2],xticklabels=['Ref.','Low','High'],yticks=[-2,-1,0],ylabel='Shift / amplitude')
r,h,l=149,215,84
sig=np.sqrt(1/r+1/h)
x=np.linspace(-.35,1,500)
for mu,col,k in [(0,H,'H'),(.4,B,'B(0.40)'),(.6,G,'G(0.30)')]:
 y=np.exp(-.5*((x-mu)/sig)**2)/(sig*np.sqrt(2*np.pi))
 p.fill_between(x,y,color=col,alpha=.13)
 p.plot(x,y,color=col,lw=1.8)
 p.text(mu-.055 if mu==0 else mu+(-.035 if mu==.4 else .035),4.04,k,ha='center',color=col,size=9,weight='bold')
p.axvline(.07,ls='--',lw=1.2,color=ink)
p.text(.09,4.8,r'$\gamma=0.070$',size=9)
p.set(xlim=(-.35,1),ylim=(0,5.23),yticks=[0,2,4],xticks=[-.2,0,.2,.4,.6,.8,1],ylabel='Gaussian density',xlabel=r'$P=\overline{R}-\overline{U}_{215}$')
for x0,x1,col,lab in [(-.35,.07,H,'High'),(.07,1,F,'Low')]:
 p.plot([x0,x1],[.35,.35],color=col,lw=2)
 p.text((x0+x1)/2,.52,lab,ha='center',color=col,size=9,weight='bold')
# Counts proportional to available readings
c.set(xlim=(0,448),ylim=(-10,140),yticks=[0,42,84],xticks=[0,149,364,448],xlabel='Cumulative readings',ylabel='Low readings')
for x0,x1,col,lab in [(0,149,grey,'149 R'),(149,364,ink,'215 U'),(364,448,F,'84')]:
 c.barh(125,x1-x0,left=x0,height=22,color=col,edgecolor='white')
 c.text((x0+x1)/2,125,lab,ha='center',va='center',color='white',weight='bold')
c.vlines([149,364],0,114,color='#9babba',ls=':',lw=1)
c.plot([0,364],[0,0],lw=2,color=ink)
for yy,col in [(0,H),(84,F)]:
 c.plot([364,448],[0,yy],color=col,lw=2.6,marker='o',ms=5,clip_on=False)
c.annotate('',(456,84),(456,0),annotation_clip=False,arrowprops=dict(arrowstyle='<->',color=ink))
c.text(444,43,'84',ha='right',va='center',size=9)
c.annotate(r'$P>\gamma$   low',xy=(420,56),xytext=(179,73),arrowprops=dict(arrowstyle='->',color=F),color=F)
c.annotate(r'$P\leq\gamma$   high',xy=(393,0),xytext=(179,26),arrowprops=dict(arrowstyle='->',color=H),color=H)
# Clip the actual linear half-spaces, including both exclusion flags.
v=l/(h+l); z=1.6448536269514722
q=np.sqrt(1/l+1/h); sd=np.sqrt(sig**2+4/l); b=(2-v)*q*q/sd**2
def clip(poly,abc):
 out=[]
 for u,t in zip(poly,poly[1:]+poly[:1]):
  i,j=[np.dot(abc,(*s,1)) for s in (u,t)]
  if i>=0:out.append(u)
  if (i>=0)!=(j>=0):out.append(u+(t-u)*i/(i-j))
 return out
rect=list(map(np.array,[(.07,-.42),(1.16,-.42),(1.16,.58),(.07,.58)]))
ib=[(1,-v,-.15),(0,1,-z*q)]
ig=[(1,-2,-z*sd),(b,1-2*b,-.03)]
d.set_facecolor('#edf1f5')
for constraints,col in [(ib,'#b9e2d9'),(ig,'#f6c9b6'),(ib+ig,'#cbbadb')]:
 poly=rect
 for k in constraints:poly=clip(poly,k)
 d.add_patch(Polygon(poly,fc=col,ec=ink,lw=.8))
for xx,yy,lab,col in [(.137,.099,r'$S_0$',ink),(.65,-.20,r'$\{\mathrm{B}\}$',B),(.36,.45,r'$\{\mathrm{G}\}$',G),(1.04,.261,r'$\varnothing$',ink)]:
 d.text(xx,yy,lab,ha='center',va='center',color=col,fontsize=11)
d.set(xlim=(.07,1.16),ylim=(-.42,.58),xlabel='Pilot contrast  P',ylabel=r'$Q=\overline{L}-\overline{U}_{215}$',xticks=[.07,.3,.6,.9,1.15])
# Marginal, pre-selection density contours on the potential low branch
cov=np.array([[sig**2,1/h],[1/h,q**2]])
t=np.linspace(0,2*np.pi,301)
for mx,my,col,mark in [(.4,0,B,'s'),(.6,.3,G,'^')]:
 for k in [1,2]:
  dx,dy=k*np.linalg.cholesky(cov)@np.array([np.cos(t),np.sin(t)])
  d.plot(mx+dx,my+dy,color=col,ls='-' if k==1 else '--',lw=1)
 d.plot(mx,my,marker=mark,color=col,ms=6,mec='white')
for ext in ['pdf','svg','png']:fig.savefig(Path(__file__).with_suffix('.'+ext),dpi=500)


