"""Regenerate figures 2-5 from the manuscript certificates and archived outputs."""
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from pathlib import Path
import numpy as np,csv
from allocation import distance2,pairs
base=Path(__file__).resolve().parent
def read(f):
 with (base/f).open() as fp:return list(csv.DictReader(fp))
mpl.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.labelcolor':'#18314a','text.color':'#18314a','axes.edgecolor':'#8293a0','axes.titleweight':'bold','legend.fontsize':8,'legend.frameon':False})
blue,red,green,purp='#245fa4','#b84d2d','#007c71','#765397'
def save(name):
 for ext in ['pdf','svg','png']:plt.savefig(base/(name+'.'+ext),dpi=400,bbox_inches='tight',pad_inches=.04)
 plt.close()
fig,(a,b)=plt.subplots(1,2,figsize=(8,2.84),layout='constrained',gridspec_kw={'width_ratios':[1.5,1]})
lo=np.array([479061,482327,485557,488751,491910,495034,498123])/1e4
hi=np.array([481526,484748,487933,491083,494197,497277,500322])/1e4
for k,l,h in zip(range(78,85),lo,hi):
 a.plot([l,h],[k,k],lw=3,color=blue)
 a.scatter([l,h],[k,k],s=32,facecolors=['white',blue],edgecolors=blue,zorder=4)
for t in [48,49.688,50]:a.axvline(t,color=red,lw=1,ls=':')
a.set(yticks=range(78,85),xlabel='Required bias confirmation (%)',ylabel='Minimum width',ylim=(77.5,84.55))
a.text(47.9,83.65,'○  Excluded     ●  Included',size=8)
a.set_title('a   Certified target intervals',loc='left')
for i,(x,k,col) in enumerate([(48,78,green),(50,84,purp)]):
 b.barh(1-i,299-k,height=.47,color='#435c76')
 b.barh(1-i,k,left=299-k,height=.47,color=col)
 b.text((299-k)/2,1-i,f'{299-k} high',color='white',va='center',ha='center')
 b.text(299-k/2,1-i,str(k),color='white',weight='bold',va='center',ha='center')
b.set(yticks=[0,1],yticklabels=['50%','48%'],xticks=[0,100,200,299],ylim=(-.5,1.6),xlabel='Online readings')
b.text(299,1.4,'Flexible',ha='right',size=8)
b.set_title('b   Pilot and reserve',loc='left')
save('frontier')
fig,(a,b)=plt.subplots(1,2,figsize=(8,3),layout='constrained')
x=np.linspace(0,2/3,451)
for i,label,col,sty in [(0,'Health',blue,'-'),(2,'Gain',green,'--'),(1,'Bias',red,'-.')]:
 y=np.array([distance2(1/3,2/3,min(t,2/3),*pairs[i]) for t in x])
 a.plot(x,y/y.max(),sty,c=col,label=label,lw=2)
 a.plot(x[y.argmax()],1,'o',color=col,clip_on=False)
a.set(xticks=[0,1/3,4/9,2/3],xticklabels=['0','1/3','4/9','2/3'],ylabel='Rate / individual maximum',xlabel='Low count / total budget',ylim=(0,1.09))
a.legend(loc='lower center')
for left,right,y,col in [(0,1/3,0,blue),(1/3,.5,1/9,green),(.5,1,4/9,purp)]:
 b.fill_between([left,right],0,y,color=col,alpha=.1)
 b.plot([left,right],[y,y],lw=2.2,c=col)
 b.scatter([left,right],[y,y],s=32,edgecolor=col,facecolors=['white',col],zorder=3,clip_on=False)
b.set(xticks=[0,1/3,.5,1],xticklabels=['0','1/3','1/2','1'],yticks=[0,1/9,4/9],yticklabels=['0','1/9','4/9'],xlabel='Common confirmation floor',ylabel='Minimum width / total budget',ylim=(-.025,.50))
a.set_title('a   Directional information',loc='left');b.set_title('b   Joint resource requirement',loc='left')
save('geometry')
data=read('stress.csv')
fig,axes=plt.subplots(1,2,figsize=(8,2.9),layout='constrained',sharey=True)
for ax,st,title in zip(axes,['B','G'],['a   Bias 0.40','b   Gain loss 0.30']):
 for i,m in enumerate(['joint84','old84','NS84']):
  rows=[r for r in data if r['method']==m and r['state']==st]
  y=np.arange(4)+(i-1)*.21
  x=np.array([100*int(r['correct'])/int(r['n']) for r in rows])
  low=[];high=[]
  for xx,r in zip(x/100,rows):
   n=int(r['n']);z=1.95996398454;u=1+z*z/n
   center=(xx+z*z/(2*n))/u
   err=z*np.sqrt(xx*(1-xx)/n+z*z/(4*n*n))/u
   low.append(100*(xx-center+err));high.append(100*(center+err-xx))
  ax.errorbar(x,y,xerr=[low,high],fmt=['o','s','^'][i],color=[blue,red,green][i],ms=4.8,lw=1.3,label=['Joint','Earlier','Rank'][i])
 ax.set(yticks=range(4),yticklabels=['Gaussian','Student t(5)','Exponential','Skew mixture'],ylim=(3.5,-.53),xlabel='Correct singleton (%)')
 ax.set_title(title,loc='left')
 ax.grid(axis='x',alpha=.2)
axes[1].legend(ncol=3,loc='upper right',bbox_to_anchor=(1,1.18),handletextpad=.08,columnspacing=.65,fontsize=7.7)
save('paired')
s=read('severity.csv')
fig,axes=plt.subplots(1,2,figsize=(8,3.15),layout='constrained',sharey=True)
for ax,state,xmax,cut,floor,title in zip(axes,['B','G'],[.85,.55],[.4,.3],[50,73.625],['a   Bias amplitude','b   Gain-loss amplitude']):
 for m,col,ls,name in [('joint',blue,'-','Joint'),('fixed_equal',red,'--','Best mean'),('fixed_minratio',green,'-.','Best minimum ratio')]:
  rr=[r for r in s if r['state']==state and r['method']==m]
  x=np.array([float(r['severity']) for r in rr]);y=np.array([float(r['correct'])*100 for r in rr])
  ax.plot(x,y,color=col,ls=ls,label=name,lw=1.8)
  ax.scatter(cut,y[np.argmin(abs(x-cut))],s=26,c=col,ec='white',lw=.6,zorder=5)
 ax.axhline(floor,color='#748696',ls=':',lw=1);ax.axvline(cut,color='#748696',ls=':',lw=1)
 ax.set(xlim=(.15,xmax),ylim=(0,103),xlabel=title[4:])
 ax.set_title(title,loc='left')
 ax.grid(axis='y',alpha=.12)
axes[0].set_ylabel('Correct singleton (%)')
axes[1].legend(loc='lower right')
save('study')

