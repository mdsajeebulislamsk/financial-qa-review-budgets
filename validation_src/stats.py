"""Aggregate only. All differences and rates are fractions, except counts."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score
from itertools import combinations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
O=Path(__file__).resolve().parents[1]/'validated'
rng=np.random.default_rng(20261218)
a='Qwen3-8B-SFT'
df=pd.read_csv(O/'derived.csv.gz',float_precision='round_trip')
df['proxy']=1-df.wrong; df['strict']=1-df.strict_wrong
e=df[df.language.eq('english')].copy()
names=e.groupby('model').proxy.mean().sort_values(ascending=False).index.tolist()
def curve(y,s):
 ix=np.argsort(s,kind='stable');v=np.asarray(y)[ix];t=np.asarray(s)[ix]
 pos=np.flatnonzero(np.r_[True,np.diff(t)!=0]);n=np.diff(np.r_[pos,len(t)])
 return np.cumsum(np.repeat(np.add.reduceat(v,pos)/n,n))/np.arange(1,len(t)+1)
def half(x,col):
 return curve(x.wrong,x[col])[len(x)-len(x)//2-1]
def holm(z):
 ix=np.argsort(z);out=np.zeros(len(z))
 out[ix]=np.minimum(1,np.maximum.accumulate(np.asarray(z)[ix]*np.arange(len(ix),0,-1)))
 return out
def test(x):
 # One row per pair, signed binary difference. Resample whole source groups jointly.
 sums=x.groupby('group').d.sum().to_numpy();sizes=x.groupby('group').size().to_numpy()
 k=len(sums);n=len(x);v=x.d.to_numpy()
 w=rng.multinomial(k,np.full(k,1/k),size=5000)
 lo,hi=np.quantile((w@sums)/(w@sizes),[.025,.975])
 b=int((v==1).sum());c=int((v==-1).sum())
 p=binomtest(b,b+c).pvalue if b+c else 1.
 # Cluster sign randomization under exchangeability of paired systems within groups.
 count=sum(int((abs(rng.choice([-1,1],(1000,k))@sums)>=abs(sums.sum())).sum()) for _ in range(20))
 return [n,k,b,c,v.mean(),lo,hi,(count+1)/20001,p]
cols='n groups first_only second_only difference low high p_group p_McNemar'.split()
def adjust(frame):
 for col in ['p_group','p_McNemar']:
  frame[col+'_Holm']=frame.groupby('family')[col].transform(lambda z:holm(z.to_numpy()))
 return frame
pairs=[]
for metric in ['proxy','strict','tat_em']:
 table=e.pivot(index=['group','row_id'],columns='model',values=metric).dropna()
 for u,v in combinations(names,2):
  if v.endswith('-SFT') and v[:-4]==u:u,v=v,u
  pairs.append([metric,u,v,*test((table[u]-table[v]).rename('d').reset_index())])
pair=adjust(pd.DataFrame(pairs,columns=['family','first','second']+cols))
lang=[];sens=[];pol=[];bins=[];figdata={}
for model in names:
 x=e[e.model==model];m=df[(df.model==model)&(df.language!='english')]
 z=m.merge(x,on=['sid','group'],validate='one_to_one',suffixes=('_m','_e'))
 assert len(z)==182
 lang.append(['paired_error',model,*test(z.assign(d=z.wrong_m-z.wrong_e))])
 for arm,y in [('English',x),('mixed',m),('FinQA',x[x.dataset=='FinQA']),('TAT-QA',x[x.dataset=='TAT-QA']),('unmasked',x[~x.redaction]),('unseen',x[~x.seen_question]),('verified_TAT',x[x.tat_em.notna()]),('valid_only',x[~x.invalid])]:
  f=half(y,'raw');g=half(y,'guard_count')
  sens.append([model,arm,len(y),y.group.nunique(),y.proxy.mean(),y.strict.mean(),y.exact_match.mean(),y.numeric_match.mean(),y.token_f1.mean(),y.tat_em.count(),y.tat_em.mean(),y.tat_f1.mean(),y.words.mean(),y.invalid.sum(),f,g,f-g])
 for key in ['raw','guard_count','calibrated','random']:
  s=x[key].to_numpy() if key!='random' else np.zeros(len(x))
  y=x.wrong.to_numpy();r=curve(y,s);figdata[model,key]=r
  prob=key in ('raw','calibrated')
  brier=ece=np.nan
  if prob:
   brier=np.mean((s-y)**2);ece=0.
   for j in range(10):
    take=np.minimum((10*s).astype(int),9)==j
    if not take.any():continue
    bins.append([model,key,j,int(take.sum()),s[take].mean(),y[take].mean()])
    ece+=abs((s[take]-y[take]).sum())/len(s)
  pol.append([model,key,average_precision_score(y,s),r.mean(),brier,ece,*[r[len(s)-int(q*len(s))-1] for q in (.25,.5,.75)]])
language=adjust(pd.DataFrame(lang,columns=['family','model']+cols))
perf=pd.DataFrame(sens,columns='model arm n groups proxy strict exact numeric token_F1 tat_n tat_EM tat_F1 mean_words invalid forest guard delta'.split())
policy=pd.DataFrame(pol,columns='model policy AP AURC Brier ECE10 risk25 risk50 risk75'.split())
cal=pd.DataFrame(bins,columns='model policy bin n predicted observed'.split())
assert np.isclose(perf.iloc[0].delta,-.015154364787617558)
tables={'Results':perf,'Contrasts':pair,'Language':language,'Screening':policy,'Reliability':cal,'Format':pd.crosstab(e.model,e.category).reset_index(),'Units':pd.crosstab(e.model,e.diagnostic).reset_index()}
for name,t in tables.items():t.to_csv(O/(name+'.csv'),index=False)

print(pair[pair['first'].str.replace('-SFT','',regex=False)==pair.second].round(5).to_string(index=False))
print(pair[(pair['first']==a)&pair.second.str.contains('mini-2026')].round(5).to_string(index=False))
print(language[['model','difference','p_group_Holm']].to_string(index=False))
def label(n):return n.replace('-2026-03-17','').replace('-instruct','').replace('-Instruct','').replace('gpt-','GPT-')
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.19,'pdf.fonttype':42})
def save(fig,key):
 fig.savefig(O/(key+'.pdf'))
 fig.savefig(O/(key+'.png'),dpi=300)
 with Image.open(O/(key+'.png')) as im:im.convert('RGB').save(O/(key+'.tif'),dpi=(300,300),compression='tiff_lzw')
 plt.close(fig)
fig,ax=plt.subplots(figsize=(7.3,4.6),layout='constrained')
sel=perf[perf.arm=='verified_TAT']
for key,title,color,m in [('proxy','Archived agreement','#04776e','o'),('strict','Strict signature','#a3410d','s'),('tat_EM','Adapted TAT-QA EM','#344a98','^')]:
 ax.scatter(100*sel[key],range(10),label=title,c=color,marker=m,s=30)
ax.set(yticks=range(10),yticklabels=list(map(label,names)),xlabel='Matches on the same 735 English TAT-QA items (%)',xlim=(-2,65))
ax.invert_yaxis();ax.legend(loc='upper center',bbox_to_anchor=(.5,1.115),ncol=3,frameon=False)
save(fig,'Scoring')
fig,axes=plt.subplots(5,2,figsize=(7.35,8.55),layout='constrained',sharex=True,sharey=True)
for ax,n in zip(axes.flat,names):
 for key,color,style in [('raw','#006c62','-'),('guard_count','#ac4300','--'),('random','#535363',':')]:
  ax.plot(np.arange(1,819)/818,figdata[n,key],color=color,ls=style,lw=1.15)
 ax.axvline(.5,color='#667788',lw=.6);ax.set(xlim=(0,1),ylim=(-.01,1.01));ax.set_title(label(n),fontsize=9)
fig.supxlabel('Fraction of answers passed',fontsize=9);fig.supylabel('Disagreement among passed answers',fontsize=9)
fig.legend(axes.flat[0].lines[:3],['Forest','Guard','Random'],loc='outside upper center',ncol=3,frameon=False)
save(fig,'Coverage')
fig,axes=plt.subplots(2,5,figsize=(7.45,3.9),layout='constrained',sharex=True,sharey=True)
for ax,n in zip(axes.flat,names):
 ax.plot([0,1],[0,1],':',color='grey')
 for key,c,m in [('raw','#006c62','o'),('calibrated','#ac4300','x')]:
  y=cal[(cal.model==n)&(cal.policy==key)]
  ax.scatter(y.predicted,y.observed,s=12,marker=m,color=c)
 ax.set(xlim=(-.04,1.04),ylim=(-.04,1.04));ax.set_title(label(n),fontsize=7)
fig.supxlabel('Mean predicted risk',fontsize=9);fig.supylabel('Observed disagreement',fontsize=9)
fig.legend(axes.flat[0].collections,['Raw','Recalibrated'],loc='outside upper center',ncol=2,frameon=False)
save(fig,'Reliability')

# Reproduce the locked resampling protocol, including ties and reranking.
members=list(e[e.model==a].reset_index(drop=True).groupby('group').indices.values())
gen=np.random.default_rng(20260726)
indices=[np.concatenate([members[j] for j in gen.integers(0,len(members),len(members))]) for _ in range(2500)]
confidence=[]
for n in names:
 x=e[e.model==n]
 assert x.row_id.tolist()==e[e.model==a].row_id.tolist()
 y=x.wrong.to_numpy();s=x.raw.to_numpy();g=x.guard_count.to_numpy()
 def measure(i):
  ix=len(i)-len(i)//2-1
  f=curve(y[i],s[i])[ix];h=curve(y[i],g[i])[ix]
  return [1-y[i].mean(),f,h,f-h]
 point=measure(np.arange(len(x)))
 boot=np.array([measure(i) for i in indices])
 for j,key in enumerate(['proxy','forest','guard','forest_minus_guard']):
  confidence.append([n,key,point[j],*np.quantile(boot[:,j],[.025,.975])])
bounds=pd.DataFrame(confidence,columns=['model','measure','estimate','low','high'])
bounds.to_csv(O/'Intervals.csv',index=False)
assert np.allclose(bounds.iloc[3][['low','high']].to_numpy(float),[-.05045931357703162,.03856595204249896])
print('Locked primary interval reproduced')
