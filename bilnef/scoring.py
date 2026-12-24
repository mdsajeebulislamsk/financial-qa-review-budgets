from pathlib import Path
import numpy as np,pandas as pd,itertools
from scipy.stats import kendalltau
A=Path(__file__).resolve().parent;O=A/'results';O.mkdir(exist_ok=True)
e=pd.read_csv(A/'matched.csv.gz');e['primary']=1-e.wrong;e['strict']=1-e.strict_wrong
e.scale=e.scale.fillna('blank')
def save(d,n):d.to_csv(O/(n+'.csv'),index=False)
save(e.groupby('model')[['primary','strict','tat_em','strict0','primary0','split','words']].mean().reset_index(),'ranking')
save(e.groupby(['model','type']).agg(n=('row_id','size'),EM=('tat_em','mean'),split=('split','mean')).reset_index(),'list')
W=np.random.default_rng(20261224)
rows=[]
for size in ['14B','8B']:
 def get(s):return e[e.model=='Qwen3-'+size+s].set_index('row_id').sort_index()
 a,b=get(''),get('-SFT')
 if size=='14B':
  z=pd.crosstab(b.strict-a.strict,b.tat_em-a.tat_em);z.to_csv(O/'matrix.csv')
  opp=(b.strict>a.strict)&(b.tat_em<a.tat_em)
  rest=((b.strict!=b.tat_em)|(a.strict!=a.tat_em))&~opp
  sample=rest[rest].sample(81,random_state=241226).index
  audit=pd.DataFrame({'sample':np.where(opp,'opposite','other'),'flag':np.select([b.bare.eq(1)&b.scale.ne('blank'),b.split.gt(b.tat_em),b.strict.gt(b.strict0),a.stripped.lt(a.tat_em)],['unmarked scalar','list','tolerance','base scale sensitive'],default='unresolved')},index=b.index)
  save(audit[opp|a.index.isin(sample)].groupby(['sample','flag']).size().reset_index(name='n'),'taxonomy')
 k=pd.factorize(a.group)[0];n=k.max()+1
 w=np.random.default_rng(20261224).multinomial(n,np.ones(n)/n,10000)
 for arm in ['all','scaled']+sorted(a.scale.unique()):
  q=np.ones(len(a),bool) if arm=='all' else (a.scale.ne('blank') if arm=='scaled' else a.scale.eq(arm))
  den=w@np.bincount(k,weights=q)
  for t in ['primary','strict','tat_em','strict0','primary0','stripped','split']:
   x=a[t];y=b[t if t!='stripped' else 'tat_em'];v=w@np.bincount(k,weights=q*(y-x))/den
   rows.append([size,arm,t,sum(q),x[q].sum(),y[q].sum(),(y-x)[q].mean(),*np.quantile(v,[.025,.975])])
save(pd.DataFrame(rows,columns='size stratum score n base adapted delta low high'.split()),'contrasts')
cols=['primary','strict','tat_em'];m=e.groupby('model')[cols].mean()
save(pd.DataFrame([(a,b,kendalltau(m[a],m[b]).statistic) for a,b in itertools.combinations(cols,2)],columns=['a','b','tau']),'tau')
t=e.pivot(index=['group','row_id'],columns='model',values=cols)
g=t.index.get_level_values(0);n=len(g.unique())
w=W.multinomial(n,np.ones(n)/n,5000);sign=W.choice([-1.,1.],size=(20000,n))
rows=[]
for u,v in itertools.combinations(m.index,2):
 ds=[]
 for c in ['strict','tat_em']:
  x=t[c][u]-t[c][v];j=x.groupby(level=0).agg(['sum','size'])
  bs=(w@j['sum'].values)/(w@j['size'].values)
  ds.append([x.mean(),*np.quantile(bs,[.025,.975]),(1+(abs(sign@j['sum'].values)>=abs(x.sum())).sum())/20001])
 a,b=ds;flip=a[0]*b[0]<0
 rows.append([u,v,*a,*b,flip,flip and a[1]*a[2]>0 and b[1]*b[2]>0,max(a[-1],b[-1]) if flip else 1])
p=pd.DataFrame(rows,columns='a b strict sl sh ps EM el eh pe flip pointwise p'.split()).sort_values('p')
p['holm']=np.minimum(1,np.maximum.accumulate(p.p.values*np.arange(45,0,-1)))
save(p,'pairs');print(p[['flip','pointwise']].sum(),(p.holm<.05).sum())
q=pd.read_csv(A/'test.csv.gz',float_precision='round_trip').query("model=='Qwen3-8B-SFT' and language=='english'").reset_index(drop=True)
blocks=list(q.groupby('group').indices.values());rng=np.random.default_rng(20260726)
def risk(s,y):
 k=len(y)//2;c=np.sort(s)[-k];u=s<c
 return (y[u].sum()+y[s==c].mean()*(len(y)-k-u.sum()))/(len(y)-k)
y=q.wrong.values;s=q.raw.values;g=q.guard_count.values
def calc(i):return risk(s[i],y[i])-risk(g[i],y[i])
v=[calc(np.concatenate([blocks[j] for j in rng.integers(0,len(blocks),len(blocks))])) for _ in range(2500)]
save(pd.DataFrame([[len(y),len(blocks),sum(y),risk(s,y),risk(g,y),calc(np.arange(len(y))),*np.quantile(v,[.025,.975])]],columns='n groups wrong raw rules delta low high'.split()),'locked')
