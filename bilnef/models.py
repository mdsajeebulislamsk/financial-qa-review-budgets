"""All ten models: screening their answers, and the same questions in English and mixed form."""
from pathlib import Path
import numpy as np,pandas as pd
from review import boot,ev,ci
A=Path(__file__).resolve().parent;O=A/'results'
d=pd.read_csv(A/'all_models.csv.gz');V=['vote0','vote1','vote2','vote3']
assert len(d)==10000 and (d.groupby('model').size()==1000).all()
d['Panel']=d[V].mean(axis=1);d['Lite']=d.Panel+d.guard_count*.001
rows=[]
for (m,l),q in d.groupby(['model','language']):
 w=boot(q);y=q.wrong.values;R={k:ev(y,q[c].values,w) for k,c in [('Rules','guard_count'),('Locked','raw'),('Lite','Lite')]}
 for k,a in R.items():
  for j,t in [(0,'AP'),(2,'50')]:rows.append([m,l,q[V].notna().iloc[0].sum(),len(q),y.mean(),k,t,*ci(a[j]),*ci(a[j]-R['Rules'][j])])
pd.DataFrame(rows,columns='model lang panel n base screen metric value low high vs_rules rl rh'.split()).to_csv(O/'all_models.csv',index=False)
# Same question in both forms. Positive differences mean more mismatches in the mixed form.
b=d[d.language=='bilingual'];e=d[(d.language=='english')].set_index(['model','sid']);i=pd.MultiIndex.from_frame(b[['model','sid']])
assert e.index.is_unique and i.isin(e.index).all()
p=b[['model','sid','group']].copy();p['mixed']=b.wrong.values;p['english']=e.wrong.reindex(i).values
rows=[]
for m,q in [*p.groupby('model'),('All ten',p)]:
 g,k=np.unique(q.group.astype(str),return_inverse=True);w=np.vstack([np.ones((1,len(g)),int),np.random.default_rng(241226).multinomial(len(g),np.ones(len(g))/len(g),2000)])[:,k]
 v=(w*(q.mixed-q.english).values).sum(1)/w.sum(1);rows.append([m,len(q),q.english.mean(),q.mixed.mean(),((q.mixed==1)&(q.english==0)).sum(),((q.mixed==0)&(q.english==1)).sum(),*ci(v)])
pd.DataFrame(rows,columns='model n english mixed worse better diff low high'.split()).to_csv(O/'language.csv',index=False)
