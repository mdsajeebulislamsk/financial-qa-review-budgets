from pathlib import Path
import pandas as pd,numpy as np,itertools as it,sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
A=Path(__file__).resolve().parent;O=A/'results';O.mkdir(exist_ok=True)
read=lambda n:pd.read_csv(A/(n+'.csv.gz'))
h=read('history');d=read('test');T='Qwen3-8B-SFT'
e=read('external');e1=read('external_first');e1['language']='external_first'
d=pd.concat([d,e,e1],ignore_index=True)
L='is_english is_bengali is_bilingual prediction_len prediction_word_count question_len answer_empty answer_too_verbose bengali_char_ratio_prediction english_char_ratio_prediction prediction_question_overlap computed_answer_requires_verification'.split()
E='context_len evidence_len unsupported_numeric_answer question_evidence_overlap prediction_evidence_overlap tfidf_pred_context_sim tfidf_question_context_sim'.split()
F=list(d.columns[d.columns.get_loc('is_english'):d.columns.get_loc('vote0')])
N=[k for k in F if k not in L+E];K='cross_model_disagreement'
V=['vote'+str(i) for i in range(4)]
assert len(F)==32 and len(N)==13 and len(h)==300 and set(h.group).isdisjoint(d.group)
for z in (d,h):z[K]=z[V].mean(axis=1)
families={'Linguistic':L,'Numeric':N,'Evidence':E,'Panel':[K]}
pd.DataFrame([(g,k,h[k].nunique()) for g,cols in families.items() for k in cols],columns=['family','name','distinct']).to_csv(O/'features.csv',index=False)
def fit(cols):
 fs=[RandomForestClassifier(300,min_samples_leaf=5,class_weight='balanced_subsample',random_state=i,n_jobs=6).fit(h[cols].values,h.wrong) for i in range(5)]
 def predict(x):return np.array([f.predict_proba(x[cols].values)[:,1] for f in fs])
 return predict
M=fit(F+[K]);S=M(d)
G={'Full':S.mean(0).round(12),'Refit32':fit(F)(d).mean(0).round(12),'Rules':d.guard_count.values,'D':d[K].values,'Lite':(d[K]+d.guard_count*.001).values,'Length':d.prediction_len.values,'Random':np.zeros(len(d)),'Locked':d.raw.values}
for k,v in {**families,'Script':[i for i in L if i.startswith('is_') or 'ratio' in i]}.items():
 if k!='Panel':G['No '+k]=fit([i for i in F if i not in v]+[K])(d).mean(0).round(12)
# Single-model signals exist for the adapted 8B generator only. First external run excluded.
sm=pd.concat([read('single_model'),read('external_single')]).set_index('row_id')
has=((d.model==T)&(d.language!='external_first')).values;z=sm.reindex(d.row_id)
def sig(v):return np.where(has,np.asarray(v,float),np.nan)
G['NLL']=sig(z.NLL);G['Judge']=sig(z.Judge)
s4=z[['s1','s2','s3','s4']].mean(axis=1).values;s2=z[['s1','s2']].mean(axis=1).values;tie=d.guard_count.values*.001
G['Self4']=sig(s4);G['Self4R']=sig(s4+tie);G['Self2']=sig(s2);G['Self2R']=sig(s2+tie)
G['Shared4R']=np.where(has,z[['shared71','shared72','shared73','shared74']].mean(axis=1,skipna=False).values+tie,np.nan)
G['One14B']=d.vote3.values+tie
def pct(v):return pd.Series(v).groupby([d.model,d.language]).rank(pct=True).values
for name,u,v in [('NLL+Rules',G['NLL'],G['Rules']),('NLL+Panel',G['NLL'],G['D']),('Self4+Panel',G['Self4'],G['D']),('NLL+14B',G['NLL'],d.vote3.values)]:G[name]=((pct(u)+pct(v))/2).round(12)
PAIRS=[('Lite','D'),('Self4R','Self4'),('Self2R','Self2'),('NLL+Rules','NLL'),('NLL+Panel','NLL'),('Self4+Panel','Self4'),('NLL+14B','NLL'),('NLL+Panel','NLL+14B'),('NLL+Panel','Lite'),('NLL+Panel','Full'),('NLL+Panel','Rules'),('Lite','Rules'),('NLL','Rules'),('Self4R','Rules'),('NLL','Lite'),('Self2R','Lite'),('Self4R','Lite'),('One14B','Lite'),('NLL','Full'),('Self2R','Full'),('Self4R','Full'),('Full','Lite'),('Full','Rules')]
df=d[['model','row_id','language','group','wrong']].copy()
for k,v in G.items():df[k]=v
df.to_csv(O/'scores.csv.gz',index=False)
def boot(q):
 g,k=np.unique(q.group.astype(str),return_inverse=True);n=len(g)
 return np.vstack([np.ones((1,len(q)),int),np.random.default_rng(241226).multinomial(n,np.ones(n)/n,2000)[:,k]])
def ev(y,s,w):
 # From low to high score. Uniform ties for retention, threshold AP for ranking.
 i=np.argsort(s);b=np.flatnonzero(np.r_[True,np.diff(s[i])!=0])
 n=np.add.reduceat(w[:,i],b,axis=1);p=np.add.reduceat(w[:,i]*y[i],b,axis=1)
 c=n.cumsum(1);u=p.cumsum(1);total=c[:,-1];pos=u[:,-1]
 ap=(((pos[:,None]-u+p)/np.maximum(total[:,None]-c+n,1))*p).sum(1)/np.maximum(pos,1)
 res=[ap];j=np.arange(len(w))
 for frac in [.25,.5,.75]:
  keep=total-(total*frac).astype(int);k=(c>=keep[:,None]).argmax(1)
  res.append((u[j,k]-(c[j,k]-keep)*p[j,k]/n[j,k])/keep)
 return np.array(res)
def ci(v):return [v[0],*np.quantile(v[1:],[.025,.975])]
def curve(y,s,w,qs):
 i=np.argsort(s);b=np.flatnonzero(np.r_[True,np.diff(s[i])!=0]);n=np.add.reduceat(w[:,i],b,axis=1);p=np.add.reduceat(w[:,i]*y[i],b,axis=1)
 c=n.cumsum(1);u=p.cumsum(1);total=c[:,-1];j=np.arange(len(w));out=[]
 for f in qs:
  keep=total-(total*f).astype(int);k=(c>=keep[:,None]).argmax(1);out.append((u[j,k]-(c[j,k]-keep)*p[j,k]/n[j,k])/keep)
 return out
QS=[i/20 for i in range(19)]
rows=[];perm=[];seeds=[];panel=[];curves=[];signals=[]
for (m,l),q in list(d.groupby(['model','language'])):
 if m!=T and l!='english':continue
 print(m,l,len(q),flush=True)
 for label in (['wrong','strict_wrong','scale_wrong','tat_em'] if m==T and l in ('english','bilingual') else (['wrong','core_wrong']+(['checked_wrong','checked_clear'] if l=='external' else []) if l.startswith('external') else ['wrong'])):
  x=q.dropna(subset=[label]);i=x.index;y=x[label].values.astype(int)
  if label=='tat_em':y=1-y
  w=boot(x)
  R={k:ev(y,s[i],w) for k,s in G.items() if np.isfinite(s[i]).all()}
  if m==T:
   for a,b in PAIRS:
    if a in R and b in R:
     for j,mtr in enumerate(['AP','25','50','75']):signals.append([l,label,mtr,a,b,*ci(R[a][j]-R[b][j])])
   if label in ('wrong','core_wrong') and l!='external_first':
    for k in ['Rules','Locked','D','Lite','Full','NLL','Self4R','NLL+Panel']:
     if k in R:
      for f,v in zip(QS,curve(y,G[k][i],w,QS)):curves.append([l,label,k,f,*ci(v)])
  for k,a in R.items():
   for j,mtr in enumerate(['AP','25','50','75']):
    rows.append([m,l,label,len(x),x.group.nunique(),k,mtr,*ci(a[j]),*ci(R['Full'][j]-a[j]),*ci(R['Lite'][j]-a[j])])
  if label!='wrong' or m!=T:continue
  for seed,s in enumerate(S):
   seeds.append([l,seed,*ev(y,s[i],w[:1])[:,0]])
  if l.startswith('external'):continue
  for j in range(1,5):
   for cols in it.combinations(V,j):
    v=x[list(cols)].mean(axis=1).values
    for key,score in [('Lite',v+x.guard_count.values*.001),('D',v)]:
     a=ev(y,score,w[:1]);panel.append([l,key,j,''.join(c[-1] for c in cols),*a[:,0]])
  rng=np.random.default_rng(321)
  for k,v in families.items():
   base=R['Full'][0];rep=[]
   z=np.tile(x[F+[K]].values,(12,1));cols=[(F+[K]).index(c) for c in v]
   for j in range(12):
    block=z[j*len(x):(j+1)*len(x)]
    block[:,cols]=block[rng.permutation(len(x))][:,cols]
   ps=M(pd.DataFrame(z,columns=F+[K])).mean(0).round(12).reshape(12,-1)
   for s in ps:rep.append(ev(y,s,w)[0])
   perm.append([l,k,*ci(base-np.mean(rep,axis=0))])
pd.DataFrame(rows,columns='model lang label n groups screen metric value low high full_diff fl fh lite_diff ll lh'.split()).to_csv(O/'metrics.csv',index=False)
for data,name,head in [(seeds,'seeds','lang seed AP q25 q50 q75'),(perm,'permutation','lang family drop low high'),(panel,'panels','lang screen size members AP q25 q50 q75'),(signals,'signals','lang label metric a b diff low high'),(curves,'curves','lang label screen quota value low high')]:pd.DataFrame(data,columns=head.split()).to_csv(O/(name+'.csv'),index=False)
# Mismatch rate at each level of a signal, and subsets of the English batch
lev=[];sub=[];share=read('evidence_share').set_index('row_id').prompt_share
for l in ['english','bilingual']:
 q=d[(d.model==T)&(d.language==l)];i=q.index;w=boot(q);y=q.wrong.values
 bins={'Rule flags':np.minimum(q.guard_count.values,3),'Panel votes against':np.rint(G['D'][i]*4),'Samples that differ':np.rint(G['Self4'][i]*4),'Token probability':np.ceil(pd.Series(G['NLL'][i]).rank(pct=True).values*5)}
 for k,b in bins.items():
  for v in np.unique(b):
   z=(b==v);num=(w*z*y).sum(1);den=(w*z).sum(1);r=num/np.maximum(den,1);lev.append([l,k,int(v),z.sum(),r[0],*np.quantile(r[1:][den[1:]>0],[.025,.975])])
q=d[(d.model==T)&(d.language=='english')];sh=share.reindex(q.row_id).values
for name,z in [('All',sh>=0),('Over 95% of report in prompt',sh>.95),('Under half of report in prompt',sh<.5),('Arithmetic',q.type.eq('arithmetic').values),('Single span',q.type.eq('span').values),('Multiple spans',q.type.eq('multi-span').values),('FinQA',q.dataset.eq('FinQA').values)]:
 x=q[z];i=x.index;w=boot(x);y=x.wrong.values;R={k:ev(y,G[k][i],w)[2] for k in ['Rules','Lite','Full','NLL','Self4R','NLL+Panel']}
 for k,v in R.items():sub.append([name,len(x),y.mean(),k,*ci(v),*ci(v-R['Rules'])])
pd.DataFrame(lev,columns='lang signal level n rate low high'.split()).to_csv(O/'levels.csv',index=False)
pd.DataFrame(sub,columns='subset n base screen value low high vs_rules rl rh'.split()).to_csv(O/'subsets.csv',index=False)
