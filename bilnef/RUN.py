from pathlib import Path
import subprocess,sys,pandas as pd,numpy as np
a=Path(__file__).resolve().parent
for f in ['screen.py','scoring.py','models.py']:
 subprocess.run([sys.executable,'-B',str(a/f)],cwd=a,check=True)
o=a/'results'
def read(f):return pd.read_csv(a/f)
x=read('test.csv.gz');e=read('external.csv.gz')
r=read('runtime.csv');q=read('timings.csv')
rows=[['historical panel',r.calls.sum(),r.seconds.sum(),r.seconds.sum()/r.calls.max()]]
panel=['SmolLM2-1.7B-Instruct','Phi-3.5-mini-instruct','Qwen3-8B','Qwen3-14B']
for b,name,keys in [('external','panel',panel),('external','one 14B',panel[3:]),('external','four samples',['own1','own2','own3','own4']),('external','greedy replay',['42']),('external','judge',['Judge']),('main','four samples',['own1','own2','own3','own4']),('main','greedy replay',['replay42']),('main','judge',['judge'])]:
 t=q[(q.batch==b)&q.key.isin(keys)];assert len(t)==len(keys)
 rows.append([b+' '+name,t.calls.sum(),t.seconds.sum(),t.seconds.sum()/t.calls.max()])
pd.DataFrame(rows,columns=['batch','calls','seconds','per_question']).to_csv(o/'cost.csv',index=False)
subprocess.run([sys.executable,'-B',str(a/'plots.py')],cwd=a,check=True)
z=read('results/scores.csv.gz');t=z.query("model=='Qwen3-8B-SFT' and language=='bilingual'")
assert t.loc[t.row_id=='lock-0821','D'].iloc[0]==1
assert len(read('results/features.csv'))==33
assert np.allclose(read('results/locked.csv').iloc[0,-3:].values,[-.015154364787617558,-.05045931357703162,.03856595204249896])
f=read('external_first.csv.gz');assert len(e)==len(f)==150 and f.wrong.sum()==138 and e.wrong.sum()==130 and e.core_wrong.sum()==93
assert read('results/pairs.csv').flip.sum()==12
assert read('results/matrix.csv').iloc[2,1]==81
# Agreement between the two FinanceBench raters before combining verdicts
k=read('checked_ratings.csv').iloc[:,1:].values;pa,pb=np.repeat(np.indices((4,4)).reshape(2,-1),k.ravel(),axis=1)
def agree(u,v):
 n=len(u);t=np.zeros((4,4));np.add.at(t,(u,v),1);po=np.trace(t)/n;s=t.sum(0)+t.sum(1);p=s/(2*n);f=lambda e:(po-e)/(1-e)
 return po,f((t.sum(1)/n)@(t.sum(0)/n)),f((s*(s-1)).sum()/(2*n*(2*n-1))),f((p*(1-p)).sum()/3)
g=np.random.default_rng(241226);b=np.array([agree(pa[i],pb[i]) for i in g.integers(0,150,(2000,150))])
pd.DataFrame({'measure':['raw','kappa','alpha','ac1'],'value':agree(pa,pb),'low':np.quantile(b,.025,axis=0),'high':np.quantile(b,.975,axis=0)}).to_csv(o/'checked_agreement.csv',index=False)
assert e.checked_wrong.sum()==82 and e.checked_clear.notna().sum()==143 and np.trace(k)==143
a1=read('aggregate.csv').iloc[:,1:].values
assert a1.sum()==300
n1=read('single_model.csv.gz').merge(x[(x.model=='Qwen3-8B-SFT')][['row_id','language']],on='row_id')
h=read('evidence_share.csv.gz').merge(n1[['row_id','language']],on='row_id');en=h[h.language=='english'].prompt_share
v={'external_wrong':e.wrong.sum(),'external_core_wrong':e.core_wrong.sum(),'external_floor_auto':(e.wrong.sum()-75)/75,'external_floor_core':(e.core_wrong.sum()-75)/75,'replay_changed_main':n1.changed.sum(),'replay_changed_external':read('external_single.csv.gz').changed.sum(),'english_under_half_evidence':(en<.5).sum(),'english_over_95_evidence':(en>.95).sum(),'rating_total':a1.sum(),'rating_diagonal':np.trace(a1),'half_cutoff':t.Full.nlargest(91).min(),'mixed_groups':t.group.nunique(),'flips':read('results/pairs.csv').flip.sum(),'holm':(read('results/pairs.csv').holm<.05).sum()}
pd.DataFrame([v]).to_csv(o/'checks.csv',index=False)
x.groupby(['model','dataset','language']).size().reset_index(name='n').to_csv(o/'cohort.csv',index=False)
print('All checks passed.')
