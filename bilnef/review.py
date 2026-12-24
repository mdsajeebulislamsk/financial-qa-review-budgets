"""Shared functions: source-group bootstrap and review-queue measures."""
import numpy as np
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
