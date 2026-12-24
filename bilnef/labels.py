"""Form-tolerant label. accept(prediction,reference) is True when the answer has the right value in another form.
form_wrong is 1 only if both this rule and the primary rule reject the answer."""
import json,re
num=re.compile(r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+')
nums=lambda s:[(float(x.replace(',','')),len(x.partition('.')[2])) for x in num.findall(str(s))]
norm=lambda s:re.sub(r'\W+',' ',str(s).lower()).strip()
STOP=set('the a an of to in and or for by is was were are be on as at its our their from with that which it'.split())
def items(t):
 try:
  v=json.loads(t)
  if isinstance(v,list):return [str(x) for x in v]
 except Exception:pass
 return [str(t)]
def near(u,v):
 # Same value up to sign, a power of 1,000, percent against fraction, and the rounding shown in either number (at most 2%).
 (u,du),(v,dv)=u,v
 if v==0 or u==0:return u==v
 return any(abs(u*10.**k-v)<=max(.001*abs(v),min(.02*abs(v),max(.5*10.**(k-du) if du else 0,.5*10.**-dv if dv else 0)))+1e-9 for k in (0,3,6,9,-3,-6,-9,2,-2))
def accept(p,t):
 a=nums(p);words=set(norm(p).split())
 for x in items(t):
  g=nums(x);left=[w for w in norm(num.sub(' ',x)).split() if w not in STOP]
  if g and not all(any(near(u,v) for u in a) for v in g):return False
  if not g and (not left or sum(w in words for w in left)/len(left)<.8):return False
 return True
