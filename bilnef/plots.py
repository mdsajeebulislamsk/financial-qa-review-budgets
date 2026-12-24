"""Draw every figure from results/*.csv. Vector PDF plus 600 dpi PNG."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import pymupdf as pdf
A=Path(__file__).resolve().parent;O=A/'results'
ink='#1B2A34';soft='#5B6B76';line='#D5DDE2'
C={'Rules':'#7A8790','Locked':'#B08D57','D':'#E69F00','Lite':'#D55E00','Full':'#8E5AA8','NLL':'#0072B2','Self4R':'#3FA7D6','NLL+Panel':'#00805E'}
N={'Rules':'Rule count','Locked':'BiLNEF-32 (locked)','D':'Panel only','Lite':'BiLNEF-Lite (panel + rules)','Full':'BiLNEF-33','NLL':'Token probability','Self4R':'Four samples + rules','NLL+Panel':'Token probability + panel','Self4':'Four samples','Self2R':'Two samples + rules','NLL+14B':'Token probability + one 14B','One14B':'One 14B + rules','NLL+Rules':'Token probability + rules'}
LANG={'english':'English (n = 818)','bilingual':'Template-mixed (n = 182)'}
plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':8,'axes.titlesize':8.5,'axes.titleweight':'bold','axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8896A0','axes.linewidth':.7,'xtick.major.width':.7,'ytick.major.width':.7,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42,'legend.frameon':False,'axes.axisbelow':True})
def out(f,k):f.savefig(O/f'Figure_{k}.pdf');plt.close(f)
def tag(ax,s,x=-.02,y=1.04):ax.text(x,y,s,transform=ax.transAxes,fontsize=10.5,fontweight='bold',ha='right',va='bottom')
def read(n):
 d=pd.read_csv(O/(n+'.csv'));
 if 'metric' in d:d['metric']=d.metric.astype(str)
 return d
m=read('metrics');m=m[m.model=='Qwen3-8B-SFT'];sg=read('signals');cv=read('curves')
def met(l,lab,k,j='50'):return m[(m.lang==l)&(m.label==lab)&(m.screen==k)&(m.metric==j)].iloc[0]
def pr(l,lab,j,a,b):return sg[(sg.lang==l)&(sg.label==lab)&(sg.metric==j)&(sg.a==a)&(sg.b==b)].iloc[0]
# ---------- Figure 1
from matplotlib.patches import Circle,Polygon,Ellipse,Rectangle
f=plt.figure(figsize=(7.1,3.08));ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,710),ylim=(27,335));ax.axis('off')
RED,GRN,BLU,ORG,NAVY='#D1495B','#00805E','#0072B2','#D55E00','#22384A'
def add(p):ax.add_patch(p);return p
def rr(x,y,w,h,fc='white',ec='none',lw=1,r=5,z=2):return add(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=lw,zorder=z))
def ln(xs,ys,c,lw=1.4,z=4):ax.plot(xs,ys,color=c,lw=lw,solid_capstyle='round',zorder=z)
def go(a,b,c=soft,rad=0):add(FancyArrowPatch(a,b,arrowstyle='-|>',connectionstyle=f'arc3,rad={rad}',mutation_scale=10,lw=1.6,color=c,shrinkA=0,shrinkB=0,zorder=1))
def T(x,y,s,sz=8,c=ink,w='normal',ha='center'):ax.text(x,y,s,fontsize=sz,color=c,fontweight=w,ha=ha,va='center',zorder=6,linespacing=1.2)
# step ribbon
for i,(x0,x1,s) in enumerate([(8,140,'Ask'),(136,252,'Answer'),(248,436,'Warn'),(432,564,'Rank'),(560,702,'Check')]):
 c=['#22384A','#2F5D73','#3A7D8C','#2B8C7E','#00805E'][i];t=12
 add(Polygon([(x0,298),(x1-t,298),(x1,313),(x1-t,328),(x0,328)]+([(x0+t,313)] if i else []),closed=True,fc=c,ec='white',lw=1.2))
 mx=(x0+x1)/2+(2 if i else -4);add(Circle((mx-25,313),8.5,fc='white',ec='none',zorder=5));T(mx-25,312.5,str(i+1),8.5,c,'bold');T(mx-11,312.5,s,9.5,'white','bold','left')
# 1 report and question
add(Ellipse((70,196),118,118,fc='#EAF1F4',ec='none',zorder=0))
add(Polygon([(40,150),(100,150),(100,228),(84,244),(40,244)],closed=True,fc='white',ec=NAVY,lw=1.6,zorder=2));add(Polygon([(84,244),(84,228),(100,228)],closed=True,fc='#C9D8DF',ec=NAVY,lw=1.2,zorder=3))
for y,x1 in [(230,74),(221,78),(212,92)]:ln([48,x1],[y,y],'#9FB2BD',1.8)
for i,h in enumerate([12,20,16,29]):add(Rectangle((49+i*11,158),7.5,h,fc=['#3FA7D6',BLU,'#3FA7D6',BLU][i],ec='none',zorder=4))
rr(10,62,120,50,'white',NAVY,1.4,10);add(Polygon([(60,111),(76,111),(68,124)],closed=True,fc='white',ec=NAVY,lw=1.4,zorder=2));add(Rectangle((61.3,107),13.4,4.8,fc='white',ec='none',zorder=3))
T(70,44,'English or\nEnglish–Bengali',7.8,soft)
# 2 model chip
add(Ellipse((194,196),104,104,fc='#EAF1F4',ec='none',zorder=0))
for k in (-18,-6,6,18):
 ln([194+k]*2,[160,232],NAVY,2,1);ln([158,230],[196+k]*2,NAVY,2,1)
rr(166,168,56,56,NAVY,r=8);rr(173,175,42,42,'#2F5D73',r=5,z=3);T(194,196,'LLM',11,'white','bold')
rr(158,74,72,30,'white',NAVY,1.4,9);add(Polygon([(187,103),(201,103),(194,114)],closed=True,fc='white',ec=NAVY,lw=1.4,zorder=2));add(Rectangle((188.3,99.5),11.4,4.4,fc='white',ec='none',zorder=3));T(194,89,'One answer',8.2,ink,'bold')
T(194,48,'Fine-tuned\nQwen3-8B',7.8,soft)
# 3 warnings
Y=[250,166,82]
for y,c,bg,a,b in zip(Y,['#5F6F7A',BLU,ORG],['#EEF1F3','#E6F2F9','#FCEEE4'],['Readable checks','Own confidence','Other models'],['32 features, rules','Token probability,\nrepeated samples','Four models vote']):
 rr(258,y-36,176,72,bg,r=36,z=1);add(Circle((298,y),29,fc='white',ec=c,lw=2,zorder=2));T(334,y+(13 if '\n' in b else 9),a,8.8,c,'bold','left');T(334,y-(10 if '\n' in b else 9),b,7.6,ink,ha='left')
y=Y[0];rr(284,y-18,28,35,'white','#5F6F7A',1.5,3,3);rr(291,y+13,14,7,'#5F6F7A',r=2,z=4)
for j,c in enumerate([GRN,GRN,RED]):
 v=y+7-j*9
 if c==GRN:ln([288,290.5,294.5],[v,v-2.5,v+3],c,1.5,5)
 else:ln([288.5,293.5],[v-2.5,v+2.5],c,1.5,5);ln([288.5,293.5],[v+2.5,v-2.5],c,1.5,5)
 ln([299,307],[v,v],'#9FB2BD',1.6,5)
y=Y[1];th=np.linspace(np.pi,0,40)
for a,b,c in [(0,14,RED),(13,27,'#E9A23B'),(26,40,GRN)]:ax.plot(298+18*np.cos(th[a:b]),y-7+18*np.sin(th[a:b]),color=c,lw=5,solid_capstyle='butt',zorder=4)
ln([298,307],[y-7,y+5],NAVY,2,5);add(Circle((298,y-7),3.2,fc=NAVY,ec='none',zorder=6))
y=Y[2]
for dx,dy,ok in [(-11,10,1),(11,10,0),(-11,-11,0),(11,-11,0)]:
 rr(298+dx-8,y+dy-7,16,14,ORG if not ok else '#F2B48C',r=3,z=4)
 for q in (-3,3):add(Circle((298+dx+q,y+dy+1),1.5,fc='white',ec='none',zorder=5))
 ln([298+dx-3,298+dx+3],[y+dy-3.6]*2,'white',1,5);ln([298+dx]*2,[y+dy+7,y+dy+10],ORG,1.2,3)
# 4 ranked stack
cm=matplotlib.colormaps['RdYlGn'];top=262;h=15;gap=4
for i in range(10):
 y=top-i*(h+gap)-(10 if i>4 else 0);rr(458,y-h/2,80,h,cm(.08+.84*i/9),r=4)
 add(Circle((467,y),3,fc='white',ec='none',zorder=4));ln([475,527-(i*7%19)],[y,y],'white',2)
cut=top-4.5*(h+gap)-5;ax.plot([446,550],[cut]*2,color=NAVY,lw=1.3,ls=(0,(4,3)),zorder=3)
T(498,44,'Riskiest first',7.8,soft)
# 5 outcome
add(Ellipse((632,229),104,84,fc='#E3F3EE',ec='none',zorder=0));add(Circle((614,241),12,fc=GRN,ec='none',zorder=3))
th=np.linspace(0,np.pi,40);add(Polygon(np.c_[614+22*np.cos(th),201+25*np.sin(th)],closed=True,fc=GRN,ec='none',zorder=3))
add(Circle((649,222),14,fc='white',ec=NAVY,lw=2.4,zorder=5));ln([659,671],[212,200],NAVY,4,4);ln([642.5,647.5,656],[222,217,228],GRN,2.2,6)
T(632,177,'Top half: a person checks',7.8,ink,'bold')
add(Ellipse((632,112),104,76,fc='#FBECEE',ec='none',zorder=0))
for k in range(3):rr(604+k*7,92+k*7,40,30,'white','#8896A0',1.2,4,2+k)
add(Polygon([(648,104),(674,104),(661,127)],closed=True,fc=RED,ec='white',lw=1.5,joinstyle='round',zorder=7));ax.text(661,111.5,'!',fontsize=10,color='white',fontweight='bold',ha='center',va='center',zorder=9)
T(632,66,'Other half: unchecked',7.8,ink,'bold');T(632,44,'We count errors\nleft here',7.8,soft)
go((130,196),(140,196));go((246,196),(259,240),rad=-.1);go((246,190),(258,170));go((246,184),(259,100),rad=.1)
go((434,250),(455,228),rad=-.15);go((434,166),(455,166));go((434,82),(455,104),rad=.15)
go((542,226),(576,226),GRN);go((542,112),(576,112),RED)
tmp=O/'_f1.pdf';f.savefig(tmp);plt.close(f)
doc=pdf.open(tmp);page=doc[0];W,H=page.rect.width,page.rect.height+27*page.rect.width/710;u=W/710
page.insert_htmlbox((13*u,H-110*u,127*u,H-64*u),'<div style="text-align:center"><span style="font-family:bn">কত ছিল</span> the <span style="font-family:bn">গড়</span> cash flow from 2004 to 2006?</div>',css="@font-face{font-family:bn;src:url(NotoSerifBengali.ttf)}body{font-size:7.6pt;line-height:1.25;color:#1B2A34;font-family:sans-serif}",archive=pdf.Archive(str(A/'fonts')))
doc.subset_fonts();doc.save(O/'Figure_1.pdf',garbage=4,deflate=True);doc.close();tmp.unlink()
# ---------- Figure 2
f=plt.figure(figsize=(7.1,6.0));g=f.add_gridspec(2,1,height_ratios=[1.42,1],hspace=.46,left=.085,right=.985,top=.885,bottom=.075);a=g[0].subgridspec(1,2,wspace=.16);b=g[1].subgridspec(1,4,wspace=.28)
top=[f.add_subplot(a[i]) for i in range(2)]
for i,(ax,l) in enumerate(zip(top,LANG)):
 for k in ['Rules','Locked','Lite','Full','Self4R','NLL','NLL+Panel']:
  z=cv[(cv.lang==l)&(cv.label=='wrong')&(cv.screen==k)];hero=k in('Lite','NLL','NLL+Panel')
  if k in('NLL+Panel',):ax.fill_between(100*z.quota,100*z.low,100*z.high,color=C[k],alpha=.13,lw=0)
  ax.plot(100*z.quota,100*z.value,color=C[k],lw=2 if hero else 1.3,ls='-' if hero else ('--' if k in('Rules','Locked') else '-.'),label=N[k])
 base=z.value.iloc[0];q=np.linspace(0,.9,91);ax.plot(100*q,100*np.maximum(0,(base-q)/(1-q)),color=ink,lw=.9,ls=':',label='Perfect ranking')
 ax.axvline(50,color=line,lw=1,zorder=0);ax.set(xlim=(0,90),ylim=(0,50),xticks=range(0,91,15),xlabel='Answers sent to review (%)',title=LANG[l]);ax.title.set_position((0,1));ax.set_title(LANG[l],loc='left');ax.grid(axis='y',color=line,lw=.6)
 ax.set_title('');ax.set_title(LANG[l],loc='left');tag(ax,'AB'[i])
top[0].set_ylabel('Mismatches among\nunchecked answers (%)')
h,n=top[0].get_legend_handles_labels();f.legend(h,n,loc='upper center',ncol=4,bbox_to_anchor=(.53,.995),columnspacing=1.6,handlelength=2.4)
lv=read('levels')
for i,(k,c,xt,xl) in enumerate([('Rule flags',C['Rules'],['0','1','2','3+'],'Flags raised'),('Panel votes against',C['Lite'],list('01234'),'Models that disagree'),('Samples that differ',C['Self4R'],list('01234'),'Samples that differ'),('Token probability',C['NLL'],['High','','Mid','','Low'],'Probability, by fifth')]):
 ax=f.add_subplot(b[i])
 for l,o,mk,al in [('english',-.11,'o',1),('bilingual',.11,'s',.5)]:
  z=lv[(lv.lang==l)&(lv.signal==k)].sort_values('level');xx=np.arange(len(z))+o
  ax.errorbar(xx,100*z.rate,yerr=100*np.array([z.rate-z.low,z.high-z.rate]).clip(0),fmt=mk,ms=4.2,color=c,mfc=c if l=='english' else 'white',lw=1,label='English' if l=='english' else 'Mixed')
 ax.set(ylim=(-3,103),yticks=range(0,101,20),xticks=range(len(xt)),xticklabels=xt,xlabel=xl);ax.grid(axis='y',color=line,lw=.6);tag(ax,'CDEF'[i],x=-.06)
 if i==0:ax.set_ylabel('Mismatch rate (%)');ax.legend(loc='upper left',handletextpad=.2,borderpad=0)
 else:ax.set_yticklabels([])
out(f,2)
# ---------- Figure 3
def forest(ax,rows,j,lab='wrong',langs=('english','bilingual'),xl='',flip=1):
 ax.axvline(0,color=ink,lw=.8,zorder=1);n=len(rows)
 for i,(a,b,t,c) in enumerate(rows):
  y=n-1-i
  if i%2==0:ax.axhspan(y-.5,y+.5,color='#F5F7F8',zorder=0,lw=0)
  for l,o,mk in zip(langs,(.17,-.17),'os'):
   r=pr(l,lab,j,a,b);k=100 if j!='AP' else 1
   ax.plot([k*r.low,k*r.high],[y+o]*2,color=c,lw=1.7,solid_capstyle='round',zorder=2);ax.plot(k*r['diff'],y+o,mk,ms=4.8,color=c,mfc=c if l=='english' else 'white',mew=1.2,zorder=3)
 ax.set(yticks=range(n),yticklabels=[r[2] for r in rows][::-1],ylim=(-.55,n-.45),xlabel=xl);ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False)
f=plt.figure(figsize=(7.1,6.1));g=f.add_gridspec(2,2,height_ratios=[1.28,1],wspace=.07,hspace=.42,left=.285,right=.985,top=.93,bottom=.1)
ks=['Rules','Locked','D','Lite','Full','NLL','Self4R','NLL+Panel']
for i,(j,xl) in enumerate([('50','Mismatches among unchecked answers (%)'),('AP','Average precision')]):
 ax=f.add_subplot(g[0,i]);k0=100 if j=='50' else 1
 for r,k in enumerate(ks):
  y=len(ks)-1-r
  if r%2==0:ax.axhspan(y-.5,y+.5,color='#F5F7F8',zorder=0,lw=0)
  for l,o,mk in [('english',.17,'o'),('bilingual',-.17,'s')]:
   z=met(l,'wrong',k,j);ax.plot([k0*z.low,k0*z.high],[y+o]*2,color=C[k],lw=1.7,solid_capstyle='round');ax.plot(k0*z.value,y+o,mk,ms=4.8,color=C[k],mfc=C[k] if l=='english' else 'white',mew=1.2)
 ax.set(yticks=range(len(ks)),yticklabels=[N[k].replace(' (panel + rules)','') for k in ks][::-1] if i==0 else [],ylim=(-.55,len(ks)-.45),xlabel=xl);ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.set_title(['Half of answers reviewed','Whole ranking'][i],loc='left');tag(ax,'AB'[i])
 ax.grid(axis='x',color=line,lw=.6)
rows=[('NLL','Lite','Instead of the panel:\nprobability − BiLNEF-Lite',C['NLL']),('Self4R','Lite','Instead of the panel:\nfour samples + rules − BiLNEF-Lite',C['Self4R']),('NLL+Panel','NLL','On top of probability:\nadd four models',C['NLL+Panel']),('Self4+Panel','Self4','On top of four samples:\nadd four models',C['NLL+Panel'])]
for i,(j,xl) in enumerate([('50','Difference in unchecked mismatches (points)\n← fewer mismatches'),('AP','Difference in average precision\nbetter ranking →')]):
 ax=f.add_subplot(g[1,i]);forest(ax,rows,j,xl=xl);tag(ax,'CD'[i]);ax.set_title(['Replace or add, half reviewed','Replace or add, whole ranking'][i],loc='left')
 if i:ax.set_yticklabels([])
f.legend([plt.Line2D([],[],marker='o',color=ink,lw=1.5,ms=4.8),plt.Line2D([],[],marker='s',color=ink,mfc='white',lw=1.5,ms=4.8)],['English','Template-mixed'],loc='upper left',bbox_to_anchor=(.005,.995),ncol=1)
out(f,3)
# ---------- Figure 4
f=plt.figure(figsize=(7.1,5.8));g=f.add_gridspec(2,2,hspace=.48,wspace=.42,left=.155,right=.985,top=.895,bottom=.085,width_ratios=[1.1,1])
ax=f.add_subplot(g[0,0]);items=[('D','Lite','Panel votes'),('Self2','Self2R','Two samples'),('Self4','Self4R','Four samples'),('NLL','NLL+Rules','Token probability')]
for i,(a0,b0,nm) in enumerate(items):
 for l,o in [('english',.17),('bilingual',-.17)]:
  y=3-i+o;u,v=met(l,'wrong',a0,'AP').value,met(l,'wrong',b0,'AP').value;c=C['NLL+Panel'] if v>u else C['Lite']
  ax.annotate('',(v,y),(u,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.6,shrinkA=2,shrinkB=0,mutation_scale=9));ax.plot(u,y,'o' if l=='english' else 's',ms=4.8,color=soft,mfc=soft if l=='english' else 'white')
ax.set(yticks=range(4),yticklabels=[i[2] for i in items][::-1],xlabel='Average precision, alone → with rule count',xlim=(.58,.92),ylim=(-.5,3.5));ax.grid(axis='x',color=line,lw=.6);ax.tick_params(axis='y',length=0);ax.set_title('Adding the rule count',loc='left');tag(ax,'A')
ax=f.add_subplot(g[0,1]);forest(ax,[(b0,a0,nm,C['NLL+Panel'] if nm!='Token probability' else C['Lite']) for a0,b0,nm in items],'AP',xl='Change in average precision');ax.set_title('Size of the change',loc='left');tag(ax,'B')
fam=['Linguistic','Numeric','Evidence','Panel'];fc=['#3FA7D6','#0072B2','#8E5AA8','#D55E00'];p=read('permutation')
ax=f.add_subplot(g[1,0]);ax.axvline(0,color=ink,lw=.8)
for i,k in enumerate(fam):
 if i%2==0:ax.axhspan(2.5-i,3.5-i,color='#F5F7F8',lw=0,zorder=0)
 for l,o,mk in [('english',.17,'o'),('bilingual',-.17,'s')]:
  z=p[(p.lang==l)&(p.family==k)].iloc[0];ax.plot([z.low,z.high],[3-i+o]*2,color=fc[i],lw=1.7);ax.plot(z['drop'],3-i+o,mk,ms=4.8,color=fc[i],mfc=fc[i] if l=='english' else 'white',mew=1.2)
ax.set(yticks=range(4),yticklabels=['Linguistic (12)','Numeric (13)','Evidence (7)','Panel (1)'][::-1],xlabel='Loss in average precision when shuffled',ylim=(-.5,3.5));ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.set_title('BiLNEF-33: shuffle a group',loc='left');tag(ax,'C')
ax=f.add_subplot(g[1,1]);ax.axvline(0,color=ink,lw=.8)
for i,k in enumerate(['No Linguistic','No Numeric','No Evidence','Refit32']):
 if i%2==0:ax.axhspan(2.5-i,3.5-i,color='#F5F7F8',lw=0,zorder=0)
 for l,o,mk in [('english',.17,'o'),('bilingual',-.17,'s')]:
  z=met(l,'wrong',k,'AP');ax.plot([z.fl,z.fh],[3-i+o]*2,color=fc[i],lw=1.7);ax.plot(z.full_diff,3-i+o,mk,ms=4.8,color=fc[i],mfc=fc[i] if l=='english' else 'white',mew=1.2)
ax.set(yticks=range(4),yticklabels=['Linguistic','Numeric','Evidence','Panel'][::-1],xlabel='Loss in average precision when removed',ylim=(-.5,3.5));ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.set_title('BiLNEF-33: remove a group and refit',loc='left');tag(ax,'D')
f.legend([plt.Line2D([],[],marker='o',color=ink,lw=1.5,ms=4.8),plt.Line2D([],[],marker='s',color=ink,mfc='white',lw=1.5,ms=4.8)],['English','Template-mixed'],loc='upper center',bbox_to_anchor=(.57,1.0),ncol=2)
out(f,4)
# ---------- Figure 5
f=plt.figure(figsize=(7.1,6.5));g=f.add_gridspec(2,2,height_ratios=[1,1.08],hspace=.42,wspace=.36,left=.09,right=.985,top=.95,bottom=.07)
cost=pd.read_csv(O/'cost.csv').set_index('batch').per_question;sec={'Rules':0,'NLL':0,'Self4R':cost['external four samples'],'Lite':cost['external panel'],'Full':cost['external panel'],'NLL+Panel':cost['external panel'],'NLL+14B':cost['external one 14B'],'One14B':cost['external one 14B']}
ax=f.add_subplot(g[0,0]);off={'Rules':(7,3),'NLL':(7,0),'Self4R':(-6,9),'Lite':(6,4),'Full':(6,-9),'NLL+Panel':(6,-3),'NLL+14B':(7,0),'One14B':(7,2)};sh={'Self4R':'Four samples\n+ rules','Lite':'Lite','Full':'BiLNEF-33','NLL+Panel':'Probability\n+ panel','NLL+14B':'Probability\n+ one 14B','One14B':'One 14B + rules','Rules':'Rule count','NLL':'Token probability'}
for k,v in sec.items():
 y=100*met('english','wrong',k).value;c=C.get(k,'#4C9A7E' if k=='NLL+14B' else '#E08A4F');ax.plot(v,y,'o',ms=7,color=c);ax.annotate(sh[k],(v,y),off[k],textcoords='offset points',fontsize=7.2,color=c,va='center' if off[k][1]>-10 else 'top',ha='left' if off[k][0]>-3 else 'right')
ax.set(xlim=(-.08,1.85),ylim=(6,26),yticks=range(10,26,5),xlabel='Extra generation time (seconds per question)',ylabel='Mismatches among\nunchecked answers (%)');ax.grid(color=line,lw=.6);ax.set_title('What the extra time buys, English',loc='left');tag(ax,'A')
ax=f.add_subplot(g[0,1]);lab={}
for k in ['Rules','Lite','Full','Self4R','NLL','NLL+Panel']:
 v=[100*met('external',q,k).value for q in ('wrong','core_wrong','checked_wrong')];ax.plot([0,1,2],v,'-o',color=C[k],lw=1.9,ms=5);lab[k]=v
def spread(d,gap):
 o=sorted(d,key=d.get);y={};last=-1e9
 for k in o:y[k]=max(d[k],last+gap);last=y[k]
 sft=np.mean([d[k]-y[k] for k in o]);return {k:y[k]+sft for k in o}
for side,xx,ha in [(0,-.1,'right'),(2,2.08,'left')]:
 for k,y in spread({k:v[side] for k,v in lab.items()},3.3).items():ax.text(xx,y,f'{sh[k].replace(chr(10)," ")+"  " if side else ""}{lab[k][side]:.1f}',ha=ha,va='center',fontsize=7.2,color=C[k])
ax.set(xlim=(-.62,4.3),ylim=(26,94),xticks=[0,1,2],xticklabels=['Auto-\nmatic','Core\nanswer','AI-drafted,\nchecked'],ylabel='Unchecked mismatches (%)');ax.set_title('FinanceBench, n = 150',loc='left');tag(ax,'B')
ax=f.add_subplot(g[1,:]);ks=['Lite','Full','NLL','Self4R','NLL+14B','NLL+Panel'];cols=[('english','wrong','Primary'),('english','form_wrong','Form-\ntolerant'),('english','strict_wrong','Strict'),('english','scale_wrong','Scale\nmarker'),('english','tat_em','EM'),('bilingual','wrong','Primary'),('bilingual','form_wrong','Form-\ntolerant'),('bilingual','strict_wrong','Strict'),('bilingual','scale_wrong','Scale\nmarker'),('bilingual','tat_em','EM'),('external','wrong','Auto-\nmatic'),('external','core_wrong','Core\nanswer'),('external','checked_wrong','Checked')]
Z=np.array([[100*(met(l,q,k).value-met(l,q,'Rules').value) for l,q,_ in cols] for k in ks]);im=ax.imshow(Z,cmap='RdBu_r',vmin=-26,vmax=26,aspect='auto')
for i,k in enumerate(ks):
 for j,(l,q,_) in enumerate(cols):ax.text(j,i,f'{100*met(l,q,k).value:.1f}',ha='center',va='center',fontsize=7.6,color='white' if abs(Z[i,j])>17 else ink)
ax.set(xticks=range(13),xticklabels=[c[2] for c in cols],yticks=range(len(ks)),yticklabels=[N[k].replace(' (panel + rules)','') for k in ks]);ax.tick_params(length=0)
for sp in ax.spines.values():sp.set_visible(False)
for v in (4.5,9.5):ax.axvline(v,color='white',lw=5)
for x0,t0 in [(2,'English'),(7,'Template-mixed'),(11,'FinanceBench')]:ax.text(x0,-.62,t0,ha='center',va='bottom',fontsize=8,fontweight='bold')
P=ax.get_position();ax.set_position([.235,P.y0,.66,P.height-.02]);cb=f.colorbar(im,cax=f.add_axes([.915,P.y0,.014,P.height-.02]));cb.set_label('Points relative to rule count');cb.outline.set_visible(False)
ax.text(-.35,1.11,'C',transform=ax.transAxes,fontsize=10.5,fontweight='bold');ax.text(-.318,1.115,'Unchecked mismatches (%) by error label',transform=ax.transAxes,fontsize=8.5,fontweight='bold')
out(f,5)
# ---------- Figure 6
am=read('all_models');am=am[am.label=='form_wrong'];lg=pd.read_csv(O/'language.csv');lg=lg[lg.label=='form_wrong'];MN={'Qwen3-8B-SFT':'Qwen3-8B, fine-tuned','Qwen3-14B-SFT':'Qwen3-14B, fine-tuned','gpt-5.4-mini-2026-03-17':'GPT-5.4 mini','gpt-5.6-luna':'GPT-5.6 luna','gpt-5.6-sol':'GPT-5.6 sol','gpt-5.6-terra':'GPT-5.6 terra','Qwen3-14B':'Qwen3-14B *','Qwen3-8B':'Qwen3-8B *','Phi-3.5-mini-instruct':'Phi-3.5-mini *','SmolLM2-1.7B-Instruct':'SmolLM2-1.7B *'};ks=list(MN)
f=plt.figure(figsize=(7.1,4.1));g=f.add_gridspec(1,2,wspace=.08,left=.215,right=.985,top=.86,bottom=.13)
ax=f.add_subplot(g[0]);ax.axvline(0,color=ink,lw=.8)
for i,k in enumerate(ks):
 y=len(ks)-i
 if i%2==0:ax.axhspan(y-.5,y+.5,color='#F5F7F8',lw=0,zorder=0)
 for l,o,mk in [('english',.17,'o'),('bilingual',-.17,'s')]:
  z=am[(am.model==k)&(am.lang==l)&(am.screen=='Lite')&(am.metric=='50')].iloc[0];ax.plot([100*z.rl,100*z.rh],[y+o]*2,color=C['Lite'],lw=1.6,solid_capstyle='round');ax.plot(100*z.vs_rules,y+o,mk,ms=4.6,color=C['Lite'],mfc=C['Lite'] if l=='english' else 'white',mew=1.2)
ax.set(yticks=range(0,len(ks)+1),yticklabels=['All ten',*[MN[k] for k in ks][::-1]],ylim=(-.6,len(ks)+.5),xlabel='BiLNEF-Lite minus rule count (points)\n← fewer unchecked mismatches');ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.set_title('Other models as a warning',loc='left');tag(ax,'A')
ax.text(-14,0,'not pooled',fontsize=7.2,color=soft,va='center',ha='center')
ax=f.add_subplot(g[1]);ax.axvline(0,color=ink,lw=.8)
for i,k in enumerate([*ks,'All ten']):
 y=len(ks)-i;z=lg[lg.model==k].iloc[0];c=C['Full'] if k!='All ten' else ink
 if i%2==0:ax.axhspan(y-.5,y+.5,color='#F5F7F8',lw=0,zorder=0)
 ax.plot([100*z.low,100*z.high],[y,y],color=c,lw=1.8,solid_capstyle='round');ax.plot(100*z['diff'],y,'D' if k=='All ten' else 'o',ms=5,color=c)
ax.set(yticks=[],ylim=(-.6,len(ks)+.5),xlabel='Mixed minus English mismatches (points)\nmore mismatches in mixed form →');ax.spines['left'].set_visible(False);ax.set_title('Same 182 questions, two forms',loc='left');tag(ax,'B')
f.legend([plt.Line2D([],[],marker='o',color=C['Lite'],lw=1.5,ms=4.6),plt.Line2D([],[],marker='s',color=C['Lite'],mfc='white',lw=1.5,ms=4.6)],['English','Template-mixed'],loc='upper left',bbox_to_anchor=(.005,.99))
out(f,6)
# ---------- Figure S1
f,axs=plt.subplots(2,2,figsize=(7.1,6.3));f.subplots_adjust(left=.115,right=.985,top=.95,bottom=.075,hspace=.4,wspace=.42);a,b,c,e=axs.flat
ct=pd.read_csv(O/'contrasts.csv');u=ct[(ct['size']=='14B')&(ct.stratum=='all')].set_index('score');a.axvline(0,color=ink,lw=.8)
for i,k in enumerate(['stripped','tat_em','strict','primary']):
 z=u.loc[k];cc=[C['Rules'],C['Lite'],C['NLL'],C['NLL+Panel']][i];a.plot([100*z.low,100*z.high],[i,i],color=cc,lw=2);a.plot(100*z.delta,i,'o',color=cc,ms=6)
a.set(yticks=range(4),yticklabels=['EM, scale\ndeleted','EM','Strict','Primary'],xlabel='Fine-tuned minus base (points)',ylim=(-.5,3.5));a.set_title('Qwen3-14B under four rules',loc='left');a.grid(axis='x',color=line,lw=.6);tag(a,'A')
z=pd.read_csv(O/'matrix.csv',index_col=0).values;b.imshow(np.sqrt(z),cmap='Blues',aspect='auto')
for i in range(3):
 for j in range(3):b.text(j,i,str(z[i,j]),ha='center',va='center',color='white' if z[i,j]>200 else ink,fontsize=9)
b.set(xticks=range(3),yticks=range(3),xticklabels=['Loss','Same','Gain'],yticklabels=['Loss','Same','Gain'],xlabel='Change under EM',ylabel='Change under strict rule');b.set_title('Items by verdict change',loc='left');b.tick_params(length=0);tag(b,'B')
r=pd.read_csv(O/'ranking.csv').set_index('model')[['primary','strict','tat_em']].rank(ascending=False);nm={'Qwen3-8B-SFT':'Qwen3-8B-SFT','Qwen3-14B-SFT':'Qwen3-14B-SFT','Qwen3-14B':'Qwen3-14B','Qwen3-8B':'Qwen3-8B','Phi-3.5-mini-instruct':'Phi-3.5-mini','SmolLM2-1.7B-Instruct':'SmolLM2-1.7B','gpt-5.4-mini-2026-03-17':'GPT-5.4 mini','gpt-5.6-luna':'GPT-5.6 luna','gpt-5.6-sol':'GPT-5.6 sol','gpt-5.6-terra':'GPT-5.6 terra'}
for k,v in r.iterrows():
 h={'Qwen3-14B-SFT':C['Lite'],'Qwen3-14B':C['NLL']}.get(k,'#B6C1C9');c.plot(range(3),v.values,'-o',ms=4.5,color=h,lw=2.2 if h!='#B6C1C9' else 1.2,zorder=3 if h!='#B6C1C9' else 1);c.text(-.12,v.primary,nm[k],ha='right',va='center',fontsize=7,color=h if h!='#B6C1C9' else soft)
c.set(xticks=range(3),xticklabels=['Primary','Strict','EM'],yticks=[],xlim=(-1.25,2.15),ylim=(10.5,.5));c.spines['left'].set_visible(False);c.set_title('Rank of ten configurations',loc='left');tag(c,'C')
u=pd.read_csv(O/'panels.csv')
for l,cc,o,mk in [('english',C['Lite'],-.05,'o'),('bilingual',C['Full'],.05,'s')]:
 v=u[(u.lang==l)&(u.screen=='Lite')];e.scatter(v['size']+o,100*v.q50,color=cc,s=18,marker=mk,alpha=.75);e.plot(range(1,5),v.groupby('size').q50.mean()*100,color=cc,lw=1.6,label=['English','Mixed'][l!='english'])
e.set(xticks=range(1,5),xlabel='Models in the panel',ylabel='Unchecked mismatches (%)');e.set_title('BiLNEF-Lite by panel size',loc='left');e.legend();e.grid(axis='y',color=line,lw=.6);tag(e,'D')
out(f,'S1')
# ---------- Figure S2
f,axs=plt.subplots(1,2,figsize=(7.1,3.9),sharey=True);f.subplots_adjust(left=.245,right=.985,top=.86,bottom=.13,wspace=.08);ks=['Rules','Locked','D','Lite','NLL','Self4R','NLL+Panel']
for i,(ax,l) in enumerate(zip(axs,LANG)):
 ax.axvline(0,color=ink,lw=.8)
 for r0,k in enumerate(ks):
  y=len(ks)-1-r0
  if r0%2==0:ax.axhspan(y-.5,y+.5,color='#F5F7F8',lw=0,zorder=0)
  for h,(j,cc,mk) in enumerate([('25','#3FA7D6','o'),('50','#0072B2','s'),('75','#1B2A34','^')]):
   z=met(l,'wrong',k,j);yy=y+(1-h)*.25;ax.plot([100*z.fl,100*z.fh],[yy]*2,color=cc,lw=1.5);ax.plot(100*z.full_diff,yy,mk,color=cc,ms=4.2,label=j+'% reviewed' if r0==0 else None)
 ax.set(yticks=range(len(ks)),yticklabels=[N[k].replace(' (panel + rules)','') for k in ks][::-1],xlabel='BiLNEF-33 minus alternative (points)',ylim=(-.5,len(ks)-.5));ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.set_title(LANG[l],loc='left');tag(ax,'AB'[i])
f.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.6,1.0));out(f,'S2')
# ---------- Figure S3
sb=pd.read_csv(O/'subsets.csv');names=list(dict.fromkeys(sb.subset));f,ax=plt.subplots(figsize=(7.1,4.0));f.subplots_adjust(left=.29,right=.985,top=.86,bottom=.12);ks=['Rules','Lite','Full','NLL','Self4R','NLL+Panel']
for i,nn in enumerate(names):
 y=len(names)-1-i
 if i%2==0:ax.axhspan(y-.5,y+.5,color='#F5F7F8',lw=0,zorder=0)
 for h,k in enumerate(ks):
  z=sb[(sb.subset==nn)&(sb.screen==k)].iloc[0];yy=y+.33-h*.132;ax.plot([100*z.low,100*z.high],[yy]*2,color=C[k],lw=1.2);ax.plot(100*z.value,yy,'o',ms=4,color=C[k],label=N[k].replace(' (panel + rules)','') if i==0 else None)
ax.set(yticks=range(len(names)),yticklabels=[f'{n} (n = {sb[sb.subset==n].n.iloc[0]})' for n in names][::-1],xlabel='Mismatches among unchecked answers (%)',xlim=(0,85),ylim=(-.5,len(names)-.5));ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.grid(axis='x',color=line,lw=.6);f.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.6,1.0));out(f,'S3')
for q in O.glob('Figure_*.pdf'):
 doc=pdf.open(q);doc[0].get_pixmap(dpi=600).save(q.with_suffix('.png'));doc.close()
