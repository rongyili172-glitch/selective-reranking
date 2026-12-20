"""Original, editable vector artwork. Dimensions use the journal's 119 mm width."""
import json,sys,hashlib,shutil,csv,math
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch,Polygon
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from matplotlib import font_manager
root=Path(__file__).resolve().parents[2]
out=root/'06_Results/figures';out.mkdir(exist_ok=True)
data=out/'data';data.mkdir(exist_ok=True)
preview=out/'preview';preview.mkdir(exist_ok=True)
paper=root/'07_Manuscript/figures'
tables=root/'06_Results/tables'
W=119/25.4*72
ink='#182B3C';body='#30485C';teal='#006759';rust='#99451D';blue='#275D94'
mid='#506576';light='#C2CDD4';pale='#F1F5F7';paleT='#EAF5F2';paleR='#FBF1E9'
font='Arial' if any(f.name=='Arial' for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':[font,'DejaVu Sans'],'font.size':8.5,
 'axes.labelsize':8.5,'axes.labelcolor':ink,'text.color':ink,'legend.fontsize':8.2,
 'xtick.labelsize':8,'ytick.labelsize':8,'xtick.color':body,'ytick.color':body,
 'axes.edgecolor':mid,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
 'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,
 'legend.frameon':False,'lines.linewidth':1.2,'lines.markersize':4.1,'pdf.fonttype':42,'ps.fonttype':42,
 'svg.fonttype':'none','svg.hashsalt':'JIIS-pairs','figure.facecolor':'white','savefig.facecolor':'white',
 'axes.unicode_minus':True,'axes.formatter.useoffset':False,'mathtext.fontset':'dejavusans'})
def sheet(H):
 f=plt.figure(figsize=(W/72,H/72),dpi=144)
 a=f.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0));a.axis('off')
 return f,a
def wording(a,x,y,s,size=8.5,color=ink,bold=False,ha='left',**kwargs):
 return a.text(x,y,s,size=size,color=color,fontweight='bold' if bold else 'normal',ha=ha,va='center',linespacing=1.23,**kwargs)
def line(a,points,col=mid,w=.85):
 a.plot(*zip(*points),color=col,lw=w,solid_capstyle='butt',solid_joinstyle='miter')
def arrow(a,x1,y1,x2,y2,col=mid,w=.85):
 a.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=8.2,linewidth=w,color=col,
    shrinkA=0,shrinkB=.3,capstyle='butt',joinstyle='miter'))
def box(a,x,y,w,h,fill='white',edge=light,lw=.75):
 a.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=edge,linewidth=lw))
def export(f,num):
 name=f'Fig{num}'
 f.canvas.draw()
 # Physical text boundary check before writing the proof image.
 renderer=f.canvas.get_renderer()
 for t in f.findobj(mpl.text.Text):
  if t.get_visible() and t.get_text().strip() and not t.get_clip_on():
   b=t.get_window_extent(renderer=renderer)
   if b.x0<-.25 or b.y0<-.25 or b.x1>f.bbox.x1+.25 or b.y1>f.bbox.y1+.25:
    raise ValueError((name,'outside',t.get_text(),b,f.bbox))
 f.savefig(preview/(name+'.png'),dpi=220)
 if '--publish' in sys.argv:
  f.savefig(out/(name+'.pdf'),metadata={'Creator':'Matplotlib','CreationDate':None,'ModDate':None})
  f.savefig(out/(name+'.svg'),metadata={'Date':None})
  f.savefig(out/(name+'.eps'),format='eps',dpi=1200)
  shutil.copy2(out/(name+'.pdf'),paper/(name+'.pdf'))
 print(name,round(f.get_figwidth()*25.4,2),'by',round(f.get_figheight()*25.4,2),'mm',font)
 plt.close(f)
def one():
 ident='5ae15c735542997b2ef7d1a4'
 def item(path):
  with (root/path).open(encoding='utf8') as fp:return next(r for r in map(json.loads,fp) if r['id']==ident)
 q=item('04_Data/check.jsonl')
 S,B,A=[item(f'06_Results/raw_predictions/check/{k}.jsonl') for k in ['set','bm25','switch_80']]
 assert S['presented']==[9,3] and A['presented']==[9,5] and set(q['support'])=={5,9}
 assert S['pred']=='1977' and A['pred']=='1945' and q['answers']==['1945']
 assert 'Michael Leunig' in q['docs'][9][1] and '1945' in q['docs'][5][1] and '1977' in q['docs'][3][1]
 entries=[]
 for r in (S,A):
  j=r['presented'][1]
  entries.append(dict(method=r['method'],second_passage=q['docs'][j][0],answer=r['pred'],rank=B['bm_order'].index(j)+1,
                  confidence=r['intermediate'].get('confidence'),passage_ids=r['presented']))
 (data/'Fig1.json').write_text(json.dumps(dict(split='check',id=ident,question=q['question'],support=q['support'],
   first=q['docs'][9][0],rows=entries,reference=q['answers']),ensure_ascii=False,indent=2),'utf8')
 f,a=sheet(152)
 wording(a,3,13,'In what year was the man who released “Billy the Rabbit”\nwith Gyan born?',10.1,ink,True)
 box(a,3,33,W-6,33,pale,pale,0)
 line(a,[(3,33),(3,66)],blue,2.2)
 wording(a,11,42,'Billy the Rabbit',9.1,blue,True)
 wording(a,W-11,42,'Shared passage',8.1,mid,False,'right')
 wording(a,11,56,'Gyan and Michael Leunig released the album in 2006.',8.8)
 x1,x2=82,W-82
 line(a,[(W/2,66),(W/2,72)],mid)
 line(a,[(x1,72),(x2,72)],mid)
 for j,(x,label,clr,entry) in enumerate(zip([x1,x2],['Always rerank with Qwen','Selective reranking'],[rust,teal],entries)):
  arrow(a,x,72,x,81)
  wording(a,x,89,label,8.6,clr,True,'center')
  wording(a,x,104,entry['second_passage'],9.4,ink,True,'center')
  wording(a,x,117,'BM25 rank '+str(entry['rank'])+' of 10',8.3,mid,False,'center')
  line(a,[(x-61,127),(x+61,127)],light,.6)
  wording(a,x,140,'Answer   '+entry['answer']+'   ('+('incorrect' if j==0 else 'correct')+')',8.8,clr,True,'center')
 line(a,[(W/2,84),(W/2,147)],light,.55)
 export(f,1)
def two():
 config=json.loads((root/'08_Logs/method_lock.json').read_text('utf8'))
 assert config['parameters']['threshold']==.8 and config['parameters']['evidence_budget']==2
 (data/'Fig2.json').write_text(json.dumps({'method':config['parameters'],'features':json.loads((root/'03_Code/configs/logit_l2_1.json').read_text('utf8'))['features']},indent=2),'utf8')
 f,a=sheet(209)
 center=W/2;left,right=80,W-80
 wording(a,center,8,'Question and candidate passages with titles',9.6,ink,True,'center')
 arrow(a,center,16,center,26)
 box(a,2,27,W-4,56,pale,pale,0)
 wording(a,center,37,'Score every unordered passage pair',9.2,blue,True,'center')
 seg=(W-12)/3
 for j,(l1,l2) in enumerate([('Relevance','of each passage'),('Question terms','added by each'),('Title mentions','and competing links')]):
  xx=6+(j+.5)*seg
  if j:line(a,[(6+j*seg,48),(6+j*seg,76)],light,.65)
  wording(a,xx,55,l1,8.6,body,True,'center')
  wording(a,xx,68,l2,8.4,body,False,'center')
 arrow(a,center,83,center,94)
 wording(a,center,102,'Largest softmax probability over pairs',9.2,ink,True,'center')
 line(a,[(center,110),(center,116)],mid)
 line(a,[(left,116),(right,116)],mid)
 for x,lbl,description,title,clr,fill in [(left,'At least 0.80','Keep the highest-scoring pair','No selection call',teal,paleT),
      (right,'Below 0.80','Qwen selects two from the pool','One selection call',rust,paleR)]:
  arrow(a,x,116,x,135,clr)
  wording(a,x+(7 if x==right else -7),125,lbl,8.5,clr,True,'left' if x==right else 'right')
  box(a,x-76,136,152,34,fill,clr,.75)
  wording(a,x,146,title,9.1,clr,True,'center')
  wording(a,x,159,description,8.4,ink,False,'center')
  line(a,[(x,170),(x,180)],mid)
 line(a,[(left,180),(right,180)],mid)
 arrow(a,center,180,center,191)
 wording(a,center,200,'Qwen3-4B reads two passages in BM25 order and answers',9.,ink,True,'center')
 export(f,2)
def grid(ax):
 ax.set_axisbelow(True);ax.grid(axis='y',color='#D6DDE2',linewidth=.5)
 ax.tick_params(axis='both',pad=3)
def five():
 z=pd.read_csv(tables/'title_mask.csv')
 z=z[z.split.isin(['hotpot','twowiki_all','musique'])].copy()
 assert set(z.n)=={7405,9825,1252} and len(z)==15
 z.to_csv(data/'Fig5.csv',index=False)
 H=171
 f=plt.figure(figsize=(W/72,H/72),dpi=144)
 labs=['HotpotQA','2WikiMultihopQA','MuSiQue-Ans']
 lines=[]
 for cx,key in enumerate(['complete','calls']):
  l=24+cx*165
  ax=f.add_axes([l/W,32/H,139/W,102/H])
  for j,(d,c,m,ls) in enumerate([('hotpot',blue,'o','-'),('twowiki_all',teal,'s',(0,(4,2))),('musique',rust,'^',(0,(1.3,1.6)))]):
   x=z[z.split==d].sort_values('masked')
   t=x.masked.to_numpy()*100;y=x[key].to_numpy()*100
   h=ax.errorbar(t,y,yerr=np.vstack((y-100*x[key+'_lo'].to_numpy(),100*x[key+'_hi'].to_numpy()-y)),
                 color=c,marker=m,linestyle=ls,lw=1.25,capsize=2.1,elinewidth=.8,capthick=.8,
                 markersize=[3.2,5.3,4.3][j],mfc=c if j==0 else 'none',mec=c,mew=.8,zorder=5-j)
   if cx==0:lines.append(h[0])
  grid(ax)
  ax.set(xlim=(-4,104),xticks=[0,25,50,75,100],ylim=(-2,104),yticks=[0,25,50,75,100])
  ax.set_title(['(a)  Complete coverage (%)','(b)  Questions routed (%)'][cx],loc='left',color=ink,fontsize=8.6,fontweight='bold',pad=6)
 f.legend(lines,labs,loc='upper center',bbox_to_anchor=(.5,1.005),ncol=3,columnspacing=1.25,handlelength=2.3,handletextpad=.5,fontsize=8.3)
 f.text(.515,.042,'Probability of hiding a passage title (%)',color=body,fontsize=8.7,ha='center',va='center')
 export(f,5)
def three():
 # Held-out threshold sensitivity. Denominators and changes are checked against both observed branches.
 split='hotpot'
 source=root/'05_Experiments/sensitivity'/f'{split}_thresholds.csv'
 z=pd.read_csv(source,dtype={'rule':str})
 assert len(z)==15 and (z.n==7405).all() and z.iloc[-1].rule=='always'
 baseline=pd.read_csv(tables/f'{split}_overall.csv').set_index('method')
 ordered=z.iloc[:-1].copy()
 ordered['threshold']=ordered.rule.astype(float)
 assert ordered.threshold.is_monotonic_increasing and ordered.calls.is_monotonic_increasing
 subset=ordered[ordered.threshold==.8].iloc[0]
 v=np.flatnonzero(ordered.threshold.to_numpy()==.8)[0]
 for key in ['complete','recall','em','f1','tokens']:
  u,s=baseline.loc['full',key],baseline.loc['set',key]
  np.testing.assert_allclose([z[key].iat[0],z[key].iat[-1],subset[key]],[u,s,baseline.loc['switch_80',key]],atol=1e-12,rtol=0)
  ordered[key+'_random']=(1-ordered.fraction)*u+ordered.fraction*s
 ordered.to_csv(data/'Fig3.csv',index=False)
 H=177;f=plt.figure(figsize=(W/72,H/72),dpi=144)
 legs=[]
 for j,key in enumerate(['complete','f1']):
  x=ordered.threshold.to_numpy();p=100*ordered[key].to_numpy();r=100*ordered[key+'_random'].to_numpy()
  l=24+j*166
  ax=f.add_axes([l/W,33/H,137/W,106/H]);grid(ax)
  vals=np.r_[p,r]
  gap=vals.max()-vals.min();pad=max(.15,.11*gap)
  ax.set_ylim(vals.min()-pad,vals.max()+pad)
  from matplotlib.ticker import MaxNLocator
  ax.yaxis.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10],min_n_ticks=3))
  ax.axvline(.8,color=mid,ls=(0,(2,2)),lw=.75,zorder=1)
  a,=ax.plot(x,p,color=teal,lw=1.25,marker='o',markersize=3.1,mfc='white',mew=.8,zorder=3)
  b,=ax.plot(x,r,color=blue,lw=1.2,ls=(0,(4,2)),marker=None,zorder=2)
  c,=ax.plot([x[v]],[p[v]],color=rust,marker='D',ms=5.6,mec='white',mew=.6,ls='none',zorder=4)
  if j==0:legs=[a,b,c]
  ax.set(xlim=(-.025,1.025),xticks=[0,.2,.4,.6,.8,1.],xticklabels=['0','.2','.4','.6','.8','1'])
  ax.set_title(['(a)  Complete coverage (%)','(b)  Answer F1'][j],loc='left',color=ink,fontsize=8.6,fontweight='bold',pad=6)
 f.legend(legs,['Pair confidence','Uniform allocation','Fixed threshold'],loc='upper center',bbox_to_anchor=(.5,1.003),
          ncol=3,columnspacing=1.15,handlelength=2.05,handletextpad=.42,fontsize=8.2)
 f.text(.515,.041,'Threshold for reranking',color=body,fontsize=8.7,ha='center',va='center')
 export(f,3)

def four():
 # Logical tokens are reported for every query. Timing uses a separate balanced, uncached sample.
 methods=['bm25','full','tree_pair','switch_80','set','all']
 labs=['BM25','Pair logit','Pair trees','Selective','Always','Full pool']
 allq=pd.read_csv(tables/'hotpot_overall.csv').set_index('method').loc[methods]
 t=pd.read_csv(root/'05_Experiments/efficiency/times.csv')
 agg=pd.read_csv(tables/'latencies.csv').set_index('method').loc[methods]
 assert (allq.n==7405).all() and (agg.n==180).all()
 np.testing.assert_allclose(allq.reader_t+allq.selector_t,allq.tokens)
 qty=allq[['n','reader_t','selector_t','tokens']].copy()
 qty['timed_n']=agg.n
 for pct in [10,50,90,95]:
  qty['p'+str(pct)]=t.groupby('method').active_ms.quantile(pct/100).loc[methods]/1000
 qty['mean']=agg.mean_ms/1000
 np.testing.assert_allclose(qty.p50,agg.median_ms/1000)
 np.testing.assert_allclose(qty.p90,agg.p90_ms/1000)
 qty.to_csv(data/'Fig4.csv',index_label='method')
 H=181;f=plt.figure(figsize=(W/72,H/72),dpi=144)
 y=np.arange(len(methods))
 ax=f.add_axes([54/W,26/H,123/W,119/H]);bx=f.add_axes([202/W,26/H,125/W,119/H])
 for p in [ax,bx]:
  p.set_axisbelow(True);p.grid(axis='x',color='#D6DDE2',lw=.5)
  p.tick_params(axis='y',length=0,pad=5)
  p.set_ylim(len(y)-.45,-.55)
  p.axhspan(2.5,3.5,facecolor=paleT,lw=0,zorder=0)
  p.spines.left.set_visible(False)
  p.set_yticks(y)
 ax.set_yticklabels(labs)
 ax.get_yticklabels()[3].set_color(teal);ax.get_yticklabels()[3].set_weight('bold')
 bx.set_yticklabels([])
 b1=ax.barh(y,qty.reader_t,height=.48,color=blue,linewidth=0)
 b2=ax.barh(y,qty.selector_t,left=qty.reader_t,height=.48,color='#E5B187',edgecolor=rust,hatch='////',linewidth=.5)
 for bar,value in zip(b2,qty.selector_t,strict=True):
  if value==0:bar.set_visible(False)
 ax.set_xlim(0,2000 if qty.tokens.max()<=2000 else 2500)
 ax.set_xticks(np.arange(0,ax.get_xlim()[1]+1,500))
 ax.set_title('(a)  Mean tokens',loc='left',color=ink,fontsize=8.7,fontweight='bold',pad=6)
 bx.set_title('(b)  Latency (s)',loc='left',color=ink,fontsize=8.7,fontweight='bold',pad=6)
 for i,m in enumerate(methods):
  row=qty.loc[m];c=teal if i==3 else ink
  h=bx.errorbar([row.p50],[i],xerr=[[row.p50-row.p10],[row.p90-row.p50]],color=c,marker='o',ms=4.2,lw=1.0,
                  elinewidth=1.05,capthick=.8,capsize=2.6,ls='none')
 from matplotlib.ticker import MaxNLocator
 bx.set_xlim(0,max(qty.p90)*1.08)
 bx.xaxis.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10]))
 f.legend([b1,b2[3],h],['Reader','Selector','Median and 10th–90th percentiles'],loc='upper center',bbox_to_anchor=(.51,1.003),
          ncol=3,columnspacing=1.35,handlelength=1.8,handletextpad=.55,fontsize=8.1)
 export(f,4)
def main():
 which=[int(v) for v in sys.argv[1:] if v.isdigit()] or [1,2,3,4,5]
 for v in which:{1:one,2:two,3:three,4:four,5:five}[v]()
if __name__=='__main__':main()
