"""Populate or verify inline manuscript rows using the archived analysis tables.

The typeset manuscript is a single editable .tex file. Only rows between
% data-begin NAME and % data-end NAME are generated. Use --preview NAME,
--write, or --check. No re-generation of experiments is performed here.
"""
import sys,csv,json,re,hashlib,math
from pathlib import Path
from functools import lru_cache
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parents[2]
article=root/'07_Manuscript/main.tex'
results=root/'06_Results'
sources={}
keys=['hotpot','twowiki_all','musique']
names=dict(zip(keys,['HotpotQA','2Wiki','MuSiQue']))
sizes=dict(zip(keys,[7405,12576,2417]))
two=dict(zip(keys,[7405,9825,1252]))
a='switch_80'
def num(v):
    assert abs(float(v)-int(v))<1e-8
    return format(int(v),',d')
def pct(v,d=2):
    assert math.isfinite(v)
    return f'{100*v:.{d}f}'
def sign(v,d=2):
    return '$'+f'{100*v:+.{d}f}'+'$'
def tokens(v):
    return f'{v:,.0f}'
def row(*items):
    return ' & '.join(map(str,items))+r' \\'
mid=r'\midrule'

@lru_cache(None)
def data(name,folder='tables'):
    path=results/folder/(name+'.csv')
    sources[path.relative_to(root).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path,low_memory=False)
def one(x,**kw):
    k=np.ones(len(x),bool)
    for name,v in kw.items():k&=(x[name]==v).to_numpy()
    t=x.loc[k]
    if len(t)!=1:raise ValueError((kw,len(t)))
    return t.iloc[0]
def group(split,m,g='all'):
    return one(data(split+'_groups'),group=g,method=m)
def diff(split,g,m,key):
    return one(data(split+'_paired'),group=g,proposed=a,baseline=m,metric=key)
def pools():
    for s in keys:
        u=data(s+'_competition','metrics')
        n=u.n_support.value_counts()
        assert len(u)==sizes[s] and n[2]==two[s] and set(n.index)<={2,3,4}
        q=u.candidates
        yield row(names[s],num(len(u)),f'{q.mean():.2f}',num(n[2]),num(n.get(3,0)),num(n.get(4,0)),pct(u.loc[u.n_support==2,'gold_visible'].mean(),1))

def hp():
    z=data('hotpot_overall')
    assert len(z)==22 and (z.n==7405).all()
    block=[
      [('bm25','BM25'),('tfidf','TF--IDF'),('rrf','Rank fusion'),('mmr','Marginal relevance'),
       ('walk','PageRank'),('title_link','Title and link bonus')],
      [('point','Summed logit'),('plain','Pair logit (16)'),('full','Pair logit (22)'),
       ('tree_point','Passage trees'),('tree_plain','Pair trees (16)'),('tree_pair','Pair trees (22)')],
      [('list','List prompt'),('set','Set prompt'),('anchor_80_90','Retain an anchor'),
       ('vote_80_10','Overlap vote'),(a,r'\textbf{Selective reranking}')],
      [('bm25_4','BM25, up to four'),('adaptive','Adaptive-$k$ (passages)'),('all','Full pool')],
      [('closed','No passages'),('gold','Annotated pair')]]
    assert set(z.method)=={m for b in block for m,l in b}
    for j,b in enumerate(block):
        if j:yield mid
        for m,label in b:
            t=one(z,method=m)
            passage=str(int(t.k)) if t.k==int(t.k) else f'{t.k:.2f}'
            cov,rec=('--','--') if m=='closed' else (pct(t.complete),pct(t.recall))
            yield row(label,passage,cov,rec,pct(t.em),pct(t.f1),pct(t.calls,1),tokens(t.tokens))
            if m=='adaptive':
                extra=data('hotpot_adaptive_reference').set_index('metric')
                assert (extra.n==7405).all() and (extra.changed==126).all()
                for r in extra.index:
                    assert abs(t[r]-extra.loc[r,'passage_rounding'])<1e-10
                ref=extra.gap_rounding
                yield row('Adaptive-$k$ (gaps)',f'{ref.k:.2f}',pct(ref.complete),pct(ref.recall),
                          pct(ref.em),pct(ref.f1),'0.0',tokens(ref.tokens))

def repairs():
    z=data('hotpot_transitions')
    z=z.loc[z.baseline=='set'].copy()
    assert z.n.sum()==7405
    z['code']=10*z.prior+z.after
    taken=[]
    pieces=[
        (r'$1\to 2$',[12]),(r'$0\to 2$',[2]),(r'$2\to 0$ or $1$',[20,21]),
        (r'$1\to 1$',[11]),('Other transitions',[0,1,10,22])]
    for label,codes in pieces+[('Total',sorted(z.code))]:
        if label=='Total':
            assert sorted(taken)==sorted(z.code)
            yield mid
        taken.extend(codes)
        h=z.loc[z.code.isin(codes)]
        up=h.f1_gain.sum();down=h.f1_loss.sum()
        yield row(label,num(h.n.sum()),num(up),num(h.n.sum()-up-down),num(down),sign(h.contribution_all.sum(),3))

def features():
    groups=[
        [('point','Summed passage features'),('joint','With joint coverage only'),('edge','With binary links only'),
         ('plain','With coverage and links (16)')],
        [('interactions','Interactions, no discount'),('title_only','Title multiplicity only'),
         ('degree_only','Link degrees only'),('both','Both discounts (22)')],
        [('tree_point','Passage trees'),('tree_plain','Pair trees (16)'),('tree_pair','Pair trees (22)')]]
    for j,b in enumerate(groups):
        if j:yield mid
        for m,label in b:
            scores=[]
            for s in keys:
                v=one(data(s+'_retrieval'),selector=m,group='two_support')
                assert v.n==two[s]
                scores.append(pct(v.complete))
            yield row(label,*scores)

def quota():
    z=data('hotpot_matched')
    k=data('hotpot_classifiers')
    assert (z.n_routed==2061).all() and (k.calls==2061).all()
    parts=[
      [('uniform_expectation','Uniform allocation'),('bm25_margin','BM25 cutoff gap'),
       ('pair_entropy','Pair entropy'),('pair_margin','Pair score gap'),
       ('weak_doc','Weaker passage marginal'),('pair_confidence','Pair confidence')],
      [('local_boost','Boosting, local signals'),('pair_boost','Boosting, pair signals'),
       ('lr_gain','Logistic, repair'),('lr_failure','Logistic, failure'),
       ('learned_coverage_gain','Ridge, coverage gain'),('learned_answer_gain','Ridge, F1 gain')],
      [('plain_confidence','Pair logit (16)'),('tree_pair_same_queries','Pair trees, same questions'),
       ('tree_pair_confidence','Pair trees, own scores')]]
    for j,b in enumerate(parts):
        if j:yield mid
        for m,name in b:
            t=one(z if m in set(z.policy) else k,policy=m)
            overlap=num(t.overlap) if m!='uniform_expectation' else '--'
            yield row(name,overlap,pct(t.complete),pct(t.f1),tokens(t.tokens))

def transfer():
    for m,label in [('bm25','BM25'),('point','Summed logit'),('plain','Pair logit (16)'),('full','Pair logit (22)'),
                    ('tree_pair','Pair trees (22)'),('set','Set prompt'),(a,r'\textbf{Selective}')]:
        scores=[]
        for s in keys[1:]:
            t=group(s,m);p=group(s,m,'support_2')
            assert t.n==sizes[s] and p.n==two[s]
            scores.extend([pct(p.complete),pct(t.recall),pct(t.em),pct(t.f1)])
        yield row(label,*scores)

def breakdown():
    for j,s in enumerate(keys):
        if j:yield mid
        groups=[('visible','Explicit'),('implicit','Implicit')]
        if s=='musique':groups.append(('support_3','Three'))
        if s!='hotpot':groups.append(('support_4','Four'))
        total=0
        for i,(g,label) in enumerate(groups):
            t=group(s,a,g);u=group(s,'full',g);r=group(s,'set',g)
            d=diff(s,g,'set','f1')
            assert d.n==t.n and abs(t.f1-r.f1-d.delta)<1e-10
            total+=t.n
            yield row(names[s] if i==0 else '',label,num(t.n),pct(t.calls,1),
                      pct(u.f1),pct(r.f1),pct(t.f1),sign(d.delta))
        assert total==sizes[s]

def scaling():
    for j,s in enumerate(keys):
        if j:yield mid
        t=data(s+'_scale')
        for k,(name,scale) in enumerate([('full','raw'),('full','scaled'),('tree_pair','raw'),('tree_pair','scaled')]):
            m=one(t,scorer=name,scale=scale,group='all')
            v=one(t,scorer=name,scale=scale,group='two_support')
            assert v.n==two[s] and m.n==sizes[s]
            label=('Logit' if name=='full' else 'Trees')+(', scaled' if scale=='scaled' else '')
            yield row(names[s] if k==0 else '',label,f'{v.ece10:.3f}',pct(m.rate,1),
                      pct(v.complete),pct(m.f1),tokens(m.tokens))

def roles():
    t=data('musique_steps')
    u=data('musique_step_deltas')
    v=data('musique_pairs')
    counts=0
    for name,key,label in [('three','3','Three'),('four','4','Four'),('long','all','Pooled')]:
        x=one(t,group=name,method=a)
        y=one(t,group=name,method='set')
        d=one(u,group=name,metric='f1')
        r=one(u,group=name,metric='recall')
        oracle=one(v,group=key,metric='f1')
        assert x.n==y.n==d.n==r.n==oracle.n
        assert abs(d.difference-(x.f1-y.f1))<1e-10 and abs(r.difference-(x.recall-y.recall))<1e-10
        assert abs(oracle.with_terminal-oracle.without_terminal-oracle.delta)<1e-10
        if key=='all':
            assert x.n==counts
            yield mid
        else:counts+=x.n
        def change(v):return '$'+format(int(v),'+d')+'$'
        yield row(label,num(x.n),change(x.earlier_hits-y.earlier_hits),change(x.last_hits-y.last_hits),
                  sign(r.difference),sign(d.difference),pct(oracle.without_terminal),pct(oracle.with_terminal))

renderers={'pools':pools,'hp':hp,'repairs':repairs,'features':features,'quota':quota,
           'transfer':transfer,'breakdown':breakdown,'scaling':scaling,'roles':roles}

def render(name):
    return '\n'.join(renderers[name]())+'\n'

def build(write=False):
    text=article.read_text('utf8')
    tags=re.findall(r'^% data-begin (\w+)$',text,re.M)
    assert tags and len(tags)==len(set(tags))
    rec={}
    for name in tags:
        body=render(name)
        begin=f'% data-begin {name}\n'
        end=f'% data-end {name}\n'
        assert text.count(begin)==text.count(end)==1
        pre,old=text.split(begin)
        original,post=old.split(end)
        if not write:assert original==body,f'Different rendered values in {name}'
        text=pre+begin+body+end+post
        rec[name]=dict(rows=body.count(r'\\'),sha256=hashlib.sha256(body.encode()).hexdigest())
    if write:
        article.write_text(text,encoding='utf8',newline='\n')
    (root/'08_Logs/manuscript_tables.json').write_text(json.dumps(dict(
        source_files=sources,inline_tables=rec,main_tex_sha256=hashlib.sha256(article.read_bytes()).hexdigest()),
        indent=2)+'\n','utf8')
    print(len(tags),'tables,',sum(x['rows'] for x in rec.values()),'rows,',len(sources),'input files.')

if __name__=='__main__':
    if sys.argv[1:2]==['--preview']:
        for name in sys.argv[2:]:print(name,render(name),sep='\n')
    elif sys.argv[1:]==['--write']:build(True)
    elif sys.argv[1:]==['--check']:build(False)
    else:raise SystemExit(__doc__)
