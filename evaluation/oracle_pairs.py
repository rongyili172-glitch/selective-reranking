"""Post hoc MuSiQue control: every two-passage subset of longer annotated chains.

Gold support IDs are used only to construct this diagnostic. No step labels or
gold answers are sent to the reader. All requests use the original answer
template and BM25 display rule. Aggregation weights each question once.
"""
import hashlib,itertools,json,math,os,random,sqlite3,sys,time
from collections import Counter
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from summarize import root,src,tables,metric,ci,read
from replay import Replay,digest
from cluster import cluster_ci
from step_support import source
from run import seen,Reader,dumps,sha,Pool,answer_prompt,scores
from evaluation.official import reference
from evaluation.scoring import normalize
from baselines.retrieval import tokens

log=root/'08_Logs'
original=src/'musique'/'calls.sqlite'
folder=src/'musique_pairs'
output=folder/'pairs.jsonl'
dbfile=folder/'calls.sqlite'
data=root/'04_Data/musique.jsonl'
fields=['f1','em','visible','tokens','recall','position_1']
def validate():
    design=json.loads((log/'method_lock.json').read_text('utf8'))
    for file,h in design['hashes'].items():
        assert digest(root/file)==h,file
    audit=json.loads((log/'replay_musique.json').read_text('utf8'))
    assert audit['official_answers']=='pass' and audit['verified_records']==16919
    assert digest(data)==audit['input_sha256']
    assert digest(source)==json.loads(source.with_suffix('.jsonl.meta.json').read_text('utf8'))['sha256']
    assert original.exists()
    db=sqlite3.connect(original.resolve().as_uri()+'?mode=ro',uri=True)
    assert db.execute('select count(*) from calls').fetchone()[0]==audit['unique_requests']
    db.close()

def questions():
    counts=Counter()
    ids=set()
    order=random.Random(17)
    for q,ann in zip(read(data),read(source),strict=True):
        i=q['id']
        assert i==ann['id'] and i not in ids and q['question']==ann['question']
        ids.add(i)
        steps=ann['question_decomposition']
        chain=[s['paragraph_support_idx'] for s in steps]
        h=len(chain)
        counts[h]+=1
        assert h==len(set(chain)) and sorted(chain)==q['support']
        assert q['answers'][0]==steps[-1]['answer']==ann['answer']
        if h==2:continue
        for idx in chain:
            a=ann['paragraphs'][idx]
            assert q['docs'][idx]==[a['title'],a['paragraph_text']]
        pool=Pool(q['question'],q['docs'])
        pairs=list(itertools.combinations(range(1,h+1),2))
        order.shuffle(pairs)
        for j,k in pairs:
            yield q,pool,chain,j,k
    assert counts=={2:1252,3:760,4:405} and len(ids)==2417

def request(prompt,cap=32):
    return dict(model='qwen3-4b',messages=[{'role':'user','content':prompt}],temperature=0,top_k=1,
                seed=17,max_tokens=cap,chat_template_kwargs={'enable_thinking':False})

class Inherit(Reader):
    def __init__(self):
        super().__init__(dbfile)
        self.old=sqlite3.connect(original.resolve().as_uri()+'?mode=ro',uri=True)
        self.inherited=0
    def ask(self,prompt,cap):
        req=request(prompt,cap)
        key=sha(req)
        if not self.db.execute('select 1 from calls where id=?',(key,)).fetchone():
            record=self.old.execute('select * from calls where id=?',(key,)).fetchone()
            if record:
                assert json.loads(record[1])==req
                with self.db:self.db.execute('insert into calls values(?,?,?,?,?)',record)
                self.inherited+=1
        ans=super().ask(prompt,cap)
        assert ans['key']==key
        return ans
    def close(self):
        self.old.close()
        self.db.close()
        self.http.close()

def present(pool,chain,j,k):
    selected=[chain[j-1],chain[k-1]]
    presented=[i for i in pool.order if i in selected]
    assert len(presented)==2
    return selected,presented

def contains_answer(q,idx):
    # Exact contiguous normalized tokens in one field. No cross-boundary matches.
    keys=[' '+s+' ' for a in q['answers'] if (s:=normalize(a))]
    return any(s in ' '+normalize(field)+' ' for field in q['docs'][idx] for s in keys)

def rowid(q,j,k):return f"{q['id']}#{j}-{k}"

def evaluate(reader,q,pool,chain,j,k):
    selected,shown=present(pool,chain,j,k)
    ans=reader.ask(answer_prompt(pool,shown),32)
    pred=ans['raw'].strip()
    h=len(chain)
    result=scores(q,shown,pred)
    assert result['n_hits']==2 and result['n_gold']==h and result['recall']==2/h and result['complete']==0
    return dict(id=rowid(q,j,k),question_id=q['id'],input_sha256=sha(q),method='annotated_pairs',budget=2,
        chain=chain,step_pair=[j,k],includes_last=(k==h),terminal_position=(shown.index(chain[-1])+1 if k==h else 0),
        bm_order=pool.order,selected=selected,presented=shown,selector_calls=[],answer=ans,pred=pred,gold=q['answers'],
        support=q['support'],metrics=result,visible_by_paragraph=[contains_answer(q,i) for i in shown])

def plan():
    validate()
    db=sqlite3.connect(original.resolve().as_uri()+'?mode=ro',uri=True)
    stored={r[0] for r in db.execute('select id from calls')}
    db.close()
    targets=set();ids=set();sizes=Counter()
    for q,pool,chain,j,k in questions():
        selected,shown=present(pool,chain,j,k)
        targets.add(sha(request(answer_prompt(pool,shown))))
        ids.add(rowid(q,j,k))
        sizes[(len(chain),k==len(chain))]+=1
    assert len(ids)==4710 and sizes=={(3,True):1520,(3,False):760,(4,True):1215,(4,False):1215}
    print('pairs',len(ids),'distinct prompts',len(targets),'shared',len(targets&stored),
          'new requests needed',len(targets-stored),sizes,flush=True)

def run():
    validate()
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    folder.mkdir(exist_ok=True)
    complete=seen(output)
    reader=Inherit()
    t=time.monotonic()
    print('Resuming with',len(complete),'pairs',flush=True)
    try:
        for ix,(q,pool,chain,j,k) in enumerate(questions(),1):
            i=rowid(q,j,k)
            if i in complete:
                r=complete.pop(i)
                assert r['input_sha256']==sha(q) and r['chain']==chain and r['step_pair']==[j,k]
                assert r['budget']==2 and r['selector_calls']==[]
                continue
            r=evaluate(reader,q,pool,chain,j,k)
            with output.open('a',encoding='utf8') as f:print(dumps(r),file=f)
            if ix%100==0 or ix in (1,4710):
                print(time.strftime('%Y-%m-%d %H:%M:%S'),ix,'fresh',reader.n,'shared',reader.inherited,
                      'seconds',round(time.monotonic()-t,1),flush=True)
        assert not complete and ix==4710
    finally:reader.close()

def summarize(frame):
    assert len(frame)==4710 and frame.id.nunique()==4710 and frame.question_id.nunique()==1165
    assert frame.groupby('question_id').size().value_counts().to_dict()=={3:760,6:405}
    assert (frame.recall==2/frame.steps).all() and frame.groupby('question_id').terminal.nunique().eq(2).all()
    by_pair=frame.groupby(['steps','pair','terminal'],as_index=False).agg(
        n=('question_id','size'),**{f:(f,'mean') for f in fields})
    assert len(by_pair)==9
    by_pair.to_csv(tables/'musique_pairs_by_step.csv',index=False)
    frame.to_csv(metric/'musique_pairs.csv',index=False)
    identity=['question_id','kind','steps','final_group']
    def per_question(part):
        g=part.groupby(identity+['terminal'])[fields].mean()
        yes=g.xs(1,level='terminal').add_suffix('_with')
        no=g.xs(0,level='terminal').add_suffix('_without')
        paired=yes.join(no,how='inner').reset_index().sort_values('question_id')
        for f in fields:paired[f+'_diff']=paired[f+'_with']-paired[f+'_without']
        return paired
    q=per_question(frame)
    assert len(q)==1165 and q.recall_diff.abs().max()==0
    q.to_csv(metric/'musique_pair_differences.csv',index=False)
    summaries=[]
    def report(group,x):
        if len(x)==0:return
        for f in fields:
            if f=='position_1':continue
            d=x[f+'_diff'].to_numpy()
            label='musique/oracle/'+group+'/'+f
            lo,hi=ci(d,label)
            cl,ch=cluster_ci(d,x.final_group,label+'/cluster')
            summaries.append(dict(group=group,metric=f,n=len(d),with_terminal=x[f+'_with'].mean(),
                without_terminal=x[f+'_without'].mean(),delta=d.mean(),lo=lo,hi=hi,wins=int((d>0).sum()),
                losses=int((d<0).sum()),ties=int((d==0).sum()),terminal_groups=x.final_group.nunique(),
                cluster_lo=cl,cluster_hi=ch))
    report('all',q)
    for h in (3,4):report(str(h),q[q.steps==h])
    for k,part in q.groupby('kind'):report('kind_'+str(k),part)
    # Restrict both arms to the same surface-presence status when possible.
    for a,group in [(1,'both_visible'),(0,'neither_visible')]:
        sub=frame[frame.visible==a]
        if sub.terminal.nunique()==2:report(group,per_question(sub))
    s=pd.DataFrame(summaries)
    s.to_csv(tables/'musique_pairs.csv',index=False)
    print(s[(s.metric=='f1')|(s.group=='all')].round(5).to_string(index=False))
    print(by_pair.round(5).to_string(index=False))

def verify():
    validate()
    reader=Replay(dbfile)
    ref=reference('musique')
    original_db=sqlite3.connect(original.resolve().as_uri()+'?mode=ro',uri=True)
    inherited=0
    rows=[]
    for (q,pool,chain,j,k),r in zip(questions(),read(output),strict=True):
        reader.local={}
        reader.begin(r)
        assert r==evaluate(reader,q,pool,chain,j,k) and not reader.calls
        em,f1=ref(r['pred'],r['gold'])
        assert em==r['metrics']['em'] and math.isclose(f1,r['metrics']['f1'],abs_tol=1e-10)
        key=r['answer']['key']
        if reader.count[key]==1:
            old=original_db.execute('select * from calls where id=?',(key,)).fetchone()
            if old:
                assert old==reader.db.execute('select * from calls where id=?',(key,)).fetchone()
                inherited+=1
        title,body=q['docs'][chain[-1]]
        group=hashlib.sha256((' '.join(tokens(title))+'\n'+' '.join(tokens(body))).encode()).hexdigest()
        rows.append(dict(id=r['id'],question_id=q['id'],steps=len(chain),kind=q['kind'],final_group=group,
            pair=f'{j}-{k}',terminal=int(r['includes_last']),position_1=int(r['terminal_position']==1),
            visible=int(any(r['visible_by_paragraph'])),answer_key=key,em=em,f1=f1,recall=r['metrics']['recall'],
            capped=int(r['answer']['stop']=='length'),tokens=r['answer']['input']+r['answer']['output']))
    original_db.close()
    assert reader.fps=={'b13304-2dbf557c4'}
    assert reader.db.execute('select count(*) from calls').fetchone()[0]==len(reader.store)
    reader.db.close()
    frame=pd.DataFrame(rows)
    assert len(frame)==sum(reader.count.values())==4710
    summarize(frame)
    report=dict(verified_utc=datetime.now(timezone.utc).isoformat(),split='musique_pairs',
        input_sha256=digest(data),annotation_sha256=digest(source),rows_sha256=digest(output),
        db_sha256=digest(dbfile),questions=1165,pairs=len(rows),unique_requests=len(reader.store),
        inherited=inherited,new_requests=len(reader.store)-inherited,unique_prompt_plus_output_tokens=reader.tokens,
        terminal_groups=frame.final_group.nunique(),answer_limit=int(frame.capped.sum()),sqlite='ok',
        official_answers='pass',server_fingerprints=sorted(reader.fps),all_hits_equal=2)
    (log/'replay_musique_pairs.json').write_text(json.dumps(report,indent=2),'utf8')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    if not sys.argv[1:]:raise SystemExit('Choose plan, run or verify')
    with threadpool_limits(limits=1):
        for stage in sys.argv[1:]:{'plan':plan,'run':run,'verify':verify}[stage]()
