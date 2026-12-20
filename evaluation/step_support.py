"""Post hoc decomposition of MuSiQue support recall by the role of a passage.

Only archived outputs and the original annotations are read. The selector and
reader never receive the decomposition or the number of steps. The last
subquestion's annotated source is a label, not proof of the reader's reasoning.
"""
import hashlib,json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from summarize import root,read,main,src,metric,tables,ci
from cluster import cluster_ci
from baselines.retrieval import tokens

data=root/'04_Data'
source=data/'source/musique_dev.jsonl'
methods=['bm25','point','plain','tree_pair','full','set',main]


def collect():
    manifest=json.loads(source.with_suffix('.jsonl.meta.json').read_text('utf8'))
    assert hashlib.sha256(source.read_bytes()).hexdigest()==manifest['sha256']
    raw=src/'musique'
    rows=[]
    for upstream,q,*results in zip(read(source),read(data/'musique.jsonl'),
                                  *(read(raw/(m+'.jsonl')) for m in methods),strict=True):
        assert q['id']==upstream['id'] and q['question']==upstream['question']
        assert q['answers'][0]==upstream['answer']
        steps=upstream['question_decomposition']
        assert steps[-1]['answer']==upstream['answer']
        chain=[s['paragraph_support_idx'] for s in steps]
        h=len(steps)
        assert sorted(chain)==q['support'] and h==len(set(chain))
        final=chain[-1]
        title,body=q['docs'][final]
        assert title==upstream['paragraphs'][final]['title']
        assert body==upstream['paragraphs'][final]['paragraph_text']
        cluster=hashlib.sha256((' '.join(tokens(title))+'\n'+' '.join(tokens(body))).encode()).hexdigest()
        for m,r in zip(methods,results,strict=True):
            assert r['id']==q['id'] and r['support']==q['support'] and r['method']==m
            selected=set(r['presented'])
            assert len(selected)==2
            hit=[int(i in selected) for i in chain]
            last=hit[-1];earlier=sum(hit[:-1]);n=sum(hit)
            assert r['metrics']['n_hits']==n and abs(r['metrics']['recall']-n/h)<1e-12
            rows.append(dict(id=q['id'],kind=q['kind'],steps=h,order=' '.join(map(str,chain)),
               final_id=final,final_group=cluster,method=m,selected=' '.join(map(str,r['presented'])),
               calls=len(r['selector_calls']),hit_vector=' '.join(map(str,hit)),hits=n,earlier=earlier,
               last=last,earlier_recall=earlier/(h-1),recall=n/h,last_share=last/h,early_share=earlier/h,
               em=r['metrics']['em'],f1=r['metrics']['f1'],answer_key=r['answer']['key']))
    df=pd.DataFrame(rows)
    assert df.id.nunique()==2417 and len(df)==len(methods)*2417
    df.to_csv(metric/'musique_steps.csv',index=False)
    return {m:t.set_index('id').sort_index() for m,t in df.groupby('method')}


def summarize(d):
    a=d[main];s=d['set']
    step=a.steps
    long=step>2
    filters={'all':step>=2,'two':step==2,'three':step==3,'four':step==4,'long':long,
             'long_kept':long&(a.calls==0),'long_deferred':long&(a.calls==1)}
    rows=[];stats=[];change=[]
    for name,mask in filters.items():
        n=mask.sum()
        for m in methods:
            t=d[m].loc[mask]
            rec=dict(group=name,n=n,method=m,earlier_hits=int(t.earlier.sum()),last_hits=int(t['last'].sum()),
                     total_hits=int(t.hits.sum()),**t[['earlier_recall','last','recall','last_share','early_share',
                                                        'em','f1','calls']].mean().to_dict())
            assert abs(rec['recall']-rec['last_share']-rec['early_share'])<1e-12
            rows.append(rec)
        x=a.loc[mask];y=s.loc[mask]
        assert x.index.equals(y.index)
        for field in ['recall','last','earlier_recall','early_share','last_share','f1','em']:
            delta=(x[field]-y[field]).to_numpy()
            lo,hi=ci(delta,f'musique/steps/{name}/{field}')
            cl,ch=cluster_ci(delta,x.final_group,f'musique/last_cluster/{name}/{field}')
            stats.append(dict(group=name,n=n,metric=field,selective=x[field].mean(),always=y[field].mean(),
                     difference=delta.mean(),lo=lo,hi=hi,wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                     contribution_all=delta.sum()/len(a),final_clusters=x.final_group.nunique(),
                     final_cluster_lo=cl,final_cluster_hi=ch))
        fx=x['last']-y['last'];hx=x.hits-y.hits
        f1=x.f1-y.f1
        for k,cut in [('lost',fx<0),('gained',fx>0),('retained',(fx==0)&(x['last']==1)),
                      ('absent',(fx==0)&(x['last']==0))]:
            for j,part in [('all',cut),('fewer',cut&(hx<0)),('same',cut&(hx==0)),('more',cut&(hx>0))]:
                if not part.any(): continue
                v=f1[part]
                change.append(dict(group=name,n_group=n,terminal=k,total_hits=j,n=int(part.sum()),
                   hits_always=int(y.loc[part,'hits'].sum()),hits_selective=int(x.loc[part,'hits'].sum()),
                   same_request=int((x.loc[part,'answer_key']==y.loc[part,'answer_key']).sum()),
                   f1_always=y.loc[part,'f1'].mean(),f1_selective=x.loc[part,'f1'].mean(),
                   f1_delta=v.mean(),wins=int((v>0).sum()),losses=int((v<0).sum()),
                   contribution=v.sum()/n,contribution_all=v.sum()/len(a)))
        for whole in [True,False]:
            selected=[v for v in change if v['group']==name and (v['total_hits']=='all')==whole]
            assert sum(v['n'] for v in selected)==n
            assert abs(sum(v['contribution'] for v in selected)-f1.mean())<1e-12
    t=pd.DataFrame(rows);q=pd.DataFrame(stats);u=pd.DataFrame(change)
    t.to_csv(tables/'musique_steps.csv',index=False)
    q.to_csv(tables/'musique_step_deltas.csv',index=False)
    u.to_csv(tables/'musique_step_transitions.csv',index=False)
    print(t[t.group.isin(['two','three','four','long'])&t.method.isin(['set',main])].round(5).to_string(index=False))
    print(q[q.group=='long'].round(5).to_string(index=False))
    print(u[(u.group=='long')&(u.total_hits=='all')].round(5).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        summarize(collect())
