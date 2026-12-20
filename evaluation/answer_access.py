"""Post hoc HotpotQA analysis of the answer after a single omission.

The supplied answer and the gold pair define evaluation strata only. Decode
nothing here. A word sequence in a title or body does not imply entailment.
"""
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from summarize import root,src,tables,metric,main,read,ci
sys.path.insert(0,str(root/'03_Code'))
from evaluation.scoring import normalize,scores

def contains(q,j):
    # One complete, nonempty normalized reference, contiguous in one field.
    keys=[' '+v+' ' for text in q['answers'] if (v:=normalize(text))]
    return any(k in ' '+normalize(field)+' ' for field in q['docs'][j] for k in keys)

def collect():
    rows=[]
    cases=read(root/'04_Data/hotpot.jsonl')
    methods=['set',main,'gold','closed']
    files=[read(src/'hotpot'/(m+'.jsonl')) for m in methods]
    count=0
    for q,s,a,g,c in zip(cases,*files,strict=True):
        count+=1
        assert q['id']==a['id']==s['id']==g['id']==c['id']
        assert len(q['support'])==2 and set(g['presented'])==set(q['support'])
        assert len(s['presented'])==len(a['presented'])==2 and not c['presented']
        if s['metrics']['n_hits']!=1:continue
        for rec,m in zip([s,a,g,c],methods):
            assert rec['method']==m and rec['gold']==q['answers']
            assert rec['metrics']==scores(q,rec['presented'],rec['pred'])
        gold=set(g['presented']);initial=set(s['presented'])
        kept,=gold&initial
        missing,=gold-initial
        other,=initial-gold
        yes_no=normalize(q['answers'][0]) in {'yes','no'}
        before=any(contains(q,i) for i in initial)
        after=any(contains(q,i) for i in gold)
        repaired=a['metrics']['n_hits']==2
        if repaired:
            assert a['presented']==g['presented'] and a['answer']['key']==g['answer']['key']
            assert a['pred']==g['pred'] and a['metrics']==g['metrics']
        flag='binary' if yes_no else ('both' if before and after else 'before_only' if before else 'new' if after else 'neither')
        row=dict(id=q['id'],repaired=int(repaired),kind=q['kind'],location=flag,
            old_support=kept,missing_support=missing,old_distractor=other,
            old_support_string=int(contains(q,kept)),missing_string=int(contains(q,missing)),
            distractor_string=int(contains(q,other)),same_answer=int(s['pred']==a['pred']),
            same_normalized=int(normalize(s['pred'])==normalize(a['pred'])),
            same_request=int(s['answer']['key']==a['answer']['key']))
        for name,r in [('initial',s),('policy',a),('gold',g),('closed',c)]:
            row[name+'_f1']=r['metrics']['f1'];row[name+'_em']=r['metrics']['em']
            row[name+'_request']=r['answer']['key']
        rows.append(row)
    df=pd.DataFrame(rows)
    assert count==7405 and df.id.is_unique
    assert len(df)==pd.read_csv(tables/'hotpot_overall.csv').set_index('method').at['set','n_one']
    df.to_csv(metric/'hotpot_answer_access.csv',index=False)
    return df

def aggregate(df):
    results=[]
    for group,sub in [('all',df),('repaired',df[df.repaired==1]),('not_repaired',df[df.repaired==0])]:
        subsets=[('all',sub),*list(sub.groupby('location',sort=True))]
        for label,z in subsets:
            if not len(z):continue
            gain=z.policy_f1-z.initial_f1
            ties=gain==0;zero=(z.initial_f1==0)&ties;one=(z.initial_f1==1)&ties
            out=dict(group=group,location=label,n=len(z),higher=int((gain>0).sum()),equal=int(ties.sum()),
                    lower=int((gain<0).sum()),same_text=int(z.same_answer.sum()),same_normalized=int(z.same_normalized.sum()),
                    equal_zero=int(zero.sum()),equal_one=int(one.sum()),equal_partial=int((ties&~zero&~one).sum()),
                    equal_em=int(((z.initial_em==1)&(z.policy_em==1)).sum()),same_request=int(z.same_request.sum()),
                    both_em_closed=int(((z.initial_em==1)&(z.policy_em==1)&(z.closed_em==1)).sum()),
                    initial_f1=z.initial_f1.mean(),policy_f1=z.policy_f1.mean(),gold_f1=z.gold_f1.mean(),closed_f1=z.closed_f1.mean(),
                    initial_em=z.initial_em.mean(),policy_em=z.policy_em.mean(),gold_em=z.gold_em.mean(),closed_em=z.closed_em.mean())
            assert out['same_text']<=out['same_normalized']<=out['equal']
            for m in ['policy','gold']:
                d=(z[m+'_f1']-z.initial_f1).to_numpy()
                low,high=ci(d,'one_hit_access/'+group+'/'+label+'/'+m)
                out[m+'_gain']=d.mean();out[m+'_low']=low;out[m+'_high']=high
                out[m+'_contribution']=d.sum()/len(df)
            results.append(out)
    v=pd.DataFrame(results)
    for _,t in v.groupby('group'):
        other=t.location!='all'
        for col in ['n','higher','lower','equal','same_text','equal_one','equal_zero','equal_em','policy_contribution','gold_contribution']:
            assert np.isclose(t.loc[other,col].sum(),t.loc[~other,col].iloc[0],rtol=0,atol=1e-12)
    v.to_csv(tables/'hotpot_answer_access.csv',index=False)
    keys='group location n higher equal lower same_text equal_zero equal_one equal_partial equal_em both_em_closed initial_f1 policy_f1 gold_f1 closed_f1 policy_gain gold_gain'.split()
    print(v[keys].round(4).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):aggregate(collect())
