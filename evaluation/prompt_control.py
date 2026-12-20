"""Offline sensitivity to the reranker instruction. The threshold and static ranks stay fixed."""
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from summarize import load,main,metric,tables,ci


def analyze(split):
    assert split in ('pilot','hotpot')
    d={name:g.set_index('id').sort_index() for name,g in load(split).groupby('method')
       if name in ('set','list','full',main)}
    u=d['full']
    assert len(d)==4 and all(x.index.equals(u.index) for x in d.values())
    assert (u.calls==0).all() and all((d[m].calls==1).all() for m in ('list','set'))
    call=u.confidence<.8
    assert np.array_equal(call,d[main].calls.astype(bool))
    keys=['complete','recall','em','f1','tokens','calls','backfill','selector_cap']
    rows={}
    for label in ('list','set'):
        rows['always_'+label]=d[label].copy()
        rows['selective_'+label]=u.where(~call,d[label],axis=0)
    x=rows['selective_set']
    assert x.answer_key.equals(d[main].answer_key) and x.selected.equals(d[main].selected)
    np.testing.assert_allclose(x[keys],d[main][keys],atol=1e-12,rtol=0)
    alt=rows['selective_list']
    assert np.array_equal(alt.answer_key,np.where(call,d['list'].answer_key,u.answer_key))
    assert np.array_equal(alt.calls,x.calls)
    alt[keys+['selected','answer_key']].to_csv(metric/f'{split}_list_fallback.csv')
    def compare(first,second,group,mask):
        a,b=rows[first][mask],rows[second][mask]
        r=dict(split=split,group=group,first=first,second=second,n=len(a),
               same_answer_request=int((a.answer_key==b.answer_key).sum()))
        for key in keys:
            r[key+'_first']=a[key].mean()
            r[key+'_second']=b[key].mean()
            delta=(a[key]-b[key]).to_numpy()
            r[key+'_diff']=delta.mean()
            if key in ['complete','f1']:
                lo,hi=ci(delta,f'{split}/prompt/{first}/{second}/{group}/{key}')
                r.update({key+'_lo':lo,key+'_hi':hi,key+'_wins':int((delta>0).sum()),
                          key+'_losses':int((delta<0).sum())})
        return r
    out=[]
    for group,mask in [('all',u.n_gold>0),('deferred',call),('kept',~call)]:
        for first,second in [('selective_set','always_set'),('selective_list','always_list'),
                             ('always_set','always_list'),('selective_set','selective_list')]:
            out.append(compare(first,second,group,mask))
    summary=pd.DataFrame(out)
    summary.to_csv(tables/f'{split}_prompt.csv',index=False)
    print(summary.query("group=='all'")[['split','first','second','n','same_answer_request','complete_first',
                   'complete_second','f1_first','f1_second','f1_diff','f1_lo','f1_hi']].round(5).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        for s in sys.argv[1:]:
            analyze(s)
