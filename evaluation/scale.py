"""Post hoc sensitivity of the pointwise 0.80 rule to the scorer's scale.

The declared threshold remains fixed (keep at or above 0.8, defer below).
Fit one inverse temperature per scorer using the 500 development gold pairs
only. Outcomes for each real branch are read from the stored answer traces.
"""
from pathlib import Path
import hashlib,itertools,json,sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from summarize import load,main,src,tables,root,read,ci
from reliability import diagnostics
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baselines.retrieval import Pool
from proposed_method.select import propose

destination=root/'05_Experiments/sensitivity'
scorers=('full','tree_pair')


def fit_scale(groups, target):
    # Pad nonexistent candidates with -inf. The optimizer only visits positive scales.
    scores=np.full((len(groups),max(map(len,groups))),-np.inf)
    for i,v in enumerate(groups):
        scores[i,:len(v)]=v
    scores-=scores.max(axis=1)[:,None]
    correct=scores[np.arange(len(scores)),target]
    assert np.isfinite(correct).all()
    def nll(a):
        return float(np.mean(logsumexp(a*scores,axis=1)-a*correct))
    result=minimize_scalar(nll,bounds=(.01,100.),method='bounded',options={'xatol':1e-9})
    assert result.success and result.fun<=nll(1.)+1e-10
    return dict(beta=float(result.x),nll_raw=nll(1.),nll_scaled=nll(result.x))


def calibration():
    groups={name:[] for name in scorers}
    target=[];ids=[]
    for split in ('pilot','check'):
        for q in read(root/f'04_Data/{split}.jsonl'):
            pool=Pool(q['question'],q['docs'])
            pair_list=list(itertools.combinations(range(len(q['docs'])),2))
            target.append(pair_list.index(tuple(sorted(q['support']))))
            ids.append(q['id'])
            for name in scorers:
                chosen,trace,requests=propose(pool,2,name,None)
                assert not requests and tuple(chosen)==pair_list[trace['best_index']]
                groups[name].append(trace['pair_scores'])
    assert len(set(ids))==len(target)==500
    params=dict(n=500,threshold=.8,fit_splits=['pilot','check'],bounds=[.01,100.],
                objective='mean multiclass negative log likelihood of the annotated pair',
                fit_id_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                estimates={name:fit_scale(v,target) for name,v in groups.items()})
    (destination/'development_scale.json').write_text(json.dumps(params,indent=2)+'\n','utf8')
    print('Fit on the 500 development pairs',params['estimates'],flush=True)
    return params,set(ids)


def run(split,params,training):
    assert split in ('hotpot','musique','twowiki','twowiki_april','twowiki_all')
    d={m:t.set_index('id').sort_index() for m,t in load(split).groupby('method')
       if m in (*scorers,'set',main)}
    s=d['set'];a=d[main]
    assert not training.intersection(s.index) and all(f.index.equals(s.index) for f in d.values())
    rows=[];samples=[]
    for name in scorers:
        u=d[name]
        beta=params['estimates'][name]['beta']
        scaled={}
        for r in read(src/split/f'{name}.jsonl'):
            trace=r['intermediate']
            v=np.asarray(trace['pair_scores'],float)
            delta=v-v.max()
            assert np.isfinite(v).all() and v[trace['best_index']]==v.max()
            assert abs(1/np.exp(delta).sum()-trace['confidence'])<1e-12
            scaled[r['id']]=1./np.exp(beta*delta).sum()
        assert set(scaled)==set(u.index)
        for label,scale,p in [('raw',1.,u.confidence),('scaled',beta,pd.Series(scaled).loc[u.index])]:
            chosen=(p<params['threshold']).to_numpy()
            keys=['complete','recall','em','f1','tokens']
            outputs=pd.DataFrame(np.where(chosen[:,None],s[keys].to_numpy(),u[keys].to_numpy()),
                                 index=s.index,columns=keys)
            outputs['answer_key']=np.where(chosen,s.answer_key,u.answer_key)
            if name=='full' and label=='raw':
                np.testing.assert_allclose(outputs[keys],a[keys],rtol=0,atol=1e-11)
                assert np.array_equal(chosen,a.calls.values.astype(bool))
                assert np.array_equal(outputs.answer_key,a.answer_key)
            samples.append(outputs.assign(scorer=name,scale=label,confidence=p,rerank=chosen.astype(int)))
            for key,keep in [('all',u.n_gold>=2),('two_support',u.n_gold==2),('longer',u.n_gold>2)]:
                if not keep.any():continue
                obs=outputs.loc[keep]
                info=dict(split=split,group=key,scorer=name,scale=label,beta=scale,n=len(obs),
                          n_called=int(chosen[keep].sum()),rate=chosen[keep].mean(),
                          **obs[keys].mean().to_dict())
                if key=='two_support':
                    info.update(diagnostics(p.loc[keep],u.complete[keep]))
                for metric in ('complete','recall','f1'):
                    for comp,ref in [('static',u),('always',s),('original',a)]:
                        diff=(obs[metric]-ref.loc[keep,metric]).to_numpy()
                        lo,hi=ci(diff,f'{split}/scales/{name}/{label}/{key}/{metric}/{comp}')
                        prefix=f'{metric}_minus_{comp}'
                        info.update({prefix:diff.mean(),prefix+'_lo':lo,prefix+'_hi':hi})
                rows.append(info)
    records=pd.concat(samples)
    assert len(records)==4*len(s)
    records.to_csv(destination/f'{split}_scale_decisions.csv',index_label='id')
    table=pd.DataFrame(rows)
    table.to_csv(tables/f'{split}_scale.csv',index=False)
    print(table.query("group=='all'")[['split','scorer','scale','n','beta','n_called','rate',
          'complete','recall','f1','tokens','f1_minus_original']].round(5).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        pars,train=calibration()
        for split in sys.argv[1:]:
            run(split,pars,train)
