"""Descriptive analysis of 2Wiki's four-support bridge comparisons.

Reconstruct the four source roles from annotation triples. No evidence,
answer or question-type labels are used by selection or generation.
"""
import json,sys,zipfile,hashlib
import pandas as pd
from threadpoolctl import threadpool_limits
from summarize import main,root,read,src,metric,tables,ci,plan
sys.path.insert(0,str(root/'03_Code'))
from evaluation.scoring import normalize
from evaluation.official import reference
source=root/'04_Data/source/2wiki.zip'
def roles():
    assert hashlib.sha256(source.read_bytes()).hexdigest()==json.loads(source.with_suffix('.zip.meta.json').read_text('utf8'))['sha256']
    with zipfile.ZipFile(source) as z:
        data=json.loads(z.read('data_ids/dev.json'))
    out={}
    for q in data:
        support=list(dict.fromkeys(x[0] for x in q['supporting_facts']))
        assert (len(support)==4)==(q['type']=='bridge_comparison')
        if len(support)!=4:continue
        e=q['evidences']
        assert list(dict.fromkeys(x[0] for x in e))==support
        assert [x[0] for x in e[:2]]==support[:2] and set(x[0] for x in e[2:])==set(support[2:])
        assert len({x[1] for x in e[:2]})==1 and e[0][1] in ('director','producer')
        assert len({x[1] for x in e[2:]})==1 and e[2][1] in ('country of citizenship','date of birth','date of death')
        answer=q['answer']
        binary=answer in ('yes','no')
        assert binary==(e[2][1]=='country of citizenship')
        if not binary:assert answer.casefold() in [x.casefold() for x in support[:2]]
        out[q['_id']]=(support,answer,binary,e[0][1],e[2][1])
    assert len(out)==2751 and sum(x[2] for x in out.values())==429
    return out
def collect(split):
    method=plan['blocks']['twowiki'][0]
    index=roles();rows=[]
    ref=reference(split)
    for q,*items in zip(read(root/f'04_Data/{split}.jsonl'),*(read(src/split/f'{m}.jsonl') for m in method),strict=True):
        assert (q['id'] in index)==(q['kind']=='bridge_comparison')
        if q['id'] not in index:continue
        names,answer,binary,link,attr=index[q['id']]
        assert sorted(names)==q['gold_titles'] and answer==q['answers'][0]
        head,tail=set(names[:2]),set(names[2:])
        label='binary' if binary else 'film'
        norm_question=' '+normalize(q['question'])+' '
        in_question=int(bool(normalize(answer)) and (' '+normalize(answer)+' ') in norm_question)
        options=sum(bool(normalize(n)) and (' '+normalize(n)+' ') in norm_question for n in head)
        # Uniform expectation over the two named alternatives or yes/no.
        # The annotated titles supply the option boundaries for this diagnostic.
        guesses=['yes','no'] if binary else names[:2]
        vals=[ref(g,q['answers']) for g in guesses]
        guess_em=sum(v[0] for v in vals)/2
        guess_f1=sum(v[1] for v in vals)/2
        assert guess_em>=.5
        assert q['id']==items[0]['id']
        for m,r in zip(method,items,strict=True):
            assert r['id']==q['id'] and r['method']==m and r['gold']==q['answers']
            selection=[q['docs'][i][0] for i in r['presented']]
            films=len(head.intersection(selection));people=len(tail.intersection(selection))
            assert films+people==r['metrics']['n_hits'] and r['metrics']['recall']==(films+people)/4
            em,f1=ref(r['pred'],r['gold'])
            assert em==r['metrics']['em'] and abs(f1-r['metrics']['f1'])<1e-10
            form={(2,0):'films',(1,1):'one_each',(0,2):'people'}.get((films,people),'other')
            rows.append(dict(id=q['id'],method=m,answer_type=label,link=link,attribute=attr,pattern=form,
                answer_in_question=in_question,film_names_in_question=options,films=films,people=people,
                uniform_em=guess_em,uniform_f1=guess_f1,
                both_films=int(films==2),both_people=int(people==2),mixed=int(form=='one_each'),
                distractor=int(form=='other'),recall=r['metrics']['recall'],f1=f1,em=em,calls=len(r['selector_calls']),
                selected=' '.join(map(str,r['presented'])),answer_key=r['answer']['key']))
    d=pd.DataFrame(rows)
    assert d.id.nunique()==(2751 if split=='twowiki_all' else 429) and len(d)==d.id.nunique()*7
    assert (d.both_films+d.both_people+d.mixed+d.distractor==1).all()
    d.to_csv(metric/f'{split}_bridge_roles.csv',index=False)
    return {m:s.set_index('id').sort_index() for m,s in d.groupby('method')}

def summarize(split,d):
    a=d[main];b=d['set']
    cuts={'all':a.f1.ge(0),'film':a.answer_type.eq('film'),'binary':a.answer_type.eq('binary')}
    if split=='twowiki_all':
        initial=set(q['id'] for q in read(root/'04_Data/twowiki.jsonl'))
        cuts.update(initial=a.index.isin(initial),additional=~a.index.isin(initial))
    scores=[];effects=[];transitions=[]
    for g,c in cuts.items():
        n=int(c.sum())
        for m,frame in d.items():
            assert a.index.equals(frame.index)
            k=frame.loc[c]
            scores.append(dict(split=split,group=g,n=n,method=m,
               names_both=int((k.film_names_in_question==2).sum()),answer_named=int(k.answer_in_question.sum()),
               both_films=int(k.both_films.sum()),both_people=int(k.both_people.sum()),mixed=int(k.mixed.sum()),
               distractor=int(k.distractor.sum()),**k[['films','people','recall','f1','em','calls','uniform_em','uniform_f1']].mean().to_dict()))
        x=a.loc[c];y=b.loc[c]
        for col in ['people','films','both_films','both_people','mixed','recall','f1','em']:
            delta=(x[col]-y[col]).to_numpy()
            lo,hi=ci(delta,f'{split}/bridge/{g}/{col}')
            effects.append(dict(group=g,metric=col,n=n,delta=delta.mean(),lo=lo,hi=hi,
                wins=int(sum(delta>0)),losses=int(sum(delta<0)),contribution=delta.sum()/len(a)))
        for col in ['f1','em']:
            delta=(x[col]-x['uniform_'+col]).to_numpy()
            lo,hi=ci(delta,f'{split}/bridge/{g}/uniform/{col}')
            effects.append(dict(group=g,metric=col+'_minus_uniform',n=n,delta=delta.mean(),lo=lo,hi=hi,
                wins=int(sum(delta>0)),losses=int(sum(delta<0)),contribution=delta.sum()/len(a)))
        changes=pd.DataFrame(dict(prior=y.pattern,after=x.pattern,matched=(x.answer_key==y.answer_key),
                                  base=y.f1,selective=x.f1,diff=x.f1-y.f1))
        for (old,new),part in changes.groupby(['prior','after']):
            transitions.append(dict(group=g,prior=old,after=new,n=len(part),same=int(part.matched.sum()),
                baseline=part.base.mean(),selective=part.selective.mean(),
                wins=int((part['diff']>0).sum()),losses=int((part['diff']<0).sum()),contribution=part['diff'].sum()/n))
        assert abs(sum(t['contribution'] for t in transitions if t['group']==g)-(x.f1-y.f1).mean())<1e-10
    d=pd.DataFrame(scores)
    d.to_csv(tables/f'{split}_bridge_roles.csv',index=False)
    pd.DataFrame(effects).to_csv(tables/f'{split}_bridge_effects.csv',index=False)
    pd.DataFrame(transitions).to_csv(tables/f'{split}_bridge_transitions.csv',index=False)
    print(d[d.method.isin(['set',main])].round(5).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        for split in sys.argv[1:]:
            assert split in ['twowiki','twowiki_all']
            summarize(split,collect(split))
