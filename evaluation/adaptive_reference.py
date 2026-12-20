"""Check the published Adaptive-k cutoff on the same HotpotQA cosine scores.

Compare two rounding rules for excluding the lowest tenth of the list.
The exact upstream route uses only the verified numerical routines from
the BSD-licensed release. No encoder, index, model service or API call.
"""
from pathlib import Path
import ast,hashlib,json,sys,sqlite3,contextlib,io,importlib.util
import numpy as np
import pandas as pd
from summarize import root,src,read,tables,ci
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(root/'03_Code'))
from run import Pool,sha,dumps,answer_prompt
from evaluation.official import reference
from evaluation.scoring import scores

location=root/'03_Code/vendor/Adaptive-k'
dest=root/'05_Experiments/sensitivity'


def upstream():
    """Use an allowlist of unmodified methods, excluding repository I/O and embeddings."""
    import torch
    srcpath=location/'retriever.py.txt'
    content=srcpath.read_bytes()
    assert hashlib.sha256(content).hexdigest()=='7c170f1b6b8aff9c3e720d982f61586ae9792bf676fb2bf4caf9b63145fbe7a4'
    run=(location/'run_qa.sh.txt').read_bytes()
    assert hashlib.sha256(run).hexdigest()=='4753d1edc68880baada5ab1e4a6ae16e6e12cce18203070c98947d316b933d76'
    assert b'--retrieval_strategy largest_gap --ignore_extreme_tail 0.1 --retrieve_more 5' in run
    node=next(c for c in ast.parse(content).body if isinstance(c,ast.ClassDef) and c.name=='Retriever')
    take={'_is_ascending','_is_descending','find_threshold_largest_gap','find_threshold','adaptive_retrieve'}
    funcs=[f for f in node.body if isinstance(f,ast.FunctionDef) and f.name in take]
    assert {f.name for f in funcs}==take
    mod=ast.parse('from __future__ import annotations\n')
    mod.body.extend(funcs)
    context=dict(np=np,torch=torch)
    exec(compile(mod,str(srcpath),'exec'),context)
    solver=type('ReferenceCutoff',(),{k:context[k] for k in take})()
    solver.ignore_below_median=False
    solver.ignore_extreme=0.
    solver.ignore_extreme_tail=.1
    solver.retrieve_more=5
    solver.strategy='largest_gap'
    torch.set_num_threads(1)
    def execute(dist,index,passages):
        with contextlib.redirect_stdout(io.StringIO()):
            out=solver.adaptive_retrieve(dist,index,passages)
        return [x['psg_id'] for x in out]
    return execute,str(torch.__version__)


def run(split,official_cut,version):
    if split=='pilot':
        # Pilot has no adaptive reader arm. Exercise only the ranking cutoff.
        count=0
        for q in read(root/'04_Data/pilot.jsonl'):
            pool=Pool(q['question'],q['docs'])
            order=pool.rank(pool.cosines)
            x=np.array([pool.cosines[j] for j in order],dtype=float)
            gaps=x[:-1]-x[1:]
            idx=int(np.argmax(gaps[:len(gaps)-int(.1*len(gaps))]))
            if official_cut:
                assert official_cut(x,order,[t+'\n'+b for t,b in q['docs']])==order[:idx+6]
            count+=1
        assert count==200
        print('Pilot scores only',count,'upstream compared',bool(official_cut),flush=True)
        return
    assert split=='hotpot'
    folder=src/split
    ref=reference(split)
    db=sqlite3.connect((folder/'calls.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    collected=[];original=[]
    filename=dest/(split+'_adaptive_reference.jsonl')
    with filename.open('w',encoding='utf8') as out:
        for q,poolrow,base in zip(read(root/f'04_Data/{split}.jsonl'),
                                  read(folder/'all.jsonl'),read(folder/'adaptive.jsonl'),strict=True):
            assert q['id']==poolrow['id']==base['id']
            assert sha(q)==base['input_sha256']==poolrow['input_sha256']
            p=Pool(q['question'],q['docs'])
            order=p.rank(p.cosines)
            np.testing.assert_array_equal(p.cosines,base['intermediate']['scores'])
            x=np.asarray([p.cosines[i] for i in order],dtype=np.float64)
            gaps=x[:-1]-x[1:]
            idx=int(np.argmax(gaps[:len(gaps)-int(.1*len(gaps))]))
            chosen=order[:idx+1+5]
            if official_cut:
                assert official_cut(x,order,[t+'\n'+b for t,b in q['docs']])==chosen
            old=int(np.argmax(gaps[:max(2,int(.90*p.n))-1]))
            assert order[:old+1+5]==base['selected']
            changed=base['selected']!=chosen
            if changed:assert len(chosen)==p.n
            shown=[i for i in p.order if i in chosen]
            source=poolrow if changed else base
            assert shown==source['presented']
            ans=source['answer']
            request,response=db.execute('select request,response from calls where id=?',(ans['key'],)).fetchone()
            req=json.loads(request);resp=json.loads(response)
            assert req['messages']==[dict(role='user',content=answer_prompt(p,shown))]
            assert sha(req)==ans['key'] and resp['choices'][0]['message']['content']==ans['raw']
            assert int(resp['usage']['total_tokens'])==ans['input']+ans['output']
            computed=scores(q,shown,source['pred'])
            assert source['metrics']==computed
            em,f1=ref(source['pred'],q['answers'])
            assert em==computed['em'] and abs(f1-computed['f1'])<1e-12
            item=dict(id=q['id'],input_sha256=sha(q),score_source='TF-IDF',scores=p.cosines,
                      original_k=len(base['selected']),upstream_gap_index=idx,selected=chosen,presented=shown,
                      source=source['method'],answer=ans,pred=source['pred'],metrics=computed,support=q['support'],gold=q['answers'])
            print(dumps(item),file=out)
            collected.append(dict(**computed,tokens=ans['input']+ans['output'],changed=int(changed)))
            original.append(dict(**base['metrics'],tokens=base['answer']['input']+base['answer']['output']))
    db.close()
    u=pd.DataFrame(collected);v=pd.DataFrame(original)
    assert len(u)==len(v)==7405
    rows=[]
    for col in ('k','complete','recall','em','f1','tokens'):
        change=u[col]-v[col]
        lo,hi=ci(change.to_numpy(),f'{split}/adaptive_gap/{col}')
        rows.append(dict(split=split,n=len(u),changed=int(u.changed.sum()),metric=col,
                         passage_rounding=v[col].mean(),gap_rounding=u[col].mean(),
                         difference=change.mean(),lo=lo,hi=hi))
    data=pd.DataFrame(rows)
    data.to_csv(tables/f'{split}_adaptive_reference.csv',index=False)
    info=dict(n=len(u),changed=int(u.changed.sum()),checks=['original selections','reference selections','reader prompts',
              'archived responses','official answer scores'],upstream_checked=bool(official_cut),torch=version,
              pinned_revision='fc86f12d7786cc68e7bd21885457c06e07c7a38c',
              sha256=hashlib.sha256(filename.read_bytes()).hexdigest())
    (root/f'08_Logs/{split}_adaptive_reference.json').write_text(json.dumps(info,indent=2)+'\n','utf8')
    print(data.round(6).to_string(index=False),flush=True)
    print('Upstream code',bool(official_cut),'Torch',version,flush=True)


if __name__=='__main__':
    must='--upstream' in sys.argv
    run_code=must or importlib.util.find_spec('torch') is not None
    provider,version=upstream() if run_code else (None,None)
    with threadpool_limits(limits=1):
        for name in sys.argv[1:]:
            if name!='--upstream':run(name,provider,version)
