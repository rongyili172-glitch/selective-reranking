"""Supplemental 2Wiki generation. Extend the predeclared 2,000 IDs without rereading them.

The full split begins with precisely the same 2,000 *serialized* inputs.
Seed the full directory with the original traces and a database snapshot.
The ordinary locked runner resumes on the remaining IDs. The two folders
are nested analyses, not independent replicates.
"""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import sqlite3,sys,json,shutil,os,hashlib,subprocess,time
from execute import root,verify,digest
from prepare import digest as order_key
from prepare import norm
source=root/'04_Data'
raw=root/'06_Results/raw_predictions'
initial='twowiki'
extended='twowiki_all'
log=root/'08_Logs'
prefix=2000
total=12576


def check_data():
    plan=verify()
    first=source/(initial+'.jsonl')
    full=source/(extended+'.jsonl')
    with full.open('rb') as h:
        initial_bytes=first.read_bytes()
        assert h.read(len(initial_bytes))==initial_bytes and initial_bytes.endswith(b'\n')
    assert initial_bytes.count(b'\n')==prefix
    with full.open(encoding='utf8') as h:
        ids=[];support=[];texts=set()
        for q in map(json.loads,h):
            ids.append(q['id']);support.append(len(q['support']))
            texts.add(norm(q['question']))
    assert ids==sorted(ids,key=order_key) and len(set(ids))==len(ids)==len(texts)==total
    assert Counter(support[:prefix])=={2:1571,4:429}
    assert Counter(support[prefix:])=={2:8254,4:2322}
    overlap={}
    for name in ['fit','pilot','check','hotpot','musique']:
        with (source/(name+'.jsonl')).open(encoding='utf8') as f:
            other={q['id']:norm(q['question']) for q in map(json.loads,f)}
        overlap[name]=dict(questions=len(texts.intersection(other.values())),ids=len(set(ids).intersection(other)))
    entry=dict(base_plan_sha256=digest(log/'method_lock.json'),primary_count=prefix,additional_count=total-prefix,
               combined_count=total,methods=plan['blocks'][initial][0],inputs={'initial':digest(first),'full':digest(full)},
               additional_support_counts={str(k):v for k,v in Counter(support[prefix:]).items()},
               overlap=overlap,role='Descriptive extension. Initial 2,000 are contained in 12,576 and never counted twice.')
    assert len(entry['methods'])==7 and all(v['ids']==0 and v['questions']==0 for v in overlap.values())
    p=log/'twowiki_extension.json'
    if p.exists():
        old=json.loads(p.read_text('utf8'))
        assert all(old[k]==v for k,v in entry.items())
    else:
        entry['recorded_utc']=datetime.now(timezone.utc).isoformat()
        entry['before_initial_answers']=not any((raw/initial).glob('*.jsonl'))
        p.write_text(json.dumps(entry,indent=2)+'\n','utf8')
    print('Identical prefix, disjoint additional inputs',entry['additional_count'],entry['additional_support_counts'],flush=True)
    return entry['methods']


def inherit(folder,destination,methods,count):
    destination.mkdir(exist_ok=True,parents=True)
    expected={}
    for m in methods:
        p=folder/(m+'.jsonl')
        with p.open(encoding='utf8') as f:
            rows=[r['id'] for r in map(json.loads,f)]
        assert len(set(rows))==len(rows)==count
        if expected:assert last==rows
        expected[m]=digest(p)
        last=rows
    previous=folder/'calls.sqlite'
    target=destination/'calls.sqlite'
    assert previous.is_file()
    old=sqlite3.connect(previous.resolve().as_uri()+'?mode=ro',uri=True)
    if not target.exists():
        tmp=target.with_suffix('.seeding')
        assert not any(destination.glob('*.jsonl'))
        writer=sqlite3.connect(tmp)
        old.backup(writer)
        assert writer.execute('pragma integrity_check').fetchone()[0]=='ok'
        writer.close()
        tmp.replace(target)
    new=sqlite3.connect(target.resolve().as_uri()+'?mode=ro',uri=True)
    present=0
    for r in old.execute('select id,request,response,ms,utc from calls'):
        assert new.execute('select id,request,response,ms,utc from calls where id=?',(r[0],)).fetchone()==r
        present+=1
    old.close();new.close()
    for m in methods:
        src=folder/(m+'.jsonl');dst=destination/src.name
        if not dst.exists():
            tmp=dst.with_suffix('.seeding')
            shutil.copyfile(src,tmp)
            assert digest(tmp)==expected[m]
            tmp.replace(dst)
        with dst.open('rb') as f:
            assert hashlib.sha256(f.read(src.stat().st_size)).hexdigest()==expected[m]
    return dict(n=count,methods=expected,inherited_requests=present)


def generate():
    methods=check_data()
    snapshot=inherit(raw/initial,raw/extended,methods,prefix)
    (log/'twowiki_inherited.json').write_text(json.dumps(snapshot,indent=2)+'\n','utf8')
    print('Verified inherited requests',snapshot['inherited_requests'],flush=True)
    cmd=[sys.executable,'-u',str(root/'03_Code/run.py'),extended,*methods]
    with (log/'twowiki_all_0.log').open('a',encoding='utf8') as f:
        env=dict(os.environ,PYTHONUTF8='1')
        print(time.strftime('%Y-%m-%d %H:%M:%S'),cmd,file=f,flush=True)
        with subprocess.Popen(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf8',errors='replace') as child:
            for row in child.stdout:
                print(row,end='',file=f,flush=True)
                print(row,end='',flush=True)
            if child.wait():raise SystemExit(child.returncode)
    assert inherit(raw/initial,raw/extended,methods,prefix)==snapshot
    for m in methods:
        with (raw/extended/(m+'.jsonl')).open('rb') as f:
            assert sum(1 for _ in f)==total


if __name__=='__main__':
    if sys.argv[1:]==['generate']:generate()
    elif sys.argv[1:]==['check']:check_data()
    else:raise SystemExit('Use check or generate.')
