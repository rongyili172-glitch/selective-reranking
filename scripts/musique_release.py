"""Compare the materialized MuSiQue-Ans split with the data archive linked in the authors' repository."""
from pathlib import Path
import requests,hashlib,json,zipfile,time
from bs4 import BeautifulSoup
from fetch import out,sha
root=out.parents[1]
source='https://drive.google.com/uc?export=download&id=1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h'
path=out/'musique_official.zip'
meta=out/'musique_official.zip.meta.json'
def download():
 if path.exists() and meta.exists() and sha(path)==json.loads(meta.read_text('utf8'))['sha256']:return
 s=requests.Session()
 with s.get(source,stream=True,timeout=30) as r:
  r.raise_for_status()
  if 'text/html' in r.headers.get('Content-Type',''):
   form=BeautifulSoup(r.content,'html.parser').select_one('form')
   assert form['action']=='https://drive.usercontent.google.com/download'
   params={v['name']:v['value'] for v in form.select('input[name]')}
   assert params['id']=='1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h'
   result=s.get(form['action'],params=params,stream=True,timeout=(18,90))
  else:result=r
  with result as archive:
   archive.raise_for_status()
   assert 'text/html' not in archive.headers.get('Content-Type','')
   tmp=path.with_suffix('.part')
   with tmp.open('wb') as f:
    for chunk in archive.iter_content(1<<18):f.write(chunk)
   assert zipfile.is_zipfile(tmp)
   digest=sha(tmp)
   if meta.exists():assert digest==json.loads(meta.read_text('utf8'))['sha256']
   tmp.replace(path)
   meta.write_text(json.dumps(dict(url=source,sha256=digest,bytes=path.stat().st_size),indent=2),'utf8')
   print('Downloaded archive',path.stat().st_size,flush=True)
def compare():
 with zipfile.ZipFile(path) as z:
  names=[n for n in z.namelist() if n.split('/')[-1]=='musique_ans_v1.0_dev.jsonl' and not n.startswith('__MACOSX')]
  assert len(names)==1,names
  with z.open(names[0]) as f:a={r['id']:r for r in map(json.loads,f)}
  with (out/'musique_dev.jsonl').open(encoding='utf8') as f:b={r['id']:r for r in map(json.loads,f)}
  keys=set(a)&set(b)
  diff={k:sum(a[i].get(k)!=b[i].get(k) for i in keys) for k in set.union(*(set(v) for v in a.values()))}
  o=dict(file=names[0],n=len(a),mirror_n=len(b),id_intersection=len(keys),differences=diff,mirror_hash=sha(out/'musique_dev.jsonl'))
  print(o);(root/'08_Logs/musique_comparison.json').write_text(json.dumps(o,indent=2),'utf8')
  assert len(a)==len(b)==len(keys)==2417 and not any(diff.values())
if __name__=='__main__':download();compare()
