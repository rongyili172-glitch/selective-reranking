"""Fetch public copies, pin revisions, verify content and retain the acquisition record."""
import requests,time,hashlib,json,concurrent.futures as cf,sys,os
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/'04_Data'/'source'
out.mkdir(parents=True,exist_ok=True)
sources={
 '2wiki.zip':'https://dl.dropboxusercontent.com/s/7ep3h8unu2njfxv/data_ids.zip',
 '2wiki_april.zip':'https://dl.dropboxusercontent.com/s/ms2m13252h6xubs/data_ids_april7.zip',
 '2wikimultihop_evaluate_v1.1.py':'https://raw.githubusercontent.com/Alab-NII/2wikimultihop/main/2wikimultihop_evaluate_v1.1.py',
 'musique_evaluate_v1.0.py':'https://raw.githubusercontent.com/StonyBrookNLP/musique/main/evaluate_v1.0.py',
 'musique_answer.py':'https://raw.githubusercontent.com/StonyBrookNLP/musique/main/metrics/answer.py',
 'musique_metric.py':'https://raw.githubusercontent.com/StonyBrookNLP/musique/main/metrics/metric.py',
 'musique_support.py':'https://raw.githubusercontent.com/StonyBrookNLP/musique/main/metrics/support.py',
 'hp_train0.parquet':('hotpotqa/hotpot_qa','distractor/train-00000-of-00002.parquet'),
 'hp_train1.parquet':('hotpotqa/hotpot_qa','distractor/train-00001-of-00002.parquet'),
 'hp_dev.parquet':('hotpotqa/hotpot_qa','distractor/validation-00000-of-00001.parquet'),
 'musique_dev.jsonl':('dgslibisey/MuSiQue','musique_ans_v1.0_dev.jsonl'),
 'hotpot_evaluate_v1.py':'https://raw.githubusercontent.com/hotpotqa/hotpot/master/hotpot_evaluate_v1.py',
}
def sha(f):
 with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def load(key):
 spec=sources[key];fn=out/key;rec=out/(key+'.meta.json')
 saved=json.loads(rec.read_text('utf8')) if rec.exists() else {}
 if fn.exists() and saved and sha(fn)==saved['sha256']:return
 for i in range(6):
  try:
   if type(spec)==tuple:
    repo,item=spec
    hf='https://'+['huggingface.co','hf-mirror.com'][i%2]
    rev=saved.get('revision') or requests.get(f'{hf}/api/datasets/{repo}',timeout=25).json()['sha']
    link=f'{hf}/datasets/{repo}/resolve/{rev}/{item}'
    if i>1:link+='?download=true'
   else:link=spec;rev=None
   print(key,'downloading',link,flush=True)
   tmp=fn.with_suffix('.part')
   with requests.get(link,stream=True,timeout=(15,75)) as r:
    if not r.ok:raise ValueError('HTTP '+str(r.status_code))
    with tmp.open('wb') as f:
     for chunk in r.iter_content(1<<18):f.write(chunk)
   if fn.suffix=='.zip':
    import zipfile
    assert zipfile.is_zipfile(tmp)
   if fn.suffix=='.parquet':
    import pyarrow.parquet as pq
    print(key,pq.ParquetFile(tmp).metadata.num_rows)
   if fn.suffix=='.jsonl':
    with tmp.open(encoding='utf-8') as f:assert isinstance(json.loads(next(f)),dict)
   h=sha(tmp)
   if saved:assert saved['sha256']==h,'Source changed'
   tmp.replace(fn)
   rec.write_text(json.dumps(dict(url=link,revision=rev,sha256=h,bytes=fn.stat().st_size),indent=2),'utf8')
   print(key,'done',fn.stat().st_size,flush=True);return
  except Exception as e:print(key,repr(e)[:160],flush=True);time.sleep(1+i)
 raise RuntimeError(key)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(3) as pool:list(pool.map(load,sys.argv[1:] or list(sources)))
