"""Stage runner for an independent copy and for checking archived predictions.

This is a command-line program. It runs only requested stages and does not start a server.
Use the separate clean reproduction archive for refitting or independent inference.
"""
import os,sys,subprocess,json,shutil,hashlib,time
from pathlib import Path
from lock import root,out,record
from execute import verify,execute
DATA=root/'04_Data'
LOG=root/'08_Logs'
code=root/'03_Code'
original=LOG/'original_design.json'
PILOT='closed bm25 bm25_4 tfidf mmr rrf set list all gold'
PAIR='full plain point title_link'
POLICY='switch_80 vote_80_4 vote_80_10 anchor_80_90'
CHECK='bm25 set point plain full switch_80 anchor_80_90 vote_80_10 gold'
SELECT='bm25 tfidf rrf mmr link_bonus cover_link title_link walk point joint edge plain full no_cover no_title only_pair tree_point tree_plain tree_pair full@0.1 full@10'
def folders():
 for fragment in ['04_Data/source','08_Logs','06_Results/raw_predictions','06_Results/tables','06_Results/figures','06_Results/metrics','07_Manuscript/figures',
    *['05_Experiments/'+v for v in ['pilot','main','ablation','efficiency','sensitivity','case_study']]]:
  (root/fragment).mkdir(exist_ok=True,parents=True)
def python(rel,*args):
 args=list(map(str,args))
 cmd=[sys.executable,'-u',str(code/rel),*args]
 print('>',rel,*args,flush=True)
 env=dict(os.environ,PYTHONUTF8='1')
 with (LOG/'reproduction.log').open('a',encoding='utf8') as log:
  print(time.strftime('%Y-%m-%d %H:%M:%S'),rel,*args,file=log,flush=True)
  with subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace',env=env) as proc:
   for line in proc.stdout:
    print(line,end='',flush=True);print(line,end='',file=log,flush=True)
   if proc.wait():raise SystemExit(proc.returncode)
def equivalent_digest(p,target):
 content=p.read_bytes()
 return any(hashlib.sha256(x).hexdigest()==target for x in [content,content.replace(b'\r\n',b'\n'),content.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')])
def initialize():
 if out.exists():
  verify();return
 if not original.exists():raise ValueError('Use a clean reproduction archive containing 08_Logs/original_design.json.')
 python('scripts/fetch.py',*'hp_train0.parquet hp_train1.parquet hp_dev.parquet hotpot_evaluate_v1.py 2wiki.zip 2wikimultihop_evaluate_v1.1.py musique_dev.jsonl musique_answer.py musique_metric.py musique_support.py musique_evaluate_v1.0.py'.split())
 python('scripts/prepare.py','train')
 # Validate the inherited design, code and inputs. The release archive never contains the prior model service or its cache.
 design=json.loads(original.read_text('utf8'))
 for rel,digest in design['hashes'].items():
  if not rel.startswith('06_Results/'):assert equivalent_digest(root/rel,digest),rel
def develop(refit=False):
 if out.exists():raise RuntimeError('The fitted configuration is locked. Use an independent directory.')
 if not original.exists():raise RuntimeError('Missing source plan.')
 python('run.py','pilot',*PILOT.split())
 if not (root/'06_Results/raw_predictions/pilot/full.jsonl').exists():
  python('evaluation/diagnose.py','pilot')
  python('evaluation/structure.py','pilot','bm25','set','list')
  python('evaluation/audit.py','pilot')
  for p,k in [(root/'06_Results/metrics/pilot_diagnostics.json','diagnostics'),(root/'06_Results/metrics/pilot_structure.json','structure'),(LOG/'audit_pilot.json','audit')]:
   shutil.copy2(p,root/f'05_Experiments/pilot/baseline_{k}.json')
 if refit:
  python('train.py','1','0.1','10')
  python('train_trees.py')
 python('run.py','pilot',*PAIR.split())
 python('evaluation/risk.py','pilot')
 python('run.py','pilot',*POLICY.split())
 python('run.py','check',*CHECK.split())
 python('evaluation/risk.py','check')
 for s in ['pilot','check']:python('evaluation/controls.py',s)
 record()
 design=json.loads(original.read_text('utf8'));new=json.loads(out.read_text('utf8'))
 for k in ['parameters','blocks','method','co_primary','transfers']:assert design[k]==new[k]
def inputs():
 verify()
 if not (DATA/'hotpot.jsonl').exists():python('scripts/prepare.py','hotpot')
 python('scripts/transfers.py')
 python('scripts/expand_wiki.py','check')
def static():
 verify()
 groups=['pilot','check','hotpot','twowiki','musique','twowiki_all']
 for s in groups:
  python('evaluation/selection.py',s,*SELECT.split())
  python('evaluation/competition.py',s)
 python('evaluation/discounts.py',*groups)
 python('evaluation/title_stress.py',*groups)
 python('evaluation/exposure.py')
 python('evaluation/retrieval_analysis.py',*groups)
def summarize(splits):
 # The development-only benefit controls train on the other split. Both
 # question tables must exist even when starting in a completely clean tree.
 deps=[s for s in ['pilot','check'] if s not in splits and not (root/f'06_Results/metrics/{s}_questions.csv').exists()]
 for name in deps+list(splits):
  for script in ['replay','summarize']:
   python(f'evaluation/{script}.py',name)
 for name in splits:
  for script in ['mechanism','controls','routing','reliability','learned_controls','cluster','visibility']:
   python(f'evaluation/{script}.py',name)
  if name in ('pilot','hotpot'):
   python('evaluation/prompt_control.py',name)
   python('evaluation/adaptive_reference.py',name)
  if name=='hotpot':
   python('evaluation/answer_access.py')
  if name=='musique':
   python('evaluation/step_support.py')
  if name in ('twowiki','twowiki_all'):
   python('evaluation/bridge_roles.py',name)
 python('evaluation/scale.py',*[name for name in splits if name not in ('pilot','check')])
def versions():
 verify()
 python('scripts/fetch.py','2wiki_april.zip')
 python('scripts/wiki_versions.py')
 python('scripts/version_transfer.py','prepare')
 python('evaluation/selection.py','twowiki_april',*SELECT.split())
 python('evaluation/competition.py','twowiki_april')
 python('evaluation/retrieval_analysis.py','twowiki_april')
 python('scripts/version_transfer.py','run','compare')
 summarize(['twowiki_april'])
def main():
 folders()
 args=sys.argv[1:]
 if not args:raise SystemExit('Choose init, develop, refit, inputs, static, generate, analyze, verify, versions, timing, oracle, expand, figures or all. See README.')
 if args[0]=='all':
  if not out.exists():
   initialize();develop('--refit' in args)
  inputs();static()
  for s,i in [('hotpot',0),('hotpot',1),('musique',0),('twowiki',0)]:execute(s,i)
  summarize(['pilot','check','hotpot','musique','twowiki'])
  versions()
  python('evaluation/latency.py')
  python('evaluation/oracle_pairs.py','run','verify')
  python('scripts/expand_wiki.py','generate')
  summarize(['twowiki_all'])
  python('scripts/figures.py','--publish')
 elif args[0]=='init':initialize()
 elif args[0] in ['develop','refit']:develop(args[0]=='refit')
 elif args[0]=='inputs':inputs()
 elif args[0]=='static':static()
 elif args[0]=='generate':
  for spec in args[1:]:
   s,b=spec.split(':');execute(s,int(b))
 elif args[0]=='verify':
  verify()
  python('evaluation/replay.py',*(args[1:] or ['pilot','check','hotpot','musique','twowiki','twowiki_april','twowiki_all']))
 elif args[0]=='analyze':summarize(args[1:] or ['pilot','check','hotpot','musique','twowiki'])
 elif args[0]=='timing':python('evaluation/latency.py',*args[1:])
 elif args[0]=='oracle':python('evaluation/oracle_pairs.py',*(args[1:] or ['run','verify']))
 elif args[0]=='versions':versions()
 elif args[0]=='expand':
  python('scripts/expand_wiki.py','generate')
  summarize(['twowiki_all'])
 elif args[0]=='figures':python('scripts/figures.py','--publish',*args[1:])
 else:raise SystemExit('Unrecognized stage: '+str(args[0]))
if __name__=='__main__':main()
