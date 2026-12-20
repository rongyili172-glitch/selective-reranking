"""Run a block in the locked evaluation plan. Partial method files resume by question ID."""
import argparse,subprocess,sys,json,hashlib,os,time
from pathlib import Path
from lock import root,out,digest
def verify():
 plan=json.loads(out.read_text('utf8'))
 for rel,checksum in plan['hashes'].items():
  assert digest(root/rel)==checksum, 'Changed since lock: '+rel
 print('Lock verified',digest(out),flush=True)
 return plan
def execute(split,part):
 plan=verify()
 assert (root/f'04_Data/{split}.jsonl').exists()
 methods=plan['blocks'][split][part]
 cmd=[sys.executable,'-u',str(root/'03_Code/run.py'),split,*methods]
 log=root/f'08_Logs/{split}_{part}.log'
 env=dict(os.environ,PYTHONUTF8='1')
 with log.open('a',encoding='utf8') as w:
  def send(s):
   print(s,file=w,flush=True);print(s,flush=True)
  send(time.strftime('%Y-%m-%d %H:%M:%S')+' '+str(cmd))
  with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace',env=env) as proc:
   for s in proc.stdout:send(s.rstrip('\r\n'))
   code=proc.wait()
   if code:raise SystemExit(code)
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('blocks',nargs='*',help='e.g., hotpot:0 hotpot:1 musique:0 twowiki:0. Empty verifies the lock.')
 args=ap.parse_args()
 if not args.blocks:verify()
 for arg in args.blocks:
  name,block=arg.split(':')
  execute(name,int(block))
