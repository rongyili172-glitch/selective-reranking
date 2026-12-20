"""Write once after the training-only runs. A local analysis plan, not an external registration."""
import json, hashlib
from pathlib import Path
from datetime import datetime, timezone
root=Path(__file__).resolve().parents[2]
out=root/'08_Logs/method_lock.json'
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def record():
 if out.exists():raise FileExistsError('This project already has a locked plan.')
 assert not (root/'04_Data/hotpot.jsonl').exists()
 files=['run.py','train.py','train_trees.py','baselines/model.py','baselines/retrieval.py','proposed_method/features.py',
  'proposed_method/select.py','evaluation/scoring.py','scripts/prepare.py','scripts/lock.py','configs/logit_l2_1.json',
  'configs/tree_pair.txt','configs/tree_point.txt','configs/tree_plain.txt']
 paths=[root/'03_Code'/f for f in files]+[root/'04_Data'/f'{s}.jsonl' for s in ('pilot','check','fit')]
 for s,n in [('pilot',200),('check',300)]:
  for m in ['set','bm25','full','switch_80','plain','point','gold','vote_80_10','anchor_80_90']:
   p=root/f'06_Results/raw_predictions/{s}/{m}.jsonl'
   with p.open(encoding='utf8') as fp:assert len({json.loads(line)['id'] for line in fp})==n
   paths.append(p)
 core='bm25 set point plain full switch_80 tree_pair'.split()
 hp=core+'tree_point tree_plain title_link walk tfidf rrf mmr closed gold anchor_80_90 vote_80_10'.split()
 plan=dict(when_utc=datetime.now(timezone.utc).isoformat(),training='HotpotQA hard fit, 15161 questions',
     development='Train hard 200 pilot, 300 separate check. The pilot also informed the threshold. No development data included in fit.',
     method='switch_80',parameters={'ranker':'full','l2':1,'threshold':0.8,'fallback':'set','evidence_budget':2},
     reader='local Qwen3-4B Q8_0 2dbf557c4; temperature=0, top_k=1, seed=17, enable_thinking=false',
     primary='HotpotQA distractor, entire public development split. All 7405 questions. No hidden test claims.',
     blocks={'hotpot':[hp,['bm25_4','list','all','adaptive']],'musique':[core],'twowiki':[core]},
     transfers={'musique':'MuSiQue-Ans v1.0 development, all 2417. No retraining or change of budget.',
        'twowiki':'2WikiMultihopQA development, first 2000 sorted by SHA256(JIIS/20261215/+id) for paired generation. Also run non-generative selection on the entire development split. Extend generation only as a distinct supplement if feasible.'},
     co_primary={'contrast':'switch_80 minus set, HotpotQA','outcomes':['complete','f1'],
     'inference':'Question-paired percentile bootstrap 10000 draws, 95% intervals. Two-sided exact McNemar for complete, 100000 random signs (+1 correction) for mean answer F1. Holm correction for these two tests. All other analyses descriptive.'},
     secondary=['EM','paragraph recall','one-hit omissions','logical tokens','selector calls','isolated latencies','bridge/comparison','support counts','title evidence and distractors','misses and regressions','paired error decomposition'],
     mechanisms=['same features with different ranker, and independent vs paired scores','gate vs static and always','same number of calls: uniform expectation, BM25 gap, pair margin, gated simpler pair and nonlinear models','threshold sweep','no title stress','question overlap audit'],
     constraints=['Use original candidate pools. No title, passage, question or answer modifications on the main arms.',
        'All readers get passages in descending BM25 order. Support labels only enter fitting and evaluation or the explicit gold diagnostic.',
        'Prompt adaptations of list and set selection and lexical Adaptive-k reproduce a decision format or algorithm, not the paper checkpoints.',
        'On transfer report complete only for feasible questions or with an attainable ceiling. Do not change budget using gold hop count.'],
     hashes={p.relative_to(root).as_posix():digest(p) for p in paths})
 out.write_text(json.dumps(plan,indent=2),'utf8');print(out,plan['when_utc'],digest(out))
if __name__=='__main__':record()
