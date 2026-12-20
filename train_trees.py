"""Nonlinear, supervision-matched controls on singleton and pair features."""
from pathlib import Path
import numpy as np,time,sys,json
import lightgbm as lgb
from train import extract,ROOT
from baselines.retrieval import Pool
from proposed_method.features import features,NAMES,POINT
def training_data():
 samples=[];groups=[];y=[]
 with (ROOT/'04_Data/fit.jsonl').open(encoding='utf8') as f:
  for line in f:
   q=json.loads(line);pool=Pool(q['question'],q['docs'])
   _,single,_=features(pool)
   groups.append(pool.n);samples.append(single)
   y.extend(int(i in q['support']) for i in range(pool.n))
 return np.vstack(samples),np.array(y),groups
def fit(x,y,g,name,cols):
 print('start',name,x.shape,x.dtype,flush=True)
 param=dict(objective='lambdarank',metric='ndcg',num_leaves=15,learning_rate=.05,min_data_in_leaf=40,
   deterministic=True,force_col_wise=True,verbosity=-1,num_threads=2,seed=17,lambdarank_truncation_level=5)
 model=lgb.train(param,lgb.Dataset(x,label=y,group=g,feature_name=cols),num_boost_round=120)
 model.save_model(str(ROOT/'03_Code/configs'/(name+'.txt')))
 print(name,'saved',time.asctime(),flush=True)
if __name__=='__main__':
 x,groups,pos=extract('fit')
 y=np.zeros(len(x),dtype=int);y[pos]=1
 g=np.diff(np.r_[groups,len(x)])
 fit(x,y,g,'tree_pair',NAMES)
 fit(x[:,:16],y,g,'tree_plain',NAMES[:16])
 del x,y,g
 x,y,g=training_data();fit(x,y,g,'tree_point',POINT)
