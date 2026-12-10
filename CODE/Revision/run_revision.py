"""RAVEN-ADE++ revision benchmark. All results computed from supplied data.
No network actions; synthetic OSDS perturbations operate on offline records only.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, hashlib, itertools, json, logging, math, platform, re, time, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
 average_precision_score, matthews_corrcoef, balanced_accuracy_score, confusion_matrix, brier_score_loss,
 precision_recall_curve, roc_curve)
from sklearn.metrics import log_loss
from scipy.stats import wilcoxon
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import sparse

SEEDS=[42,123,2026,3407,7890]
FAMILIES=['DoS','Payload','HeaderFlood','APIAbuse','InsiderMimic']
NUM_OS=['num_vars','vars_size_bytes','response_size_bytes','processing_time_ms','num_headers','headers_size_bytes','core_switches']
CAT_OS=['method','route','status']
TEXT_NUM=['length','target_length','body_length','digits','spaces','punctuation','unique_chars','entropy','segments','query_length','parameters','percent_count','nonascii']
CAT_TEXT=['method','route']
METRICS=[]; FAMILIES_OUT=[]; EFF=[]; PRED_INDEX=[]; AUDIT={}; HISTORY=[]; IMPORTANCE=[]; SPLITS=[]
LOG=logging.getLogger('revision')

def digest(s): return hashlib.sha256(str(s).encode('utf-8',errors='replace')).hexdigest()
def write_json(path,obj): Path(path).write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')
def seed_all(seed):
 random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
 if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.benchmark=False
 torch.backends.cudnn.deterministic=True
 torch.use_deterministic_algorithms(True,warn_only=True)
def route_norm(s):
 s=str(s).split('?',1)[0].split('#',1)[0].lower()
 s=re.sub(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',':uuid',s)
 s=re.sub(r'\d+',':n',s)
 return s[:300]
def template(s):
 # Conservative grouping: normalized numbers, hex IDs, whitespace, case. Not a guarantee against all near duplicates.
 s=re.sub(r'\s+',' ',str(s).strip().lower())
 s=re.sub(r'\b[0-9a-f]{12,}\b',':hex',s)
 s=re.sub(r'\d+',':n',s)
 return digest(s)
def text_features(d):
 d=d.copy(); s=d.text.astype(str)
 p=s.str.extract(r'^\s*([A-Za-z]+)\s+(\S+)(?:\s+(.*))?',expand=True).fillna('')
 d['method']=p[0].str.upper().replace('', 'UNKNOWN'); target=p[1]; body=p[2]
 d['route']=target.map(route_norm); d['length']=s.str.len(); d['target_length']=target.str.len(); d['body_length']=body.str.len()
 d['digits']=s.str.count(r'\d'); d['spaces']=s.str.count(r'\s'); d['punctuation']=s.str.count(r'[^\w\s]')
 d['unique_chars']=s.map(lambda t:len(set(t)))
 from collections import Counter
 def entropy(t):
  if not t:return 0.
  n=len(t); return -sum((v/n)*math.log2(v/n) for v in Counter(t).values())
 d['entropy']=s.map(entropy); d['segments']=target.str.count('/'); d['query_length']=target.str.partition('?')[2].str.len()
 d['parameters']=s.str.count('='); d['percent_count']=s.str.count('%'); d['nonascii']=s.str.count(r'[^\x00-\x7f]')
 return d

def audit_load(args):
 osd=pd.read_csv(args.osds,low_memory=False); raw=len(osd); osd=osd.drop_duplicates().reset_index(drop=True)
 osd['source']=osd.index.map(lambda x:f'o{x}'); osd['group']=osd.source
 osd['time']=pd.to_datetime(osd.timestamp,format='%a %b %d %H:%M:%S %Y',errors='coerce')
 if osd.time.isna().any(): raise ValueError('Unparseable OSDS timestamp')
 osd['route']=osd.path.map(route_norm); osd['y']=0; osd['family']='Normal-assumed'
 AUDIT['OSDS']={'raw_rows':raw,'deduplicated_rows':len(osd),'columns':list(osd.columns[:17]),'cardinality':osd.iloc[:,:17].nunique().to_dict(), 'status_counts':osd.status.value_counts().to_dict(),'method_counts':osd.method.value_counts().to_dict(),'first':str(osd.time.min()),'last':str(osd.time.max()),'provenance':'Original background treated as normal by assumption; not independently verified.'}
 def read_srbh(p):
  d=pd.read_csv(p,low_memory=False); assert {'text','label','category'}<=set(d)
  d=d.dropna(subset=['text','label','category']).copy(); d['y']=(d.label.str.strip()!='000 - Normal').astype(int)
  if ((d.category.eq('Normal')) != d.y.eq(0)).any(): LOG.warning('Label/category normal mismatch; binary label follows label column')
  d['source']=d.text.map(digest); d['group']=d.text.map(template); d['family']=d.label
  return d
 a=read_srbh(args.combine); b=read_srbh(args.transfer)
 for name,d in [('combine',a),('transfer',b)]:
  AUDIT[name]={'rows':len(d),'label_counts':d.label.value_counts().to_dict(),'category_counts':d.category.value_counts().to_dict(),'unique_texts':int(d.source.nunique()),'unique_templates':int(d.group.nunique()),'binary_conflicting_exact_texts':int(d.groupby('source').y.nunique().gt(1).sum())}
 # Quarantine inconsistent binary labels jointly, and remove transfer overlaps from development pool.
 both=pd.concat([a[['source','y']],b[['source','y']]],ignore_index=True); bad=set(both.groupby('source').y.nunique().loc[lambda s:s>1].index)
 overlap=set(a.source)&set(b.source); transfer_groups=set(b.group)
 AUDIT['SRBH_overlap']={'exact':len(overlap),'conflicting_binary_texts':len(bad),'shared_templates':len(set(a.group)&transfer_groups)}
 a=a.loc[~a.source.isin(bad|overlap)].drop_duplicates('source').reset_index(drop=True)
 b=b.loc[~b.source.isin(bad)].drop_duplicates('source').reset_index(drop=True)
 # All transfer templates excluded from combine for strict holdout.
 a=a.loc[~a.group.isin(set(b.group))].reset_index(drop=True)
 AUDIT['SRBH_overlap'].update(combine_after_quarantine=len(a),transfer_after_quarantine=len(b),combine_binary_counts=a.y.value_counts().to_dict(),transfer_binary_counts=b.y.value_counts().to_dict())
 return osd,a,b

def grouped_split(d,seed,chronological=False):
 if chronological:
  # Entire 10-minute blocks, with strict chronological ordering.
  blocks=d.time.dt.floor('10min'); unique=np.sort(blocks.unique()); a=max(1,int(len(unique)*.7)); b=max(a+1,int(len(unique)*.85)); b=min(b,len(unique)-1)
  parts=[d.loc[blocks.isin(x)] for x in [unique[:a],unique[a:b],unique[b:]]]
 else:
  tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=seed).split(d,groups=d.group)); remain=d.iloc[tr]
  tr2,va=next(GroupShuffleSplit(n_splits=1,test_size=.15/.85,random_state=seed+1).split(remain,groups=remain.group)); parts=[remain.iloc[tr2],remain.iloc[va],d.iloc[te]]
 parts=[x.copy().reset_index(drop=True) for x in parts]
 for a,b in itertools.combinations(parts,2): assert not set(a.group)&set(b.group)
 return parts

def cap_part(d,n,seed):
 if n<=0 or len(d)<=n:return d.reset_index(drop=True)
 # Uniform sampling preserves approximate observed prevalence. No test selection by model score.
 return d.sample(n=n,random_state=seed).reset_index(drop=True)
def inject(d,severity,seed,exclude=None):
 rng=np.random.default_rng(seed); normals=d.copy(); normals['row_id']=normals.source+'-normal'
 allowed=[f for f in FAMILIES if f!=exclude]; order=rng.permutation(len(d)); subsets=np.array_split(order,len(allowed)); output=[normals]
 for family,idx in zip(allowed,subsets):
  s=d.iloc[idx].copy(); before=s[NUM_OS+['method','path']].copy()
  if severity=='original':
   bands={'DoS':(8,15),'Payload':(10,20),'HeaderFlood':(8,15),'InsiderMimic':(1.3,2.5)}
   lo,hi=bands.get(family,(1,1))
  else:lo,hi={'moderate':(2,5),'low':(1.1,2),'near':(1.01,1.1)}[severity]
  cols={'DoS':['processing_time_ms'],'Payload':['vars_size_bytes','num_vars'],'HeaderFlood':['num_headers','headers_size_bytes'],'InsiderMimic':['processing_time_ms','vars_size_bytes','response_size_bytes']}.get(family,[])
  for c in cols:
   l,h=(5,10) if severity=='original' and c=='num_vars' else (lo,hi)
   s[c]=np.rint(s[c].to_numpy()*rng.uniform(l,h,len(s))).astype(np.int64)
  if family=='APIAbuse':
   # Offline categorical mismatch diagnostic, not a claim of executed abuse.
   picks=d.iloc[rng.integers(0,len(d),len(s))]; s['method']=picks.method.to_numpy(); s['path']=picks.path.to_numpy(); s['route']=s.path.map(route_norm)
  changed=(s[NUM_OS+['method','path']].to_numpy()!=before.to_numpy()).any(axis=1)
  s=s.loc[changed].copy(); s['y']=1;s['family']=family;s['row_id']=s.source+'-'+family;output.append(s)
 return pd.concat(output,ignore_index=True).sample(frac=1,random_state=seed).reset_index(drop=True)

class Context:
 def __init__(self,spec): self.spec=spec
 def fit(self,d):
  self.tables=[];self.source_tables=[];self.fallback=[]
  for key,val in self.spec:
   w=pd.DataFrame({'k':d[key].astype(str),'source':d.source.astype(str),'v':np.log1p(np.maximum(0,d[val].astype(float)))})
   w['sq']=w.v*w.v
   self.tables.append(w.groupby('k').agg(n=('v','size'),s=('v','sum'),q=('sq','sum')))
   self.source_tables.append(w.groupby(['k','source']).agg(n=('v','size'),s=('v','sum'),q=('sq','sum')))
   # Unseen or singleton-after-exclusion uses explicit zero vector, not global statistics containing self.
  return self
 def transform(self,d,train=False):
  blocks=[]
  for (key,val),tab,st in zip(self.spec,self.tables,self.source_tables):
   keys=d[key].astype(str); a=tab.reindex(keys).fillna(0).to_numpy(float)
   if train:
    ix=pd.MultiIndex.from_arrays([keys,d.source.astype(str)]); a-=st.reindex(ix).fillna(0).to_numpy(float)
   n,s,q=a.T; n=np.maximum(n,0); den=np.maximum(n,1); mean=s/den; std=np.sqrt(np.maximum(q/den-mean**2,0)); mean[n==0]=0;std[n==0]=0
   blocks.append(np.column_stack([np.log1p(n),mean,std]))
  return np.hstack(blocks).astype('float32')

class Prep:
 def __init__(self,domain,seed):
  self.domain=domain; self.seed=seed; self.num=NUM_OS if domain=='OSDS' else TEXT_NUM;self.cat=CAT_OS if domain=='OSDS' else CAT_TEXT
  spec=[('src_ip','processing_time_ms'),('route','response_size_bytes'),('method','vars_size_bytes')] if domain=='OSDS' else [('route','length'),('method','body_length')]
  self.context=Context(spec);self.ohe=OneHotEncoder(handle_unknown='ignore',min_frequency=5,max_categories=96,sparse_output=False,dtype=np.float32)
  self.scaler=StandardScaler();self.cs=StandardScaler();self.tfidf=None;self.svd=None
 def fit(self,d):
  self.ohe.fit(d[self.cat].astype(str)); self.scaler.fit(np.log1p(np.maximum(0,d[self.num].to_numpy(float))));self.context.fit(d);self.cs.fit(self.context.transform(d,True))
  if self.domain!='OSDS':
   self.tfidf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=18000,sublinear_tf=True,dtype=np.float32)
   t=self.tfidf.fit_transform(d.text); self.svd=TruncatedSVD(n_components=min(48,t.shape[1]-1,t.shape[0]-1),random_state=self.seed,n_iter=5).fit(t)
  return self
 def transform(self,d,train=False):
  num=self.scaler.transform(np.log1p(np.maximum(0,d[self.num].to_numpy(float)))); cat=self.ohe.transform(d[self.cat].astype(str)); parts=[num,cat]; sp=None
  if self.tfidf is not None:
   sp=self.tfidf.transform(d.text);parts.append(self.svd.transform(sp))
  raw=np.hstack(parts).astype('float32'); ctx=self.cs.transform(self.context.transform(d,train)).astype('float32');return raw,np.hstack([raw,ctx]),sp
 def feature_names(self):
  a=self.num+list(self.ohe.get_feature_names_out(self.cat));
  if self.svd is not None:a+=['char_svd_'+str(i) for i in range(self.svd.n_components)]
  return a+[f'{k}_{v}_{s}' for k,v in self.context.spec for s in ['log_count','mean_log','std_log']]

class Raven(nn.Module):
 def __init__(self,d,att=True,var=True,mlp=False):
  super().__init__();self.att=att;self.var=var;self.mlp=mlp
  if mlp:self.encoder=nn.Sequential(nn.Linear(d,256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,128),nn.ReLU());self.head=nn.Linear(128,1);return
  layers=[];prev=d
  for h in [256,128,64]:layers += [nn.Linear(prev,h),nn.LayerNorm(h),nn.ELU(),nn.Dropout(.2)];prev=h
  self.encoder=nn.Sequential(*layers);self.gate=nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,64),nn.Sigmoid()) if att else None
  self.mu=nn.Linear(64,32);self.lv=nn.Linear(64,32) if var else None;self.head=nn.Sequential(nn.Linear(32,64),nn.ELU(),nn.Dropout(.3),nn.Linear(64,1))
 def forward(self,x):
  h=self.encoder(x)
  if self.mlp:return self.head(h).flatten(),h.new_zeros(())
  if self.att:h=h*self.gate(h)
  mu=self.mu(h);kl=h.new_zeros(())
  if self.var:
   lv=self.lv(h).clamp(-8,6);kl=(-.5*(1+lv-mu.square()-lv.exp())).sum(1).mean();z=mu+torch.randn_like(mu)*torch.exp(.5*lv) if self.training else mu
  else:z=torch.nn.functional.elu(mu)
  return self.head(z).flatten(),kl

def torch_predict(m,X,device,batch=2048):
 m.eval();out=[]
 with torch.inference_mode():
  for i in range(0,len(X),batch):out.append(torch.sigmoid(m(torch.as_tensor(X[i:i+batch],device=device))[0]).cpu().numpy())
 return np.concatenate(out)
def train_nn(X,y,V,yv,seed,args,att,var,mlp=False):
 seed_all(seed);dev=args.device;m=Raven(X.shape[1],att,var,mlp).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
 X=torch.as_tensor(X,device=dev);Y=torch.as_tensor(y.astype('float32'),device=dev);best=-1;state=None;wait=0; hist=[]
 for ep in range(args.epochs):
  m.train();perm=torch.randperm(len(X),device=dev); losses=[]
  for idx in perm.split(args.batch):
   opt.zero_grad(set_to_none=True);out,kl=m(X[idx]);loss=nn.functional.binary_cross_entropy_with_logits(out,Y[idx])+(args.beta*kl if var and not mlp else 0);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();losses.append(float(loss.detach().cpu()))
  p=torch_predict(m,V,dev);score=average_precision_score(yv,p);hist.append({'epoch':ep+1,'train_loss':np.mean(losses),'val_AP':score})
  if score>best+1e-5:best=score;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()};wait=0
  else:wait+=1
  if wait>=args.patience:break
 m.load_state_dict(state);return m,hist

def threshold(y,p):
 # Validation-only maximize F1. A fixed 0.5 result is also reported separately.
 pr,rc,th=precision_recall_curve(y,p); f=2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-12);return float(th[np.argmax(f)]) if len(th) else .5

def metrics(y,p,t):
 z=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel();both=len(np.unique(y))==2
 ece=0.
 for lo in np.linspace(0,1,11)[:-1]:
  mask=(p>=lo)&(p<(lo+.1) if lo<.89 else p<=1)
  if mask.any():ece+=mask.mean()*abs(y[mask].mean()-p[mask].mean())
 return dict(n=len(y),positives=int(sum(y)),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),accuracy=accuracy_score(y,z),precision=precision_score(y,z,zero_division=0) if both else np.nan,recall=tp/(tp+fn) if tp+fn else np.nan,F1=f1_score(y,z,zero_division=0) if both else np.nan,ROC_AUC=roc_auc_score(y,p) if both else np.nan,AP=average_precision_score(y,p) if both else np.nan,MCC=matthews_corrcoef(y,z) if both else np.nan,balanced_accuracy=balanced_accuracy_score(y,z) if both else np.nan,FPR=fp/(fp+tn) if fp+tn else np.nan,specificity=tn/(tn+fp) if tn+fp else np.nan,brier=brier_score_loss(y,p) if both else np.nan,ECE=ece if both else np.nan,threshold=t,F1_fixed_05=f1_score(y,p>=.5,zero_division=0) if both else np.nan)

def model_specs(full=True,text=False):
 a=[('DecisionStump',False,'stump'),('LogisticRegression',False,'lr'),('RandomForest',False,'rf'),('XGBoost',False,'xgb'),('MLP',False,'mlp'),('IsolationForest',False,'iso'),('PCA-Reconstruction',False,'pca'),('XGBoost+Context',True,'xgb'),('MLP+Context',True,'mlp')]
 if text:a.append(('CharTFIDF-LR',False,'sparse'))
 combos=list(itertools.product([False,True],repeat=3)) if full else [(False,True,True),(True,True,False),(True,True,True)]
 for c,a1,v in combos:
  name='RAVEN-Full' if c and a1 and v else f'RAVEN-C{int(c)}A{int(a1)}V{int(v)}';a.append((name,c,('nn',a1,v)))
 return a

def fit_model(spec,X,y,V,yv,seed,args):
 name,ctx,kind=spec;hist=[];start=time.perf_counter()
 if kind=='mlp' or isinstance(kind,tuple):
  att,var=(False,False) if kind=='mlp' else kind[1:];m,hist=train_nn(X,y,V,yv,seed,args,att,var,kind=='mlp');pred=lambda z:torch_predict(m,z,args.device)
 elif kind=='pca':
  xn=X[y==0]; k=max(1,min(16,xn.shape[1]//2,xn.shape[0]-1));m=PCA(n_components=k,random_state=seed).fit(xn)
  def err(z):return np.mean((z-m.inverse_transform(m.transform(z)))**2,axis=1)
  lo,hi=np.quantile(err(V),[.01,.99]);den=max(hi-lo,1e-9);pred=lambda z:np.clip((err(z)-lo)/den,0,1);m.revision_score_bounds=(float(lo),float(hi))
 elif kind=='iso':
  m=IsolationForest(n_estimators=100,max_samples=1024,random_state=seed,n_jobs=args.threads).fit(X[y==0]);v=-m.score_samples(V);lo,hi=np.quantile(v,[.01,.99]);den=max(hi-lo,1e-9);pred=lambda z:np.clip((-m.score_samples(z)-lo)/den,0,1);m.revision_score_bounds=(float(lo),float(hi))
 else:
  if kind=='stump':m=DecisionTreeClassifier(max_depth=1,random_state=seed)
  elif kind in ['lr','sparse']:m=LogisticRegression(max_iter=500,C=1,random_state=seed)
  elif kind=='rf':m=RandomForestClassifier(n_estimators=120,max_depth=20,min_samples_leaf=2,n_jobs=args.threads,random_state=seed)
  elif kind=='xgb':m=xgb.XGBClassifier(n_estimators=250,max_depth=6,learning_rate=.08,subsample=.85,colsample_bytree=.85,tree_method='hist',device='cuda' if args.device=='cuda' else 'cpu',n_jobs=args.threads,random_state=seed,eval_metric='logloss')
  try:m.fit(X,y)
  except xgb.core.XGBoostError:
   if kind!='xgb' or args.device!='cuda':raise
   LOG.warning('XGBoost CUDA fit failed; explicitly falling back to CPU');m.set_params(device='cpu');m.fit(X,y)
  pred=lambda z:m.predict_proba(z)[:,1]
 return m,pred,hist,time.perf_counter()-start

def save_model(m,path,spec,input_dim,t):
 if isinstance(m,nn.Module):
  torch.save({'state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()},'input_dim':input_dim,'spec':spec,'threshold':t},path.with_suffix('.pt'));return path.with_suffix('.pt')
 joblib.dump({'model':m,'threshold':t,'spec':spec},path.with_suffix('.joblib'),compress=3);return path.with_suffix('.joblib')

def safe_name(s):return re.sub(r'[^A-Za-z0-9_-]+','_',s)
def select_array(triple,spec):return triple[2] if spec[2]=='sparse' else triple[1 if spec[1] else 0]
def prevalence_indices(y,rate,seed):
 rng=np.random.default_rng(seed);n=np.flatnonzero(y==0);p=np.flatnonzero(y==1)
 if rate==0:return n
 if rate>=1:return p
 # Keep as many available rows as possible without duplicating observations.
 nn=min(len(n),int(len(p)*(1-rate)/rate));pp=min(len(p),max(1,int(round(nn*rate/(1-rate)))))
 return np.r_[rng.choice(n,nn,False),rng.choice(p,pp,False)]

def record(domain,protocol,seed,scenario,name,d,p,t,out,save_pred=True):
 y=d.y.to_numpy(int); row={'dataset':domain,'protocol':protocol,'seed':seed,'scenario':scenario,'model':name,**metrics(y,p,t)};METRICS.append(row)
 for f,idx in d.groupby('family').indices.items():
  idx=np.asarray(idx);yy=y[idx];zz=p[idx]>=t
  FAMILIES_OUT.append(dict(dataset=domain,protocol=protocol,seed=seed,scenario=scenario,model=name,family=f,n=len(idx),positives=int(yy.sum()),attack_recall=float(zz[yy==1].mean()) if (yy==1).any() else np.nan,background_FPR=float(zz[yy==0].mean()) if (yy==0).any() else np.nan))
 if save_pred:
  path=out/'predictions'/f'{safe_name(domain)}__{safe_name(protocol)}__{seed}__{safe_name(scenario)}__{safe_name(name)}.npz'
  np.savez_compressed(path,y=y,p=p.astype('float32'),threshold=t,group=d.group.to_numpy(str),source=d.source.to_numpy(str));PRED_INDEX.append(dict(dataset=domain,protocol=protocol,seed=seed,scenario=scenario,model=name,file=str(path.relative_to(out))))
 return row

def benchmark(m,pred,prep,d,spec,triple,args):
 # Warm-up, then single-request model-only and complete frozen feature processing + prediction.
 n=min(args.latency_n,len(d)); inds=np.linspace(0,len(d)-1,n,dtype=int);X=select_array(triple,spec)
 def sync():
  if args.device=='cuda':torch.cuda.synchronize()
 pred(X[:min(64,len(d))]);sync();model=[];end=[]
 for i in inds:
  sync();s=time.perf_counter();pred(X[i:i+1]);sync();model.append((time.perf_counter()-s)*1000)
  raw=d.iloc[[i]].copy();sync();s=time.perf_counter()
  if prep.domain!='OSDS':raw=text_features(raw[['text','source','group','y','family']])
  else:raw['route']=raw.path.map(route_norm)
  pred(select_array(prep.transform(raw),spec));sync();end.append((time.perf_counter()-s)*1000)
 sync();s=time.perf_counter();pred(X);sync();elapsed=time.perf_counter()-s
 return dict(batch1_p50_ms=np.median(model),batch1_p95_ms=np.percentile(model,95),end_to_end_p50_ms=np.median(end),end_to_end_p95_ms=np.percentile(end,95),batch_model_throughput=len(d)/max(elapsed,1e-9),latency_samples=n,parameters=sum(x.numel() for x in m.parameters()) if isinstance(m,nn.Module) else np.nan)

def flush(out):
 for n,rows in [('metrics',METRICS),('family_metrics',FAMILIES_OUT),('efficiency',EFF),('prediction_index',PRED_INDEX),('training_history',HISTORY),('permutation_importance',IMPORTANCE),('split_manifest',SPLITS)]:pd.DataFrame(rows).to_csv(out/'tables'/f'{n}.csv',index=False)
 write_json(out/'audit.json',AUDIT)

def run_suite(domain,protocol,train,val,tests,seeds,args,out,full=True,short=False):
 # Fixed held-out partitions; model-seed variation reported separately from data split variability.
 assert train.y.nunique()==2 and val.y.nunique()==2
 for name,d in [('train',train),('validation',val),*tests.items()]:
  SPLITS.append(dict(dataset=domain,protocol=protocol,partition=name,n=len(d),positive=int(d.y.sum()),groups=d.group.nunique(),sources=d.source.nunique(),family_counts=json.dumps(d.family.value_counts().to_dict())))
 for t in tests.values():assert not set(train.group)&set(t.group) and not set(val.group)&set(t.group)
 assert not set(train.group)&set(val.group)
 prep=Prep(domain,args.split_seed).fit(train);A=prep.transform(train,True);V=prep.transform(val);T={n:prep.transform(d) for n,d in tests.items()}
 folder=out/'models'/domain/protocol;folder.mkdir(parents=True,exist_ok=True);
 for split_name,df in [('train',train),('validation',val),*tests.items()]:
  df[['source','group','y','family']].to_csv(folder/f'partition_{safe_name(split_name)}.csv.gz',index=False,compression='gzip')
 joblib.dump(prep,folder/'preprocessing.joblib',compress=3)
 write_json(folder/'features.json',{'base_dimension':A[0].shape[1],'context_dimension':A[1].shape[1]-A[0].shape[1],'names':prep.feature_names(),'grouping_metadata_not_direct_features':['source','group','label','category','family','request_sequence','timestamp','src_ip']})
 specs=model_specs(full,domain!='OSDS')
 if short:specs=[s for s in specs if s[0] in ['DecisionStump','RandomForest','XGBoost','MLP','RAVEN-Full','CharTFIDF-LR']]
 y=train.y.to_numpy(int);yv=val.y.to_numpy(int)
 for seed in seeds:
  candidates=[]
  for spec in specs:
   name=spec[0];LOG.info('%s | %s | seed=%s | %s',domain,protocol,seed,name);X=select_array(A,spec);vv=select_array(V,spec)
   if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
   m,predict,hist,train_s=fit_model(spec,X,y,vv,yv,seed,args);peak_gpu=torch.cuda.max_memory_allocated() if args.device=='cuda' and isinstance(m,nn.Module) else np.nan;pv=predict(vv);thr=threshold(yv,pv);va=metrics(yv,pv,thr)
   HISTORY.append(dict(dataset=domain,protocol=protocol,seed=seed,model=name,epoch='selected_validation',val_AP=va['AP'],val_F1=va['F1'],threshold=thr))
   for h in hist:HISTORY.append(dict(dataset=domain,protocol=protocol,seed=seed,model=name,**h))
   file=save_model(m,folder/f'{seed}_{safe_name(name)}',spec,X.shape[1],thr)
   if name.startswith('RAVEN'):candidates.append((va['AP'],name,thr,str(file)))
   for scenario,d in tests.items():
    p=predict(select_array(T[scenario],spec));r=record(domain,protocol,seed,scenario,name,d,p,thr,out);LOG.info('  %s F1=%s AP=%s',scenario,round(r['F1'],4),round(r['AP'],4))
    if scenario=='primary':
     for rate in [0,.001,.01,.05,.1,.5]:
      ix=prevalence_indices(d.y.to_numpy(),rate,args.split_seed);record(domain,protocol,seed,f'prevalence_{rate:g}',name,d.iloc[ix],p[ix],thr,out,False)
     if seed==seeds[0] and not short:
      e=benchmark(m,predict,prep,d,spec,T[scenario],args);EFF.append(dict(dataset=domain,protocol=protocol,seed=seed,model=name,train_seconds=train_s,model_bytes=file.stat().st_size,peak_torch_gpu_allocated_bytes=peak_gpu,preprocessor_bytes=(folder/'preprocessing.joblib').stat().st_size,device=('cuda' if isinstance(m,nn.Module) and args.device=='cuda' else str(m.get_params().get('device','cpu')) if hasattr(m,'get_params') else 'cpu'),**e))
      if name in ['RAVEN-Full','XGBoost']:
       xx=select_array(T[scenario],spec);ix=np.random.default_rng(seed).choice(len(d),min(3000,len(d)),replace=False);xx=xx[ix].copy();yy=d.y.to_numpy()[ix];base=average_precision_score(yy,predict(xx));rng=np.random.default_rng(seed)
       # Jointly permute meaningful feature blocks rather than invalid single dummy columns.
       names=prep.feature_names()[:xx.shape[1]];blocks={k:[i for i,n in enumerate(names) if n==k or n.startswith(k+'_')] for k in prep.num+prep.cat+['char_svd']};blocks['context']=list(range(A[0].shape[1],xx.shape[1]))
       for block,cols in blocks.items():
        if not cols:continue
        drops=[]
        for rep in range(3):
         zz=xx.copy();zz[:,cols]=zz[rng.permutation(len(zz))][:,cols];drops.append(base-average_precision_score(yy,predict(zz)))
        IMPORTANCE.append(dict(dataset=domain,protocol=protocol,seed=seed,model=name,block=block,AP_drop_mean=np.mean(drops),AP_drop_sd=np.std(drops,ddof=1)))
   flush(out)
  if candidates:
   # Selection strictly on validation AP; no test-driven selection. Copy evaluated predictions/metrics under a separate label.
   score,name,thr,file=max(candidates,key=lambda x:(x[0],x[1]));LOG.info('Validation-selected RAVEN: %s AP %.5f',name,score)
   with (folder/'validation_selection.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(seed=seed,selected=name,val_AP=score,threshold=thr,model=file))+'\n')
   for r in list(METRICS):
    if (r['dataset'],r['protocol'],r['seed'],r['model'])==(domain,protocol,seed,name):METRICS.append({**r,'model':'RAVEN-ValidationSelected'})
   for r in list(FAMILIES_OUT):
    if (r['dataset'],r['protocol'],r['seed'],r['model'])==(domain,protocol,seed,name):FAMILIES_OUT.append({**r,'model':'RAVEN-ValidationSelected'})
   for r in list(PRED_INDEX):
    if (r['dataset'],r['protocol'],r['seed'],r['model'])==(domain,protocol,seed,name):PRED_INDEX.append({**r,'model':'RAVEN-ValidationSelected'})
  flush(out)

def cluster_comparisons(out,args):
 idx=pd.DataFrame(PRED_INDEX); results=[]
 if idx.empty:return
 # Same fixed partition, same seeds; resample groups jointly across paired models and seeds.
 for (ds,protocol,scenario),block in idx.groupby(['dataset','protocol','scenario']):
  if scenario!='primary':continue
  for proposed in ['RAVEN-Full','RAVEN-ValidationSelected']:
   for baseline in ['XGBoost','RandomForest','MLP','XGBoost+Context','MLP+Context','CharTFIDF-LR','RAVEN-C0A1V1','RAVEN-C1A1V0']:
    a=block[block.model==proposed];b=block[block.model==baseline];seeds=sorted(set(a.seed)&set(b.seed));
    if not seeds:continue
    counts=[];group_order=None
    for seed in seeds:
     x=np.load(out/a.loc[a.seed==seed,'file'].iloc[0]);z=np.load(out/b.loc[b.seed==seed,'file'].iloc[0]);y=x['y'];g=x['group'];assert np.array_equal(y,z['y']) and np.array_equal(g,z['group']);assert np.array_equal(x['source'],z['source'])
     unique,inv=np.unique(g,return_inverse=True)
     if group_order is None:group_order=unique
     assert np.array_equal(unique,group_order)
     def c(w):
      p=w['p']>=w['threshold'];return np.stack([np.bincount(inv,weights=(y==1)&p),np.bincount(inv,weights=(y==0)&p),np.bincount(inv,weights=(y==1)&~p)],axis=1)
     counts.append(np.stack([c(x),c(z)],axis=0))
    C=np.stack(counts,axis=0);ng=len(group_order)
    if ng<2:continue
    def f1(c):return 2*c[...,0]/np.maximum(2*c[...,0]+c[...,1]+c[...,2],1e-12)
    observed=f1(C.sum(axis=2));delta=float((observed[:,0]-observed[:,1]).mean()); rng=np.random.default_rng(928); dif=[]
    for _ in range(args.bootstrap):
     w=np.bincount(rng.integers(0,ng,ng),minlength=ng);s=np.einsum('smgc,g->smc',C,w);v=f1(s);dif.append(float((v[:,0]-v[:,1]).mean()))
    ar=np.array(dif); extreme=0
    for _ in range(args.bootstrap):
     swap=rng.integers(0,2,ng).astype(bool);left=np.where(swap[None,:,None],C[:,1],C[:,0]).sum(axis=1);right=np.where(swap[None,:,None],C[:,0],C[:,1]).sum(axis=1);null=float((f1(left)-f1(right)).mean());extreme+=abs(null)>=abs(delta)-1e-12
    p=(1+extreme)/(args.bootstrap+1)
    results.append(dict(dataset=ds,protocol=protocol,scenario=scenario,proposed=proposed,baseline=baseline,seeds=len(seeds),test_groups=ng,F1_difference=delta,CI_low=np.quantile(ar,.025),CI_high=np.quantile(ar,.975),paired_permutation_p=p,bootstrap_replicates=len(ar)))
 df=pd.DataFrame(results)
 if not df.empty:
  # Holm correction within each prespecified dataset/protocol family.
  df['holm_p']=np.nan
  for _,b in df.groupby(['dataset','protocol','scenario']):
   ix=b.paired_permutation_p.sort_values().index; m=len(ix); adj=np.maximum.accumulate(df.loc[ix,'paired_permutation_p'].to_numpy()*np.arange(m,0,-1));df.loc[ix,'holm_p']=np.minimum(adj,1)
 df.to_csv(out/'tables'/'paired_group_bootstrap.csv',index=False)

def summarize(out):
 d=pd.DataFrame(METRICS);group=['dataset','protocol','scenario','model'];cols=['accuracy','precision','recall','F1','ROC_AUC','AP','MCC','balanced_accuracy','FPR','specificity','brier','ECE','F1_fixed_05']
 a=d.groupby(group)[cols].agg(['mean','std','count']);a.columns=['_'.join(x) for x in a.columns];a=a.reset_index();a.to_csv(out/'tables'/'summary_mean_sd.csv',index=False)
 family=pd.DataFrame(FAMILIES_OUT);family.groupby(group+['family'])[['attack_recall','background_FPR','n']].agg(['mean','std']).to_csv(out/'tables'/'family_summary.csv')
 def fmt(x,m):
  v=x[m+'_mean'];s=x[m+'_std'];return 'N/A' if pd.isna(v) else f'{v:.4f} ± {s:.4f}' if pd.notna(s) else f'{v:.4f}'
 report=['# Computed revision results','', 'AP is average precision, not trapezoidal PR area. One-class recall/ROC-AUC etc. are undefined where appropriate. These are measured results, not prewritten claims.','']
 for (ds,pr,sc),q in a.groupby(['dataset','protocol','scenario']):
  if sc not in ['primary','transfer','near','moderate','original','prevalence_0.01']:continue
  report += [f'## {ds} / {pr} / {sc}', '|Model|F1|AP|Recall|FPR|MCC|','|---|---|---|---|---|---|']
  for _,r in q.sort_values('F1_mean',ascending=False).iterrows():report.append('|'+r.model+'|'+'|'.join(fmt(r,m) for m in ['F1','AP','recall','FPR','MCC'])+'|')
  report.append('')
 (out/'RESULTS.md').write_text('\n'.join(report),encoding='utf8')
 # LaTeX ready numeric tables (escape text using pandas). Tables include actual best values; no automatic proposed-model emphasis.
 for (ds,pr,sc),q in a.groupby(['dataset','protocol','scenario']):
  if sc not in ['primary','transfer','near','moderate','original','prevalence_0.01']:continue
  rows=pd.DataFrame([{'Model':r.model,**{m:fmt(r,m).replace('±',r'$\pm$') for m in ['F1','AP','recall','FPR','MCC']}} for _,r in q.iterrows()])
  # Model strings restricted to generated safe names; escape underscores.
  rows['Model']=rows.Model.str.replace('_',r'\_',regex=False)
  (out/'latex'/f'{ds}_{pr}_{safe_name(sc)}.tex').write_text(rows.to_latex(index=False,escape=False),encoding='utf8')
 return a

def figures(out,a):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.grid':True,'grid.alpha':.2,'pdf.fonttype':42,'figure.dpi':150})
 def save(fig,name):
  fig.tight_layout();fig.savefig(out/'figures'/f'{name}.pdf',bbox_inches='tight');fig.savefig(out/'figures'/f'{name}.png',dpi=350,bbox_inches='tight');plt.close(fig)
 models=['DecisionStump','LogisticRegression','RandomForest','XGBoost','MLP','XGBoost+Context','MLP+Context','CharTFIDF-LR','RAVEN-Full','RAVEN-ValidationSelected']
 for (ds,pr),b in a.groupby(['dataset','protocol']):
  q=b[(b.scenario=='primary')&b.model.isin(models)].sort_values('F1_mean');
  if not q.empty:
   fig,ax=plt.subplots(figsize=(6,3.4));ax.barh(q.model,q.F1_mean,xerr=q.F1_std.fillna(0),capsize=2);ax.set_xlim(0,1.05);ax.set_xlabel('F1-score (mean ± SD)');save(fig,f'{ds}_{pr}_main')
  q=b[(b.scenario=='primary')&b.model.str.startswith('RAVEN-C')|((b.scenario=='primary')&(b.model=='RAVEN-Full'))].sort_values('F1_mean')
  if not q.empty:
   fig,ax=plt.subplots(figsize=(5.5,3.4));ax.barh(q.model,q.F1_mean,xerr=q.F1_std.fillna(0),capsize=2);ax.set_xlim(0,1.05);ax.set_xlabel('F1-score (mean ± SD)');save(fig,f'{ds}_{pr}_ablation')
  for cases,label,metric in [(['original','moderate','primary','near'],'severity','AP'),(['prevalence_0.001','prevalence_0.01','prevalence_0.05','prevalence_0.1','prevalence_0.5'],'prevalence','F1')]:
   if not set(cases)<=set(b.scenario):continue
   fig,ax=plt.subplots(figsize=(5.8,3.4))
   for m in ['XGBoost','RandomForest','MLP','RAVEN-Full','RAVEN-ValidationSelected']:
    r=b[b.model==m].set_index('scenario').reindex(cases)
    if r[metric+'_mean'].isna().all():continue
    ax.errorbar(range(len(cases)),r[metric+'_mean'],yerr=r[metric+'_std'].fillna(0),marker='o',label=m,capsize=2)
   ax.set_xticks(range(len(cases)),[c.replace('prevalence_','') if c!='primary' else 'low' for c in cases]);ax.set_ylabel(metric);ax.legend(fontsize=7);save(fig,f'{ds}_{pr}_{label}')
  ix=pd.DataFrame(PRED_INDEX);ix=ix[(ix.dataset==ds)&(ix.protocol==pr)&(ix.scenario=='primary')];
  if ix.empty:continue
  ix=ix[ix.seed==ix.seed.min()]
  for kind in ['ROC','PR','calibration']:
   fig,ax=plt.subplots(figsize=(5.1,3.6))
   for m in ['XGBoost','RandomForest','MLP','CharTFIDF-LR','RAVEN-Full','RAVEN-ValidationSelected']:
    r=ix[ix.model==m];
    if r.empty:continue
    z=np.load(out/r.file.iloc[0]);y=z['y'];p=z['p'];
    if len(np.unique(y))<2:continue
    if kind=='ROC':xx,yy,_=roc_curve(y,p);ax.set(xlabel='False positive rate',ylabel='True positive rate')
    elif kind=='PR':yy,xx,_=precision_recall_curve(y,p);ax.set(xlabel='Recall',ylabel='Precision')
    else:
     from sklearn.calibration import calibration_curve
     yy,xx=calibration_curve(y,p,n_bins=10,strategy='uniform');ax.set(xlabel='Predicted probability',ylabel='Observed fraction')
    ax.plot(xx,yy,label=m)
   if kind in ['ROC','calibration']:ax.plot([0,1],[0,1],':',color='gray')
   ax.legend(fontsize=6);save(fig,f'{ds}_{pr}_{kind}')
  r=ix[ix.model=='RAVEN-Full']
  if not r.empty:
   z=np.load(out/r.file.iloc[0]);cm=confusion_matrix(z['y'],z['p']>=z['threshold'],labels=[0,1]);fig,ax=plt.subplots(figsize=(3.2,3));im=ax.imshow(cm,cmap='Blues');
   for i,j in itertools.product(range(2),repeat=2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
   ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Normal','Attack'],yticklabels=['Normal','Attack'],xlabel='Predicted',ylabel='Reference');save(fig,f'{ds}_{pr}_confusion')
 if IMPORTANCE:
  p=pd.DataFrame(IMPORTANCE)
  for (ds,pr,m),g in p.groupby(['dataset','protocol','model']):
   r=g.groupby('block').AP_drop_mean.mean().sort_values();fig,ax=plt.subplots(figsize=(5.3,3.4));ax.barh(r.index,r);ax.set_xlabel('Mean AP decrease after permutation');save(fig,f'{ds}_{pr}_{safe_name(m)}_importance')
 if EFF:
  e=pd.DataFrame(EFF)
  for (ds,pr),r in e.groupby(['dataset','protocol']):
   fig,ax=plt.subplots(figsize=(5,3.5));r=r.sort_values('end_to_end_p95_ms');ax.barh(r.model,r.end_to_end_p95_ms);ax.set_xlabel('End-to-end p95 latency (ms)');save(fig,f'{ds}_{pr}_latency')

def main():
 global LOG
 p=argparse.ArgumentParser(description=__doc__);root=Path(__file__).resolve().parents[2]/'Dataset'
 p.add_argument('--osds',type=Path,default=root/'OSDS-LOGSEC-DATASET'/'OSDS-LOGSEC-DATASET.csv');p.add_argument('--combine',type=Path,default=root/'SRBH2020'/'SRBH2020dataset_capec_combine.csv');p.add_argument('--transfer',type=Path,default=root/'SRBH2020'/'SRBH2020dataset_capec_transfer.csv');p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'outputs');p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--profile',choices=['pilot','full'],default='full');p.add_argument('--epochs',type=int,default=30);p.add_argument('--patience',type=int,default=5);p.add_argument('--batch',type=int,default=512);p.add_argument('--beta',type=float,default=.01);p.add_argument('--threads',type=int,default=4);p.add_argument('--srbh-cap',type=int,default=50000);p.add_argument('--osds-cap',type=int,default=0,help='0=all background rows, otherwise proportional cap per split');p.add_argument('--split-seed',type=int,default=2026);p.add_argument('--bootstrap',type=int,default=1000);p.add_argument('--latency-n',type=int,default=30);p.add_argument('--seeds',nargs='+',type=int,default=SEEDS);p.add_argument('--skip-unseen',action='store_true');p.add_argument('--skip-chronological',action='store_true');p.add_argument('--skip-original',action='store_true');args=p.parse_args()
 if args.profile=='pilot':args.epochs=min(args.epochs,2);args.srbh_cap=min(args.srbh_cap,2400);args.osds_cap=2400;args.seeds=args.seeds[:1];args.bootstrap=min(args.bootstrap,30);args.latency_n=3;args.skip_unseen=True;args.skip_chronological=True;args.skip_original=True
 if args.device=='auto':args.device='cuda' if torch.cuda.is_available() else 'cpu'
 if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable. Install CUDA-enabled PyTorch or use --device cpu.')
 torch.set_num_threads(args.threads);out=args.out.resolve()
 if (out/'run_config.json').exists():raise FileExistsError(f'Output already exists: {out}. Select a new --out folder to avoid mixing runs.')
 for f in ['tables','figures','models','predictions','latex']: (out/f).mkdir(parents=True,exist_ok=True)
 logging.getLogger('fontTools').setLevel(logging.WARNING);logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(out/'run.log',encoding='utf8')]);write_json(out/'run_config.json',{**vars(args),'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'xgboost':xgb.__version__,'pandas':pd.__version__,'gpu':torch.cuda.get_device_name(0) if args.device=='cuda' else None})
 for f in [args.osds,args.combine,args.transfer]:
  if not f.is_file():raise FileNotFoundError(f)
  LOG.info('Input %s',f)
 write_json(out/'input_hashes.json',{str(f):hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in [args.osds,args.combine,args.transfer]})
 LOG.info('Auditing datasets on %s',args.device);osd,a,b=audit_load(args);flush(out)
 # Split BEFORE sampling, feature fitting, or injection. Fixed IDs across all model seeds.
 parts=grouped_split(osd,args.split_seed);parts=[cap_part(d,int(args.osds_cap*f) if args.osds_cap else 0,args.split_seed+i) for i,(d,f) in enumerate(zip(parts,[.7,.15,.15]))]
 def osds_suite(parts,protocol,severity='low',short=False):
  tr,va,te=parts;train=inject(tr,severity,args.split_seed+10);val=inject(va,severity,args.split_seed+11);tests={'primary':inject(te,severity,args.split_seed+12)}
  if severity=='low':
   for sev in ['original','moderate','near']:tests[sev]=inject(te,sev,args.split_seed+12)
  run_suite('OSDS',protocol,train,val,tests,args.seeds,args,out,full=not short,short=short)
 osds_suite(parts,'source_grouped')
 if not args.skip_original:osds_suite(parts,'original_diagnostic','original',True)
 if not args.skip_chronological:
  chrono=osd.copy();chrono['group']=chrono.time.dt.floor('10min').astype(str);pp=grouped_split(chrono,args.split_seed,True);pp=[cap_part(d,int(args.osds_cap*f) if args.osds_cap else 0,args.split_seed+i) for i,(d,f) in enumerate(zip(pp,[.7,.15,.15]))];osds_suite(pp,'chronological','low',True)
 if not args.skip_unseen:
  for family in FAMILIES:
   tr,va,te=parts;train=inject(tr,'low',args.split_seed+10,exclude=family);val=inject(va,'low',args.split_seed+11,exclude=family);test=inject(te,'low',args.split_seed+12);test=test[test.family.isin([family,'Normal-assumed'])].reset_index(drop=True)
   if test.y.nunique()<2:LOG.warning('Unseen family %s has no generated positives; skipped',family);continue
   run_suite('OSDS','unseen_'+family,train,val,{'primary':test},args.seeds,args,out,full=False,short=True)
 s=grouped_split(a,args.split_seed);s=[cap_part(d,int(args.srbh_cap*f),args.split_seed+i) for i,(d,f) in enumerate(zip(s,[.7,.15,.15]))];s=[text_features(d) for d in s];b=text_features(b)
 run_suite('SRBH','template_grouped',s[0],s[1],{'primary':s[2],'transfer':b},args.seeds,args,out,full=True)
 flush(out);LOG.info('Computing paired group bootstrap');cluster_comparisons(out,args);summary=summarize(out);figures(out,summary);write_json(out/'COMPLETE.json',{'status':'complete','metrics_rows':len(METRICS),'warning':'OSDS normal labels assumed; SRBH derived CSV provenance not fully verified. Pilot is not publication evidence.' if args.profile=='pilot' else 'OSDS normal labels assumed; SRBH derived CSV provenance not fully verified.'});LOG.info('Completed: %s',out)
if __name__=='__main__':
 # Stable pickle module path for saved preprocessors.
 sys.modules['run_revision']=sys.modules[__name__]
 Context.__module__=Prep.__module__='run_revision'
 main()
