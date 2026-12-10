"""Feature-adapted research baselines; not author implementations. Run beside run_revision.py."""
import argparse, hashlib, json, copy, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
import joblib
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
 roc_auc_score, average_precision_score, matthews_corrcoef, balanced_accuracy_score, confusion_matrix)
import run_revision as r
MET=['accuracy','precision','recall','F1','ROC_AUC','AP','MCC','balanced_accuracy','FPR']
MODELS=['Griffin-adapted','ARCADE-adapted','RAVEN-Full']
def ae(d):
 h=max(1,int(np.ceil(d*.75))); return nn.Sequential(nn.Linear(d,h),nn.Sigmoid(),nn.Linear(h,d))
class Griffin(nn.Module):
 def __init__(self,groups):
  super().__init__(); self.groups=groups;self.aes=nn.ModuleList([ae(len(g)) for g in groups]);self.output=ae(len(groups))
 def errors(self,x):
  return torch.stack([((x[:,g]-m(x[:,g])).square().mean(1)+1e-12).sqrt() for g,m in zip(self.groups,self.aes)],1)
 def forward(self,x):
  e=self.errors(x);return (e-self.output(e)).square().mean(1)
class Arcade(nn.Module):
 def __init__(self,d):
  super().__init__();self.d=d;self.enc=nn.Sequential(nn.Conv1d(1,16,3,padding=1),nn.LeakyReLU(.2),nn.Conv1d(16,8,3,stride=2,padding=1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(8*((d+1)//2),min(32,max(2,d//2))))
  self.dec=nn.Sequential(nn.Linear(min(32,max(2,d//2)),8*((d+1)//2)),nn.Unflatten(1,(8,(d+1)//2)),nn.ConvTranspose1d(8,16,4,stride=2,padding=1),nn.ReLU(),nn.Conv1d(16,1,3,padding=1))
 def reconstruct(self,x):return self.dec(self.enc(x[:,None,:]))[:,0,:self.d]
 def forward(self,x):return (x-self.reconstruct(x)).square().mean(1)
def groups_for(x):
 d=x.shape[1]
 if d==1:return [[0]]
 with np.errstate(invalid='ignore',divide='ignore'): c=np.corrcoef(x,rowvar=False)
 c=np.nan_to_num(c,nan=0);dist=np.clip(1-c,0,2);dist=(dist+dist.T)/2;np.fill_diagonal(dist,0)
 labels=fcluster(linkage(squareform(dist),method='average'),t=max(1,int(np.ceil(d/10))),criterion='maxclust')
 return [g[i:i+10].tolist() for k in np.unique(labels) for g in [np.flatnonzero(labels==k)] for i in range(0,len(g),10)]
@torch.no_grad()
def scores(m,x,device):
 m.eval();return np.concatenate([m(torch.as_tensor(z,device=device)).cpu().numpy() for z in np.array_split(x,max(1,int(np.ceil(len(x)/2048))))])
def batches(x,batch,rng,device):
 for ix in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/batch)))):yield torch.as_tensor(x[ix],device=device)
def fit(name,X,y,V,yv,seed,a):
 r.seed_all(seed);rng=np.random.default_rng(seed); normal=X[y==0]; d=X.shape[1];device=a.device
 if not len(normal):raise ValueError('No normal training records')
 history=[];best=None;bestap=-np.inf;wait=0
 if name=='Griffin-adapted':
  groups=groups_for(normal);m=Griffin(groups).to(device);o=torch.optim.Adam(m.aes.parameters(),lr=.001)
  # Local reconstruction phase; output model is fitted separately, with local AEs frozen.
  for epoch in range(a.epochs):
   for z in batches(normal,a.batch,rng,device):
    loss=m.errors(z).square().mean();o.zero_grad();loss.backward();o.step()
  for p in m.aes.parameters():p.requires_grad_(False)
  o=torch.optim.Adam(m.output.parameters(),lr=.001)
 else:
  groups=None;m=Arcade(d).to(device);critic=nn.Sequential(nn.Conv1d(1,16,3,padding=1),nn.LeakyReLU(.2),nn.Conv1d(16,8,3,stride=2,padding=1),nn.LeakyReLU(.2),nn.Flatten(),nn.Linear(8*((d+1)//2),1)).to(device)
  o=torch.optim.Adam(m.parameters(),lr=1e-4,betas=(0.0,.9));co=torch.optim.Adam(critic.parameters(),lr=1e-4,betas=(0.0,.9))
 for epoch in range(a.epochs):
  m.train()
  for z in batches(normal,a.batch,rng,device):
   if groups is not None:loss=m(z).mean()
   else:
    fake=m.reconstruct(z);real=z[:,None,:];f=fake.detach()[:,None,:];u=torch.rand((len(z),1,1),device=device);mix=(u*real+(1-u)*f).requires_grad_(True)
    grad=torch.autograd.grad(critic(mix).sum(),mix,create_graph=True)[0];gp=(grad.flatten(1).norm(2,dim=1)-1).square().mean()
    cl=critic(f).mean()-critic(real).mean()+10*gp;co.zero_grad();cl.backward();co.step()
    # MSE substitutes packet-image MSSIM: engineered request vectors have no pixel geometry.
    loss=(fake-z).square().mean()-.01*critic(fake[:,None,:]).mean()
   o.zero_grad();loss.backward();o.step()
  pv=scores(m,V,device);ap=average_precision_score(yv,pv);history.append({'epoch':epoch+1,'val_AP':float(ap)})
  if ap>bestap+1e-10:bestap=ap;best=copy.deepcopy(m.state_dict());wait=0
  else:wait+=1
  if wait>=a.patience:break
 m.load_state_dict(best);return m,groups,history

def metrics(y,p,t):
 z=p>=t;tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel();both=len(np.unique(y))==2
 return dict(n=len(y),positives=int(y.sum()),threshold=float(t),accuracy=accuracy_score(y,z),precision=precision_score(y,z,zero_division=0) if both else np.nan,recall=recall_score(y,z,zero_division=0) if tp+fn else np.nan,F1=f1_score(y,z,zero_division=0) if both else np.nan,ROC_AUC=roc_auc_score(y,p) if both else np.nan,AP=average_precision_score(y,p) if both else np.nan,MCC=matthews_corrcoef(y,z) if both else np.nan,balanced_accuracy=balanced_accuracy_score(y,z) if both else np.nan,FPR=fp/(fp+tn) if fp+tn else np.nan)
def table_file(src,name):
 for p in [src/'tables'/name,src/name]:
  if p.is_file():return p
 raise FileNotFoundError(name)
def make_tables(df,out):
 s=df.groupby(['dataset','protocol','scenario','model'])[MET].agg(['mean','std']);s.columns=['_'.join(c) for c in s.columns];s=s.reset_index();s.to_csv(out/'summary_mean_sd.csv',index=False)
 names={'Griffin-adapted':r'Griffin-adapted \cite{yang2022griffin}','ARCADE-adapted':r'ARCADE-adapted \cite{lunardi2023arcade}','RAVEN-Full':'RAVEN-ADE++'}
 for scenario,fn in [('primary','table_TNSM_comparison.tex'),('transfer','table_transfer_recall.tex')]:
  x=s[s.scenario==scenario];cols=MET[:8] if scenario=='primary' else ['recall'];heads=['Acc.','Prec.','Rec.','F1','AUC','AP','MCC','BAcc.'] if scenario=='primary' else ['Recall']
  lines=[r'\begin{table*}[t]',r'\centering',r'\caption{\textcolor{blue}{Same-partition comparison with feature-adapted published detectors: '+('five-seed held-out test mean and sample SD.' if scenario=='primary' else 'attack-only SRBH2020 transfer recall.')+'}}',r'\label{tab:tnsm_'+scenario+'}',r'\begingroup\color{blue}\scriptsize\setlength{\tabcolsep}{2pt}',r'\begin{adjustbox}{max width=\textwidth}',r'\begin{tabular}{ll'+'c'*len(cols)+'}',r'\toprule','Dataset & Method & '+' & '.join(heads)+r' \\',r'\midrule']
  for row in x.itertuples():
   vals=[]
   for c in cols:
    v=getattr(row,c+'_mean');sd=getattr(row,c+'_std');vals.append(f'${v:.5f}\\pm{sd:.5f}$' if np.isfinite(sd) else '--')
   lines.append(row.dataset+' & '+names[row.model]+' & '+' & '.join(vals)+r' \\')
  lines += [r'\bottomrule',r'\end{tabular}',r'\end{adjustbox}',r'\par\smallskip\parbox{0.98\textwidth}{\footnotesize Adapted detectors use normal-only training and validation-derived thresholds; RAVEN uses supervised training. Shared training-fitted base features, held-out partitions; detector adaptations are not exact system reproductions. Transfer recall alone cannot establish discrimination.}',r'\endgroup',r'\end{table*}'];(out/fn).write_text('\n'.join(lines),encoding='utf8')

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',default='outputs_final');p.add_argument('--out',default='outputs_tnsm');p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--epochs',type=int,default=30);p.add_argument('--patience',type=int,default=5);p.add_argument('--batch',type=int,default=512);p.add_argument('--verify-only',action='store_true');p.add_argument('--osds');p.add_argument('--combine');p.add_argument('--transfer');a=p.parse_args();src=Path(a.source).resolve();out=Path(a.out).resolve()
 if out==src or src in out.parents or out.exists():raise ValueError('Choose a new output directory outside original results')
 if a.epochs<1 or a.patience<1 or a.batch<1:raise ValueError('Training settings must be positive')
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 cfg=json.loads((src/'run_config.json').read_text());args=SimpleNamespace(**cfg);hashes=json.loads((src/'input_hashes.json').read_text());torch.set_num_threads(args.threads)
 for k in ['osds','combine','transfer']:
  old=str(cfg[k]);f=Path(getattr(a,k) or old)
  with f.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
  if actual!=hashes[old]:raise ValueError('Input hash mismatch: '+str(f))
  setattr(args,k,f)
 if sorted(args.seeds)!=[42,123,2026,3407,7890]:raise ValueError('Use original full five-seed results, not pilot')
 original=pd.read_csv(table_file(src,'metrics.csv'));out.mkdir(parents=True);(out/'models').mkdir();(out/'predictions').mkdir();(out/'settings.json').write_text(json.dumps(vars(a),indent=2));rows=[];audit=[]
 osd,combine,transfer=r.audit_load(args);s=args.split_seed
 def cap(d,n):return [r.cap_part(x,int(n*f) if n else 0,s+i) for i,(x,f) in enumerate(zip(r.grouped_split(d,s),[.7,.15,.15]))]
 os_parts=cap(osd,args.osds_cap);sr_parts=cap(combine,args.srbh_cap)
 suites=[('OSDS','source_grouped',dict(train=r.inject(os_parts[0],'low',s+10),validation=r.inject(os_parts[1],'low',s+11),primary=r.inject(os_parts[2],'low',s+12))),('SRBH','template_grouped',dict(train=r.text_features(sr_parts[0]),validation=r.text_features(sr_parts[1]),primary=r.text_features(sr_parts[2]),transfer=r.text_features(transfer)))]
 for domain,protocol,frames in suites:
  folder=src/'models'/domain/protocol
  for k,d in frames.items():
   cols=['source','group','y','family'];saved=pd.read_csv(folder/f'partition_{k}.csv.gz',dtype={'source':str,'group':str,'family':str},keep_default_na=False);pd.testing.assert_frame_equal(d[cols].reset_index(drop=True),saved,check_dtype=False);audit.append(dict(dataset=domain,partition=k,n=len(d),verified=True))
  ref=original[(original.dataset==domain)&(original.protocol==protocol)&(original.model=='RAVEN-Full')&original.scenario.isin([k for k in frames if k not in ['train','validation']])];expected=5*(len(frames)-2)
  if len(ref)!=expected or ref.duplicated(['seed','scenario']).any():raise ValueError('Missing original RAVEN results')
  for e in ref.itertuples():
   d=frames[e.scenario];path=src/'predictions'/f'{domain}__{protocol}__{e.seed}__{e.scenario}__RAVEN-Full.npz'
   with np.load(path) as pred:
    for k in ['source','group','y']:np.testing.assert_array_equal(pred[k],d[k].to_numpy(int if k=='y' else str))
    actual=metrics(pred['y'],pred['p'],float(pred['threshold']))
   for k in ['accuracy','F1','AP','ROC_AUC','recall']:
    if np.isfinite(getattr(e,k)) and not np.isclose(actual[k],getattr(e,k),atol=1e-4,rtol=0):raise ValueError(f'RAVEN prediction mismatch {domain} {e.seed} {k}')
   rows.append({k:getattr(e,k) for k in ['dataset','protocol','seed','scenario','model','n','positives','threshold']+MET})
 pd.DataFrame(audit).to_csv(out/'partition_verification.csv',index=False)
 print('All saved partitions and original RAVEN predictions verified before training.',flush=True)
 if a.verify_only:
  (out/'PREFLIGHT_OK.json').write_text(json.dumps({'status':'verified','partitions':len(audit)}));return
 for domain,protocol,frames in suites:
  folder=src/'models'/domain/protocol
  prep=joblib.load(folder/'preprocessing.joblib');arrays={k:prep.transform(d,k=='train')[0] for k,d in frames.items()};X=arrays['train'];V=arrays['validation'];y=frames['train'].y.to_numpy(int);yv=frames['validation'].y.to_numpy(int)
  # Normal-only scale fitting; no clipping, so novel large values remain detectable.
  lo=X[y==0].min(0);span=X[y==0].max(0)-lo;span=np.where(span<1e-6,1.,span);arrays={k:((v-lo)/span).astype('float32') for k,v in arrays.items()};X=arrays['train'];V=arrays['validation']
  for seed in args.seeds:
   for name in MODELS[:2]:
    start=time.perf_counter();m,g,h=fit(name,X,y,V,yv,seed,a);t=r.threshold(yv,scores(m,V,a.device));key=f'{domain}_{seed}_{name}';torch.save(dict(state_dict=m.state_dict(),groups=g,lo=lo,span=span,threshold=t,input_dim=X.shape[1],history=h),out/'models'/f'{key}.pt')
    for k,d in frames.items():
     pp=scores(m,arrays[k],a.device);yy=d.y.to_numpy(int);rows.append(dict(dataset=domain,protocol=protocol,seed=seed,scenario=k,model=name,**metrics(yy,pp,t)));np.savez_compressed(out/'predictions'/f'{key}_{k}.npz',y=yy,p=pp,threshold=t,source=d.source.to_numpy(str),group=d.group.to_numpy(str))
    pd.DataFrame(rows).to_csv(out/'baseline_metrics_progress.csv',index=False);print(domain,seed,name,'finished',round(time.perf_counter()-start,1),'s',flush=True)
 pd.DataFrame(audit).to_csv(out/'partition_verification.csv',index=False);df=pd.DataFrame(rows);df.to_csv(out/'comparison_per_seed.csv',index=False);make_tables(df,out);(out/'COMPLETE.json').write_text(json.dumps({'status':'complete','rows':len(df),'new_fits':20,'note':'Feature-adapted methods, not exact author systems'},indent=2));print('Complete:',out,flush=True)
if __name__=='__main__':main()
