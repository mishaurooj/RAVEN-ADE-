"""Read-only checkpoint recovery. Run beside original run_revision.py."""
import argparse, json, hashlib, sys, re
from pathlib import Path
from types import SimpleNamespace
import run_revision as r
import numpy as np
import pandas as pd
import torch, joblib
import matplotlib.pyplot as plt

KEY=['dataset','protocol','seed','model']
MET=['accuracy','precision','recall','F1','ROC_AUC','AP','MCC','balanced_accuracy','FPR','specificity','brier','ECE']
def table_file(src, name):
 for candidate in (src/'tables'/name, src/name):
  if candidate.is_file(): return candidate
 raise FileNotFoundError(f'Missing {name}; checked {src / "tables" / name} and {src / name}')

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',default='outputs_final');p.add_argument('--out',default='outputs_recovered_v3');p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--resume',help='Previous recovery directory containing CSVs');p.add_argument('--osds');p.add_argument('--combine');p.add_argument('--transfer');a=p.parse_args()
 src=Path(a.source).resolve();out=Path(a.out).resolve()
 if out==src or src in out.parents or out.exists():raise ValueError('Choose a new output directory outside original results')
 cfg=json.loads((src/'run_config.json').read_text());cfg.update(device=a.device);args=SimpleNamespace(**cfg)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 hashes=json.loads((src/'input_hashes.json').read_text())
 for k in ['osds','combine','transfer']:
  old=str(cfg[k]);f=Path(getattr(a,k) or old);expected=hashes[old];actual=hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
  if actual!=expected:raise ValueError(f'Input hash mismatch: {f}')
  setattr(args,k,f)
 torch.set_num_threads(args.threads)
 original=pd.read_csv(table_file(src,'metrics.csv'));hist=pd.read_csv(table_file(src,'training_history.csv')); hist=hist[hist.epoch.astype(str)=='selected_validation'];rows=[];checks=[];splits=[]
 out.mkdir(parents=True);(out/'latex').mkdir();(out/'figures').mkdir()
 if a.resume:
  previous=Path(a.resume).resolve()
  rows=pd.read_csv(previous/'recovered_metrics.csv').to_dict('records');checks=pd.read_csv(previous/'verification.csv').to_dict('records');splits=pd.read_csv(previous/'dataset_partitions.csv').to_dict('records')
  print('Reusing completed inference CSVs; no model inference repeated.',flush=True)
 print('Reading original datasets; no training will be performed.',flush=True)
 osd,combine,transfer=r.audit_load(args);s=args.split_seed
 def cap(parts,n):return [r.cap_part(d,int(n*f) if n else 0,s+i) for i,(d,f) in enumerate(zip(parts,[.7,.15,.15]))]
 parts=cap(r.grouped_split(osd,s),args.osds_cap)
 def suite(domain,protocol,frames):
  folder=src/'models'/domain/protocol
  if not folder.exists():return
  print(domain,protocol,flush=True)
  for name,d in frames.items():
   cols=['source','group','y','family'];saved=pd.read_csv(folder/f'partition_{name}.csv.gz',dtype={'source':str,'group':str,'family':str},keep_default_na=False)
   pd.testing.assert_frame_equal(d[cols].reset_index(drop=True),saved,check_dtype=False)
   splits.append(dict(dataset=domain,protocol=protocol,partition=name,n=len(d),positive=int(d.y.sum()),family_counts=json.dumps(d.family.value_counts().to_dict())))
  prep=joblib.load(folder/'preprocessing.joblib');arrays={k:prep.transform(d,k=='train') for k,d in frames.items()};local=[]
  expected=original[(original.dataset==domain)&(original.protocol==protocol)&(original.scenario=='primary')]
  for e in expected.itertuples():
   if e.model=='RAVEN-ValidationSelected':continue
   stem=folder/f'{e.seed}_{r.safe_name(e.model)}';pt=stem.with_suffix('.pt')
   if pt.exists():
    ck=torch.load(pt,map_location='cpu',weights_only=True);spec=ck['spec'];kind=spec[2];att,var=(False,False) if kind=='mlp' else kind[1:];m=r.Raven(ck['input_dim'],att,var,kind=='mlp').to(a.device);m.load_state_dict(ck['state_dict']);predict=lambda x:r.torch_predict(m,x,a.device)
   else:
    ck=joblib.load(stem.with_suffix('.joblib'));spec=ck['spec'];kind=spec[2];m=ck['model']
    if kind in ['iso','pca']:
     lo,hi=m.revision_score_bounds
     predict=lambda x:np.clip(((-m.score_samples(x) if kind=='iso' else np.mean((x-m.inverse_transform(m.transform(x)))**2,axis=1))-lo)/max(hi-lo,1e-9),0,1)
    else:
     if kind=='xgb':m.set_params(device=a.device)
     predict=lambda x:m.predict_proba(x)[:,1]
   t=float(ck['threshold']);assert abs(t-e.threshold)<1e-10
   for k,d in frames.items():
    prob=predict(r.select_array(arrays[k],spec));v=r.metrics(d.y.to_numpy(int),prob,t);row=dict(dataset=domain,protocol=protocol,seed=e.seed,model=e.model,partition='test' if k=='primary' else k,**v);local.append(row)
    if k=='primary':
     delta=max(abs(v[z]-getattr(e,z)) for z in ['accuracy','F1','AP','ROC_AUC']);checks.append(dict(**{x:getattr(e,x) for x in KEY},partition='test',max_delta=delta,passed=delta<=1e-4))
    if k=='validation':
     h=hist[(hist.dataset==domain)&(hist.protocol==protocol)&(hist.seed==e.seed)&(hist.model==e.model)].iloc[0];delta=max(abs(v['AP']-h.val_AP),abs(v['F1']-h.val_F1));checks.append(dict(**{x:getattr(e,x) for x in KEY},partition=k,max_delta=delta,passed=delta<=1e-4))
   print(e.seed,e.model,flush=True)
  for line in (folder/'validation_selection.jsonl').read_text().splitlines():
   v=json.loads(line);local.extend([{**x,'model':'RAVEN-ValidationSelected'} for x in list(local) if x['seed']==v['seed'] and x['model']==v['selected']])
  rows.extend(local);pd.DataFrame(rows).to_csv(out/'recovered_metrics.csv',index=False);pd.DataFrame(checks).to_csv(out/'verification.csv',index=False)
 def os_suite(protocol,parts,severity='low',exclude=None):
  tr,va,te=parts;test=r.inject(te,severity,s+12)
  if exclude:test=test[test.family.isin([exclude,'Normal-assumed'])].reset_index(drop=True)
  suite('OSDS',protocol,{'train':r.inject(tr,severity,s+10,exclude),'validation':r.inject(va,severity,s+11,exclude),'primary':test})
 if not a.resume:
  os_suite('source_grouped',parts);os_suite('original_diagnostic',parts,'original')
  chrono=osd.copy();chrono['group']=chrono.time.dt.floor('10min').astype(str);os_suite('chronological',cap(r.grouped_split(chrono,s,True),args.osds_cap))
  for f in r.FAMILIES:os_suite('unseen_'+f,parts,exclude=f)
  tr,va,te=[r.text_features(d) for d in cap(r.grouped_split(combine,s),args.srbh_cap)];suite('SRBH','template_grouped',dict(train=tr,validation=va,primary=te))
 df=pd.DataFrame(rows);audit=pd.DataFrame(checks);pd.DataFrame(splits).to_csv(out/'dataset_partitions.csv',index=False)
 # Reconcile against original CSVs, not just the previous boolean flags.
 raw=df.copy();raw.to_csv(out/'recovered_metrics_UNVERIFIED.csv',index=False)
 ref=original[original.scenario=='primary'].copy()
 details=[]
 for row in raw.itertuples():
  if row.partition=='train' or row.model=='RAVEN-ValidationSelected':continue
  key={k:getattr(row,k) for k in KEY};base=ref if row.partition=='test' else hist
  match=base
  for k,v in key.items():match=match[match[k]==v]
  if len(match)!=1:raise RuntimeError(f'Missing or duplicate reference: {key}')
  e=match.iloc[0];pairs=[(z,z) for z in ['accuracy','F1','AP','ROC_AUC']] if row.partition=='test' else [('AP','val_AP'),('F1','val_F1')]
  for z,w in pairs:
   actual=float(getattr(row,z));expected=float(e[w]);delta=abs(actual-expected)
   details.append(dict(**key,partition=row.partition,metric=z,recovered=actual,original=expected,delta=delta,passed=bool(np.isfinite(delta) and delta<=1e-4)))
 detail=pd.DataFrame(details);detail.to_csv(out/'verification_detailed.csv',index=False)
 failed=detail[~detail.passed];failed.to_csv(out/'verification_failures.csv',index=False)
 audit=detail.groupby(KEY+['partition'],as_index=False).agg(max_delta=('delta','max'),passed=('passed','all'));audit.to_csv(out/'verification.csv',index=False)
 bad=set(map(tuple,failed[KEY].itertuples(index=False,name=None)))
 # Exclude selected aliases if any candidate for that seed failed (conservative).
 bad_seed={x[:3] for x in bad}
 keep=[tuple(getattr(x,k) for k in KEY) not in bad and not (x.model=='RAVEN-ValidationSelected' and tuple(getattr(x,k) for k in KEY[:3]) in bad_seed) for x in raw.itertuples()]
 df=raw.loc[keep].copy()
 # Only export complete five-seed groups for publication summaries.
 counts=df.groupby(['dataset','protocol','model','partition']).seed.transform('nunique')
 df=df[counts==original.seed.nunique()].copy()
 df.to_csv(out/'recovered_metrics.csv',index=False)
 print(f'Failed metric checks: {len(failed)}; excluded model/seed combinations: {len(bad)}',flush=True)
 if len(failed):print('PARTIAL verification: failed groups excluded from recovered tables. Original test results remain unchanged.',flush=True)
 summary=df.groupby(['dataset','protocol','model','partition'])[MET].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(out/'summary_mean_sd.csv',index=False)
 df[df.accuracy>=.99].to_csv(out/'accuracy_at_least_99_percent.csv',index=False)
 original.to_csv(out/'original_test_all_scenarios.csv',index=False)
 for (domain,protocol),g in df.groupby(['dataset','protocol']):
  for part,h in g.groupby('partition'):
   for stat in ['mean','std']:
    tab=getattr(h.groupby('model')[MET[:8]],stat)();tab.to_latex(out/'latex'/f'{domain}_{protocol}_{part}_{stat}.tex',float_format='%.5f',escape=True)
  tab=g.groupby(['model','partition'])[['accuracy','F1','AP']].mean().unstack();tab.to_latex(out/'latex'/f'{domain}_{protocol}_comparison.tex',float_format='%.5f',escape=True)
 # Preserve all original numerical test tables and ancillary exports.
 import shutil
 for name in ['latex','tables']:
  if (src/name).exists():shutil.copytree(src/name,out/('original_'+name))
 for name in ['efficiency.csv','permutation_importance.csv','family_metrics.csv','paired_group_bootstrap.csv','split_manifest.csv','training_history.csv','summary_mean_sd.csv']:
  try: original_file=table_file(src,name)
  except FileNotFoundError: continue
  shutil.copy2(original_file,out/('original_'+name))
 figure(out,pd.DataFrame(splits),original,osd,combine)
 (out/('COMPLETE.json' if failed.empty else 'PARTIAL.json')).write_text(json.dumps({'verified':bool(failed.empty),'status':'complete' if failed.empty else 'partial_verified_only','failed_metric_checks':len(failed),'rows':len(df),'tolerance':1e-4,'training_metrics':'in-sample inference, source-excluded context'},indent=2))

def figure(out,splits,original,osd,combine):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
 fig,axs=plt.subplots(2,3,figsize=(10,6),layout='constrained');fig.patch.set_facecolor('white');orange='#D97706';gray='#667085'
 for ax,domain,protocol,title in [(axs[0,0],'OSDS','source_grouped','(a) OSDS class distribution'),(axs[0,1],'SRBH','template_grouped','(b) SRBH class distribution')]:
  d=splits[(splits.dataset==domain)&(splits.protocol==protocol)].set_index('partition').loc[['train','validation','primary']];x=np.arange(3);ax.bar(x,d.n-d.positive,color=gray,label='Normal / assumed normal');ax.bar(x,d.positive,bottom=d.n-d.positive,color=orange,label='Attack');ax.set_xticks(x,['Train','Val.','Test']);ax.set_ylabel('Requests');ax.set_title(title);ax.legend(fontsize=6,frameon=False)
 ax=axs[0,2];d=json.loads(splits[(splits.dataset=='OSDS')&(splits.protocol=='source_grouped')&(splits.partition=='train')].iloc[0].family_counts);d.pop('Normal-assumed');ax.barh(list(d),list(d.values()),color=orange);ax.set_title('(c) OSDS training attacks');ax.set_xlabel('Requests')
 ax=axs[1,0];d=combine[combine.y==1].family.value_counts().head(7).sort_values();ax.barh([str(x)[:22] for x in d.index],d.values,color=gray);ax.set_title('(d) SRBH pool: top attack labels');ax.set_xlabel('Requests');ax.tick_params(axis='y',labelsize=7)
 ax=axs[1,1];d=osd.method.value_counts();ax.bar(d.index,d.values,color=orange);ax.set_yscale('log');ax.set_title('(e) OSDS HTTP methods');ax.set_ylabel('Requests (log scale)');ax.tick_params(axis='x',rotation=30)
 ax=axs[1,2];d=original[(original.dataset=='OSDS')&(original.protocol=='source_grouped')&(original.model=='RAVEN-Full')];order=['near','primary','moderate','original'];v=d.groupby('scenario').F1.agg(['mean','std']).loc[order];ax.errorbar(range(4),v['mean'],yerr=v['std'],marker='o',color=orange,capsize=3);ax.set_xticks(range(4),['Near','Low','Moderate','Original'],rotation=25);ax.set_ylim(0,1.05);ax.set_ylabel('Test F1');ax.set_title('(f) Perturbation sensitivity')
 for ext in ['png','pdf','svg']:fig.savefig(out/'figures'/f'Figure3.{ext}',dpi=900,facecolor='white',bbox_inches='tight')
 plt.close(fig)
if __name__=='__main__':main()
