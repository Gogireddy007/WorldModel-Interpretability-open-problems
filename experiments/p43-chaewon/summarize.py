"""Seed-level descriptive summaries; no inferential claim from pilot."""
import argparse,csv,json,statistics as st
from pathlib import Path
from collections import defaultdict
from verify_results import read,verify
from run import csvwrite

def main(root):
    verified=verify(root);meta=json.loads((root/'metadata.json').read_text());assert not meta['pilot'],'Use full results, not pilot';groups=defaultdict(list);times=defaultdict(list);acc=defaultdict(list)
    for w in meta['widths']:
        for seed in meta['seeds']:
            key=f'w{w}_s{seed}'
            for r in read(root/f'{key}_curves.csv'):groups[(w,int(r['horizon']),int(r['budget']),r['method'])].append(r)
            for r in read(root/f'{key}_timing.csv'):times[(w,seed,r['method'],int(r['budget']))].append(r)
            for r in read(root/f'{key}_accuracy.csv'):acc[(w,int(r['horizon']))].append(r)
    rows=[]
    for (w,h,k,m),v in sorted(groups.items()):
        row=dict(width=w,horizon=h,budget=k,method=m,seeds=len(v))
        for field in ('recall_pct','coverage_pct'):
            a=[float(r[field]) for r in v];row[field+'_mean']=st.mean(a);row[field+'_sd']=st.stdev(a);row[field+'_min']=min(a);row[field+'_max']=max(a)
        rows.append(row)
    csvwrite(root/'seed_summary.csv',rows)
    csvwrite(root/'prediction_accuracy_summary.csv',[dict(width=w,horizon=h,seeds=len(v),mse_mean=st.mean(float(r['mse']) for r in v),mse_sd=st.stdev(float(r['mse']) for r in v),persistence_mse_mean=st.mean(float(r['persistence_mse']) for r in v),cosine_mse_mean=st.mean(float(r['cosine_mse']) for r in v)) for (w,h),v in sorted(acc.items())])
    med={k:dict(seconds=st.median(float(r['seconds']) for r in v),recall_pct=st.mean(float(r['recall_pct']) for r in v),coverage_pct=st.mean(float(r['coverage_pct']) for r in v)) for k,v in times.items()}
    csvwrite(root/'timing_medians.csv',[dict(width=w,seed=s,method=m,budget=k,**v) for (w,s,m,k),v in sorted(med.items())]);matched=[];speed=[]
    for w in meta['widths']:
        k0=w//4*(w//4-1)//2;P=w*(w-1)//2
        for s in meta['seeds']:
            mm=med[w,s,'mixed_gradient',k0];ee=med[w,s,'exhaustive',P];cl=med[w,s,'clique',k0];speed.append(dict(width=w,seed=s,budget=k0,exhaustive_over_mixed=ee['seconds']/mm['seconds'],mixed_over_clique=mm['seconds']/cl['seconds']))
            for m in ('clique','product','random_pairs','mixed_gradient','exhaustive'):
                # Select largest measured budget under mixed-gradient 6% reference latency, not best observed recall.
                eligible=[(k,v) for (ww,ss,method,k),v in med.items() if ww==w and ss==s and method==m and v['seconds']<=mm['seconds']]
                if eligible:
                    k,v=max(eligible,key=lambda x:x[0]);matched.append(dict(width=w,seed=s,method=m,latency_cap_s=mm['seconds'],budget=k,**v))
                else:matched.append(dict(width=w,seed=s,method=m,latency_cap_s=mm['seconds'],budget='',seconds='',recall_pct='',coverage_pct=''))
    csvwrite(root/'matched_runtime.csv',matched);csvwrite(root/'speedup_by_seed.csv',speed);print('Full seed summaries and matched-runtime grid written.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);a=p.parse_args();main(a.results)
