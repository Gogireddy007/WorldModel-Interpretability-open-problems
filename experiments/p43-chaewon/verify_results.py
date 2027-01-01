"""Offline integrity/metric verification. Does not rerun model inference or timing."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
H=(1,5,10,20); METHODS=('clique','product','random_pairs','mixed_gradient','oracle')
def read(p):return list(csv.DictReader(p.open(newline='')))
def metrics(a,idx):
    a=np.abs(a);valid=a.sum(1)>1e-12;mask=np.zeros(a.shape,bool);np.put_along_axis(mask,idx,True,axis=1);top=np.argsort(-a,axis=1,kind='stable')[:,:20];return 100*np.take_along_axis(mask,top,axis=1)[valid].mean(),100*((a*mask).sum(1)[valid]/a.sum(1)[valid]).mean(),int(valid.sum())
def selection(p,g,c,k,method,ref):
    if method=='clique':
        b=next(b for b in range(2,g.shape[1]+1) if b*(b-1)//2==k);s=np.argsort(-abs(g),axis=1,kind='stable')[:,:b];return np.stack([np.flatnonzero(np.isin(p[:,0],q)&np.isin(p[:,1],q)) for q in s])
    score={'product':lambda:abs(g[:,p[:,0]]*g[:,p[:,1]]),'mixed_gradient':lambda:abs(c),'oracle':lambda:abs(ref)}[method]();return np.argsort(-score,axis=1,kind='stable')[:,:k]
def verify(root,allow_partial=False):
    meta=json.loads((root/'metadata.json').read_text());done=[];missing=[];count=0;timcount=0;tim_unverified=0
    for w in meta['widths']:
        for seed in meta['seeds']:
            key=f'w{w}_s{seed}';v=root/f'{key}_validation.json'
            if not v.exists():missing.append(key);continue
            info=json.loads(v.read_text());assert info['status']=='PASS';assert hashlib.sha256((root/f'{key}.pt').read_bytes()).hexdigest()==info['checkpoint_sha256'];assert info['direct_joint_max_error']<3e-6
            with np.load(root/f'{key}.npz',allow_pickle=False) as f:q={k:f[k] for k in f.files}
            p=q['pairs'];ref=q['interactions'];n=meta['cases'];expected=np.array([(i,j) for i in range(w) for j in range(i+1,w)]);np.testing.assert_array_equal(p,expected);np.testing.assert_array_equal(q['horizons'],H);assert ref.shape==(n,len(p),4);assert q['gradients'].shape==(n,w,4);assert q['mixed_scores'].shape==ref.shape;assert all(np.isfinite(x).all() for x in q.values());np.testing.assert_array_equal(ref,q['joint']-q['singles'][:,p[:,0]]-q['singles'][:,p[:,1]])
            rows=read(root/f'{key}_curves.csv');ks={b*(b-1)//2 for b in (w//8,w//4,w//2,16) if 2<=b<=w};expected_rows={(h,k,m) for h in H for k in ks for m in METHODS};assert len(rows)==len(expected_rows);assert {(int(r['horizon']),int(r['budget']),r['method']) for r in rows}==expected_rows
            for r in rows:
                h=H.index(int(r['horizon']));k=int(r['budget']);meth=r['method'];a=ref[:,:,h]
                if meth=='random_pairs':rec=cov=100*k/len(p);valid=int((abs(a).sum(1)>1e-12).sum())
                else:rec,cov,valid=metrics(a,selection(p,q['gradients'][:,:,h],q['mixed_scores'][:,:,h],k,meth,a))
                np.testing.assert_allclose([float(r['recall_pct']),float(r['coverage_pct'])],[rec,cov],atol=2e-5,rtol=1e-6);assert int(r['valid_cases'])==valid;count+=1
            acc=read(root/f'{key}_accuracy.csv');assert len(acc)==4;assert {int(r['horizon']) for r in acc}==set(H);assert all(np.isfinite(float(r[k])) and float(r[k])>=0 for r in acc for k in ('mse','persistence_mse','cosine_mse'))
            times=read(root/f'{key}_timing.csv');assert len(times)==info['timing_rows'];expected_configs={(m,k) for m in METHODS[:-1] for k in ([w//4*(w//4-1)//2] if meta['pilot'] else ks)}|{('exhaustive',len(p))};assert len(times)==len(expected_configs)*meta['timing_repeats'];assert {(r['method'],int(r['budget']),int(r['repeat'])) for r in times}=={(m,k,i) for m,k in expected_configs for i in range(meta['timing_repeats'])};assert all(float(r['seconds'])>0 for r in times)
            ta=root/f'{key}_timing_arrays.npz'
            if ta.exists():
                with np.load(ta,allow_pickle=False) as f:
                    for r in times:
                        tag=f"{r['method']}_{r['budget']}_{r['repeat']}";idx=f[tag+'_idx'];vals=f[tag+'_effects'];a=ref[:meta['timing_cases'],:,2];assert idx.shape==(meta['timing_cases'],int(r['budget']));assert np.all((idx>=0)&(idx<len(p)));assert all(len(np.unique(i))==len(i) for i in idx);np.testing.assert_allclose(vals,np.take_along_axis(a,idx,axis=1),atol=4e-6,rtol=1e-4);rec,cov,valid=metrics(a,idx);np.testing.assert_allclose([float(r['recall_pct']),float(r['coverage_pct'])],[rec,cov],atol=2e-5,rtol=1e-6);assert int(r['valid_cases'])==valid;timcount+=1
            else:
                assert meta['pilot'], 'Missing timing arrays for full study';tim_unverified+=len(times)
            done.append(key)
    if not allow_partial:assert not missing and meta['status']=='COMPLETE',f'Incomplete: {missing}'
    result=dict(status='PASS' if not missing and meta['status']=='COMPLETE' else 'PARTIAL_PASS',completed=done,missing=missing,curve_rows_recomputed=count,timing_recovery_rows_recomputed=timcount,pilot_timing_rows_checked_structure_only=tim_unverified,scope='Offline; inference, prediction accuracy and elapsed time not independently rerun');print(json.dumps(result,indent=2));(root/'offline_verification.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('--allow-partial',action='store_true');a=p.parse_args();verify(a.results,a.allow_partial)
