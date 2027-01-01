"""Matched-data width scaling; P43 pendulum, no external data or checkpoints."""
import argparse,csv,json,hashlib,platform,time,sys,subprocess
from pathlib import Path
import numpy as np
import torch as t
from archived_screening import rank,metrics,grads,mixed
import archived_screening as old
H=(1,5,10,20); METHODS=('clique','product','random_pairs','mixed_gradient')
class Model(t.nn.Module):
    def __init__(self,w):
        super().__init__();self.enc=t.nn.Linear(3,w);self.gru=t.nn.GRUCell(1,w);self.head=t.nn.Linear(w,3)
    def multi(self,z,a,hs):
        out=[]
        for h,u in enumerate(a[:,:max(hs)].unbind(1),1):
            z=self.gru(u,z)
            if h in hs:out.append(self.head(z))
        return t.stack(out,1)
    def roll(self,z,a,h):return self.multi(z,a,(h,))[:,0,0]
def data(n,g):
    q=(t.rand(n,generator=g)*2-1)*t.pi;v=t.rand(n,generator=g)*2-1;a=t.rand(n,20,1,generator=g)*2-1
    def obs():return t.stack((q.cos(),q.sin(),v/8),-1)
    x=obs();ys=[]
    for u in a[:,:,0].unbind(1):
        v=(v+.05*(15*q.sin()+6*u)).clamp(-8,8);q=q+.05*v;ys.append(obs())
    return x,a,t.stack(ys,1)
def train(w,seed):
    t.manual_seed(seed);m=Model(w);opt=t.optim.Adam(m.parameters(),lr=.003);g=t.Generator().manual_seed(100000+seed);losses=[]
    for _ in range(500):
        x,a,y=data(64,g);pred=m.multi(m.enc(x).tanh(),a,tuple(range(1,21)));loss=(pred-y).square().mean();opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
    return m.eval().requires_grad_(False),losses
def cases(n):
    g=t.Generator().manual_seed(920261225);x,a,y=data(128,g);donor,_,_=data(128,g);return x[:n],a[:n],y[:n],donor[:n]
def pairs(w):return t.triu_indices(w,w,1).T.numpy()
def budgets(w):return sorted({b*(b-1)//2 for b in (w//8,w//4,w//2,16) if 2<=b<=w})
@t.no_grad()
def exact_multi(m,z,d,a,hs,idx):
    n,w=z.shape;base=m.multi(z,a,hs)[:,:,0];out=[];donor=z+d
    for b in idx.split(max(1,4096//n),dim=1):
        k=b.shape[1];zz=z[:,None].expand(-1,k,-1).clone();zz.scatter_(2,b,donor[:,None].expand(-1,k,-1).gather(2,b));aa=a[:,None].expand(-1,k,-1,-1).reshape(n*k,a.shape[1],1)
        out.append(m.multi(zz.reshape(n*k,w),aa,hs)[:,:,0].reshape(n,k,len(hs))-base[:,None])
    return t.cat(out,1)
def exact(m,z,d,a,h,idx):return exact_multi(m,z,d,a,(h,),idx)[:,:,0]
old.exact=exact

def csvwrite(path,rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def getmetrics(ref,idx,p):
    v=metrics(ref,idx,p);assert len(v)>0;return float(100*v[:,0].mean()),float(100*v[:,1].mean()),len(v)
def study(w,seed,args,out,x,a,y,donor):
    key=f'w{w}_s{seed}';st=time.perf_counter();m,losses=train(w,seed);print(key,'trained',round(time.perf_counter()-st,2),flush=True)
    with t.no_grad():z=m.enc(x).tanh();d=m.enc(donor).tanh()-z;pred=m.multi(z,a,H);target=y[:,np.array(H)-1]
    p=pairs(w);n=len(z);ks=budgets(w);cp=out/f'{key}.pt';t.save(dict(model=m.state_dict(),width=w,seed=seed,losses=losses,z=z,delta=d,actions=a,x=x,target=target,donor=donor),cp)
    s=exact_multi(m,z,d,a,H,t.arange(w)[None,:,None].expand(n,-1,-1));j=exact_multi(m,z,d,a,H,t.as_tensor(p)[None].expand(n,-1,-1));ref=(j-s[:,p[:,0]]-s[:,p[:,1]]).numpy();assert np.isfinite(ref).all()
    errors=[]
    with t.no_grad():
        for case,i in [(0,0),(n-1,len(p)//2),(0,len(p)-1)]:
            zz=z[case:case+1].clone();zz[:,p[i]]=(z+d)[case:case+1,p[i]];e=m.multi(zz,a[case:case+1],H)[0,:,0]-m.multi(z[case:case+1],a[case:case+1],H)[0,:,0];errors.append(float((e-j[case,i]).abs().max()));t.testing.assert_close(e,j[case,i],atol=3e-6,rtol=1e-4)
    print(key,'exhaustive complete',flush=True);gs=[];cs=[];rows=[];acc=[]
    for hi,h in enumerate(H):
        g,c=mixed(m,z,d,a,h,p);g=g.numpy();c=c.numpy();assert np.isfinite(c).all();gs.append(g);cs.append(c)
        acc.append(dict(width=w,seed=seed,horizon=h,parameters=sum(q.numel() for q in m.parameters()),mse=float((pred[:,hi]-target[:,hi]).square().mean()),persistence_mse=float((x-target[:,hi]).square().mean()),cosine_mse=float((pred[:,hi,0]-target[:,hi,0]).square().mean())))
        for k in ks:
            for meth in METHODS+('oracle',):
                if meth=='random_pairs':rec=cov=k/len(p)*100;valid=int((abs(ref[:,:,hi]).sum(1)>1e-12).sum())
                else:
                    idx=np.argsort(-abs(ref[:,:,hi]),axis=1,kind='stable')[:,:k] if meth=='oracle' else rank(g,p,k,meth,None,c);rec,cov,valid=getmetrics(ref[:,:,hi],idx,p)
                rows.append(dict(width=w,seed=seed,horizon=h,pair_count=len(p),budget=k,fraction=k/len(p),method=meth,recall_pct=rec,coverage_pct=cov,valid_cases=valid))
        print(key,'H',h,'ranking complete',flush=True)
    np.savez(out/f'{key}.npz',pairs=p,horizons=H,singles=s.numpy(),joint=j.numpy(),interactions=ref,gradients=np.stack(gs,-1),mixed_scores=np.stack(cs,-1))
    csvwrite(out/f'{key}_curves.csv',rows);csvwrite(out/f'{key}_accuracy.csv',acc)
    (out/f'{key}_reference_validation.json').write_text(json.dumps(dict(checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256((out/f'{key}.npz').read_bytes()).hexdigest(),direct_joint_max_error=max(errors)),indent=2))
    timing_study(w,seed,args,out,m,z,d,a,p,ref,ks,max(errors))
def timing_study(w,seed,args,out,m,z,d,a,p,ref,ks,direct_error):
    key=f'w{w}_s{seed}';cp=out/f'{key}.pt'
    nt=args.timing_cases;hi=H.index(10);configs=[(m,k) for k in ks for m in METHODS]+[('exhaustive',len(p))]
    if args.pilot:configs=[(m,w//4*(w//4-1)//2) for m in METHODS]+[('exhaustive',len(p))]
    def invoke(meth,k):return old.pipeline(m,z[:nt],d[:nt],a[:nt],10,p,meth,k)
    def check(idx,val):np.testing.assert_allclose(val,np.take_along_axis(ref[:nt,:,hi],idx,axis=1),atol=4e-6,rtol=1e-4)
    for meth,k in configs:
        idx,val,_=invoke(meth,k);check(idx,val)
    timed=[];timing_arrays={};rng=np.random.default_rng(1937+seed)
    for rep in range(args.repeats):
        for i in rng.permutation(len(configs)):
            meth,k=configs[i];st=time.perf_counter();idx,val,width=invoke(meth,k);sec=time.perf_counter()-st;check(idx,val);rec,cov,valid=getmetrics(ref[:nt,:,hi],idx,p);timing_arrays[f'{meth}_{k}_{rep}_idx']=idx;timing_arrays[f'{meth}_{k}_{rep}_effects']=val;timed.append(dict(width=w,seed=seed,horizon=10,method=meth,budget=k,repeat=rep,seconds=sec,recall_pct=rec,coverage_pct=cov,valid_cases=valid,single_slots=width))
    np.savez(out/f'{key}_timing_arrays.npz',**timing_arrays)
    csvwrite(out/f'{key}_timing.csv',timed)
    (out/f'{key}_validation.json').write_text(json.dumps(dict(checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),direct_joint_max_error=direct_error,timing_rows=len(timed),status='PASS'),indent=2));print(key,'PASS',flush=True)
def memory_worker(args):
    import resource
    t.set_num_threads(args.threads);t.set_num_interop_threads(1);d=t.load(args.checkpoint,weights_only=True,map_location='cpu');w=d['width'];m=Model(w).eval().requires_grad_(False);m.load_state_dict(d['model']);n=min(16,len(d['z']));p=pairs(w);before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    old.pipeline(m,d['z'][:n],d['delta'][:n],d['actions'][:n],10,p,args.method,args.budget);peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(width=w,seed=d['seed'],method=args.method,budget=args.budget,cases=n,baseline_highwater_kib=before,peak_rss_kib=peak)))
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--out',type=Path,default=Path('scaling_results'));pa.add_argument('--pilot',action='store_true');pa.add_argument('--resume',action='store_true');pa.add_argument('--threads',type=int,default=2);pa.add_argument('--memory-worker',action='store_true');pa.add_argument('--checkpoint',type=Path);pa.add_argument('--method');pa.add_argument('--budget',type=int);args=pa.parse_args()
    if args.memory_worker:return memory_worker(args)
    t.set_num_threads(args.threads);t.set_num_interop_threads(1);args.out.mkdir(parents=True,exist_ok=args.resume);widths=(32,64,128);seeds=(42,) if args.pilot else tuple(range(42,47));n=8 if args.pilot else 128;args.timing_cases=4 if args.pilot else 16;args.repeats=1 if args.pilot else 3
    x,a,y,donor=cases(n);meta=dict(pilot=args.pilot,widths=widths,seeds=seeds,cases=n,training_steps=500,timing_cases=args.timing_cases,timing_repeats=args.repeats,threads=args.threads,max_patch_batch=4096,torch=t.__version__,numpy=np.__version__,platform=platform.platform(),cpu=platform.processor() or (Path('/proc/cpuinfo').read_text().split('model name\t: ')[1].splitlines()[0] if Path('/proc/cpuinfo').exists() else ''),evaluation_seed=920261225,status='INCOMPLETE');
    meta_path=args.out/'metadata.json'
    if args.resume:
        saved=json.loads(meta_path.read_text());assert all(saved[k]==json.loads(json.dumps(v)) for k,v in meta.items() if k!='status'), 'Resume configuration mismatch'
    meta_path.write_text(json.dumps(meta,indent=2))
    for w in widths:
        for seed in seeds:
            key=f'w{w}_s{seed}';v=args.out/f'{key}_validation.json'
            if args.resume and v.exists() and json.loads(v.read_text())['status']=='PASS':
                assert all((args.out/f'{key}{suffix}').is_file() for suffix in ('.pt','.npz','_curves.csv','_accuracy.csv','_timing.csv'))
                assert hashlib.sha256((args.out/f'{key}.pt').read_bytes()).hexdigest()==json.loads(v.read_text())['checkpoint_sha256']
                print(key,'already PASS',flush=True);continue
            marker=args.out/f'{key}_reference_validation.json'
            if args.resume and marker.exists():
                info=json.loads(marker.read_text());cp=args.out/f'{key}.pt';npz=args.out/f'{key}.npz'
                assert hashlib.sha256(cp.read_bytes()).hexdigest()==info['checkpoint_sha256']
                assert hashlib.sha256(npz.read_bytes()).hexdigest()==info['reference_sha256']
                assert all((args.out/f'{key}_{suffix}.csv').is_file() for suffix in ('accuracy','curves'))
                c=t.load(cp,weights_only=True,map_location='cpu');m=Model(w).eval().requires_grad_(False);m.load_state_dict(c['model'])
                with np.load(npz) as f:ref=f['interactions'];p=f['pairs']
                print(key,'resuming timing',flush=True)
                timing_study(w,seed,args,args.out,m,c['z'],c['delta'],c['actions'],p,ref,budgets(w),info['direct_joint_max_error'])
            else:study(w,seed,args,args.out,x,a,y,donor)
    mem=[]
    if not args.pilot and sys.platform.startswith('linux'):
        for w in widths:
            for meth in METHODS+('exhaustive',):
                k=len(pairs(w)) if meth=='exhaustive' else w//4*(w//4-1)//2;cmd=[sys.executable,__file__,'--memory-worker','--checkpoint',str(args.out/f'w{w}_s42.pt'),'--method',meth,'--budget',str(k),'--threads',str(args.threads)];mem.append(json.loads(subprocess.check_output(cmd,text=True)))
        csvwrite(args.out/'memory.csv',mem)
    meta['memory_protocol']='Linux fresh subprocess, seed 42, H10, near 6% budget, total process peak RSS' if mem else 'Not measured';meta['status']='COMPLETE';(args.out/'metadata.json').write_text(json.dumps(meta,indent=2));print('COMPLETE',flush=True)
if __name__=='__main__':main()
