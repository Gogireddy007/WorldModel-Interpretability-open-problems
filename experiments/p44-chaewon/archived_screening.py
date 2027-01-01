"""Pair-budget comparison using archived exhaustive references and fresh pendulum gradients."""
import csv,json,time,hashlib,platform,math
from pathlib import Path
import numpy as np
import torch as t
P=Path(__file__).resolve().parent;t.set_num_threads(2)
def write(name,rows):
 with (P/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rank(s,p,k,method,rng=None,c=None):
 n,d=s.shape
 if method=='clique':
  b=next(b for b in range(2,d+1) if b*(b-1)//2==k);idx=np.argsort(-abs(s),axis=1,kind='stable')[:,:b];mask=np.zeros((n,d),bool);np.put_along_axis(mask,idx,True,axis=1);return np.where(mask[:,p[:,0]]&mask[:,p[:,1]])[1].reshape(n,k)
 if method=='product':score=abs(s[:,p[:,0]]*s[:,p[:,1]])
 elif method=='random_pairs':score=rng.random((n,len(p)))
 elif method=='mixed_gradient':score=abs(c)
 else:raise ValueError(method)
 return np.argsort(-score,axis=1,kind='stable')[:,:k]
def metrics(ref,idx,p):
 a=abs(ref);den=a.sum(1);valid=den>1e-12;top=np.argsort(-a,axis=1,kind='stable')[:,:20];mask=np.zeros(a.shape,bool);np.put_along_axis(mask,idx,True,axis=1)
 return np.stack([np.take_along_axis(mask,top,axis=1).mean(1),(a*mask).sum(1)/np.maximum(den,1e-12),[len(np.unique(p[i])) for i in idx]],1)[valid]
def study(name,ref,s,p,hs,ks,c=None):
 rows=[]
 for hi,h in enumerate(hs):
  for k in ks:
   v={}
   for method in ['clique','product','random_pairs']+(['mixed_gradient'] if c is not None else []):
    if method=='random_pairs':
     # Exact expectation under uniform sampling without replacement.
     n=len(p);d=s.shape[1];valid=abs(ref[:,:,hi]).sum(1)>1e-12
     endpoints=d*(1-math.comb(n-d+1,k)/math.comb(n,k));v[method]=np.tile([k/n,k/n,endpoints],(valid.sum(),1))
    else:v[method]=metrics(ref[:,:,hi],rank(s[:,:,hi],p,k,method,None,None if c is None else c[:,:,hi]),p)
   for method,x in v.items():
    dif=x[:,:2]-v['clique'][:,:2];boot=dif[np.random.default_rng(99).integers(0,len(x),(2000,len(x)))].mean(1);ci=np.quantile(boot,[.025,.975],axis=0)*100
    rows.append(dict(study=name,horizon=int(h),pairs=k,method=method,episodes=len(x),recall_pct=100*x[:,0].mean(),coverage_pct=100*x[:,1].mean(),mean_single_endpoints=x[:,2].mean(),recall_gain_pp=100*dif[:,0].mean(),recall_gain_ci_low=ci[0,0],recall_gain_ci_high=ci[1,0],coverage_gain_pp=100*dif[:,1].mean(),coverage_gain_ci_low=ci[0,1],coverage_gain_ci_high=ci[1,1]))
 return rows
class Model(t.nn.Module):
 def __init__(self):
  super().__init__();self.enc=t.nn.Linear(3,64);self.gru=t.nn.GRUCell(1,64);self.head=t.nn.Linear(64,3)
 def roll(self,z,a,h):
  for u in a[:,:h].unbind(1):z=self.gru(u,z)
  return self.head(z)[:,0]
def load():
 d=t.load(P/'seed42_h20.pt',weights_only=True,map_location='cpu');m=Model().eval();m.load_state_dict(d['model']);m.requires_grad_(False);return m,d['z'],d['delta'],d['actions']
def grads(m,z,d,a,h):
 g=t.zeros_like(z,requires_grad=True);return t.autograd.grad(m.roll(z+g*d,a,h).sum(),g)[0].detach()
def mixed(m,z,d,a,h,p,chunk=8):
 # Symmetrized directional finite differences of gate gradients at half patches.
 n,w=z.shape;g0=grads(m,z,d,a,h);diff=[]
 for block in t.eye(w).split(chunk):
  k=len(block);g=(block[:,None,:].expand(k,n,w)*.5).clone().requires_grad_(True);zz=z[None]+g*d[None];aa=a[None].expand(k,-1,-1,-1).reshape(k*n,a.shape[1],1);y=m.roll(zz.reshape(k*n,w),aa,h);diff.append((t.autograd.grad(y.sum(),g)[0]-g0[None])/.5)
 mat=t.cat(diff).permute(1,0,2);i,j=p.T;return g0,(mat[:,i,j]+mat[:,j,i])*.5
@t.no_grad()
def exact(m,z,d,a,h,idx):
 n,w=z.shape;base=m.roll(z,a,h);out=[]
 for b in idx.split(128,dim=1):
  k=b.shape[1];zz=z[:,None].expand(-1,k,-1).clone();zz.scatter_(2,b,(z+d)[:,None].expand(-1,k,-1).gather(2,b));aa=a[:,None].expand(-1,k,-1,-1).reshape(n*k,a.shape[1],1);out.append(m.roll(zz.reshape(n*k,w),aa,h).reshape(n,k)-base[:,None])
 return t.cat(out,1)
def pipeline(m,z,d,a,h,p,meth,k):
 n,w=z.shape
 if meth=='exhaustive':idx=np.broadcast_to(np.arange(len(p)),(n,len(p)))
 else:
  if meth=='mixed_gradient':s,c=mixed(m,z,d,a,h,p)
  elif meth=='random_pairs':s=t.zeros_like(z);c=None
  else:s=grads(m,z,d,a,h);c=None
  idx=rank(s.numpy(),p,k,meth,np.random.default_rng(43),None if c is None else c.numpy())
 pi=t.as_tensor(p[idx]);end=[np.unique(p[i]) for i in idx];width=max(map(len,end));ep=t.as_tensor(np.stack([np.pad(x,(0,width-len(x)),mode='edge') for x in end]));single=exact(m,z,d,a,h,ep[:,:,None]);joint=exact(m,z,d,a,h,pi);lookup=t.zeros(n,w).scatter_(1,ep,single);return idx,(joint-lookup.gather(1,pi[:,:,0])-lookup.gather(1,pi[:,:,1])).numpy(),width
def main():
 m,z,d,a=load();p=np.load(P/'pendulum_effects.npz');pairs=p['pairs'];hs=p['horizons'];cur=[];times=[]
 for hi,h in enumerate(hs):
  st=time.perf_counter();g,c=mixed(m,z,d,a,int(h),pairs);np.testing.assert_allclose(g.numpy(),p['gradient_scores'][:,:,hi,0],atol=2e-6,rtol=1e-4);cur.append(c.numpy());times.append(time.perf_counter()-st);print('mixed',h,times[-1],flush=True)
 cur=np.stack(cur,-1);assert np.isfinite(cur).all();np.savez_compressed(P/'mixed_scores.npz',mixed=cur,horizons=hs,pairs=pairs)
 rows=study('pendulum',p['interactions'][:,:,:,0],p['gradient_scores'][:,:,:,0],pairs,hs,[28,66,120,496],cur);q=np.load(P/'tdmpc2_effects.npz');rows+=study('tdmpc2',q['interactions'][:,:,:,1].transpose(1,0,2),q['gradients'].transpose(1,0,2),q['pairs'],range(1,6),[28,66,120,276]);write('budget_curves.csv',rows)
 methods=['clique','product','random_pairs','mixed_gradient','exhaustive'];rng=np.random.default_rng(817);tim=[];ref=p['interactions'][:16,:,2,0]
 for meth in methods:
  i,x,w=pipeline(m,z[:16],d[:16],a[:16],10,pairs,meth,120);np.testing.assert_allclose(x,np.take_along_axis(ref,i,axis=1),atol=2e-6,rtol=1e-4);print('verification passed',meth,w,flush=True)
 for rep in range(3):
  for meth in rng.permutation(methods):
   st=time.perf_counter();i,x,w=pipeline(m,z[:16],d[:16],a[:16],10,pairs,meth,120);dt=time.perf_counter()-st;tim.append(dict(method=meth,repeat=rep,seconds=dt,verified_pairs=i.shape[1],batched_single_slots=w));print('time',meth,dt,flush=True)
 write('timings.csv',tim);meta=dict(torch=t.__version__,numpy=np.__version__,platform=platform.platform(),threads=2,checkpoint_sha256=hashlib.sha256((P/'seed42_h20.pt').read_bytes()).hexdigest(),mixed_seconds_all_128=times,timing_cases=16,timing_horizon=10,timing_budget=120,notes='Fresh rankings; timed verification uses per-case endpoints padded to maximum; training and loading excluded. Reference arrays used only for verification and evaluation. Coverage is mean of per-case fractions for both models.');(P/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()
