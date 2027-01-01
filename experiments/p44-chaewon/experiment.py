"""P44 latent intervention selectivity experiment. Independent test data and fixed seeds."""
import argparse,csv,json,math,time,hashlib
from pathlib import Path
import numpy as np
import torch as t
from run import Model,train,data

WIDTHS=(32,64,128);SEEDS=(42,43,44,45,46);HORIZONS=(1,5,10,20)
AMOUNTS={'angle':(0.10,0.25,0.40),'velocity':(0.20,0.50,0.80)}

def change(x,var,amount):
    if var=='angle':
        c,s=x[:,0],x[:,1];return t.stack((c*math.cos(amount)-s*math.sin(amount),s*math.cos(amount)+c*math.sin(amount),x[:,2]),-1)
    if var=='velocity':
        # Signed change points toward zero, keeping target states within the physical velocity range.
        return t.stack((x[:,0],x[:,1],x[:,2]+amount/8*t.where(x[:,2]>0,-1.,1.)),-1)
    raise ValueError(var)

def physics(x,a):
    q=t.atan2(x[:,1],x[:,0]);v=x[:,2]*8;out=[]
    for u in a[:,:,0].unbind(1):
        v=(v+0.05*(15*q.sin()+6*u)).clamp(-8,8);q=q+0.05*v
        out.append(t.stack((q.cos(),q.sin(),v/8),-1))
    return t.stack(out,1)[:,[h-1 for h in HORIZONS]]

def random_orthogonal(width,dir,n,seed):
    g=t.Generator().manual_seed(seed);v=t.randn(n,width,generator=g)
    v=v-(v@dir)[:,None]*dir[None,:];return v/v.norm(dim=1,keepdim=True).clamp_min(1e-9)

def evaluate(m,w,seed,ncal,ntest,nrandom):
    xc,_,_=data(ncal,t.Generator().manual_seed(441003))
    x,a,y=data(ntest,t.Generator().manual_seed(441004))
    rows=[]
    with t.no_grad():
        zc=m.enc(xc).tanh();z=m.enc(x).tanh();base=m.multi(z,a,HORIZONS)
        assert t.allclose(physics(x,a),y[:,[h-1 for h in HORIZONS]],atol=3e-5,rtol=3e-5)
        directions={}
        for var,eps in (('angle',0.02),('velocity',0.10)):
            d=(m.enc(change(xc,var,eps)).tanh()-zc).mean(0)
            assert d.norm()>1e-9
            directions[var]=d/d.norm()
        # The two supervised directions need not be orthogonal. Record this as an interference diagnostic.
        alignment=float((directions['angle']@directions['velocity']).abs())
        for vi,var in enumerate(('angle','velocity')):
            direction=directions[var]
            controls=random_orthogonal(w,direction,nrandom,51000+w*100+seed*13+vi)
            other='velocity' if var=='angle' else 'angle'
            for amount in AMOUNTS[var]:
                xt=change(x,var,amount);zt=m.enc(xt).tanh();delta=zt-z
                coeff=delta@direction
                full=m.multi(zt,a,HORIZONS);truth=physics(xt,a)
                true_resp=truth-physics(x,a);model_resp=full-base
                # All edits use the same per-example scalar coefficient; only direction differs.
                variants=[('targeted',0,z+coeff[:,None]*direction[None,:]),('full_target',-1,zt)]
                variants += [('random_orthogonal',i,z+coeff[:,None]*d[None,:]) for i,d in enumerate(controls)]
                for method,control_id,zedit in variants:
                    pred=m.multi(zedit,a,HORIZONS);response=pred-base
                    for hi,h in enumerate(HORIZONS):
                        r=response[:,hi];mr=model_resp[:,hi];pr=true_resp[:,hi]
                        # Cosine/sine jointly measure angle output; third coordinate measures velocity.
                        own_idx=(0,1) if var=='angle' else (2,)
                        other_idx=(2,) if var=='angle' else (0,1)
                        own=list(own_idx);off=list(other_idx)
                        rows.append(dict(width=w,seed=seed,variable=var,amount=amount,horizon=h,method=method,control_id=control_id,
                            parameters=sum(p.numel() for p in m.parameters()),
                            physical_response_mse=float((r-pr).square().mean()),
                            model_response_mse=float((r-mr).square().mean()),
                            own_physical_mse=float((r[:,own]-pr[:,own]).square().mean()),
                            off_target_physical_mse=float((r[:,off]-pr[:,off]).square().mean()),
                            off_target_response_energy=float(r[:,off].square().mean()),
                            physical_off_target_response_energy=float(pr[:,off].square().mean()),
                            baseline_prediction_mse=float((base[:,hi]-y[:,h-1]).square().mean()),
                            target_prediction_mse=float((full[:,hi]-truth[:,hi]).square().mean()),
                            latent_edit_norm=float((zedit-z).norm(dim=-1).mean()),
                            full_edit_norm=float(delta.norm(dim=-1).mean()),
                            projection_fraction=float(coeff.square().sum()/delta.square().sum().clamp_min(1e-9)),
                            direction_abs_cosine=alignment,n_cal=ncal,n_test=ntest))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('results_exp3'))
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--ncal',type=int,default=512)
    p.add_argument('--ntest',type=int,default=128)
    p.add_argument('--nrandom',type=int,default=16)
    args=p.parse_args()
    assert args.nrandom>=2 and args.ncal>0 and args.ntest>0
    args.out.mkdir(parents=True,exist_ok=True)
    t.set_num_threads(2)
    try:t.set_num_interop_threads(1)
    except RuntimeError:pass
    seeds=(42,) if args.pilot else SEEDS
    ncal=min(args.ncal,64) if args.pilot else args.ncal
    ntest=min(args.ntest,16) if args.pilot else args.ntest
    nrandom=min(args.nrandom,3) if args.pilot else args.nrandom
    expected_per_model=2*3*len(HORIZONS)*(nrandom+2)
    expected=len(WIDTHS)*len(seeds)*expected_per_model
    config=dict(pilot=args.pilot,widths=list(WIDTHS),seeds=list(seeds),horizons=list(HORIZONS),amounts=AMOUNTS,ncal=ncal,ntest=ntest,nrandom=nrandom)
    config_path=args.out/'configuration.json'
    if config_path.exists():
        assert json.loads(config_path.read_text())==config, 'Existing output configuration differs; choose another --out directory'
    else:
        assert not any(args.out.iterdir()), 'Output directory is not empty and has no configuration.json; choose another --out directory'
        config_path.write_text(json.dumps(config,indent=2))
    parts=args.out/'parts';parts.mkdir(exist_ok=True)
    start=time.time()
    for w in WIDTHS:
        for seed in seeds:
            part=parts/f'w{w}_s{seed}.csv'
            if part.exists():
                with part.open(newline='') as f: cached=list(csv.DictReader(f))
                assert len(cached)==expected_per_model, f'Incomplete checkpoint: {part}'
                assert all(int(r['width'])==w and int(r['seed'])==seed for r in cached),f'Checkpoint mismatch: {part}'
                print(f'width={w} seed={seed} resumed rows={len(cached)}',flush=True)
                continue
            m,_=train(w,seed)
            rows=evaluate(m,w,seed,ncal,ntest,nrandom)
            assert len(rows)==expected_per_model,(w,seed,len(rows),expected_per_model)
            assert all(math.isfinite(v) for r in rows for v in r.values() if isinstance(v,float))
            temporary=part.with_suffix('.csv.tmp')
            with temporary.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
            temporary.replace(part)
            print(f'width={w} seed={seed} checkpointed rows={len(rows)}',flush=True)
    combined=args.out/'metrics.csv';temporary=combined.with_suffix('.csv.tmp')
    count=0
    with temporary.open('w',newline='') as dest:
        writer=None
        for w in WIDTHS:
            for seed in seeds:
                with (parts/f'w{w}_s{seed}.csv').open(newline='') as f:
                    reader=csv.DictReader(f)
                    if writer is None:
                        writer=csv.DictWriter(dest,fieldnames=reader.fieldnames)
                        writer.writeheader()
                    else:assert reader.fieldnames==writer.fieldnames
                    for row in reader:writer.writerow(row);count+=1
    assert count==expected,(count,expected)
    temporary.replace(combined)
    metadata=dict(status='COMPLETE',**config,rows=count,runtime_seconds_this_invocation=time.time()-start,
                  design='Supervised finite-difference directions; held-out state data; multiple random orthogonal directions; fixed rank-one edit budget; off-target response metrics. No causal identification claim.')
    (args.out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print('PASS',expected,flush=True)
if __name__=='__main__':main()
