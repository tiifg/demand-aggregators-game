"""Recalculate the main experiment grid (174 runs)."""
import csv, json
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import root, minimize_scalar
from concurrent.futures import ProcessPoolExecutor
from src.model import Model, R, W, EQ
from src.effort import solve_sym, solve_hetero, check
RESULTS = Path(__file__).resolve().parents[1] / 'results'
RESULTS.mkdir(exist_ok=True)

def run(cfg):
    group,key,rho,seed,mu,a,eta,q,w,start=cfg;mod=Model(seed);row=dict(group=group,key=key,rho=rho,seed=seed,mu=mu,alpha=a,eta=eta,q=q,w=w.tolist())
    try:
        prof,P0=mod.scenario(rho,mu,a,eta,q,w)
        if start is None:e=solve_sym(prof,P0);it=None
        else:e,it=solve_hetero(prof,start)
        gap=check(prof,P0,e,start is None)
        method='symmetric_brent' if start is None else 'sequential_best_response'
        if gap>1e-6 and start is None:
            # Refine the smallest detected regret near a discontinuity of best responses.
            v=float(e[0]);opt=minimize_scalar(lambda y:check(prof,P0,np.full(len(e),y),True),bounds=(max(0.,v-.03),min(30.,v+.03)),method='bounded',options={'xatol':1e-8})
            if opt.fun<gap:e=np.full(len(e),opt.x);gap=check(prof,P0,e,True);method='local_symmetric_regret_minimization'
        elif gap>1e-6 and min(e)>1e-3 and max(e)<29.999:
            # Interior first-order candidate; always check unilateral deviations afterwards.
            def foc(z):
                h=1e-4;v=np.empty(len(z))
                for j in range(len(z)):
                    x=z.copy();y=z.copy();x[j]+=h;y[j]-=h;v[j]=(prof(x)[j]-prof(y)[j])/(2*h*P0[j])
                return v
            so=root(foc,e,tol=1e-9)
            if np.all((so.x>=0)&(so.x<=30)):
                g=check(prof,P0,so.x,False)
                if g<gap:e=so.x;gap=g;method='interior_foc_refinement'
        row.update(prof(e,True),iterations=it,method=method,max_relative_deviation=gap,max_demand_residual=mod.max_res,status='checked_1e-6' if gap<=1e-6 else 'approximate_only')
    except Exception as ex:row['error']=repr(ex)
    return row

def main():
    rows=[];model=Model();print('capacity',model.T,flush=True)
    for rho in [.5,1.3]:
        F=rho*model.T;p,fm=model.symmetric(F)
        for m in [1,2,5,20,50]:
            t,f=model.symmetric(F,m);print('table1',rho,m,100*(1-f@model.c(f)/(p*F)),flush=True)
        f,fj,t=model.nash(F*W);print('table2',rho,100*(1-fj@model.c(f)/(p*F*W)),(fj>1e-9).sum(1),flush=True)
        f0,fj0,t=model.nash(np.full(5,F/5));print('symmetric KKT difference',np.max(abs(f0-model.symmetric(F,5)[1])),flush=True)
    for beta in [1,2,4]:
        mod=Model(beta=beta);grid=np.linspace(.05,2.5,246);g=[]
        for rho in grid:
            F=rho*mod.T;p,_=mod.symmetric(F);_,f=mod.symmetric(F,1);g.append(1-f@mod.c(f)/(p*F))
        print('curve',beta,grid[np.argmax(g)],max(g)*100,g[-1]*100,flush=True)
    configs=[]
    for rho in [.5,1.3]:configs.append(('demo_sym','demo',rho,42,.2,.05,.02,2,EQ,None))
    for a in [0,.01,.02,.03,.05]:
        for rho in R:configs.append(('phase',str(a),rho,42,.4,a,.04,2,EQ,None))
    for mu in [.1,.2,.4,1.]:
        for rho in R:configs.append(('mu',str(mu),rho,42,mu,.05,.02,2,EQ,None))
    for q in [3,4]:
        for rho in R:configs.append(('pw',str(q),rho,42,.4,.02,.04,q,EQ,None))
    for seed in [1,2,3,4]:
        for rho in R:configs.append(('seed',str(seed),rho,seed,.4,.02,.04,2,EQ,None))
    for rho in [.5,1.3]:configs.append(('demo_hetero','demo',rho,42,.2,.05,.02,2,W,np.zeros(5)))
    for name,a,eta in [('strong',.05,.02),('weak',.02,.04)]:
        for rho in R:configs.append((name,'x',rho,42,.4,a,eta,2,W,np.zeros(5)))
    for name,w in [('equal',EQ),('mild',np.array([.16,.18,.2,.22,.24])),('strong',np.array([.05,.1,.2,.3,.35]))]:
        for rho in [.5,1.2]:configs.append(('disp',name,rho,42,.4,.05,.02,2,w,np.zeros(5)))
    for seed in [1,2,3,4]:configs.append(('starts',str(seed),1.2,42,.4,.05,.02,2,W,np.random.default_rng(seed).uniform(0,3,5)))
    for mu in [.1,.2,1.]:
        for rho in R:configs.append(('hetero_mu',str(mu),rho,42,mu,.05,.02,2,W,np.zeros(5)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(run,configs):
            rows.append(row);(RESULTS/'results.json').write_text(json.dumps(rows,indent=2));print(row['group'],row['key'],row['rho'],round(100*row.get('dPi',float('nan')),4),row.get('max_relative_deviation'),row.get('error',''),flush=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (RESULTS/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    print('versions',np.__version__,scipy.__version__,flush=True)
if __name__=='__main__':main()
