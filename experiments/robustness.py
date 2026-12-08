import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src.model import Model, EQ
from src.effort import solve_sym, check
from pathlib import Path
HERE=Path(__file__).resolve().parents[1] / "results"
HERE.mkdir(exist_ok=True)

def derivatives(mod,rho,mu,alpha,eta):
    F=rho*mod.T; p,_=mod.symmetric(F); r=(1+mu)*p; t,f=mod.symmetric(F,5); active=f>0
    c=mod.c(f)[active]; d=mod.b*(c-mod.a[active])/f[active]; w=1/d; w/=w.sum()
    A=w@c; M=w@(c+d*f[active]); P=F/5*(eta*(r-M)+4*alpha*(r-A)); T=F*eta*(r-M)
    prof,P0=mod.scenario(rho,mu,alpha,eta,2,EQ)
    h=1e-5; x=np.zeros(5); z=x.copy(); z[0]=h; y=x.copy(); y[0]=2*h
    num=(-3*prof(x)+4*prof(z)-prof(y))/(2*h)
    return dict(rho=rho,A=A,M=M,r=r,individual=P,aggregate=T,individual_fd=num[0],aggregate_fd=num.sum(),entry_distance=float(np.min(abs(t-mod.a))))

def run(cfg):
    group,seed,rho,q,norm=cfg; mod=Model(seed); mu=.4; a=.02; eta=.04
    try:
        profit,P0=mod.scenario(rho,mu,a,eta,q,EQ)
        def prof(e):
            v=profit(e)
            if norm=='equal_total_at_1':v=v-.3*P0*(.5-1/q)*e**q
            return v
        e=solve_sym(prof,P0); gap=check(prof,P0,e,True)
        return dict(group=group,seed=seed,rho=rho,q=q,normalization=norm,effort=float(e[0]),profit_change=float((prof(e)-P0).sum()/P0.sum()),relative_deviation=gap,max_demand_residual=mod.max_res,status='checked' if gap<=1e-6 else 'approximate')
    except Exception as ex:return dict(group=group,seed=seed,rho=rho,q=q,normalization=norm,status='error',error=repr(ex))

def write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    write('local_derivatives.csv',[derivatives(Model(),rho,.2,.05,.02) for rho in [.5,1.2,1.3]])
    configs=[('seed',s,rho,2,'equal_marginal_at_1') for s in [42]+list(range(1,30)) for rho in [.3,1.2]]
    configs += [('normalization',42,rho,q,norm) for rho in [.3,1.2] for q in [2,3,4] for norm in ['equal_marginal_at_1','equal_total_at_1']]
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(run,configs):
            rows.append(row);write('local_robustness.csv',rows);print(row,flush=True)
