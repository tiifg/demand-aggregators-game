"""Best-response solvers and numerical unilateral-deviation diagnostic."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

def best(profit,e,j,scan=False):
    z=np.array(e,dtype=float)
    def fun(x):z[j]=x;return -profit(z)[j]
    opt=minimize_scalar(fun,bounds=(0,30),method='bounded',options={'xatol':2e-6});local=minimize_scalar(fun,bounds=(0,3),method='bounded',options={'xatol':2e-6});candidates=[(opt.fun,opt.x),(local.fun,local.x),(fun(0),0.),(fun(30),30.)]
    if scan:
        grid=np.unique(np.r_[np.linspace(0,30,31),np.linspace(0,3,61),np.clip(e[j]+np.linspace(-.08,.08,17),0,30),e[j]]);vals=np.array([fun(x) for x in grid]);k=np.argmin(vals);candidates.append((vals[k],grid[k]))
        for k in range(1,len(grid)-1):
            if vals[k]<=vals[k-1] and vals[k]<=vals[k+1]:
                o=minimize_scalar(fun,bounds=(grid[k-1],grid[k+1]),method='bounded',options={'xatol':2e-6});candidates.append((o.fun,o.x))
    return min(candidates)
def check(profit,P0,e,sym):
    pi=profit(e);return max(max(0.,-best(profit,e,j,True)[0]-pi[j])/P0[j] for j in (range(1) if sym else range(len(e))))
def solve_sym(profit,P0):
    m=len(P0)
    def h(y):return best(profit,np.full(m,y,dtype=float),0)[1]-y
    hi=1.
    while h(hi)>0 and hi<30:hi=min(2*hi,30.)
    e=0. if h(0)<=0 else brentq(h,0,hi,xtol=1e-6);return np.full(m,e)
def solve_hetero(profit,start):
    e=np.array(start,dtype=float)
    for i in range(80):
        old=e.copy()
        for j in range(len(e)):e[j]=best(profit,e,j)[1]
        if np.max(abs(e-old))<2e-5:return e,i+1
    return e,80
