"""Producer prices, procurement equilibria, and effort-game payoffs."""
import numpy as np
from scipy.optimize import brentq, root, least_squares

R=[.3,.6,.8,1.,1.2,1.4,1.7,2.]
W=np.array([.1,.15,.2,.25,.3]); EQ=np.full(5,.2)
class Model:
    def __init__(self,seed=42,beta=4):
        rng=np.random.default_rng(seed);self.a=np.sort(rng.uniform(5,15,100));self.theta=rng.uniform(3,7,100);self.T=self.theta.sum();self.b=beta;self.max_res=0.
    def c(self,f):return self.a*(1+.15*(f/self.theta)**self.b)
    def supply(self,p):return self.theta*(np.maximum(p/self.a-1,0)/.15)**(1/self.b)
    def symmetric(self,F,m=np.inf):
        Q=(1+self.b/m)**(-1/self.b);hi=self.a.max()*(1+.15*(F/(Q*self.theta.min()))**self.b)
        t=brentq(lambda p: Q*self.supply(p).sum()-F,self.a.min(),hi,xtol=1e-12);return t,Q*self.supply(t)
    def nash(self,Fs,tau0=None):
        Fs=np.asarray(Fs);m=len(Fs)
        anchor=np.zeros(m)
        def orders(t):
            diff=t[:,None]+(anchor[:,None]-self.a);cs=np.vstack([np.zeros(len(self.a)),np.cumsum(np.sort(diff,axis=0)[::-1],axis=0)]);delta=np.max(cs/(self.b+np.arange(m+1)[:,None]),axis=0);f=self.theta*(delta/(.15*self.a))**(1/self.b);d=self.b*delta
            fj=np.divide(np.maximum(diff-delta,0)*f,d,out=np.zeros((m,len(f))),where=d>0);return f,fj
        def residual(t):return orders(t)[1].sum(axis=1)-Fs
        def jac(t):
            diff=t[:,None]+(anchor[:,None]-self.a);cs=np.vstack([np.zeros(len(self.a)),np.cumsum(np.sort(diff,axis=0)[::-1],axis=0)]);delta=np.max(cs/(self.b+np.arange(m+1)[:,None]),axis=0);act=(diff>delta)&(delta>0);k=act.sum(0);pos=delta>0
            f=self.theta[pos]*(delta[pos]/(.15*self.a[pos]))**(1/self.b);A=act[:,pos].astype(float);D=delta[pos];factor=f/(self.b*D);order=factor*np.maximum(diff[:,pos]-D,0);dprice=A/(self.b+k[pos]);return np.diag((A*factor).sum(1))+((order*((1/self.b-1)/D)-A*factor)@dprice.T)

        if tau0 is None:tau0=np.full(m,self.symmetric(Fs.sum(),m)[0])
        sol=root(residual,tau0,jac=jac,tol=1e-11);err=np.max(np.abs(residual(sol.x)))
        if err>1e-8 or not np.isfinite(err):
            sol=root(residual,np.full(m,self.symmetric(Fs.sum(),m)[0]),jac=jac,tol=1e-11);err=np.max(np.abs(residual(sol.x)))
        if err>1e-8 or not np.isfinite(err):
            ls=least_squares(residual,sol.x,jac=jac,xtol=1e-15,ftol=1e-15,gtol=1e-13,max_nfev=300);sol=ls;err=np.max(np.abs(residual(sol.x)))
        def polish(t):
            nonlocal anchor
            anchor=self.a[np.argmin(abs(t[:,None]-self.a),axis=1)]
            u=t-anchor
            best_u=u.copy(); best_err=np.max(abs(residual(u)))
            for k in range(60):
                R=residual(u); err1=np.max(abs(R))
                if err1<best_err:best_u=u.copy();best_err=err1
                if err1<=1e-8:break
                try: step=np.linalg.solve(jac(u),-R)
                except np.linalg.LinAlgError:break
                for l in range(50):
                    trial=u+step*(.5**l)
                    if np.max(abs(residual(trial)))<err1:
                        u=trial;break
                else:break
            if best_err<=1e-8:return best_u,best_err
            # Resolve a singular entry using the new producer's load as coordinate.
            j=int(np.argmax(t));i=int(np.argmin(abs(t[j]-self.a)))
            if abs(t[j]-self.a[i])<1e-7 and np.sum(abs(t-t[j])<1e-7)==1:
                u=best_u.copy();u[j]=0.;idx=np.arange(m)!=j
                def fixed(v):
                    u[idx]=v;return residual(u)[idx]
                so=root(fixed,u[idx],tol=1e-12);u[idx]=so.x
                missing=-residual(u)[j]
                if missing>0:
                    coef=(self.b+1)*.15*self.a[i]/self.theta[i]**self.b
                    v=u.copy();v[j]=missing
                    def convert(v):
                        uu=v.copy();uu[j]=coef*v[j]**self.b;return uu
                    def rr(v):return residual(convert(v))
                    def jj(v):
                        J=jac(convert(v));J[:,j]*=coef*self.b*v[j]**(self.b-1);return J
                    so=root(rr,v,jac=jj,tol=1e-12);u=convert(so.x);err1=np.max(abs(residual(u)))
                    if err1<=1e-8:return u,err1
                else:
                    so=root(residual,u,jac=jac,tol=1e-12);err1=np.max(abs(residual(so.x)))
                    if err1<=1e-8:return so.x,err1
            # A multiplier can lie just below a producer-entry threshold;
            # a damped Newton step alone can stall on this singular boundary.
            u=best_u.copy()
            for k in range(120):
                for j in np.argsort(-Fs):
                    def r(x):
                        u[j]=x;return residual(u)[j]
                    lo=self.a.min()-anchor[j];hi=max(2*np.max(abs(u))+1.,self.a.max())
                    while r(hi)<0:hi*=2
                    u[j]=brentq(r,lo,hi,xtol=1e-25,rtol=9e-16,maxiter=500)
                err1=np.max(abs(residual(u)))
                if err1<=1e-8:return u,err1
                if k%4==0:
                    try: step=np.linalg.solve(jac(u),-residual(u))
                    except np.linalg.LinAlgError:continue
                    for l in range(50):
                        trial=u+step*(.5**l)
                        if np.max(abs(residual(trial)))<err1:
                            u=trial;break
            anchor=np.zeros(m)
            return t,np.max(abs(residual(t)))
        if err>1e-8 and err<.1:
            sol.x,err=polish(sol.x)
        if err>1e-8 or not np.isfinite(err):
            t=np.array(sol.x)
            for k in range(100):
                for j in range(m):
                    def r(x):
                        t[j]=x;return residual(t)[j]
                    lo=self.a.min();hi=max(t.max(),self.a.max())*2
                    while r(hi)<0:hi*=2
                    t[j]=brentq(r,lo,hi,xtol=1e-14)
                err=np.max(np.abs(residual(t)))
                if err<=1e-8:break
                if k%10==0:
                    so=root(residual,t,jac=jac,tol=1e-11)
                    if np.max(np.abs(residual(so.x)))<err:t=so.x
            sol.x=t;err=np.max(np.abs(residual(t)))
        if err>1e-8 and err<.1:sol.x,err=polish(sol.x)
        if err>1e-8 or not np.isfinite(err):raise RuntimeError(f'demand residual {err}; Fs={Fs.tolist()}; t={sol.x.tolist()}')
        self.max_res=max(self.max_res,float(err));f,fj=orders(sol.x)
        assert np.max(np.abs(fj.sum(0)-f))<1e-8
        return f,fj,sol.x+anchor
    def scenario(self,rho,mu,alpha,eta,q,w):
        w=np.asarray(w);F0=rho*self.T;p,_=self.symmetric(F0);r=(1+mu)*p;f,fj,t=self.nash(F0*w);C0=fj@self.c(f);P0=r*F0*w-C0;assert min(P0)>0
        def profit(e,details=False):
            F=F0*(1+eta*sum(e));shares=(w+alpha*e)/(1+alpha*sum(e));Fs=F*shares;f,fj,_=self.nash(Fs,t);C=fj@self.c(f);K=.3*P0*e**q/q;pi=r*Fs-C-K
            if not details:return pi
            f1,fj1,_=self.nash(F*w,t);C1=sum(fj1@self.c(f1));P=sum(P0)
            return dict(e=e.tolist(),dPi=float(sum(pi-P0)/P),effort=float(sum(K)/P),rev=float(r*(F-F0)/P),extra_pay=float(sum(C-C0)/P),volume_pay=float((C1-sum(C0))/P),structure_pay=float((sum(C)-C1)/P),shares=shares.tolist(),dPi_j=((pi-P0)/P0).tolist())
        return profit,P0
