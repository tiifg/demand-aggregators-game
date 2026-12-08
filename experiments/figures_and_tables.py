"""Generate every figure and table value from the independent audit."""
import csv, json, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.model import Model, R, W
HERE=pathlib.Path(__file__).resolve().parents[1]
RESULTS=HERE/"results"
TABLES=RESULTS/"tables"
TABLES.mkdir(parents=True,exist_ok=True)
OUT=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'figures'
OUT.mkdir(parents=True,exist_ok=True)
rows=json.loads((RESULTS/'results.json').read_text())
if len(rows)!=174 or any('error' in r for r in rows):
    raise RuntimeError('Run python -m experiments.main successfully before generating figures.')
plt.rcParams.update({'font.size':12,'axes.labelsize':12,'axes.titlesize':12,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'0.85','grid.linewidth':.5,'axes.axisbelow':True,'pdf.fonttype':42,'figure.dpi':140,'savefig.dpi':300})
blue,red,orange,gray='0.15','0.05','0.45','0.60'
def save(fig,n):
    fig.tight_layout();fig.savefig(OUT/f'Fig{n}.pdf',bbox_inches='tight');plt.close(fig)
def get(g,rho,**filters):
    return next(x for x in rows if x['group']==g and x['rho']==rho and all(x[k]==v for k,v in filters.items()))
def write(name,items):
    with (TABLES/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
m=Model();i=np.arange(1,101);t1=[];t2=[];t3=[];t4=[]
fig,axs=plt.subplots(2,2,figsize=(10,6),sharex=True)
for k,rho in enumerate([.5,1.3]):
    F=rho*m.T;p,f0=m.symmetric(F);t,f=m.symmetric(F,1);lab='Excess capacity' if k==0 else 'Capacity shortage'
    ax=axs[0,k];ax.bar(i-.19,f0,.38,color='0.72',label='Market');ax.bar(i+.19,f,.38,color='0.05',label='Aggregator');ax.set_title(f'({"ab"[k]}) {lab} ($\\rho={rho}$): loads');ax.set_ylabel('Load $f_i$');ax.legend(frameon=False,fontsize=10)
    ax=axs[1,k];ax.plot(i,m.a,':',color='0.25',lw=1.5,label='Base price $a_i$');ax.axhline(p,color='0.25',ls='--',lw=1.2,label='Market price $p$');ax.plot(i,m.c(f),color='black',lw=1.5,label='Aggregator: $c_i(f_i)$');ax.set_title(f'({"cd"[k]}) {lab} ($\\rho={rho}$): unit prices');ax.set_xlabel('Producer $i$ (ordered by $a_i$)');ax.set_ylabel('Unit price');ax.legend(frameon=False,fontsize=10)
    for count in [1,2,5,20,50]:
        _,ff=m.symmetric(F,count);t1.append(dict(rho=rho,m=count,savings_pct=100*(1-ff@m.c(ff)/(p*F))))
    ff,fj,t=m.nash(F*W);d=m.b*.15*m.a*ff**(m.b-1)/m.theta**m.b;K=m.c(ff)[None,:]+d[None,:]*fj-t[:,None]
    for j,w in enumerate(W):t2.append(dict(rho=rho,share=w,savings_pct=100*(1-(fj@m.c(ff))[j]/(p*F*w)),active_producers=int(sum(fj[j]>1e-9)),demand_residual=float(abs(fj[j].sum()-F*w)),kkt_active_residual=float(np.max(abs(K[j,fj[j]>1e-9]))),kkt_inactive_violation=float(np.max(np.maximum(-K[j,fj[j]<=1e-9],0))) if np.any(fj[j]<=1e-9) else 0.))
save(fig,1)
fig,ax=plt.subplots(figsize=(8,4.2));grid=np.linspace(.05,2.5,246);ax.axvline(1,ls='--',color=gray,lw=1)
for b,ls,mk in [(1,'--','s'),(2,'-.','^'),(4,'-','o')]:
    mod=Model(beta=b);s=[]
    for rho in grid:
        F=rho*mod.T;p,_=mod.symmetric(F);_,f=mod.symmetric(F,1);s.append(100*(1-f@mod.c(f)/(p*F)))
    ix=np.argmax(s);ax.plot(grid,s,color='black',ls=ls,label=fr'$\beta={b}$',lw=1.8);ax.scatter(grid[ix],s[ix],color='black',marker=mk,s=42,zorder=3)
ax.set_xlabel(r'Capacity utilization $\rho=F/\sum_i\theta_i$');ax.set_ylabel(r'Relative savings $\delta$ (%)');ax.set_xlim(0,2.5);ax.legend(frameon=False);save(fig,2)
fig,ax=plt.subplots(figsize=(8,4.2));ax.axhline(1,color=gray,ls='--',label='Market')
for rho,ls,mk,label in [(.5,'-','o','Excess capacity'),(1.3,'--','s','Capacity shortage')]:
    F=rho*m.T;p,_=m.symmetric(F);vals=[]
    for count in range(1,51):_,f=m.symmetric(F,count);vals.append(f@m.c(f)/(p*F))
    ax.plot(range(1,51),vals,ls=ls,marker=mk,markevery=4,ms=4,color='black',mfc='white',lw=1.5,label=fr'{label} ($\rho={rho}$)')
ax.set_xlabel('Number of aggregators $m$ (equal demands)');ax.set_ylabel('Average procurement price / market price');ax.legend(frameon=False);save(fig,3)
fig,axs=plt.subplots(1,2,figsize=(9,4),sharey=True)
for k,rho in enumerate([.5,1.3]):
    row=get('demo_sym',rho);vals=[100*row['rev'],-100*row['extra_pay'],-100*row['effort'],100*row['dPi']];t3.append(dict(rho=rho,effort=row['e'][0],additional_revenue_pct=vals[0],additional_procurement_pct=vals[1],effort_cost_pct=vals[2],net_change_pct=vals[3]));ax=axs[k];ax.axhline(0,color=gray,lw=.8);bars=ax.bar(range(4),vals,color=['white','0.78','0.9','0.15'],edgecolor='black',linewidth=.65);[bar.set_hatch(h) for bar,h in zip(bars,['///','\\\\','...',''])];ax.set_xticks(range(4),['Additional\nrevenue','Additional\nprocurement','Effort\ncosts','Net\nchange'],fontsize=10);ax.set_title(('Excess capacity' if k==0 else 'Capacity shortage')+fr' ($\rho={rho}$)');ax.set_ylim(-24,23)
    for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,v+(.65 if v>=0 else -.65),f'{v:+.2f}%',ha='center',va='bottom' if v>=0 else 'top',fontsize=10)
axs[0].set_ylabel('Percentage of baseline profit');save(fig,4)
fig,ax=plt.subplots(figsize=(8,4.3));alphas=[0,.01,.02,.03,.05];vals=np.zeros((5,8));mask=np.zeros((5,8),bool)
for j,a in enumerate(alphas):
    for k,rho in enumerate(R):
        row=get('phase',rho,alpha=a);vals[j,k]=100*row['dPi'];mask[j,k]=max(row['e'])<1e-3;t4.append(dict(alpha=a,rho=rho,net_change_pct=vals[j,k],effort=row['e'][0],negligible_effort=bool(mask[j,k])))
cmap=plt.get_cmap('Greys_r').copy();cmap.set_bad('white');im=ax.imshow(np.ma.array(vals,mask=mask),cmap=cmap,vmin=-10,vmax=10,aspect='auto');ax.set_xticks(range(8),[str(x) for x in R]);ax.set_yticks(range(5),[f'$\\alpha={a:g}$' for a in alphas]);ax.axvline(3.5,ls='--',color='#333',lw=1);ax.grid(False)
from matplotlib.patches import Rectangle
for j,k in zip(*np.where(mask)): ax.add_patch(Rectangle((k-.5,j-.5),1,1,facecolor='white',edgecolor='0.7',hatch='///',linewidth=.35))
for j in range(5):
    for k in range(8):ax.text(k,j,'--' if mask[j,k] else f'{vals[j,k]:+.1f}',ha='center',va='center',color=('black' if mask[j,k] or cmap(im.norm(vals[j,k]))[0]>.46 else 'white'),fontsize=10)
ax.set_xlabel(r'Capacity utilization $\rho$ (dash: negligible effort)');ax.set_ylabel('Competition intensity');fig.colorbar(im,ax=ax,label=r'Change in aggregate profit $\Delta\Pi/\Pi^0$ (%)');save(fig,5)
fig,ax=plt.subplots(figsize=(8,4.3));E=np.array([get('strong',rho)['e'] for rho in R]);ax.axvline(1,color=gray,ls='--',lw=1)
for j,w in enumerate(W):ax.plot(R,E[:,j],color='black',ls=['-','--','-.',':',(0,(5,2,1,2))][j],marker=['o','s','^','D','v'][j],mfc='white',ms=5,lw=1.5,label=f'Baseline share {w:.0%}')
ax.set_xlabel(r'Capacity utilization $\rho$');ax.set_ylabel(r'Equilibrium effort $e_j$');ax.legend(frameon=False,ncol=3,fontsize=10,loc='lower center',bbox_to_anchor=(0.5,1.015));save(fig,6)
for name,table in [('table1.csv',t1),('table2.csv',t2),('table3.csv',t3),('table4.csv',t4)]:write(name,table)
with (RESULTS/'local_robustness.csv').open(newline='') as f:
    normalization = {(float(r['rho']),int(r['q']),r['normalization']):float(r['profit_change']) for r in csv.DictReader(f) if r['group']=='normalization'}
t5=[dict(rho=rho,q=q,fixed_marginal_cost_at_1_pct=100*normalization[rho,q,'equal_marginal_at_1'],fixed_total_cost_at_1_pct=100*normalization[rho,q,'equal_total_at_1']) for rho in [.3,1.2] for q in [2,3,4]]
write('table5.csv',t5)
print('All six figures and five table datasets generated.')
