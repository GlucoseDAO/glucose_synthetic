# /// script
# dependencies = ["numpy","scipy"]
# ///
import numpy as np
from scipy.optimize import minimize
dt=0.1; T=np.arange(0,1000,dt)
KD,KA1,KA2=0.0159,0.0034,0.0159; KE=0.113
def sim(kd,ka1,ka2,tau):
    x1,x2,c=1.0,0.0,0.0; ra=np.zeros_like(T); cp=np.zeros_like(T)
    n=int(round(tau/dt))
    for i in range(len(T)):
        r=ka1*x1+ka2*x2; ra[i]=r; cp[i]=c
        x1+=dt*(-(kd+ka1)*x1); x2+=dt*(kd*x1-ka2*x2); c+=dt*(r-KE*c)
    ra=np.concatenate([np.zeros(n),ra[:len(T)-n]]); cp=np.concatenate([np.zeros(n),cp[:len(T)-n]])
    return ra,cp
def metrics(ra,cp):
    cum=np.cumsum(ra)*dt; tot=cum[-1]
    i=np.argmax(cp); cmax=cp[i]
    A=lambda a,b: cp[(T>=a)&(T<b)].sum()*dt
    on=T[np.argmax(cp>=0.02*cmax)]
    return dict(onset=on,tmax=T[i],e50=T[np.argmax(cp>=cmax/2)],l50=T[i+np.argmax(cp[i:]<=cmax/2)],
        auc15=A(0,15),auc30=A(0,30),auc60=A(0,60),auc3h=A(180,1000),
        ra_tmax=T[np.argmax(ra)],abs50=T[np.argmax(cum>=0.5*tot)],abs90=T[np.argmax(cum>=0.9*tot)],f30=cum[int(30/dt)]/tot,f60=cum[int(60/dt)]/tot)
r=lambda d:{k:round(float(v),3) for k,v in d.items()}
print('template tau0',r(metrics(*sim(KD,KA1,KA2,0))))
# baseline rapid analog: choose tau so e50 ~27 min (Humalog 25.3-29.0, NovoRapid 26.7)
for tau in [8,10,12,14]:
    print('template tau',tau,r(metrics(*sim(KD,KA1,KA2,tau))))
print('Faggionato2021',r(metrics(*sim(0.0283,0.000134,0.0128,5.62))))
print('Schiavon2018 (ka1 slow-subset)',r(metrics(*sim(0.028,0.0034,0.014,7.6))))
print('Schiavon2018 (ka1=0)',r(metrics(*sim(0.028,0.0,0.014,7.6))))
def fit(target_abs=None, target_ratio=None, base=None, x0=(0.0283,0.0003,0.0128,6.0)):
    def L(p):
        kd,ka1,ka2=np.exp(p[:3]); tau=max(0,p[3])
        m=metrics(*sim(kd,ka1,ka2,tau)); s=0
        for k,v in (target_abs or {}).items(): s+=(np.log((m[k]+0.5)/(v+0.5)))**2
        for k,v in (target_ratio or {}).items(): s+=(np.log(m[k]/base[k])-np.log(v))**2
        return s
    best=None
    for t0 in [0,3,6]:
      for k1 in [1e-4,2e-3,1e-2]:
        p0=np.r_[np.log([x0[0],k1,x0[2]]),t0]
        rr=minimize(L,p0,method='Nelder-Mead',options=dict(maxiter=600,xatol=1e-3,fatol=1e-6))
        if best is None or rr.fun<best.fun: best=rr
    kd,ka1,ka2=np.exp(best.x[:3]); tau=max(0,best.x[3])
    return (kd,ka1,ka2,tau),best.fun
std,l=fit(target_abs=dict(onset=7.0,e50=27.0,tmax=60.0))
ms=metrics(*sim(*std)); print('STANDARD fit kd=%.4f ka1=%.5f ka2=%.4f tau=%.1f loss=%.4f'%(*std,l)); print('  ',r(ms))
fi,l=fit(target_abs=dict(onset=4.2,e50=18.7),target_ratio=dict(tmax=0.89,auc30=2.01,auc3h=0.89),base=ms)
mf=metrics(*sim(*fi)); print('FIASP fit kd=%.4f ka1=%.5f ka2=%.4f tau=%.1f loss=%.4f'%(*fi,l)); print('  ',r(mf)); print('   ratios',{k:round(mf[k]/ms[k],2) for k in ['tmax','auc15','auc30','auc60','auc3h','l50']})
ur,l=fit(target_abs=dict(onset=1.3,e50=13.5),target_ratio=dict(auc15=7.5,auc30=3.0,auc60=1.5,auc3h=0.57),base=ms)
mu=metrics(*sim(*ur)); print('URLI fit kd=%.4f ka1=%.5f ka2=%.4f tau=%.1f loss=%.4f'%(*ur,l)); print('  ',r(mu)); print('   ratios',{k:round(mu[k]/ms[k],2) for k in ['tmax','auc15','auc30','auc60','auc3h','l50']})
rh,l=fit(target_abs=dict(onset=12.0,tmax=100.0),target_ratio=dict(auc3h=2.0),base=ms)
mr=metrics(*sim(*rh)); print('RHI fit kd=%.4f ka1=%.5f ka2=%.4f tau=%.1f loss=%.4f'%(*rh,l)); print('  ',r(mr))
for nm,p in [('fiasp',fi),('urli',ur),('rhi',rh)]:
    print(nm,'multipliers vs STANDARD: kd x%.2f ka1 x%.2f ka2 x%.2f tau %+.1f min'%(p[0]/std[0],p[1]/max(std[1],1e-9),p[2]/std[2],p[3]-std[3]))
