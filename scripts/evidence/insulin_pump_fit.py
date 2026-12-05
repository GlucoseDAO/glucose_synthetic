# /// script
# dependencies = ["numpy","scipy"]
# ///
"""Pump rows for Fiasp and ultra-rapid lispro, fitted the same way as insulin_type_fit.py's injection rows.

By pump, Fiasp's advantage over aspart is larger than by injection (Heise, Zijlstra 2017: half of peak plasma
insulin at 20.7 against 32.5 min, peak at 56.6 against 82.3 min, exposure over 30 min 2.95 times), and ultra-rapid
lispro's is about half of its injection advantage (Leohr 2024: half of peak 6 min earlier by pump, 12 by injection).
Fiasp's pump row is fitted to those three ratios against the standard row, and to its injection exposure from
2 hours on (0.89 times), since without that term the fit empties the depot within 3 hours. Ultra-rapid lispro's pump row is fitted
to half its injection effect: half of peak 6 min earlier than standard, and the square root of each injection
exposure ratio (Linnebjerg 2020). The standard row is insulin_type_fit.py's (kd 0.0217, ka1 1e-5, ka2 0.0193,
tau 4.5) and is used unchanged by pump. Our fit (E), not peer-reviewed.
"""
import numpy as np
from scipy.optimize import minimize
dt=0.1; T=np.arange(0,1000,dt); KE=0.113
def sim(kd,ka1,ka2,tau):
    x1,x2,c=1.0,0.0,0.0; ra=np.zeros_like(T); cp=np.zeros_like(T)
    n=int(round(tau/dt))
    for i in range(len(T)):
        r=ka1*x1+ka2*x2; ra[i]=r; cp[i]=c
        x1+=dt*(-(kd+ka1)*x1); x2+=dt*(kd*x1-ka2*x2); c+=dt*(r-KE*c)
    ra=np.concatenate([np.zeros(n),ra[:len(T)-n]]); cp=np.concatenate([np.zeros(n),cp[:len(T)-n]])
    return ra,cp
def metrics(ra,cp):
    cum=np.cumsum(ra)*dt; tot=cum[-1]; i=np.argmax(cp); cmax=cp[i]
    A=lambda a,b: cp[(T>=a)&(T<b)].sum()*dt
    return dict(onset=T[np.argmax(cp>=0.02*cmax)],tmax=T[i],e50=T[np.argmax(cp>=cmax/2)],auc15=A(0,15),auc30=A(0,30),
                auc60=A(0,60),auc3h=A(180,1000),abs50=T[np.argmax(cum>=0.5*tot)],abs90=T[np.argmax(cum>=0.9*tot)])
STD=(0.0217,1e-5,0.0193,4.5)
ms=metrics(*sim(*STD))
def fit(target_abs,target_ratio,x0):
    def L(p):
        kd,ka1,ka2=np.exp(np.clip(p[:3],-12,0)); tau=max(0,p[3])
        m=metrics(*sim(kd,ka1,ka2,tau)); s=0
        for k,v in target_abs.items(): s+=(np.log((m[k]+0.5)/(v+0.5)))**2
        for k,v in target_ratio.items(): s+=(np.log(max(m[k],1e-9)/ms[k])-np.log(v))**2
        return s
    best=None
    for t0 in [0,3]:
        p0=np.r_[np.log(x0[:3]),t0]
        rr=minimize(L,p0,method='Nelder-Mead',options=dict(maxiter=400,xatol=1e-3,fatol=1e-6))
        if best is None or rr.fun<best.fun: best=rr
    kd,ka1,ka2=np.exp(best.x[:3]); return (kd,ka1,ka2,max(0,best.x[3])),best.fun
r=lambda d:{k:round(float(v),2) for k,v in d.items()}
print('STANDARD',STD,r(ms),flush=True)
fi,l=fit({},dict(e50=20.7/32.5,tmax=56.6/82.3,auc30=2.95,auc3h=0.89),(0.0133,0.0026,0.0311))
print('FIASP_PUMP kd=%.4f ka1=%.5f ka2=%.4f tau=%.1f loss=%.4f'%(*fi,l),r(metrics(*sim(*fi))),flush=True)
ur,l=fit(dict(e50=ms['e50']-6.0),dict(auc15=7.5**0.5,auc30=3.0**0.5,auc60=1.5**0.5,auc3h=0.57**0.5),(0.0772,0.0009,0.0156))
print('URLI_PUMP kd=%.4f ka1=%.5f ka2=%.4f tau=%.1f loss=%.4f'%(*ur,l),r(metrics(*sim(*ur))),flush=True)
