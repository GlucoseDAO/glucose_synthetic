# /// script
# dependencies = ["numpy"]
# ///
import numpy as np
dt=0.05; T=np.arange(0,400,dt)
def zo(D,rate,kabs=0.205,f=0.9,lag=0.0):
    s,g=D,0.0; ra=np.zeros_like(T)
    for i in range(len(T)):
        e=min(rate,s/dt) if T[i]>=lag else 0.0
        ra[i]=f*kabs*g; s-=dt*e; g+=dt*(e-kabs*g)
    cum=np.cumsum(ra)*dt; tot=cum[-1]; t=lambda fr:round(T[np.argmax(cum>=fr*tot)],1)
    return dict(tpk=round(T[np.argmax(ra)],1),t10=t(.1),t50=t(.5),t90=t(.9),f15=round(cum[int(15/dt)]/tot,2),f30=round(cum[int(30/dt)]/tot,2),f60=round(cum[int(60/dt)]/tot,2))
for D in [15,20]:
    for rate in [0.57,1.0]:
        print('zero-order emptying D=%d g rate=%.2f g/min'%(D,rate),zo(D,rate))
