# /// script
# dependencies = ["numpy"]
# ///
import numpy as np
dt=0.05; T=np.arange(0,600,dt)
def gut(D,kmax,kmin,kabs,b,c,f=0.9,bolus=True):
    a=5/(2*D*(1-b)); be=5/(2*D*c)
    s1,s2,g=D,0.0,0.0; ra=np.zeros_like(T)
    for i in range(len(T)):
        q=s1+s2
        ke=kmin+(kmax-kmin)/2*(np.tanh(a*(q-b*D))-np.tanh(be*(q-c*D))+2)
        ra[i]=f*kabs*g
        s1,s2,g=s1+dt*(-kmax*s1), s2+dt*(kmax*s1-ke*s2), g+dt*(ke*s2-kabs*g)
    cum=np.cumsum(ra)*dt; tot=cum[-1]
    t=lambda fr:T[np.argmax(cum>=fr*tot)]
    first=T[np.argmax(ra>=0.1*ra.max())]
    return dict(t10pk=round(first,1),tpk=round(T[np.argmax(ra)],1),t10=t(0.1),t50=t(0.5),t90=t(0.9),f15=round(cum[int(15/dt)]/tot,3),f30=round(cum[int(30/dt)]/tot,3),f60=round(cum[int(60/dt)]/tot,3))
OG=dict(kmax=0.045,kmin=0.013,kabs=0.205,b=0.85,c=0.25)
ME=dict(kmax=0.054,kmin=0.006,kabs=0.071,b=0.69,c=0.17)
for D in [15,20,75]:
    print('OGTT params D=%dg'%D,gut(D,**OG))
for D in [15,50,75]:
    print('MEAL params D=%dg'%D,gut(D,**ME))
# linear emptying at kmax (small dose, hypoglycaemia-accelerated emptying)
print('OGTT kabs, kempt=kmax const D=15', gut(15,0.045,0.045,0.205,0.85,0.25))
print('OGTT, kmax x1.75 (Schvarcz half-emptying 48.5->27.6 min) D=15', gut(15,0.045*1.75,0.013*1.75,0.205,0.85,0.25))
