import math
adults = {  # simglucose vpatient_params.csv: kabs, kmax, kmin, b, d
 '001':(0.08906,0.046122,0.0037927,0.70391,0.21057),'002':(0.021419,0.046859,0.0065141,0.62708,0.20388),
 '003':(0.16971,0.042043,0.0056532,0.86326,0.20675),'004':(0.080911,0.058161,0.00861298,0.637997,0.092496),
 '005':(0.039026,0.046023,0.0045175,0.7092,0.18486),'006':(0.58151,0.029515,0.014852,0.96206,0.1446),
 '007':(0.58034,0.032851,0.013232,0.93322,0.10058),'008':(0.14058,0.024009,0.0048009,0.81105,0.17117),
 '009':(0.21433,0.02187,0.0028379,0.76528,0.33742),'010':(0.17966,0.039728,0.0091182,0.83824,0.13833)}
miomm = ('T1D MI-OMM median',(0.0496,0.0295,0.00807,0.872,0.283))
def sim(p, D=50000., mult=1.0, eat_min=1.0, T=600, dt=0.05):
    kabs,kmax,kmin,b,d = p; kabs*=mult; kmax*=mult; kmin*=mult
    a=5/(2*D*(1-b)); be=5/(2*D*d)
    q1=q2=qg=0.; t=0.; cum=0.; ra=[]; c2=None; c4=None; c6=None
    rate=D/eat_min
    while t<T:
        inp = rate if t<eat_min else 0.
        qs=q1+q2
        ke = kmin+(kmax-kmin)/2*(math.tanh(a*(qs-b*D))-math.tanh(be*(qs-d*D))+2)
        ra_t = kabs*qg
        q1 += dt*(-kmax*q1+inp); q2 += dt*(-ke*q2+kmax*q1); qg += dt*(-kabs*qg+ke*q2)
        cum += dt*ra_t; t+=dt; ra.append((t,ra_t))
        if c2 is None and t>=120: c2=cum/D
        if c4 is None and t>=240: c4=cum/D
        if c6 is None and t>=360: c6=cum/D
    tp = max(ra,key=lambda x:x[1])[0]
    t50 = next(tt for tt,_ in [(x[0],0) for x in ra] if True) # placeholder
    # time to 50% absorbed
    cum=0.; t50=None
    for tt,r in ra:
        cum+=dt*r
        if t50 is None and cum>=0.5*D: t50=tt
    return tp,c2,c4,c6,t50
print('who mult tpeakRa frac2h frac4h frac6h t50')
for k,p in list(adults.items())+[miomm]:
    for m in (0.6,1.0,1.2):
        r=sim(p if k!='T1D MI-OMM median' else p, mult=m) if not isinstance(p,str) else None
        print(k,m,' '.join(f'{x:.2f}' if isinstance(x,float) else str(x) for x in r))
