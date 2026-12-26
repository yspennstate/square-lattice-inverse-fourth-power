"""Offline finite quadrature checks for CONTINUOUS_PLANE.
All variable spins use the common Mth roots of unity. Open edges have a
nondifferentiable angle factor. For fixed graph, uniform shifts of any
unanchored component preserve these factors, and averaging the
trigonometric polynomials in one rotation is exact for M > 2*|E|+1.
"""
import csv, itertools, math, os, sys
from pathlib import Path
import numpy as np
np.seterr(all='raise')

def product(a,b):
    if b.ndim==1:
        return np.einsum('ij,j->i',a,b,optimize=False)
    return np.einsum('ij,jk->ik',a,b,optimize=False)

def mean(w,x):
    return float(np.sum(w*x,dtype=np.longdouble))

# The order has no ties across the length classes.
X=np.array([[0,0],[1,0],[0,2],[2,2],[-2,1]],int)
N=3
edges=[(1,0),(0,2),(2,3),(4,0),(2,1),(1,4),(3,0)]
edges=sorted(edges,key=lambda e:max(abs(X[e[0]]-X[e[1]])))
m=len(edges)
alpha=np.array([.24,-.16,.35,-.29,.12,-.33,.41])
beta=np.array([.11,.33,-.24,.57,.08,.49,.22])
shape=np.array([.29,.34,.52,.26,.17,.27,.35])
omega=np.array([.13,.41,-1.2,.9,.36,-1.55,.33])
phi=np.array([1.,.74,.16,0.,0.])
pivot=np.array([.38,-1.1])
assert all(len(v)==m for v in (alpha,beta,shape,omega))

def speeds_and_groups(edges):
    t=[]; groups=[]; prev=[]; changes=[]
    for row in itertools.product((0,1),repeat=m):
        vel=phi.copy()
        comp=[{i} for i in range(len(X))]
        history=[]; change=[]
        for take,(x,y) in zip(row,edges):
            a,b=comp[x],comp[y]
            history.append(tuple(sorted(a)))
            old=vel.copy()
            if take and a!=b:
                val=0. if max(a|b)>=N else vel[y]
                both=a|b
                for u in both:
                    vel[u]=val
                    comp[u]=both
            change.append(vel-old)
        groups.append([tuple(sorted(g)) if max(g)<N else () for g in comp])
        t.append(vel); prev.append(history); changes.append(change)
    return np.array(t),groups,prev,np.array(changes)

def run(M,reverse,mode):
    assert M>2*m+1
    ts,groups,history,h=speeds_and_groups(edges)
    if reverse:
        # a fixed permutation applied to the whole data, including the order
        order=list(range(m))[::-1]
        ts,groups,history,h=speeds_and_groups([edges[i] for i in order])
    else:
        order=list(range(m))
    angles=np.indices((M,)*N).reshape(N,-1).T*(2*np.pi/M)
    angles=np.c_[angles,np.tile(pivot,(len(angles),1))]
    E=np.zeros((m,len(X)))
    for i,(x,y) in enumerate(edges):
        E[i,x]=1; E[i,y]=-1
    diff=product(angles,E.T)
    raw=diff-omega
    u=1+alpha*np.cos(raw)
    smooth=u*u
    neg_der=2*alpha*np.sin(raw)/u
    neg_dder=2*alpha*(np.cos(raw)+alpha)/u**2
    if mode=='cusp':
        res=shape*np.abs(np.sin((diff-beta)/2))**.5
    elif mode=='smooth':
        res=shape*(1+np.sin(diff+beta))/2
    elif mode=='tiny':
        res=.03*shape*(.15+np.abs(np.sin((diff-beta)/2)))
    else: raise ValueError(mode)
    rowwt=np.prod(smooth*(1+res),axis=1)
    rowwt/=rowwt.sum()
    prob=(res/(1+res))[:,order]
    graphwt=np.ones((len(rowwt),1))
    for i in range(m):
        pg=prob[:,i,None]
        graphwt=np.stack((graphwt*(1-pg),graphwt*pg),axis=2).reshape(len(rowwt),-1)
    assert np.max(abs(graphwt.sum(axis=1)-1))<2e-14
    df=product(ts,E.T)
    score=product(neg_der,df.T)
    curvature=product(neg_dder,(df*df).T)
    joint=graphwt*rowwt[:,None]
    av=lambda x:float(np.sum(joint*x))
    Z=np.sum(graphwt*score,axis=1)
    avgq=av(curvature); avgsq=av(score**2); zee=mean(rowwt,Z*Z)
    totalvar=av((score-Z[:,None])**2)
    vals=score.copy()
    doob=[]
    for i in range(m-1,-1,-1):
        p=prob[:,i,None]; off=vals[:,0::2]; on=vals[:,1::2]
        weight=joint.reshape(len(rowwt),2**i,-1).sum(axis=2)
        doob.append(float(np.sum(weight*p*(1-p)*(on-off)**2)))
        vals=(1-p)*off+p*on
    # Uniform conditional identities for each fixed component of the final graph
    worst=0.
    for v in range(len(X)):
        unit=np.zeros_like(ts)
        for g,gs in enumerate(groups):
            if gs[v]: unit[g,list(gs[v])]=1.
        jump=product(unit,E.T)
        q=product(neg_dder,(jump*jump).T)
        b=product(neg_der,jump.T)
        worst=max(worst,float(np.sum(abs(np.sum(joint*(q-b*b),axis=0)))))
    # A deliberate wrong-component control, differentiating a single site
    # regardless of open edges that leave it. The rough weight is then not constant.
    bug=max(abs(mean(rowwt,product(neg_dder,col**2)-product(neg_der,col)**2)) for col in E[:,:N].T)
    obs=np.sin(angles[:,0]-.4)
    ward1=av(np.cos(angles[:,0]-.4)[:,None]*ts[None,:,0])
    ward2=mean(rowwt,obs*Z)
    old=np.broadcast_to(phi,ts.shape).copy()
    costs=np.sum(neg_dder*product(E,phi)**2,axis=1)
    accounted=mean(rowwt,costs)
    for i in range(m):
        a=product(old,E.T)
        c=product(h[:,i,:],E.T)
        accounted+=av(product(neg_dder,(2*a*c+c*c).T))
        old+=h[:,i,:]
    err=max(abs(avgsq-avgq),abs(zee+totalvar-avgq),abs(sum(doob)-totalvar),
            abs(ward1-ward2),abs(accounted-avgq),worst,float(np.max(abs(vals[:,0]-Z))))
    assert np.isfinite([avgq,avgsq,zee,totalvar,ward1,ward2,worst,accounted,bug,*doob]).all()
    assert err<3e-11,err
    assert min(doob)>-1e-12 and totalvar>1e-5
    assert bug>1.e-5
    return dict(M=M,reverse=int(reverse),factor=mode,Q=avgq,S2=avgsq,Z2=zee,variance=totalvar,
                doob_sum=sum(doob),ward_left=ward1,ward_right=ward2,
                max_error=err,wrong_component=bug,**{'step'+str(i+1):v for i,v in enumerate(doob[::-1])})

if __name__=='__main__':
    rows=[]
    for M in (16,19,23):
        for flag in (False,True):
            for mode in ('smooth','cusp','tiny'):
                rows.append(run(M,flag,mode))
    print('cases',len(rows),'bonds',m,'graphs',2**m)
    print('max absolute discrepancy',max(r['max_error'] for r in rows))
    print('wrong control range',min(r['wrong_component'] for r in rows),max(r['wrong_component'] for r in rows))
    print('one case',rows[1])
    with Path('rotation_check.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
