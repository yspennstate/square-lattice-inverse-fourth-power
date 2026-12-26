"""Exact finite checks for the block argument. Standard library only.

The angular code uses Laurent constant terms, independently of the doubling
calculation in the manuscript.  Each field or interaction is a simple cosine.
We test the exact coefficients of the cross-multiplied inequality in all
independent, nonnegative edge variables.  No numerical integral is needed.
"""
from fractions import Fraction as Q
from itertools import product, combinations, combinations_with_replacement
from functools import lru_cache
from math import comb
from collections import Counter
import csv, json
from pathlib import Path

def profiles(label, n):
    if label=='point':
        return tuple(((Q(1,i+1),Q(1)),) for i in range(n))
    if label=='holes':
        return tuple(((0,Q(i+1,i+2)),(1,Q(1,i+2))) for i in range(n))
    if label=='skew':
        return tuple(((Q(1,8+i),Q(1,5)),(Q(1,2),Q(1,10)),(1,Q(7,10))) for i in range(n))
    if label=='sparse':
        return tuple(((0,Q(99,100)),(Q(1,2),Q(1,200)),(1,Q(1,200))) for i in range(n))
    raise ValueError(label)

def moment(law,i):
    return sum((pr*r**i for r,pr in law),Q(0))

@lru_cache(None)
def integral(n,powers):
    # E product cos(theta_x-theta_y)^k under uniform angles.
    # The powers include one copy of the observable if x and y differ.
    edges=list(combinations(range(n),2))
    a=Counter({(0,)*n:1})
    for (x,y),k in zip(edges,powers):
        if k:
            b=Counter()
            for i in range(k+1):
                for key,weight in a.items():
                    idx=list(key)
                    idx[x]+=2*i-k
                    idx[y]-=2*i-k
                    b[tuple(idx)]+=weight*comb(k,i)
            a=b
    return Q(a[(0,)*n],1<<sum(powers))

def test(n,order,label,scale):
    E=list(combinations(range(n),2))
    each=list(combinations_with_replacement(range(n),2))
    priors=profiles(label,n)
    fixed=tuple(((scale*moment(p,1),Q(1)),) for p in priors)
    assert all(moment(p,0)==1 for p in priors)
    moments=[[[moment(p,i) for i in range(order+3)] for p in pr] for pr in (priors,fixed)]
    @lru_cache(None)
    def value(copy,k,obs):
        deg=[0]*n
        for (x,y),power in zip(E,k):
            deg[x]+=power
            deg[y]+=power
        kk=list(k)
        if obs is not None:
            u,v=obs
            deg[u]+=1
            deg[v]+=1
            if u!=v:
                kk[E.index(obs)]+=1
        s=integral(n,tuple(kk))
        if s:
            for i,d in enumerate(deg):
                s*=moments[copy][i][d]
        return s
    ans=[]
    for total in range(order+1):
        seen=pos=neg=zero=0
        largest=Q(0)
        least=None
        for chosen in combinations_with_replacement(range(len(E)),total):
            p=tuple(chosen.count(j) for j in range(len(E)))
            sums=[Q(0)]*len(each)
            # p! times coefficients in N_random*Z_fixed - Z_random*N_fixed.
            for a in product(*(range(1+i) for i in p)):
                b=tuple(h-i for h,i in zip(p,a))
                factor=1
                for h,i in zip(p,a):
                    factor*=comb(h,i)
                zr=value(0,a,None)
                zf=value(1,b,None)
                if zr or zf:
                    for j,pair in enumerate(each):
                        sums[j]+=factor*(value(0,a,pair)*zf-zr*value(1,b,pair))
            for val in sums:
                seen+=1
                if val>0:
                    pos+=1
                    largest=max(largest,val)
                elif val==0:
                    zero+=1
                else:
                    neg+=1
                least=val if least is None else min(val,least)
        assert seen==comb(len(E)+total-1,total)*len(each)==pos+neg+zero
        ans.append([n,label,str(scale),total,seen,pos,zero,neg,str(least),str(largest)])
    return ans

def folding():
    rows=[]
    for N in (4,6,8,12,16,32,64,128,256,512):
        p=list(range(0,N,2))+list(range(N-1,0,-2))
        assert sorted(p)==list(range(N))
        for D in (1,3,8,16):
            count=bad=0
            best=Q(0)
            plain=Q(0)
            for i,j in combinations(range(N),2):
                k=min(j-i,N-j+i)
                bound=abs(p[i]-p[j])*D+(D-1)
                assert bound<=3*D*k
                if bound*best.denominator>best.numerator*D*k:
                    best=Q(bound,D*k)
                raw=(j-i)*D+(D-1)
                if raw>3*D*k:
                    bad+=1
                if raw*plain.denominator>plain.numerator*D*k:
                    plain=Q(raw,D*k)
                count+=1
            assert count==N*(N-1)//2
            rows.append([N,D,count,str(best),bad,str(plain)])
    return rows

def save(name,head,rows):
    with Path(name).open('w',newline='',encoding='ascii') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(head.split())
        w.writerows(rows)

if __name__=='__main__':
    good=[]
    for n,order in [(3,10),(4,6)]:
        for label in ['point','holes','skew','sparse']:
            good.extend(test(n,order,label,Q(1,2)))
    # An invalid recommendation must fail. It gives a negative diagonal
    # lower bound comparison at order zero for deterministic radii.
    wrong=test(3,5,'point',Q(3,2))
    assert not any(row[7] for row in good)
    assert wrong[0][7]==3 and wrong[1][7]>0
    print('valid tests', [sum(r[j] for r in good) for j in (4,5,6,7)])
    print('wrong factor', [sum(r[j] for r in wrong) for j in (4,5,6,7)])
    save('block_comparison.csv','vertices prior factor degree checked positive zero negative least greatest',good+wrong)
    geo=folding()
    assert sum(r[4] for r in geo)>0
    print('geometry',len(geo),'pairs',sum(r[2] for r in geo),'wrong failures',sum(r[4] for r in geo),'max',max(Q(r[3]) for r in geo))
    save('fold_geometry.csv','torus_side block_side pairs max_ratio plain_failures plain_ratio',geo)
