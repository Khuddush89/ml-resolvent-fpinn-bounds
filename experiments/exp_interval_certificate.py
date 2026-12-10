"""Experiment E4: fixed-feature fPINN with lambda=1/2, trained by
linear least squares, and a fully rigorous interval-arithmetic enclosure of its terminal error
(Theorem on the exact finite-sample range).  Output: results/certificates.csv, weights.csv,
figures/validation.pdf."""
from pathlib import Path
from functools import lru_cache
import csv
import math
import numpy as np
from scipy.special import gamma
from mpmath import iv
from common import plt

ROOT = Path(__file__).resolve().parent.parent
iv.dps = 35
I = iv.mpf
LAM = 0.5
ORDERS = (0.25, 0.5, 0.75)
COUNTS = (8, 16, 32, 64, 128)
KNOTS = np.arange(4) / 4
DEGREES = (2, 3, 3, 3, 3)
SHIFTS = (0, *KNOTS)
# The source is prescribed by its four generalized-power coefficients.
def action(k, z, a):
    return gamma(k+1)/gamma(k+1-a)*z**(k-a)-LAM*z**k

def fit(a):
    t = (np.arange(32)+0.5)/32
    design = np.column_stack([action(k,np.maximum(t-b,0),a)
                              for k,b in zip(DEGREES, SHIFTS)])
    forcing = action(2,t,a)+action(4,t,a)
    w = np.linalg.lstsq(design,forcing,rcond=None)[0]
    return [f"{v:.10f}" for v in w]

def terms(weights):
    # Collect identical powers in D^a v-lambda*v-f before interval evaluation.
    return [(I(weights[0])-1,2,0), *[(I(w),3,b) for w,b in zip(weights[1:],KNOTS)],
            (I(-1),4,0)]

@lru_cache(None)
def multiplier(k,a):
    return iv.gamma(k+1)/iv.gamma(k+1-I(a))

def residual(x,coeff,a,derivative=False):
    total = I(0)
    for w,k,b in coeff:
        z = x-b
        z = I([max(I(0),z.a),max(I(0),z.b)])
        p = k-I(a)
        if derivative:
            total += w*(multiplier(k,a)*p*z**(p-1)-LAM*k*z**(k-1))
        else:
            total += w*(multiplier(k,a)*z**p-LAM*z**k)
    return total

@lru_cache(None)
def series(a,d):
    return [I(LAM)**k/iv.gamma(1+d+(k+1)*I(a)) for k in range(44)]

def primitive(x,a,d):
    # d=0 gives the kernel mass, d=1 its first primitive.
    if x.b==0:
        return I(0)
    coeff=series(a,d)
    y=x**I(a)
    acc=I(0)
    for c in reversed(coeff[:40]):
        acc=acc*y+c
    tail=I([0,(sum(coeff[40:])*I(16)/15).b])
    return x**(I(a)+d)*(acc+tail)

def outside(x,side,scale=10**10):
    end=float(x.a if side<0 else x.b)
    return (math.floor(np.nextafter(end,-np.inf)*scale)-1 if side<0
            else math.ceil(np.nextafter(end,np.inf)*scale)+1)/scale

def certify(a,w,n):
    coeff=terms(w)
    grid=[I(j)/n for j in range(n+1)]
    vals=[residual(t,coeff,a) for t in grid]
    q=[primitive(1-t,a,1) for t in grid]
    mass=primitive(I(1),a,0)
    lower=upper=vals[0]*mass
    cap=I(0)
    for j in range(n):
        left,right=grid[j:j+2]
        y,z=vals[j:j+2]
        pieces=[I([(left+I(k)/(8*n)).a,(left+I(k+1)/(8*n)).b]) for k in range(8)]
        slope=max(abs(residual(piece,coeff,a,True)).b for piece in pieces)+I('1e-14')
        cell_cap=(max(abs(y).b,abs(z).b)+slope/(2*n)).b
        cap=max(cap,cell_cap)
        up=(left+right+(z-y)/slope)/2
        down=(left+right-(z-y)/slope)/2
        assert up.a>=left.b and up.b<=right.a and down.a>=left.b and down.b<=right.a
        upper+=slope*(q[j]-2*primitive(1-up,a,1)+q[j+1])
        lower-=slope*(q[j]-2*primitive(1-down,a,1)+q[j+1])
    error=sum(v*I(1-b)**k for v,k,b in coeff)
    assert lower.b<=error.a and error.b<=upper.a
    return [outside(lower,-1), outside(upper,1),float(error.mid),outside(cap*mass,1)]

def profile(t,a,w):
    return sum(float(v.mid)*action(k,np.maximum(t-b,0),a) for v,k,b in terms(w))

def main():
    rows=[]
    weights=[]
    for a in ORDERS:
        w=fit(a)
        weights.append([a,*w])
        for n in COUNTS:
            rows.append([a,n,*certify(a,w,n)])
    for filename,header,data in [('certificates',['alpha','cells','lower','upper','terminal_error','uniform_abs_bound'],rows),
                                 ('weights',['alpha','quadratic','cubic0','cubic1','cubic2','cubic3'],weights)]:
        with (ROOT/'results'/f'{filename}.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(header);writer.writerows(data)
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.8),layout='constrained')
    t=np.linspace(0,1,1001)
    for a in ORDERS:
        v=np.array([row for row in rows if row[0]==a])
        axes[0].plot(t,profile(t,a,fit(a)),label=fr'$\alpha={a}$')
        axes[1].loglog(v[:,1],v[:,3]-v[:,2],marker='o',label=fr'$\alpha={a}$')
    axes[0].axhline(0,color='0.65',lw=.7)
    axes[0].set(xlabel='Time',ylabel='Signed residual')
    axes[1].set(xlabel='Validation cells',ylabel='Terminal interval width',xticks=COUNTS,
                xticklabels=list(map(str,COUNTS)))
    for ax in axes:ax.legend(frameon=False,fontsize=8)
    fig.savefig(ROOT/'figures'/'validation.pdf')
if __name__=='__main__':main()
