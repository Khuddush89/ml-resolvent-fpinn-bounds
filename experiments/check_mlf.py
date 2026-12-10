import numpy as np, mpmath as mp
from mlf import *
from scipy.integrate import quad
rng=np.random.default_rng(0)
# 1) E_{1/2}(-x) = exp(x^2) erfc(x)
x=np.linspace(0,3,31)
from scipy.special import erfcx
print('E1/2 series err', np.max(np.abs(ml(.5,1,-x)-erfcx(x))))
print('E1/2 laplace err', np.max(np.abs(ml_neg_laplace(.5,x)-erfcx(x))))
xx=np.array([0.3,2.,10.,50.])
print('laplace vs mp a=.3', ml_neg_laplace(.3,xx[:2]), ml_mp(.3,1,-xx[:2]))
# 2) P' = K, Q' = P numerically; lam*P = E-1
for a in (.3,.5,.9):
  for lam in (-1.,0.,.5):
    t=0.37
    dP=(P(a,lam,t+1e-6)-P(a,lam,t-1e-6))/2e-6
    dQ=(Q(a,lam,t+1e-6)-Q(a,lam,t-1e-6))/2e-6
    print(a,lam,abs(dP-K(a,lam,t)),abs(dQ-P(a,lam,t)), abs(lam*P(a,lam,t)-(E(a,lam,t)-1)))
# 3) conv_pl exact for linear g against quad
a,lam=.4,-1.;h=1/50;tt=np.arange(51)*h;g=np.cos(3*tt)
J=conv_pl_uniform(a,lam,h,g)
gi=lambda s: np.interp(s,tt,g)
# y=(1-s)^a removes the singularity; include the transformed spline knots.
ref=quad(lambda y: ml(a,a,lam*y)*gi(1-y**(1/a))/a,0,1,
         points=sorted((1-tt[1:-1])**a),limit=400,epsabs=1e-12)[0]
assert abs(J[-1]-ref)<1e-11
print('product integration error',abs(J[-1]-ref))
z=4.954732462444574
assert abs(ml(.3,1,z)/ml_mp(.3,1,z)-1)<1e-12
# 4) L1 sharp constant: v=t^2
for a in (.3,.5,.7,.9):
  for N in (10,100,1000):
    h=1/N;t=np.arange(N+1)*h
    err=np.abs(l1_caputo(a,h,t**2)[1:]-caputo_power(a,2,t[1:]))
    print(a,N, err.max()/(2*h**(2-a)), l1_cn(a,N), l1_sharp_constant(a), err[-1]/(2*h**(2-a)))
    assert abs(err.max()/(2*h**(2-a))-l1_cn(a,N))<1e-9

# 5) High-n cancellation-free check for l1_cn
for a in (0.1, 0.3, 0.5, 0.9):
  c_val = l1_cn(a, 10000)
  assert 0.0 < c_val < l1_sharp_constant(a)
print('high-n l1_cn check passed')
