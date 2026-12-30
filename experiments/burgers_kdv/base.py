import os,sys,time,pickle,json
from time import perf_counter as now
import numpy as np
import jax,jax.numpy as j,jax.random as jr
from jax.flatten_util import ravel_pytree
from jax.example_libraries import optimizers
import teacher
jax.config.update("jax_default_matmul_precision","highest")
os.environ.update(VAR='5',T_STUD='2')
a=teacher.extract('ablation_variants.py','if __name__ ==')
theta0,unpack=ravel_pytree(a.params0)
F,U,S=teacher.data()
u=U[:500]
Y=a.make_grid(.5); Ytest=a.make_grid(2)
fp,bp,tp=pickle.load(open('teacher_extrap_params.pkl','rb'))['sparse_26']
fnet=a.modified_MLP(a.F_LAYERS)[1]
features=fnet(fp,F[::500])
K=a.b_apply(bp,u); TT=a.t_apply(tp,a.trunk_feat(*Y.T))
co=j.asarray(np.load('combos.npy'))
rng=np.random.RandomState(0)
coords=j.asarray(np.c_[rng.uniform(0,2,1250000),rng.uniform(0,1,1250000)])
def dataset(c):
    return features[c],co[c],S[c*500:c*500+500],(K*features[c])@TT.T
def branch(b,u,f):
    return a.b_apply(b,u)*f
def trunk(p,y):
    return a.t_apply(p,a.trunk_feat(*y.T))
def jet(p,y):
    # [value, dt, dx, dxx, dxxx] propagated through the gated trunk.
    t,x=y.T
    h=2*j.pi; q=j.sin(h*x);r=j.cos(h*x);o=j.zeros_like(t)
    stack=lambda *xs:j.stack(xs,-1)
    X=j.stack([stack(t,q,r),stack(o+1,o,o),stack(o,h*r,-h*q),stack(o,-h**2*q,-h**2*r),stack(o,-h**3*r,h**3*q)])
    def act(X,w,b):
        v,t,x,xx,xxx=X@w
        a=j.tanh(v+b);f=1-a*a;g=-2*a*f
        return j.stack([a,f*t,f*x,f*xx+g*x*x,f*xxx+3*g*x*xx+(6*a*a-2)*f*x**3])
    layers,w,b,w2,b2=p
    V=act(X,w2,b2); d,dt,dx,dxx,dxxx=act(X,w,b)-V
    for w,b in layers[:-1]:
        a,t,x,xx,xxx=act(X,w,b)
        X=V+j.stack([a*d,t*d+a*dt,x*d+a*dx,xx*d+2*x*dx+a*dxx,xxx*d+3*xx*dx+3*x*dxx+a*dxxx])
    w,b=layers[-1]
    return (X@w).at[0].add(b)
def pde(z,c):
    v,t,x,xx,xxx=z
    return t+v*x-c[0]*xx+c[1]*xxx
def rmse(x):return j.sqrt(j.mean(x*x)+1e-20)
def errors(th,ds,ids,mask=1.,cart=False):
    f,c,s,kd=ds
    i,l,m,r=ids
    bp,tp=unpack(th)
    B=branch(bp,u,f)*mask
    T=trunk(tp,Y)
    e1=B[i]@T.reshape(101,101,100)[::4,::4].reshape(-1,100).T-s[i]
    e2=B[l]@T.T-kd[l]
    e3=j.sum(B[m//101]*T[(m%101)*101],axis=1)-u.reshape(-1)[m]
    if cart:
        rows,points=r
        z=B[rows]@jet(tp,coords[points]).transpose(0,2,1)
    else:
        z=j.sum(jet(tp,coords[r])*B[r//2500][None],axis=-1)
    return e1,e2,e3,pde(z,c)
def energy(es):
    d,k,i,r=es
    return 10*j.mean(d*d)+10*rmse(k)+100*rmse(i)+rmse(r)
def warm(th,ds,idx):
    bp,tp=unpack(th)
    return rmse(branch(bp,u[idx],ds[0])@trunk(tp,Y).T-ds[3][idx])
def check():
    y=coords[:12]
    z=j.sum(jet(unpack(theta0)[1],y)*branch(unpack(theta0)[0],u[:12],features[0])[None],axis=-1)
    ref=jax.jit(jax.vmap(a.residual,(None,0,0,0)))(a.params0,u[:12],*y.T)
    dif=float(abs(pde(z,co[0])-ref).max())
    print('nparam',len(theta0),'PDE max delta',dif,'scale',float(abs(ref).max()))
    assert j.allclose(pde(z,co[0]),ref,rtol=1e-4,atol=1e-5)
