from base import *
from jax.experimental import enable_x64
N=160
scale=338000.
eta=2e-6
temp=.01
prior=500.
keep=.95
names=['sgHMC','EKI','Dropout','SGLD','pSGLD']
def batch(k):
    keys=jr.split(k,5)
    def draw(i,n,d):return jr.randint(keys[i],(n,),0,d)
    return (draw(0,32,500),draw(1,32,500),draw(2,5000,50500),(draw(3,32,500),draw(4,625,1250000)))
def chain(name):
    @jax.jit
    def solve(center,ds,seed):
        def step(state,i):
            x,v,r=state
            ids=batch(jr.fold_in(jr.PRNGKey(11+seed),i))
            k=jr.fold_in(jr.PRNGKey((2000 if name=='Dropout' else 1000)+seed),i)
            mask=jr.bernoulli(k,keep,(500,100))/keep if name=='Dropout' else 1.
            g=jax.grad(lambda th:energy(errors(th,ds,ids,mask,True)))(x)
            if name=='Dropout':
                v=.9*v+.1*g;r=.999*r+.001*g*g
                x=x-1e-5*(v/(1.-.9**(i+1)))/(j.sqrt(r/(1.-.999**(i+1)))+1e-8)
                return (x,v,r),j.array(0.)
            g=g*scale
            norm=j.linalg.norm(g)
            g=g*j.minimum(1.,300./norm)+prior*(x-center)
            noise=jr.normal(k,x.shape)
            if name=='sgHMC':
                v=.9*v-eta*g+j.sqrt(2*eta*(.1-.05*eta)*temp)*noise
                x=x+v
            else:
                h=eta/(1.+i/1000.)**.35
                M=1.
                if name=='pSGLD':
                    v=.99*v+.01*g*g
                    M=1/(j.sqrt(v)+.1)
                x=x-h*M*g+j.sqrt(2*h*temp*M)*noise
            return (x,v,r),norm
        state=(center,j.zeros_like(center),j.zeros_like(center))
        if name=='Dropout':
            (x,_,_),_=jax.lax.scan(step,state,j.arange(2400))
            masks=jr.bernoulli(jr.PRNGKey(3000+seed),keep,(N,100))/keep
            return j.broadcast_to(x,(N,len(x))),masks,j.zeros(2)
        state,pre=jax.lax.scan(step,state,j.arange(800))
        def ten(state,k):
            state,norms=jax.lax.scan(step,state,800+k*10+j.arange(10))
            return state,(state[0],norms)
        _,(arr,ns)=jax.lax.scan(ten,state,j.arange(N))
        norms=j.concatenate([pre,ns.ravel()])
        return arr,j.ones((N,100)),j.stack([norms.min(),(norms>300).mean()])
    return solve
gamma=15*temp/(2*scale)
def obs(th,ds,ids):
    d,k,i,r=errors(th,ds,ids,cart=True)
    def vector(e,w):return e.ravel()*j.sqrt(w/e.size)
    return j.concatenate([vector(d,10.),vector(k,10./rmse(k)),vector(i,100./rmse(i)),vector(r,1./rmse(r))])
@jax.jit
def forward(x,ds,key):
    ids=batch(key)
    return jax.lax.map(lambda a:jax.vmap(obs,(0,None,None))(a,ds,ids),x.reshape(10,16,-1)).reshape(N,-1)
@jax.jit
def update(x,f,z):
    x=x.astype('float64');f=f.astype('float64');z=z.astype('float64')
    a=x-x.mean(0);b=f-f.mean(0)
    H=b@b.T+(N-1)*gamma*j.eye(N)
    rhs=b@(j.sqrt(gamma)*z-f).T
    C=jax.scipy.linalg.solve(H,rhs,assume_a='pos')
    return (x+C.T@a).astype('float32'),j.linalg.norm(H@C-rhs)/j.linalg.norm(rhs)
def eki(center,ds,seed):
    key=jr.PRNGKey(4000+seed)
    x=center+j.sqrt(temp/prior)*jr.normal(key,(N,len(center)))
    logs=[]
    for i in range(15):
        f=forward(x,ds,jr.fold_in(jr.PRNGKey(11+seed),i))
        z=jr.normal(jr.fold_in(key,i),f.shape)
        with enable_x64():
            x,err=update(x,f,z)
        logs.append(err)
    return x,j.ones((N,100)),j.stack([j.max(j.stack(logs)),j.mean(j.sum(f*f,1))])
def predict(th,m,u0,feat):
    b,t=unpack(th)
    return ((branch(b,u0,feat)*m)@trunk(t,Ytest).T).reshape(len(u0),101,101).transpose(0,2,1)
@jax.jit
def evaluate(x,m,u0,f):
    p=jax.lax.map(lambda a:jax.vmap(predict,(0,0,None,None))(*a,u0,f),(x.reshape(10,16,-1),m.reshape(10,16,100))).reshape(N,len(u0),101,101)
    mu=p.mean(0)
    return mu,j.sqrt(((p-mu)**2).mean(0))
def main(combos):
    fns={n:chain(n) if n!='EKI' else eki for n in names}
    test=j.asarray(np.load('test.npy')[:100,0])
    c=combos[0]
    ds=dataset(c-1)
    center=j.asarray(np.load(f'runs/student{c}.npz')['theta'])
    ids=batch(jr.PRNGKey(90))
    E=energy(errors(center,ds,ids,cart=True));y=obs(center,ds,ids)
    print('EKI energy',float(E),float(y@y))
    assert np.isclose(E,y@y,rtol=1e-4)
    # Compile before timing. Warm-up outputs discarded.
    for name,fun in fns.items():
        t=now()
        x,m,d=jax.block_until_ready(fun(center,ds,9))
        mu,sd=jax.block_until_ready(evaluate(x,m,test,ds[0]))
        print('warm',name,now()-t,d)
    for seed in range(4):
        for c in combos:
            ds=dataset(c-1)
            center=j.asarray(np.load(f'runs/student{c}.npz')['theta'])
            jax.block_until_ready((ds,center))
            order=(c+seed)%5
            for name in names[order:]+names[:order]:
                dest=f'runs/c{c}_{name}_{seed}.npz'
                if os.path.exists(dest):continue
                t=now()
                x,m,d=jax.block_until_ready(fns[name](center,ds,seed))
                dt=now()-t
                times=[]
                for rep in range(3):
                    t=now()
                    mu,sd=jax.block_until_ready(evaluate(x,m,test,ds[0]))
                    times.append(now()-t)
                mu,sd,d=map(np.asarray,(mu,sd,d))
                assert np.isfinite(mu).all() and np.isfinite(sd).all() and np.isfinite(d).all()
                if name=='EKI':assert d[0]<1e-5
                print(c,seed,name,round(dt,4),round(np.median(times),5),d,sd.mean())
                np.savez(dest+'.tmp.npz',mu=mu,sd=sd,seconds=dt,pred=times,diagnostics=d)
                os.replace(dest+'.tmp.npz',dest)
    print('DONE')
if __name__=='__main__': main(list(map(int,sys.argv[1:])))
