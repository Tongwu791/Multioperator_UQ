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
    def solve(center,ds,seed,factor):
        temp=.01*factor
        keep=19./(19.+factor)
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
def update(x,f,z,gamma):
    x=x.astype('float64');f=f.astype('float64');z=z.astype('float64')
    a=x-x.mean(0);b=f-f.mean(0)
    H=b@b.T+(N-1)*gamma*j.eye(N)
    rhs=b@(j.sqrt(gamma)*z-f).T
    C=jax.scipy.linalg.solve(H,rhs,assume_a='pos')
    return (x+C.T@a).astype('float32'),j.linalg.norm(H@C-rhs)/j.linalg.norm(rhs)
def eki(center,ds,seed,factor):
    temp=.01*factor
    gamma=15*temp/(2*scale)
    key=jr.PRNGKey(4000+seed)
    x=center+j.sqrt(temp/prior)*jr.normal(key,(N,len(center)))
    logs=[]
    for i in range(15):
        f=forward(x,ds,jr.fold_in(jr.PRNGKey(11+seed),i))
        z=jr.normal(jr.fold_in(key,i),f.shape)
        with enable_x64():
            x,err=update(x,f,z,gamma)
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
from pathlib import Path
root=Path(__file__).resolve().parent
seeds=j.arange(4)
def getdata(p):
    path=root/f'n{p}' if p else root.parent
    tr=np.load(path/'train.npy')
    assert np.array_equal(tr[:,0],np.load(root.parent/'train.npy')[:,0])
    fp,bp,tp=pickle.load(open(path/'teacher_extrap_params.pkl','rb'))['sparse_26']
    ff=fnet(fp,F[::500]); BB=a.b_apply(bp,u); TT=a.t_apply(tp,a.trunk_feat(*Y.T))
    targets=j.asarray(tr.transpose(0,2,1).reshape(9,500,-1))
    def loadone(c):
        ds=ff[c-1],co[c-1],targets[c-1],(BB*ff[c-1])@TT.T
        theta=j.asarray(np.load(path/'runs'/f'student{c}.npz')['theta'])
        return theta,ds
    return loadone
def makefunc(n):
    fn=eki if n=='EKI' else chain(n)
    def many(center,ds,k):
        return jax.tree_util.tree_map(lambda *args:j.stack(args),*[fn(center,ds,i,k) for i in range(4)])
    return many
test=j.asarray(np.load('test.npy')[:100,0])
def call(fn,theta,ds,k):
    jax.block_until_ready((theta,ds,test))
    t=now()
    x,m,d=jax.block_until_ready(fn(theta,ds,k))
    dt=now()-t
    preds=[]
    for i in range(4):
        mu,sd=evaluate(x[i],m[i],test,ds[0])
        preds.append(tuple(map(np.asarray,(mu,sd,d[i]))))
    return preds,dt
def go(group):
    print('start',jax.devices(),group)
    center,ds=getdata(0)(1)
    fns={}
    loaded={}
    # Paired sgHMC controls first. GPU work is distributed by atomic claim.
    for methods in (['sgHMC','fixed'],['EKI','Dropout','SGLD','pSGLD']):
        for name in methods:
            if name=='fixed':
                fns[name]=fns['sgHMC']
                continue
            fn=makefunc(name)
            fns[name]=fn
            pp,dt=call(fn,center,ds,1.)
            diffs=[]
            for i,row in enumerate(pp):
                old=np.load(root.parent/f'runs/c1_{name}_{i}.npz')
                diffs.append([abs(row[k]-old[key]).max() for k,key in enumerate(['mu','sd'])])
            print('clean replay',name,dt,np.max(diffs,axis=0))
            assert np.isfinite(diffs).all()
        for c in range(1,10):
            for p in [10,1,5]:
                for name in methods:
                    dest=root/f'n{p}/runs/c{c}_{name}.npz'
                    if dest.exists():continue
                    lock=dest.with_suffix('.claim')
                    try:lock.mkdir()
                    except FileExistsError:continue
                    try:
                        if dest.exists():continue
                        if p not in loaded:loaded[p]=getdata(p)
                        src=root/f'n{p}/runs/student{c}.npz'
                        while not src.exists():time.sleep(2)
                        th,data=loaded[p](c)
                        k=1. if name=='fixed' else 1.+(p/5.)**2
                        pp,dt=call(fns[name],th,data,k)
                        mu,sd,d=[np.stack(t) for t in zip(*pp)]
                        assert np.isfinite(mu).all() and np.isfinite(sd).all() and np.isfinite(d).all()
                        if name=='EKI': assert np.max(d[:,0])<1e-5
                        print(p,c,name,k,round(dt,3),sd.mean(),d[0])
                        np.savez(str(dest)+'.tmp.npz',mu=mu,sd=sd,diagnostics=d,seconds=dt,k=k)
                        os.replace(str(dest)+'.tmp.npz',dest)
                    finally:lock.rmdir()
        print('completed worker group',methods)
    print('UQ_DONE')
if __name__=='__main__':go(int(os.environ['GPU']))
