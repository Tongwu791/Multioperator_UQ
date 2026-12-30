from uq import *
from pathlib import Path
root=Path(__file__).resolve().parent
from likelihood import obs, sigma,student_loss
def loc(p):
    return root/(f'n{p}' if p>=0 else f'f{-p}')
def loader(p):
    path=loc(p)
    tr=np.load(path/'train.npy'); assert np.array_equal(tr[:,0],np.load(root.parent/'train.npy')[:,0])
    params=pickle.load(open(path/'teacher_extrap_params.pkl','rb'))['sparse_26']
    fp,bp,tp=params
    ff=fnet(fp,F[::500]); BB=a.b_apply(bp,u); TT=trunk(tp,Y)
    targets=j.asarray(tr.transpose(0,2,1).reshape(9,500,-1))
    def one(c):
        if not c:return ravel_pytree(params)[0],targets.reshape(4500,-1)
        ds=ff[c-1],co[c-1],targets[c-1],(BB*ff[c-1])@TT.T
        theta=j.asarray(np.load(path/'runs'/f'student{c}.npz')['theta'])
        return theta,ds
    return one
_,tunpack=ravel_pytree((fp,bp,tp))
yt=a.make_grid(.5,26)
xtest=j.asarray(np.load('test.npy')[:100,0])
def teaching(th,ds,key,w):
    i=jr.randint(key,(32,),0,4500)
    fp,bp,tp=tunpack(th)
    B=a.b_apply(bp,U[i])*fnet(fp,F[i])
    return obs(B@trunk(tp,yt).T-ds[i],w,'teacher')
def student(th,ds,key,w):
    d,k,i,r=errors(th,ds,batch(key),cart=True)
    return student_loss((d,k,i,r),w)
def sampler(teacher):
    loss=teaching if teacher else student
    ss=4500*676. if teacher else 500*676.
    @jax.jit
    def solve(center,ds,seed,w):
        def step(state,i):
            x,v=state
            key=jr.fold_in(jr.PRNGKey(11+seed),i)
            k=jr.fold_in(jr.PRNGKey(1000+seed),i)
            g=jax.grad(loss)(x,ds,key,w)*ss
            norm=j.linalg.norm(g)
            g=g*j.minimum(1.,300./norm)+prior*(x-center)
            v=.9*v-eta*g+j.sqrt(2*eta*(.1-.05*eta)*temp)*jr.normal(k,x.shape)
            return (x+v,v),norm
        state,pre=jax.lax.scan(step,(center,j.zeros_like(center)),j.arange(800))
        def ten(state,k):
            state,norms=jax.lax.scan(step,state,800+k*10+j.arange(10))
            return state,(state[0],norms)
        _,(arr,ns)=jax.lax.scan(ten,state,j.arange(N))
        norms=j.concatenate([pre,ns.ravel()])
        return arr,j.stack([norms.min(),(norms>300).mean(),norms.mean()])
    return solve
def tpred(x,f):
    fp,bp,tp=tunpack(x)
    return (branch(bp,xtest,fnet(fp,f[None]))@trunk(tp,Ytest).T).reshape(100,101,101).transpose(0,2,1)
@jax.jit
def teval(x,f):
    p=jax.lax.map(lambda a:jax.vmap(tpred,(0,None))(a,f),x.reshape(10,16,-1)).reshape(N,100,101,101)
    mu=p.mean(0)
    return mu,j.sqrt(((p-mu)**2).mean(0))
def run():
    group=int(os.environ['GPU'])
    isteacher=(sys.argv[1]=='teacher')
    fn=sampler(isteacher)
    ps=list(map(int,sys.argv[2:]))
    print('start',group,isteacher,jax.devices(),ps)
    tasks=[(p,c) for p in ps for c in ([0] if isteacher else range(1,10))]
    loaded={}
    for p,c in tasks:
        m='matched' if p>=0 else 'control'
        model='teacher' if isteacher else 'student'
        w=sigma(p if p>=0 else 1,model)
        fnbase=f'{model}_{abs(p)}_{c}_{m}'
        dest=root/'pred'/(fnbase+'.npz')
        if dest.exists():continue
        lock=dest.with_suffix('.claim')
        try:lock.mkdir()
        except FileExistsError:continue
        try:
            if dest.exists():continue
            if p not in loaded:loaded[p]=loader(p)
            th,ds=loaded[p](c)
            t=now();mus=[];sds=[];diags=[]
            for seed in range(4):
                x,d=fn(th,ds,seed,w)
                if isteacher:
                    parts=[teval(x,f) for f in F[::500]]
                    mu,sd=[np.stack([np.asarray(v) for v in vs]) for vs in zip(*parts)]
                else:
                    mu,sd=evaluate(x,j.ones((N,100)),xtest,ds[0])
                mus.append(np.asarray(mu));sds.append(np.asarray(sd));diags.append(np.asarray(d))
            assert np.isfinite(mus).all() and np.isfinite(sds).all() and np.isfinite(diags).all()
            print(fnbase,'w',w,'s',round(now()-t,2),'diag',diags[0], 'mean sd',np.mean(sds))
            np.savez(str(dest)+'.tmp.npz',mu=mus,sd=sds,diagnostics=diags,sigma=w)
            os.replace(str(dest)+'.tmp.npz',dest)
        finally:lock.rmdir()
    print('DONE')
if __name__=='__main__':run()
