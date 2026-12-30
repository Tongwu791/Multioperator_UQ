from base import *
from likelihood import student_loss,sigma
p=int(sys.argv[1]);sig=sigma(p,'student')
print('student sigma',sig)

oi,ou,gp=optimizers.adam(optimizers.exponential_decay(1e-3,2000,.9))
def run(warmup):
    @jax.jit
    def step(opt,start,ds,ids):
        def one(opt,args):
            i,b=args
            if warmup:fun=lambda x:warm(x,ds,b)
            else:fun=lambda x:student_loss(errors(x,ds,b),sig)
            loss,g=jax.value_and_grad(fun)(gp(opt))
            return ou(i,g,opt),loss
        return jax.lax.scan(one,opt,(start+j.arange(100),ids))
    return step
w=run(True);mix=run(False)
if __name__=='__main__':
    print('startup',jax.devices());check()
    def choices(seed,num,width,n=5000):
        return j.asarray(np.random.RandomState(seed).choice(num,(n,width)).astype('i'))
    ki=choices(777,500,32,10000)
    mid=(ki[:5000],ki[5000:],choices(6666,50500,5000),choices(6666,1250000,20000))
    def slice_(i):return tuple(x[i:i+100] for x in mid)
    ds=dataset(0)
    t=now()
    for fn,b in [(w,ki[:100]),(mix,slice_(0))]:
        jax.block_until_ready(fn(oi(theta0),0,ds,b))
        print('warm',now()-t)
    for combo in range(1,10):
        ds=dataset(combo-1); opt=oi(theta0);jax.block_until_ready((ds,opt))
        t=now();hist=[]
        for i in range(0,10000,100):
            opt,L=w(opt,i,ds,ki[i:i+100]) if i<5000 else mix(opt,i,ds,slice_(i-5000))
            hist.append(float(L.mean()))
            if (i+100)%2500==0: print(combo,i+100,hist[-1],now()-t)
        dt=now()-t
        th=np.asarray(gp(opt))
        assert np.isfinite(th).all()
        np.savez(f'runs/student{combo}.npz',theta=th,seconds=dt,hist=hist)
