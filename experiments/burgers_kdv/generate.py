import sys,time,numpy as np,jax
jax.config.update("jax_enable_x64",True)
import jax.numpy as j
from pathlib import Path
C=np.array([(a,b) for a in (.01,.02,.03) for b in (.0001,.0004,.0009)])
x=np.linspace(0,1,101)
def inputs():
    r=np.random.default_rng(20261230)
    k=2*np.pi*np.arange(1,2049)
    s=np.sqrt(2.)*625/(k**2+25)**2
    u=sum((r.normal(size=(1200,len(k)))*s)@f(np.outer(k,x)) for f in (np.cos,np.sin))
    u[:,-1]=u[:,0]
    return u
def simulate(u,c,tend,ns,dt=5e-5):
    n=256
    w=np.stack([np.interp(np.arange(n)/n,x,a) for a in u])
    k=np.fft.fftfreq(n,1/n)*2*np.pi
    L=-c[:,:1]*k**2+1j*c[:,1:]*k**3
    E=j.asarray(np.exp(dt*L)); H=j.asarray(np.exp(dt*L/2))
    mask=np.ones(n); mask[n//3:n-n//3]=0
    def nl(z):
        v=j.fft.ifft(z*mask).real
        return (-.5j*k)*j.fft.fft(v*v)
    def block(z,E,H):
        def step(i,z):
            a=nl(z); b=nl(z+dt/2*a); d=nl(z+dt/2*b); f=nl(E*z+dt*H*d)
            return E*z+dt/6*(E*a+2*H*(b+d)+f)
        return jax.lax.fori_loop(0,round(tend/(ns-1)/dt),step,z)
    advance=jax.jit(block)
    z=j.fft.fft(j.asarray(w)); q=np.linspace(0,n,ns); lo=q.astype(int); p=q-lo
    out=[u[:,::100//(ns-1)]]
    for i in range(1,ns):
        z=advance(z,E,H)
        v=np.asarray(j.fft.ifft(z).real)
        out.append(v[:,lo%n]*(1-p)+v[:,(lo+1)%n]*p)
        if i%10==0:print(i, time.time()-start)
    res=np.stack(out,1)
    assert np.isfinite(res).all()
    return res
if __name__=='__main__':
    start=time.time(); u=inputs()
    print(jax.devices(),u.std(),u.min(),u.max())
    if sys.argv[1]=='train':
        np.save('ics.npy',u);np.save('combos.npy',C)
        tr=simulate(np.tile(u[:500],(9,1)),np.repeat(C,500,0),.5,26)
        np.save('train.npy',tr.astype('f'))
    else:
        te=simulate(np.tile(u[1000:1100],(9,1)),np.repeat(C,100,0),2.,101)
        np.save('test.npy',te.astype('f'))
        sys.path.insert(0,'snapshot/benchmark_student_extrap_26')
        from gen_extrap_refs import solve_one
        ref=solve_one((*C[0],u[1000],2.))
        print('repo check max abs x<1',abs(te[0,:,:-1]-ref[:,:-1]).max(),'endpoint vs repo',abs(te[0,:,-1]-ref[:,-1]).max())
        fine=simulate(np.tile(u[1000:1001],(9,1)),C,2.,101,2.5e-5)
        print('step check',np.linalg.norm(te[::100]-fine,axis=(1,2))/np.linalg.norm(fine,axis=(1,2)))
    print('done',time.time()-start)
