from pathlib import Path
import numpy as n,jax,pickle,time
from jax import numpy as j
from teacher import data, repo
from likelihood import obs,sigma
import sys
p=int(sys.argv[1])
sig=sigma(p,'teacher')
def loss(par,f,u,s):
    pred=model.operator_net(par,f,u,grid[:,0],grid[:,1],True)
    return obs(pred-s,sig,'teacher')
print('teacher sigma',sig)
if __name__=='__main__':
    F,U,S=data();model=repo.Teacher_model(); grid=repo.make_grid(.5,26)
    @jax.jit
    def chunk(opt,i,ids,F,U,S):
        def step(opt,inputs):
            k,idx=inputs
            g=jax.grad(loss)(model.get_params(opt),F[idx],U[idx],S[idx])
            return model.opt_update(k,g,opt),None
        return jax.lax.scan(step,opt,(i+j.arange(len(ids)),ids))[0]
    ids=n.random.RandomState(0).choice(len(U),(50000,32)).astype('i')
    state=model.opt_state
    print('compiling',jax.devices())
    s=time.time()
    jax.block_until_ready(chunk(state,0,ids[:500],F,U,S))
    t=time.time()
    for i in range(0,50000,500):
        state=chunk(state,i,ids[i:i+500],F,U,S)
        if (i+500)%5000==0:
            pars=model.get_params(state)
            print(i+500,float(model.loss_data(pars,((F,U),S),grid)),time.time()-t)
    print('teacher seconds',time.time()-t,'incl compilation and warmup',time.time()-s)
    with open('teacher_extrap_params.pkl','wb') as f:pickle.dump({'sparse_26':jax.device_get(pars)},f)
