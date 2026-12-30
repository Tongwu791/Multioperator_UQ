from pathlib import Path
import numpy as n,jax,pickle,time
from jax import numpy as j
base=Path('snapshot/examples/burgers_kdv/code/experiments')
def extract(name,end):
    src=(base/name).read_text().split(end)[0].replace('from torch.utils import data as tdata','').replace('tdata.Dataset','object')
    import types
    mod=types.ModuleType('repo')
    exec(compile(src,name,'exec'),vars(mod))
    return mod
repo=extract('eval_teacher_extrap.py','def make_predict')
def data():
    u=n.load('train.npy')
    v=n.stack([n.interp(n.linspace(0,1,101),n.linspace(0,1,26),a) for a in u[:,0]]).astype('f')
    F=n.repeat(n.load('combos.npy')/[.01,.001],500,0)
    return tuple(map(j.asarray,(F,v,u.transpose(0,2,1).reshape(len(v),-1))))
if __name__=='__main__':
    F,U,S=data();model=repo.Teacher_model(); grid=repo.make_grid(.5,26)
    @jax.jit
    def chunk(opt,i,ids,F,U,S):
        def step(opt,inputs):
            k,idx=inputs
            return model.step(k,opt,grid,((F[idx],U[idx]),S[idx])),None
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
