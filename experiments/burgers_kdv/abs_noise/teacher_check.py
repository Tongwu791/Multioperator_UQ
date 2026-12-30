import numpy as np, pickle
import jax
jax.config.update("jax_default_matmul_precision","highest")
import teacher
from jax import numpy as j
from pathlib import Path
from analyse import Y,P,G,out,dump
x=Y[0,:,0]
yy=teacher.repo.make_grid(2.)
apply=teacher.repo.modified_MLP(teacher.repo.LAYERS)[1]
rows=[]
for p in P:
    root=Path(f'n{p}' if p else '..')
    fp,bp,tp=pickle.load(open(root/'teacher_extrap_params.pkl','rb'))['sparse_26']
    features=apply(fp,j.array(G/[.01,.001]))
    T=apply(tp,j.stack([yy[:,0],j.sin(2*j.pi*yy[:,1]),j.cos(2*j.pi*yy[:,1])],1))
    B=apply(bp,j.array(x))
    pred=np.stack([np.asarray((B*f)@T.T).reshape(100,101,101).transpose(0,2,1) for f in features])
    e=pred.astype(float)-Y
    for key,sl in [('inside',slice(0,26)),('outside',slice(26,None))]:
        rel=np.linalg.norm(e[:,:,sl],axis=(2,3))/np.linalg.norm(Y[:,:,sl].astype(float),axis=(2,3))
        rows.append([p*.01,key,rel.mean(),np.sqrt(np.mean(e[:,:,sl]**2))])
        print(rows[-1])
dump('teacher_check',['sigma','domain','relL2','RMSE'],rows)
