import sys
from sampling import *
for p in [0,1]:
    loader_p=loader(p)
    for c,method in [(0,'teacher'),(1,'student')]:
        hx,ds=loader_p(c)
        key=jr.PRNGKey(7)
        s=sigma(p,method)
        if c==0:
            idx=jr.randint(key,(32,),0,4500)
            xx=tunpack(hx)
            model=teacher.repo.Teacher_model()
            q=model.operator_net(xx,F[idx],U[idx],yt[:,0],yt[:,1],True)-ds[idx]
            val=obs(q,s,'teacher');sample=teaching(hx,ds,key,s)
        else:
            ids=batch(key)
            val=student_loss(errors(hx,ds,ids,cart=True),s)
            sample=student(hx,ds,key,s)
        print(p,method,float(val),float(sample))
        assert np.allclose(val,sample,rtol=1e-5)
print('OK')
