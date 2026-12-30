from base import *
from pathlib import Path
root=Path(__file__).resolve().parent
basepath=root.parent
y=a.make_grid(.5,26)
s=S.reshape(9,500,26,26)
tall=[];sall=[]
for c in range(9):
    th=j.asarray(np.load(basepath/f'runs/student{c+1}.npz')['theta'])
    b,t=unpack(th)
    for pars,out in [((bp,tp),tall),((b,t),sall)]:
        pred=branch(pars[0],u,features[c])@trunk(pars[1],y).T
        err=np.asarray(pred.reshape(500,26,26)-s[c],float)[:,:,1:]
        out.append(np.mean(err**2))
print('clean train residuals',np.sqrt(tall),np.sqrt(sall))
res=dict(teacher=float(np.sqrt(np.mean(tall))),student=float(np.sqrt(np.mean(sall))))
print(res);(root/'floor.json').write_text(json.dumps(res))
