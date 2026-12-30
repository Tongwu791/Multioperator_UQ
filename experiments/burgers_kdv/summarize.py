from pathlib import Path
import csv,sys,time,os
import numpy as np
from scipy.special import ndtri
out=Path('report')
out.mkdir(exist_ok=True)
names=['sgHMC','EKI','Dropout','SGLD','pSGLD']
labels=['teacher','student']+names
grid=np.load('combos.npy')
test=np.load('test.npy').reshape(9,100,101,101).astype(float)
bands={'all':slice(None),'inside':slice(0,26),'outside':slice(26,None),'late':slice(51,None)}
levels=np.array([.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99])
keys=['relL2','pooledL2','rmse','avg_std','width90','IS90']+['coverage%d'%round(k*100) for k in levels]
def metrics(y,mu,std):
    e=abs(mu-y)
    v=[np.mean(np.linalg.norm(e,axis=(1,2))/np.linalg.norm(y,axis=(1,2))),np.linalg.norm(e)/np.linalg.norm(y),np.sqrt(np.mean(e*e))]
    if std is None:return v+[np.nan]*(len(keys)-len(v))
    q=ndtri(.95)*std
    return v+[std.mean(),2*q.mean(),(2*q+20*np.maximum(0,e-q)).mean()]+[(e<=ndtri(.5+k/2)*std).mean() for k in levels]
def dump(name,head,rows):
    with open(out/(name+'.csv'),'w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(rows)
def reduce(n):
    allres=[];summary=[];bycombo=[];temporal=[];case=[];base=[]
    for method in labels:
        uq=method in names
        count=n if uq else 1
        arr=np.empty((count,9,len(bands),len(keys)))
        ts=np.zeros((count,9,2)); curves=[];cas=[]
        for s in range(count):
            sq=[];unc=[];hits=[]
            for c in range(1,10):
                y=test[c-1]
                with np.load(f'runs/c{c}_{method}_{s}.npz' if uq else f'runs/base{c}.npz') as z:
                    mu=z['mu' if uq else method].astype(float)
                    std=z['sd'].astype(float) if uq else None
                    if uq:ts[s,c-1]=[z['seconds'],np.median(z['pred'])]
                for b,(domain,sl) in enumerate(bands.items()):
                    v=metrics(y[:,sl],mu[:,sl],std[:,sl] if uq else None)
                    arr[s,c-1,b]=v
                    allres.append([method,c,*grid[c-1],s,domain,*v,*ts[s,c-1]])
                if uq:
                    e2=(mu-y)**2
                    sq.append(e2.mean((0,2)));unc.append((std**2).mean((0,2)))
                    hits.append((abs(mu-y)<=ndtri(.95)*std).mean((0,2)))
                    if c==1:
                        cas.append(np.stack([np.sqrt(e2[0].mean(1)),np.sqrt((std[0]**2).mean(1))]))
            if uq:curves.append(np.stack([np.sqrt(np.mean(sq,0)),np.sqrt(np.mean(unc,0)),np.mean(hits,0)]))
        for b,domain in enumerate(bands):
            # pooled metrics and RMSE combined using equal-sized regions and true norms
            avg=arr[:,:,b].mean(1)
            avg[:,2]=np.sqrt(np.mean(arr[:,:,b,2]**2,axis=1))
            avg[:,1]=avg[:,2]/np.sqrt(np.mean(test[:,:,bands[domain]]**2))
            vals=np.column_stack((avg,ts.mean(1)))
            if not uq:vals[:,-2:]=np.nan
            summary.append([method,domain,*vals.mean(0),*(vals.std(0,ddof=1) if count>1 else [np.nan]*vals.shape[1])])
            for c in range(9):
                bycombo.append([method,c+1,*grid[c],domain,*arr[:,c,b].mean(0),*(ts[:,c].mean(0) if uq else [np.nan]*2)])
        if uq:
            for k,t in enumerate(np.linspace(0,2,101)):
                temporal.append([method,t,*np.mean(curves,0)[:,k]])
                case.append([method,t,*np.mean(cas,0)[:,k]])
        print(method,summary[-4][2:8],summary[-4][16:21],flush=True)
    fields=keys+['UQ_seconds','predict_seconds']
    dump('summary',['method','domain']+fields+[k+'_sd_seeds' for k in fields],summary)
    dump('by_combo',['method','combo','eps','delta','domain']+fields,bycombo)
    dump('by_run',['method','combo','eps','delta','seed','domain']+fields,allres)
    dump('time_grid',['method','t','RMSE','RMS_std','coverage90'],temporal)
    dump('case01',['method','t','RMSE','RMS_std'],case)
if __name__=='__main__':reduce(int(sys.argv[1]) if len(sys.argv)>1 else 4)
