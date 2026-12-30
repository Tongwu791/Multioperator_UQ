from pathlib import Path
import os,time,csv,sys
import numpy as np
from scipy.special import ndtri
from itertools import product
M=['teacher','student','fixed','sgHMC','EKI','Dropout','SGLD','pSGLD']
P=[0,1,5,10]
C=list(range(1,10))
G=np.load('../combos.npy')
Y=np.load('../test.npy',mmap_mode='r').reshape(9,100,101,101)
rms=np.sqrt(np.mean(np.load('../train.npy')[:,1:].astype(float)**2))
cache=Path('cache');cache.mkdir(exist_ok=True)
out=Path('report')
fields=['relL2','RMSE','RMS_std','mean_std','coverage90','coverage95','width90','IS90']
bands={'all':slice(None),'inside':slice(0,26),'outside':slice(26,None)}
def locate(p,c,m):
    path=Path(f'n{p}' if p else '..')/'runs'
    if m in M[:2]:return [path/f'base{c}.npz']
    if p==0:
        return [path/f'c{c}_{"sgHMC" if m=="fixed" else m}_{i}.npz' for i in range(4)]
    return [path/f'c{c}_{m}.npz']
def read(p,c,m):
    paths=locate(p,c,m)
    if m in M[:2]:
        with np.load(paths[0]) as f:
            mu=f[m][None]
            return mu,np.full_like(mu,np.nan),np.full((1,2),np.nan)
    with np.load(paths[0]) as f:
        if p>0:
            assert f['k']==(1. if m=='fixed' else 1+(p/5)**2)
            return f['mu'],f['sd'],f['diagnostics']
    with np.load(paths[0]) as f:
        return tuple(np.stack([np.load(pt)[k] for pt in paths]) for k in ['mu','sd','diagnostics'])
def combine(v,axis=0):
    # RMSE, RMS_std are stored as mean squares until after pooling.
    a=np.mean(v,axis=axis)
    a[...,1:3]=np.sqrt(a[...,1:3])
    return a
def calc(p,c,m):
    mu,std,d=read(p,c,m);y=Y[c-1].astype(float)
    e=abs(mu.astype(float)-y[None]);std=std.astype(float)
    assert np.isfinite(e).all()
    q=ndtri(.95)*std
    good=e<=q
    iscore=2*q+20*np.maximum(0,e-q)
    if m in M[2:]:
        assert np.isfinite(std).all() and (std>=0).all()
    per=[]
    for domain,sl in bands.items():
        v=e[:,:,sl]
        avg=lambda x:x[:,:,sl].mean((2,3))
        rel=np.linalg.norm(v,axis=(2,3))/np.linalg.norm(y[:,sl],axis=(1,2))
        a=np.stack([rel,avg(e**2),avg(std**2),avg(std),avg(good),avg(e<=ndtri(.975)*std),2*avg(q),avg(iscore)],-1)
        if m in M[:2]:a[...,2:]=np.nan
        per.append(a)
    curves=np.stack([(e**2).mean((1,3)),(std**2).mean((1,3)),good.mean((1,3)),iscore.mean((1,3))],-1)
    case=np.stack([(e[:,0]**2).mean(-1),(std[:,0]**2).mean(-1)],-1)
    dest=cache/f'{p}_{c}_{m}.npz'
    np.savez(str(dest)+'.tmp.npz',per=np.stack(per),curves=curves,case=case,diag=d)
    os.replace(str(dest)+'.tmp.npz',dest)
def dump(name,head,rows):
    with open(out/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(rows)
def full(group):
    rows=[];conds=[];byrun=[];paired=[];curves=[];samples=[];diag=[]
    idx=np.random.default_rng(1432).integers(0,100,(5000,100))
    for p in P:
        store={}
        for m in group:
            pack=[]
            for c in C:
                with np.load(cache/f'{p}_{c}_{m}.npz') as z:pack.append(dict(z))
            v=np.stack([a['per'] for a in pack]) # c,domain,run,IC,metric
            mu=combine(v,axis=(0,3)) # domain,run,metric
            store[m]=v
            for b,key in enumerate(bands):
                seeds=mu[b]
                rows.append([p,m,key,len(seeds),*seeds.mean(0),*(seeds.std(0,ddof=1) if len(seeds)>1 else np.full(len(fields),np.nan))])
                for s,a in enumerate(seeds):byrun.append([p,m,key,s,*a])
                byc=combine(v[:,b],axis=2).mean(1)
                for c,a in enumerate(byc):conds.append([p,m,key,c+1,*G[c],*a])
            if m in M[2:]:
                for c,f in enumerate(pack):
                    for s,(a,b) in enumerate(f['diag']):diag.append([p,m,c+1,s,*([a,b,''] if m in ['fixed','sgHMC','SGLD','pSGLD'] else (['','',a] if m=='EKI' else ['','','']))])
                u=np.mean([a['curves'] for a in pack],0);u[:,:,:2]=np.sqrt(u[:,:,:2])
                case=np.sqrt(pack[0]['case']).mean(0)
                for k,t in enumerate(np.linspace(0,2,101)):
                    curves.append([p,m,t,*u.mean(0)[k]])
                    samples.append([p,m,t,*case[k]])
        if 'fixed' in store and 'sgHMC' in store:
            diff=(store['sgHMC']-store['fixed']).mean((0,2))
            for b,key in enumerate(bands):
                for k in [0,4,6,7]:
                    d=diff[b,:,k];sim=d[idx].mean(1)
                    paired.append([p,key,fields[k],d.mean(),*np.quantile(sim,[.025,.975])])
    h=['noise_pct','method','domain']
    dump('summary',h+['seeds']+fields+[k+'_sd_seeds' for k in fields],rows)
    dump('by_combo',h+['combo','epsilon','delta']+fields,conds)
    dump('by_seed',h+['seed']+fields,byrun)
    dump('paired_delta',['noise_pct','domain','metric','scaled_minus_fixed','bootstrap_low','bootstrap_high'],paired)
    dump('time_grid',['noise_pct','method','t','RMSE','RMS_std','coverage90','IS90'],curves)
    dump('case01',['noise_pct','method','t','RMSE','RMS_std'],samples)
    dump('diagnostics',['noise_pct','method','combo','seed','min_grad','clip_fraction','EKI_solve_max_relative_residual'],diag)
    dump('settings',['noise_pct','sigma','factor','temperature','dropout_probability','EKI_noise_variance'],[[p,rms*p/100,k,.01*k,k/(19+k),15*.01*k/676000] for p in P for k in [1+(p/5)**2]])
    for row in rows:
        if row[2]=='all':print(*row[:4],np.round(row[4:12],7))
def watch():
    jobs=set(product(P,C,M));done=set()
    while jobs:
        for p,c,m in sorted(jobs):
            if not (cache/f'{p}_{c}_{m}.npz').exists():
                if not all(x.exists() and time.time()-x.stat().st_mtime>1 for x in locate(p,c,m)):continue
                calc(p,c,m)
            jobs.remove((p,c,m))
        for n in (2,4,8):
            if n not in done and not any(m in M[:n] for p,c,m in jobs):
                full(M[:n]);done.add(n);print('READY',n,flush=True)
        if jobs:time.sleep(5)
if __name__=='__main__':
    if len(sys.argv)>1:full(M[:int(sys.argv[1])])
    else:watch()
