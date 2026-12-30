from pathlib import Path
import time,sys,csv,numpy as np,json,os
from scipy.special import ndtri
from itertools import product
P=[0,1,3,5];C=range(1,10);models=['teacher','student']; modes=['point','matched','control_train','control']
cache=Path('cache');cache.mkdir(exist_ok=True)
out=Path('report')
areas={'inside':slice(0,26),'outside':slice(26,None),'all':slice(None),'positive':slice(1,26)}
Y=np.load('../test.npy',mmap_mode='r').reshape(9,100,101,101)
G=np.load('../combos.npy')
floors=json.loads(Path('floor.json').read_text())
z=ndtri(.95)
fields=['relL2','rmse','rms_sd','mean_sd','coverage90','width90','IS90','rms_predictive_sd']
def dump(name,head,rows):
    with open(out/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(rows)
def getfile(m,p,c,mode):
    if mode in ('point','control_train'):
        return [Path(f'n{p}' if mode=='point' else f'f{p}')/f'runs/base{c}.npz']
    return [Path(f'pred/{m}_{p}_{c if m=="student" else 0}_{mode}.npz')]
def scale(p,m,mode):
    return .01 if mode.startswith('control') else (p*.01 if p else floors[m])
def load(m,p,c,mode):
    path=getfile(m,p,c,mode)[0]
    if mode in ('point','control_train'):
        a=np.load(path)[m][None];return a,np.full_like(a,np.nan),np.full((1,3),np.nan)
    with np.load(path) as zf:
        assert np.isclose(zf['sigma'],scale(p,m,mode))
        a,b,d=zf['mu'],zf['sd'],zf['diagnostics']
        if m=='teacher':a,b=a[:,c-1],b[:,c-1]
        return a,b,d
def valid(p,mode):
    return not mode.startswith('control') or p in (3,5)
def obs_noise(c):
    v=np.random.default_rng(20261300+c).normal(size=(100,25,100))
    return np.concatenate([v,v[:,:,:1]],axis=-1)
def combine(a,axis):
    v=a.mean(axis=axis);v[...,[1,2,7]]=np.sqrt(v[...,[1,2,7]])
    return v
def compute(m,p,c,mode):
    pred,sd,d=load(m,p,c,mode)
    assert pred.shape[1:]==(100,101,101) and np.isfinite(pred).all()
    if mode not in ('point','control_train'):assert np.isfinite(sd).all() and (sd>=0).all() and len(pred)==4
    y=Y[c-1].astype(float)
    err=abs(pred.astype(float)-y[None]);sd=sd.astype(float);rad=z*sd
    hit=err<=rad
    score=2*rad+20*np.maximum(0,err-rad)
    e2=err**2;v=sd**2
    noise2=(((np.arange(101)>0)&(np.arange(101)<=25))*(p*.01)**2)[None,None,:,None]
    obs=v+noise2
    # Independent noisy observations are only for a separate held-out measurement check.
    test_obs=y[:,1:26]+p*.01*obs_noise(c)
    obs_err=abs(pred[:,:,1:26].astype(float)-test_obs[None])
    obs_sigma=(.01 if mode=='control' else p*.01)
    obs_sd=np.sqrt(v[:,:,1:26]+obs_sigma**2)
    obs_rad=z*obs_sd
    avg=lambda t:t.mean(axis=(1,2,3))
    scores=np.stack([np.sqrt(avg(obs_err**2)),np.sqrt(avg(obs_sd**2)),avg(obs_err<=obs_rad),avg(2*obs_rad),avg(2*obs_rad+20*np.maximum(0,obs_err-obs_rad))],1)
    stats=[]
    for b,sl in areas.items():
        mean=lambda t:t[:,:,sl].mean((2,3))
        relative=np.sqrt(e2[:,:,sl].sum((2,3))/np.sum(y[:,sl]**2,(1,2)))
        a=np.stack([relative,mean(e2),mean(v),mean(sd),mean(hit),mean(2*rad),mean(score),mean(obs)],-1)
        if mode in ('point','control_train'):a[...,2:]=np.nan
        stats.append(a)
    timecurves=np.stack([e2.mean((1,3)),v.mean((1,3)),obs.mean((1,3)),hit.mean((1,3))],-1)
    casecurves=np.stack([e2[:,0].mean(2),v[:,0].mean(2),obs[:,0].mean(2),hit[:,0].mean(2)],-1)
    if mode in ('point','control_train'):
        timecurves[...,1:]=np.nan;casecurves[...,1:]=np.nan
    dest=cache/f'{m}_{p}_{c}_{mode}.npz'
    np.savez(str(dest)+'.tmp.npz',per=np.stack(stats),t=timecurves,case=casecurves,diag=d,observed=scores)
    os.replace(str(dest)+'.tmp.npz',dest)
def full(selected):
    observed=[];big=[];byc=[];byseed=[];diag=[];traces=[];case=[];paired=[]; D={}
    idx=np.random.default_rng(8139).integers(0,100,size=(5000,100))
    for m,p,mode in product(models,P,selected):
        if not valid(p,mode):continue
        pack=[dict(np.load(cache/f'{m}_{p}_{c}_{mode}.npz')) for c in C]
        v=np.stack([q['per'] for q in pack]) # combo,band,seed,ic,metric
        D[m,p,mode]=v
        run=combine(v,(0,3))
        group=combine(v,3).mean(2)
        for b,domain in enumerate(areas):
            a=run[b]
            big.append([m,p/100,mode,domain,len(a),*a.mean(0),*(a.std(0,ddof=1) if len(a)>1 else np.full(len(fields),np.nan))])
            for j,vec in enumerate(a):byseed.append([m,p/100,mode,domain,j,*vec])
            for c in C:byc.append([m,p/100,mode,domain,c,*G[c-1],*group[c-1,b]])
        if mode not in ('point','control_train'):
            obs=np.stack([q['observed'] for q in pack])
            score=obs.mean(0)
            score[:,:2]=np.sqrt((obs[:,:,:2]**2).mean(0))
            observed.append([m,p*.01,mode,scale(p,m,mode),*score.mean(0)])
            for c in C if m=='student' else [1]:
                for j,d in enumerate(pack[c-1]['diag']):diag.append([m,p/100,mode,c if m=='student' else 0,j,*d])
        for key,rows in [('t',traces),('case',case)]:
            a=np.mean([q[key] for q in pack],0) if key=='t' else pack[0][key]
            a[...,:3]=np.sqrt(a[...,:3]);a=a.mean(0)
            for k,t in enumerate(np.linspace(0,2,101)):rows.append([m,p/100,mode,t,*a[k]])
    for m,p,mode in product(models,P[1:],selected):
        if mode not in ('point','matched'):continue
        refs=[((m,0,mode),'vs_clean')]
        fixed='control_train' if mode=='point' else 'control'
        if p in (3,5) and fixed in selected:refs.append(((m,p,fixed),'vs_control'))
        for ref,cmp in refs:
            delta=(D[m,p,mode]-D[ref]).mean((0,2))
            for b,domain in enumerate(areas):
                for k in ([0] if mode in ('point','control_train') else [0,4,5,6]):
                    vec=delta[b,:,k]
                    q=np.quantile(vec[idx].mean(1),[.025,.975])
                    paired.append([m,p*.01,mode,domain,cmp,fields[k],vec.mean(),*q])
    h=['model','sigma','mode','domain']
    dump('summary',h+['n_seeds']+fields+[k+'_sd_seeds' for k in fields],big)
    dump('by_combo',h+['combo','epsilon','delta']+fields,byc)
    dump('by_seed',h+['seed']+fields,byseed)
    dump('diagnostics',h[:3]+['combo','seed','min_grad','fraction_clipped','mean_grad'],diag)
    dump('paired_delta',h+['contrast','metric','delta','low95','high95'],paired)
    for name,a in [('time_grid',traces),('case01',case)]:
        dump(name,h[:3]+['t','rmse','rms_sd','rms_predictive_sd','coverage90'],a)
    dump('settings',['model','sigma','mode','sigma_likelihood','coefficient','temperature'],[[m,p*.01,mode,scale(p,m,mode),.5/scale(p,m,mode)**2,.01] for m,p,mode in product(models,P,selected) if valid(p,mode)])
    dump('new_measurements',['model','sigma','mode','sigma_likelihood','rmse','rms_total_sd','coverage90','width90','IS90'],observed)
    for r in big:
        if r[3]=='inside':print(*r[:4],np.round(r[5:13],6))
def watch():
    tasks={j for j in product(models,P,C,modes) if valid(j[1],j[3])};stage=0
    while tasks:
        for job in sorted(tasks):
            m,p,c,mode=job
            if not (cache/f'{m}_{p}_{c}_{mode}.npz').exists():
                if not all(x.exists() and time.time()-x.stat().st_mtime>1 for x in getfile(*job)):continue
                compute(*job)
            tasks.remove(job)
        while stage<4 and not any(x[-1] in modes[:stage+1] for x in tasks):
            stage+=1;full(modes[:stage]);print('STAGE',stage,flush=True)
        if tasks:time.sleep(6)
if __name__=='__main__':
    if len(sys.argv)==1:watch()
    else:full(modes)
