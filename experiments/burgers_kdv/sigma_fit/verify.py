from figures import rows
from analyse import *
import sys
R={(r['model'],r['sigma'],r['mode'],r['domain']):r for r in rows('summary')}
for r in rows('teacher_check'):
    x=R['teacher',r['sigma'],'point',r['domain']]
    assert np.isclose(x['relL2'],r['relL2']) and np.isclose(x['rmse'],r['RMSE'])
print('teacher replay verified')
if sys.argv[1]=='point':quit()
measure={(r['model'],r['sigma'],r['mode']):r for r in rows('new_measurements')}
for (m,s,mode,b),r in R.items():
    if mode in ('point','control_train'):continue
    assert r['n_seeds']==4 and np.isclose(r['width90'],2*z*r['mean_sd']) and r['IS90']>=r['width90'] and 0<=r['coverage90']<=1
    if b=='outside':assert r['rms_sd']==r['rms_predictive_sd']
    if b=='positive' and mode=='matched':assert np.isclose(measure[m,s,mode]['rms_total_sd'],r['rms_predictive_sd'])
for x in rows('paired_delta'):
    m,p,k,b=x['model'],x['sigma'],x['metric'],x['domain']
    ref=R[m,p,'control' if x['mode']=='matched' else 'control_train',b] if x['contrast']=='vs_control' else R[m,0,x['mode'],b]
    assert abs(R[m,p,x['mode'],b][k]-ref[k]-x['delta'])<1e-12
for m in models:
    for mode in (['matched','control'] if sys.argv[1]=='end' else ['matched']):
        vals=[x['fraction_clipped'] for x in rows('diagnostics') if x['model']==m and x['mode']==mode]
        print('clip',m,mode,len(vals),min(vals),max(vals))
        hit=mh=0;count=mc=0;rel=[];rm=[];sd2=[]
        for c in C:
            mu,sd,d=load(m,5,c,mode)
            err=np.abs(mu[:,:,:26].astype(float)-Y[c-1,:,:26].astype(float)[None])
            rad=sd[:,:,:26].astype(float)*1.6448536269514722
            hit+=np.count_nonzero(err<=rad);count+=err.size
            nerr=abs(mu[:,:,1:26].astype(float)-Y[c-1,:,1:26][None]-.05*obs_noise(c)[None])
            nrad=1.6448536269514722*np.hypot(sd[:,:,1:26].astype(float),.01 if mode=='control' else .05)
            mh+=np.count_nonzero(nerr<=nrad);mc+=nerr.size
            rm.append(np.mean(err**2,(1,2,3)));sd2.append(np.mean(sd[:,:,:26].astype(float)**2,(1,2,3)))
            rel.append(np.mean(np.sqrt(np.sum(err*err,axis=(2,3))/np.sum(Y[c-1,:,:26].astype(float)**2,axis=(1,2)))))
        chk=[hit/count,np.mean(rel),np.sqrt(np.mean(rm,0)).mean(),np.sqrt(np.mean(sd2,0)).mean()]
        print('direct check',chk,'measurements',mh/mc)
        assert np.allclose(chk,[R[m,.05,mode,'inside'][k] for k in ['coverage90','relL2','rmse','rms_sd']],rtol=1e-10)
        assert np.isclose(mh/mc,measure[m,.05,mode]['coverage90'])
if sys.argv[1]=='end':
    assert len(R)==96 and len(measure)==12
    assert len(list(Path('pred').glob('*.npz')))==60
print('verified')
