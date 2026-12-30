from figures import rows
from analyse import *
import hashlib
for p in P[1:]:
    path=Path(f'n{p}');d=json.loads((path/'settings.json').read_text())
    assert hashlib.sha256((path/'train.npy').read_bytes()).hexdigest()==d['sha']
    a=np.load(path/'train.npy')
    assert np.array_equal(a[:,0],np.load('../train.npy')[:,0])
    assert np.array_equal(a[:,:,-1],a[:,:,0])
    assert (path/'test.npy').resolve()==Path('../test.npy').resolve()
    assert abs(d['real_std']/(p*.01)-1)<.001 and abs(d['sigma']-p*.01)<1e-12
R={(x['model'],x['sigma'],x['mode'],x['domain']):x for x in rows('summary')}
for r in rows('teacher_check'):
    a=R['teacher',r['sigma'],'point',r['domain']]
    assert np.allclose([a['relL2'],a['rmse']],[r['relL2'],r['RMSE']],atol=1e-7)
print('teacher point check OK')
if len(R)==32:
    print('point check complete')
    quit()
assert len(R)==96
for (m,s,mode,b),x in R.items():
    if mode=='point':continue
    assert x['width90']>0 and x['IS90']>=x['width90']-1e-12
    assert 0<=x['coverage90']<=1
    assert np.isclose(2*z*x['mean_sd'],x['width90'])
    assert x['n_seeds']==4
    if b=='outside':assert x['rms_sd']==x['rms_predictive_sd']
for m in models:
    for p in P:
        for b in ['inside','outside']:
            a=R[m,p/100,'aware',b]
            print(m,p,b,*[round(a[k],7) for k in fields])
for x in rows('paired_delta'):
    m,p,k,b=x['model'],x['sigma'],x['metric'],x['domain']
    ref=R[m,p,'fixed',b] if x['contrast']=='vs_fixed' else R[m,0,x['mode'],b]
    assert abs(R[m,p,x['mode'],b][k]-ref[k]-x['delta'])<1e-12
for m in models:
    vals=[x['fraction_clipped'] for x in rows('diagnostics') if x['model']==m]
    print('clip',m,len(vals),min(vals),max(vals))
    # Directly compute metrics for the strongest noise case without caches
    hit=0; count=0; rel=[];rm=[];sd2=[]
    for c in C:
        mu,sd,d=load(m,5,c,'aware')
        err=np.abs(mu[:,:,:26].astype(float)-Y[c-1,:,:26].astype(float)[None])
        rad=sd[:,:,:26].astype(float)*1.6448536269514722
        hit+=np.count_nonzero(err<=rad);count+=err.size
        rm.append(np.mean(err**2,(1,2,3)));sd2.append(np.mean(sd[:,:,:26].astype(float)**2,(1,2,3)))
        rel.append(np.mean(np.sqrt(np.sum(err*err,axis=(2,3))/np.sum(Y[c-1,:,:26].astype(float)**2,axis=(1,2)))))
    chk=[hit/count,np.mean(rel),np.sqrt(np.mean(rm,0)).mean(),np.sqrt(np.mean(sd2,0)).mean()]
    print('direct check',chk)
    assert np.allclose(chk,[R[m,.05,'aware','inside'][k] for k in ['coverage90','relL2','rmse','rms_sd']],rtol=1e-10)
print('verified')
