from draw import rows
from collect import *
import json,hashlib
for p in P[1:]:
    path=Path(f'n{p}');d=json.loads((path/'settings.json').read_text())
    assert hashlib.sha256((path/'train.npy').read_bytes()).hexdigest()==d['sha']
    a=np.load(path/'train.npy')
    assert np.array_equal(a[:,0],np.load('../train.npy')[:,0])
    assert np.array_equal(a[:,:,-1],a[:,:,0])
    assert (path/'test.npy').resolve()==Path('../test.npy').resolve()
    assert abs(d['real_std']/d['sigma']-1)<.001
orig={}
with open('../report/summary.csv',encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        orig[r['method'],r['domain']]=r
R={(x['noise_pct'],x['method'],x['domain']):x for x in rows('summary')}
methods=set(m for p,m,b in R)
print('summary size',len(R))
assert len(R)==4*len(methods)*3
diffs=[]
for (p,m,b),x in R.items():
    if p==0:
        z=orig['sgHMC' if m=='fixed' else m,b]
        for field,k in zip(fields,['relL2','rmse',None,'avg_std','coverage90','coverage95','width90','IS90']):
            if k and (m not in M[:2] or field in fields[:2]):diffs.append(abs(x[field]-float(z[k])))
    if m in M[2:]:
        assert x['width90']>0 and x['IS90']>=x['width90']-1e-12
        assert 0<=x['coverage90']<=x['coverage95']<=1
        assert np.isclose(2*ndtri(.95)*x['mean_std'],x['width90'])
        assert x['seeds']==4
print('max clean difference',max(diffs));assert max(diffs)<1e-9
if 'sgHMC' in methods:
    for p in P:
        for m in ['fixed','sgHMC']:
            for b in bands:
                r=R[p,m,b]
                print(p,m,b,*[round(r[k],6) for k in fields])
    for x in rows('paired_delta'):
        a=x['noise_pct'],x['domain'],x['metric']
        p,b,k=a
        assert abs(R[p,'sgHMC',b][k]-R[p,'fixed',b][k]-x['scaled_minus_fixed'])<1e-12
    for m in ['fixed','sgHMC','SGLD','pSGLD']:
        if m not in methods:continue
        vals=[x['clip_fraction'] for x in rows('diagnostics') if x['method']==m]
        print('clip',m,len(vals),min(vals),max(vals))
        assert len(vals)==144
    # Recompute the 10% condition directly on the saved predictions, independently of per-IC summaries.
    hit=0; count=0; scores=[];rel=[]
    for c in C:
        mu,sd,d=read(10,c,'sgHMC')
        err=np.abs(mu.astype(float)-Y[c-1].astype(float)[None]);rad=sd.astype(float)*1.6448536269514722
        hit+=np.count_nonzero(err<=rad);count+=err.size
        scores.append(np.mean(rad*2+20*np.maximum(err-rad,0)))
        rel.append(np.mean(np.sqrt(np.sum(err*err,axis=(2,3))/np.sum(Y[c-1].astype(float)**2,axis=(1,2)))))
    calc10=[hit/count,np.mean(scores),np.mean(rel)]
    assert np.allclose(calc10,[R[10,'sgHMC','all'][k] for k in ['coverage90','IS90','relL2']],rtol=1e-10)
    print('direct check',calc10)
print('verified')
