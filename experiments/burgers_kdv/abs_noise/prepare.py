import numpy as np, pathlib,hashlib,json
P=pathlib.Path
tr=np.load('../train.npy')
rms=float(np.sqrt(np.mean(tr[:,1:].astype(float)**2)))
z=np.random.default_rng(20261231).standard_normal(tr[:,1:,:25].shape)
z=np.concatenate([z,z[:,:,:1]],axis=-1)
for p in (1,3,5):
    b=P(f'n{p}');b.mkdir(exist_ok=True)
    (b/'runs').mkdir(exist_ok=True)
    for f in ['combos.npy','test.npy','snapshot']:
        l=b/f
        if not l.exists():l.symlink_to('../../'+f)
    sigma=p/100
    u=tr.copy();u[:,1:]+=sigma*z
    np.save(b/'train.npy',u)
    assert np.array_equal(u[:,0],tr[:,0]) and np.array_equal(u[:,:,-1],u[:,:,0])
    noise=(u[:,1:]-tr[:,1:]).astype(float)
    d=dict(absolute_std=sigma,seed=20261231,sigma=sigma,rms=rms,real_std=noise.std(),mean=noise.mean(),sha=hashlib.sha256((b/'train.npy').read_bytes()).hexdigest())
    print(d);(b/'settings.json').write_text(json.dumps(d,indent=2))
