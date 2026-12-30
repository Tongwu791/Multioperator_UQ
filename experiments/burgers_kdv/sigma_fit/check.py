from pathlib import Path
import numpy as np
import jax,jax.numpy as j
from likelihood import obs,student_loss,sigma,floor
from analyse import P,models,dump
import json,hashlib
rows=[]
for p in P:
    d=Path(f'n{p}')
    if p:
        meta=json.loads((d/'settings.json').read_text())
        assert hashlib.sha256((d/'train.npy').read_bytes()).hexdigest()==meta['sha']
    if p>=3:
        for f in ['train.npy','test.npy','combos.npy']:
            assert (Path(f'f{p}')/f).resolve()==(d/f).resolve()
    clean=np.load('../train.npy')
    data=np.load(d/'train.npy')
    assert np.array_equal(clean[:,0],data[:,0]) and (d/'test.npy').resolve()==Path('../test.npy').resolve()
    for m in models:
        s=sigma(p,m)
        rng=np.random.default_rng(52)
        e=rng.standard_normal((32,676)).astype('f')*.005
        a,g=jax.value_and_grad(obs)(j.asarray(e),s,m)
        var=np.full((32,676),s*s);var[:,::26]=floor[m]**2
        den=.5*np.mean(e.astype(float)**2/var)
        grad=e/var/e.size
        q=np.linalg.norm(g-grad)/np.linalg.norm(grad)
        print(p,m,s,float(a),den,q)
        assert np.isclose(den,float(a),rtol=1e-5) and q<1e-5
        rows.append([p*.01,m,s,floor[m],float(a),den,q])
    if p:
        v=(data-clean)[:,1:]
        assert abs(v.std()/(p*.01)-1)<.001
dump('likelihood_check',['sigma','model','sigma_positive','sigma_initial','objective','expected','gradient_relative_error'],rows)
