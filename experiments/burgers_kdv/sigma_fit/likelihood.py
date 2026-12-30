from pathlib import Path
import json
import jax.numpy as j
floor=json.loads((Path(__file__).resolve().parent/'floor.json').read_text())
def sigma(p,m):
    return p*.01 if p else floor[m]
def obs(res,s,m):
    # Known standard deviations, omit the parameter-independent log normalizer.
    e=res.reshape(-1,26)
    return .5*(j.sum(e[:,0]**2)/floor[m]**2+j.sum(e[:,1:]**2)/s**2)/e.size
def student_loss(es,s):
    d,k,i,r=es
    rms=lambda a:j.sqrt(j.mean(a*a)+1e-20)
    return obs(d,s,'student')+10*rms(k)+100*rms(i)+rms(r)
