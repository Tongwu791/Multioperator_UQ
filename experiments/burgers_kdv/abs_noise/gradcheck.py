from sampling import *
import csv
def stats(th,ds,w,i):
    key=jr.fold_in(jr.PRNGKey(11),i)
    def terms(x):
        d,k,t,p=errors(x,ds,batch(key),cart=True)
        d=d.reshape(-1,26)
        return j.stack([10*j.sum(d[:,1:]**2)/d.size,10*j.sum(d[:,0]**2)/d.size,10*rmse(k),100*rmse(t),rmse(p)])
    grads=jax.jacrev(terms)(th)
    g=grads.sum(0);g1=g-(1-w)*grads[0]
    norm=j.linalg.norm
    return j.concatenate([j.linalg.norm(grads,axis=1),j.stack([norm(g),norm(grads[0])/norm(g),norm(g/norm(g)-g1/norm(g1)),norm(g)*338000])])
def calculate():
    fn=jax.jit(stats)
    rec=[]
    for p in (1,3,5):
        fetch=loader(p)
        for c in range(1,10):
            th,ds=fetch(c)
            w=weight(p,'student')
            for i in range(8):
                v=np.asarray(fn(th,ds,w,i))
                assert np.isfinite(v).all()
                rec.append([p/100,c,i,*v.tolist()])
        r=np.array(rec[-72:])
        print('p',p,'median',np.median(r[:,3:],axis=0))
    with open(root/'report/gradient_check.csv','w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['sigma','combo','step','noisy_data','t0_data','KD','IC','PDE','total','noisy_over_total','unit_gradient_delta','before_clip'])
        wr.writerows(rec)
    print('medians',np.median(np.array(rec)[:,3:],axis=0))
if __name__=='__main__':calculate()
