from uq import *
refs=np.load('test.npy').reshape(9,100,101,101)
assert np.array_equal(refs[0,:,0],refs[-1,:,0])
def rel(mu,y):
    return np.mean(np.linalg.norm(mu-y,axis=(1,2))/np.linalg.norm(y,axis=(1,2)))
for c in range(1,10):
    while not os.path.exists(f'runs/student{c}.npz'):time.sleep(2)
    th=j.asarray(np.load(f'runs/student{c}.npz')['theta'])
    f=features[c-1]
    y=refs[c-1];x=j.asarray(y[:,0])
    teacher_mu=np.asarray(((branch(bp,x,f))@trunk(tp,Ytest).T).reshape(len(x),101,101).transpose(0,2,1))
    mu=np.asarray(predict(th,1.,x,f))
    if c==1:
        ref=np.asarray(a.predict_grid(unpack(th),x[:1],Ytest))[0].reshape(101,101).T
        print('forward check',abs(mu[0]-ref).max())
        assert np.allclose(mu[0],ref,atol=2e-6)
    print('combo',c,'teacher',rel(teacher_mu,y),'student',rel(mu,y))
    np.savez(f'runs/base{c}.npz',teacher=teacher_mu,student=mu)
