"""Minimal NumPy neural regression; trainable CNN, DNN, LSTM and GRU.
No alternative framework dependency. All networks use explicit backpropagation.
"""
import numpy as np

class Param:
    def __init__(self, value):
        self.value=np.asarray(value,dtype=np.float32)
        self.grad=np.zeros_like(self.value)
        self.m=np.zeros_like(self.value)
        self.v=np.zeros_like(self.value)

def init(rng, shape, gain=1.):
    return Param(rng.normal(0,gain/np.sqrt(shape[0]),shape).astype(np.float32))

class Linear:
    def __init__(self,n,h,rng,gain=1.):
        self.w,self.b=init(rng,(n,h),gain),Param(np.zeros(h))
        self.params=[self.w,self.b]
    def forward(self,x,train):
        self.x=x
        return x@self.w.value+self.b.value
    def backward(self,g):
        self.w.grad[:]=self.x.T@g
        self.b.grad[:]=g.sum(0)
        return g@self.w.value.T

class BN:
    def __init__(self,n):
        self.gamma,self.beta=Param(np.ones(n)),Param(np.zeros(n))
        self.params=[self.gamma,self.beta]
        self.running_mean=np.zeros(n,dtype=np.float32)
        self.running_var=np.ones(n,dtype=np.float32)
    def forward(self,x,train):
        if train:
            m=x.mean(0); v=x.var(0)
            self.running_mean=.9*self.running_mean+.1*m
            self.running_var=.9*self.running_var+.1*v
        else:
            m,v=self.running_mean,self.running_var
        self.iv=1/np.sqrt(v+1e-5)
        self.z=(x-m)*self.iv
        return self.gamma.value*self.z+self.beta.value
    def backward(self,g):
        self.gamma.grad[:]=(g*self.z).sum(0)
        self.beta.grad[:]=g.sum(0)
        g=g*self.gamma.value
        return self.iv*(g-g.mean(0)-self.z*(g*self.z).mean(0))

class Activation:
    params=[]
    def __init__(self,alpha=.01): self.alpha=alpha
    def forward(self,x,train):
        self.mask=x>0
        return np.where(self.mask,x,self.alpha*x)
    def backward(self,g): return g*np.where(self.mask,1.,self.alpha).astype(np.float32)

class Dropout:
    params=[]
    def __init__(self,p,rng): self.p,self.rng=p,rng
    def forward(self,x,train):
        self.mask=(self.rng.random(x.shape)>=self.p).astype(np.float32)/(1-self.p) if train else 1.
        return x*self.mask
    def backward(self,g): return g*self.mask

class ConvPool:
    """Valid 1D convolution -> ReLU -> non-overlap maxpool 2 -> flatten."""
    def __init__(self,n,k,f,rng):
        self.k,self.f=k,f
        self.w,self.b=init(rng,(n*k,f),np.sqrt(2)),Param(np.zeros(f))
        self.params=[self.w,self.b]
    def forward(self,x,train):
        windows=np.lib.stride_tricks.sliding_window_view(x,self.k,axis=1).transpose(0,1,3,2)
        B,T,K,C=windows.shape
        self.B,self.T=B,T
        self.cols=windows.reshape(B*T,K*C)
        self.z=(self.cols@self.w.value+self.b.value).reshape(B,T,self.f)
        z=np.maximum(self.z[:,:T//2*2],0).reshape(B,T//2,2,self.f)
        self.argmax=z.argmax(2)
        return z.max(2).reshape(B,-1)
    def backward(self,g):
        B,T,F=self.B,self.T,self.f
        p=np.zeros((B,T//2,2,F),dtype=np.float32)
        np.put_along_axis(p,self.argmax[:,:,None,:],g.reshape(B,T//2,1,F),axis=2)
        dz=np.zeros((B,T,F),dtype=np.float32)
        dz[:,:T//2*2]=p.reshape(B,T//2*2,F)
        dz=(dz*(self.z>0)).reshape(B*T,F)
        self.w.grad[:]=self.cols.T@dz;self.b.grad[:]=dz.sum(0)

        return None

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30,30)))

class Recurrent:
    """Unidirectional one-layer LSTM or reset-before GRU with full BPTT."""
    def __init__(self,n,h,kind,rng,return_sequences=False):
        self.n,self.h,self.kind=n,h,kind
        self.return_sequences=return_sequences
        self.w=init(rng,(n+h,h*(4 if kind=="lstm" else 3)))
        self.b=Param(np.zeros(h*(4 if kind=="lstm" else 3)))
        self.params=[self.w,self.b]
    def forward(self,x,train):
        B,T,C=x.shape; H=self.h
        h=np.zeros((B,H),dtype=np.float32); c=np.zeros_like(h)
        self.cache=[]; states=[]
        W,b=self.w.value,self.b.value
        for j in range(T):
            a=np.concatenate([x[:,j],h],1)
            if self.kind=="lstm":
                i,f,g,o=np.split(a@W+b,4,axis=1)
                i,f,g,o=sigmoid(i),sigmoid(f),np.tanh(g),sigmoid(o)
                cn=f*c+i*g
                h=o*np.tanh(cn)
                self.cache.append((a,c,i,f,g,o,cn))
                c=cn
            else:
                z,r=np.split(a@W[:,:2*H]+b[:2*H],2,axis=1)
                z,r=sigmoid(z),sigmoid(r)
                q=np.concatenate([x[:,j],r*h],1)
                v=np.tanh(q@W[:,2*H:]+b[2*H:])
                self.cache.append((a,h,z,r,q,v))
                h=z*h+(1-z)*v
            states.append(h.copy())
        return np.stack(states,axis=1) if self.return_sequences else h
    def backward(self,dh):
        W=self.w.value;H=self.h;N=self.n
        dW=np.zeros_like(W); db=np.zeros_like(self.b.value)
        upstream=dh if self.return_sequences else None
        if self.return_sequences:dh=np.zeros_like(upstream[:,0])
        dc=np.zeros_like(dh)
        dx=np.zeros((dh.shape[0],len(self.cache),N),np.float32)
        for j in reversed(range(len(self.cache))):
            cache=self.cache[j]
            if upstream is not None:dh=dh+upstream[:,j]
            if self.kind=="lstm":
                a,cprev,i,f,g,o,c=cache
                tc=np.tanh(c)
                do=dh*tc; dc=dc+dh*o*(1-tc*tc)
                di=dc*g; dg=dc*i; df=dc*cprev
                dc=dc*f
                dz=np.concatenate([di*i*(1-i),df*f*(1-f),dg*(1-g*g),do*o*(1-o)],1)
                dW+=a.T@dz;db+=dz.sum(0)
                dcat=dz@W.T;dx[:,j]=dcat[:,:N];dh=dcat[:,N:]
            else:
                a,hprev,z,r,q,v=cache
                dz=dh*(hprev-v)*z*(1-z)
                dv=dh*(1-z)*(1-v*v)
                dq=dv@W[:,2*H:].T
                dr=dq[:,N:]*hprev*r*(1-r)
                drhz=np.concatenate([dz,dr],1)
                dW[:,:2*H]+=a.T@drhz;db[:2*H]+=drhz.sum(0)
                dW[:,2*H:]+=q.T@dv;db[2*H:]+=dv.sum(0)
                dcat=drhz@W[:,:2*H].T;dx[:,j]=dq[:,:N]+dcat[:,:N];dh=dh*z+dq[:,N:]*r+dcat[:,N:]
        self.w.grad[:]=dW; self.b.grad[:]=db
        return dx

class Network:
    def __init__(self,model,n,p,seed):
        self.rng=np.random.default_rng(seed)
        if model=="dnn":
            layers=[]
            for h in p["hidden"]:
                layers += [BN(n),Linear(n,h,self.rng,np.sqrt(2)),Activation(.01),Dropout(p["dropout"],self.rng)]
                n=h
            self.layers=layers+[BN(n),Linear(n,1,self.rng)]
        elif model=="cnn":
            k,f=p["kernel"],p["filters"]
            self.layers=[ConvPool(n,k,f,self.rng),Dropout(p["dropout"],self.rng),Linear(((20-k+1)//2)*f,1,self.rng)]
        else:
            h=p["units"]
            self.layers=[]
            for i in range(p.get("layers",1)):
                self.layers += [Recurrent(n,h,model,self.rng,return_sequences=i<p.get("layers",1)-1),Dropout(p["dropout"],self.rng)]
                n=h
            self.layers.append(Linear(h,1,self.rng))
        self.params=[p for l in self.layers for p in l.params]
        self.t=0
    def forward(self,x,train):
        for layer in self.layers: x=layer.forward(x,train)
        return x.ravel()
    def backward(self,g):
        g=g.reshape(-1,1)
        for layer in reversed(self.layers): g=layer.backward(g)
    def step(self,lr,decay):
        self.t+=1

        norm=np.sqrt(sum(float((p.grad*p.grad).sum()) for p in self.params))
        scale=min(1.,5./max(norm,1e-12))
        for p in self.params:
            g=p.grad*scale
            p.m=.9*p.m+.1*g;p.v=.999*p.v+.001*g*g
            p.value-=lr*(p.m/(1-.9**self.t)/(np.sqrt(p.v/(1-.999**self.t))+1e-8)+decay*p.value)
    def checkpoint(self):
        return [p.value.copy() for p in self.params],[(l.running_mean.copy(),l.running_var.copy()) for l in self.layers if isinstance(l,BN)]
    def restore(self,state):
        for p,v in zip(self.params,state[0]): p.value[:]=v
        for l,(m,v) in zip([l for l in self.layers if isinstance(l,BN)],state[1]):
            l.running_mean[:]=m;l.running_var[:]=v

def train_network(model,p,x,y,xp,seed,epochs=30,patience=6,vy=None):
    x=np.asarray(x,np.float32);y=np.asarray(y,np.float32);xp=np.asarray(xp,np.float32)
    net=Network(model,x.shape[-1],p,seed)
    rng=np.random.default_rng(seed+1234)
    best=np.inf; best_state=None; best_epoch=0
    for epoch in range(1,epochs+1):
        order=rng.permutation(len(x));bs=p.get("batch",32)
        chunks=[order[i:i+bs] for i in range(0,len(x),bs)]
        if len(chunks)>1 and len(chunks[-1])==1:
            chunks[-1]=np.r_[chunks[-2][-1:],chunks[-1]];chunks[-2]=chunks[-2][:-1]
        for ix in chunks:
            e=net.forward(x[ix],True)-y[ix]
            g=(np.clip(e,-1,1) if model=="dnn" else 2*e)/len(ix)
            net.backward(g.astype(np.float32))
            net.step(p["lr"],p.get("decay",0))
        if vy is not None:
            pred=net.forward(xp,False);mse=float(np.mean((vy-pred)**2))
            if mse<best:
                best=mse;best_epoch=epoch;best_state=net.checkpoint()
            if epoch-best_epoch>=patience: break
    if vy is not None:
        if best_state is None: raise RuntimeError("Training failed")
        net.restore(best_state)
    else: best_epoch=epochs
    pred=net.forward(xp,False)
    if not np.isfinite(pred).all(): raise ValueError("non-finite neural forecast")
    return pred,best_epoch
