"""Small neural behavior-cloning policy implemented using NumPy."""
import numpy as np

class Policy:
    def __init__(self, input_dim, seed=7, hidden=64):
        rng=np.random.default_rng(seed)
        self.w1=rng.normal(0, np.sqrt(2/input_dim), (input_dim,hidden)).astype(np.float32)
        self.b1=np.zeros(hidden,dtype=np.float32)
        self.w2=rng.normal(0, np.sqrt(2/hidden), (hidden,6)).astype(np.float32)
        self.b2=np.zeros(6,dtype=np.float32)
    @property
    def params(self):
        return [self.w1,self.b1,self.w2,self.b2]
    def logits(self, x):
        return np.maximum(x@self.w1+self.b1,0)@self.w2+self.b2
    def act(self,x):
        return int(np.argmax(self.logits(x[None,:])[0]))
    def train(self, x, y, xv, yv, epochs=70, batch=128, lr=.004, seed=8):
        rng=np.random.default_rng(seed); m=[np.zeros_like(p) for p in self.params]; v=[np.zeros_like(p) for p in self.params]
        history=[]; step=0
        for epoch in range(epochs):
            for ids in np.array_split(rng.permutation(len(x)), max(1,len(x)//batch)):
                xb=x[ids]; yb=y[ids]
                z=xb@self.w1+self.b1; h=np.maximum(z,0); scores=h@self.w2+self.b2
                prob=np.exp(scores-scores.max(axis=1,keepdims=True)); prob/=prob.sum(axis=1,keepdims=True)
                prob[np.arange(len(ids)),yb]-=1; prob/=len(ids)
                dh=(prob@self.w2.T)*(z>0)
                grads=[xb.T@dh,dh.sum(0),h.T@prob,prob.sum(0)]
                step+=1
                for i,(p,g) in enumerate(zip(self.params,grads)):
                    m[i]=.9*m[i]+.1*g; v[i]=.999*v[i]+.001*g*g
                    p-=lr*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
            history.append({"epoch":epoch+1,"train_accuracy":float((self.logits(x).argmax(1)==y).mean()),
                            "validation_accuracy":float((self.logits(xv).argmax(1)==yv).mean())})
        return history
    def save(self,path):
        np.savez_compressed(path,w1=self.w1,b1=self.b1,w2=self.w2,b2=self.b2)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            model=cls(data["w1"].shape[0],hidden=data["w1"].shape[1])
            for i,name in enumerate(("w1","b1","w2","b2")):
                setattr(model,name,data[name].copy())
        return model
