"""Kepler. Catalog-conditioned residual estimation with an independent neural opponent model."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from arena_obs import KITS, QUALITY_IDS, CATEGORIES
from effects import PACKS
from warehouse import WarehouseFactory

S=1_000_000
# Price bins share a fixed scale across the five turns.
STEP=.04
K=73
@lru_cache(None)
def distribution():
    # Posterior statistics keyed by (visible geometry, quality, category or excluded groups).
    f=WarehouseFactory()
    ncat=len(CATEGORIES)
    u=1<<ncat
    rows=np.zeros((6,6,7,ncat+u,9),np.float64)
    for it,w in zip(f.items,f.weights):
        qi=QUALITY_IDS.index(it.quality)+1
        ci=CATEGORIES.index(it.category)
        mean=it.value/S
        body=.32 if mean>4 else mean
        moment=np.array([1,body,mean-body,it.area,body**2,qi==6,qi==5,mean>4,it.area**2])*w
        allowed=np.r_[ci,ncat+np.where((np.arange(u)&(1<<ci))==0)[0]]
        for ww,hh in ((it.width,it.height),(0,0)):
            rows[ww,hh,0,allowed]+=moment
            rows[ww,hh,qi,allowed]+=moment
    p=rows[...,1:]/np.maximum(rows[...,:1],1)
    p[...,3]=np.maximum(p[...,3]-p[...,0]**2,0)
    p[...,7]=np.maximum(p[...,7]-p[...,2]**2,0)
    return p.astype('f')

def encode(z):
    d=z['dense']
    n=len(d)
    j=z['owners'].astype(np.int64,copy=False)
    xx,yy,w,h,q,c,m=z['items'][:,:7].T
    scans=d[:,10].astype(np.int64)
    codes=np.where(c>=0,c,len(CATEGORIES)+scans[j])
    tab=distribution()
    a,b,area,var,red,gold,p,va=tab[w.clip(0,5),h.clip(0,5),q+1,codes].T
    exact=m>=0
    mv=m/S
    a=np.where(exact,np.where(mv>4,.32,mv),a)
    b=np.where(exact,mv-a,b)
    var=np.where(exact,0,var)
    def total(y):
        return np.bincount(j,weights=y,minlength=n)
    def peak(y):
        out=np.zeros(n)
        np.maximum.at(out,j,y)
        return out
    counted=d[:,7]
    cells=d[:,8]
    seen=d[:,59]
    body=total(a)
    excess=total(b)
    fixed=total(np.where(exact,b,0))
    known_s=total(area)
    unknown=tab[0,0,0,len(CATEGORIES)+scans]
    depth=peak(yy+np.maximum(h,1))
    count_est=np.where(counted>0,counted,np.where(cells>0,cells/3.75,35))
    rest_count=np.maximum(0,count_est-seen)
    rem_area=np.maximum(0,np.where(cells>0,cells,130)-known_s)
    rest_area=rem_area/unknown[:,2].clip(.5)
    rest=np.where(counted>0,rest_count,(.45*rest_count+.55*rest_area))
    # A tractable posterior before prices from other seats are observed.
    normal=body+rest*unknown[:,0]
    addon=excess-fixed+rest*unknown[:,1]
    lower=z['floor']/S
    round_id=d[:,2].astype(int)
    allb=z['bids'][:,:4,:].astype('f')/S
    opponents=allb[:,:,1:]
    ranked=np.sort(opponents,axis=2)
    recent=ranked[np.arange(n),np.maximum(0,round_id-2)]
    last=recent[:,-1]
    prev=ranked[np.arange(n),np.maximum(0,round_id-3),2]
    pub=z['public']
    groups=np.zeros((n,11))
    for k in range(2):
        number=pub[:,k,0]
        groups[np.arange(n),number]=np.log1p(pub[:,k,2].clip(min=0))
    f=[normal,addon,fixed,lower,last,round_id,body,total(exact*a),excess-fixed,
       known_s,rest_count,rest_area,rest,depth,peak(a),peak(np.where(exact,0,b)),
       total(var)**.5,total(va)**.5, total(exact),total(w<0),total(q<0),
       total((q<0)*area),total(red),total(gold),total((q==5)*area),
       total((q==4)*area),total((q==5)&(w<0)),total((q==4)&(w<0)),
       total((w==5)&(h==5)),total((w==4)&(h==4)),total((w==3)&(h==3)),
       total((w>0)&(c>=0)&(q<0)),total((q==5)&exact),total((q==4)&exact),
       total((q==5)&(w>0)&~exact),total((q==5)&(c>=0)&~exact),
       unknown[:,0],unknown[:,1],unknown[:,2],unknown[:,4],
       known_s/np.maximum(seen,1),counted,cells,d[:,9],seen,d[:,66],
       d[:,9]-d[:,63:66].sum(1),np.maximum(0,10*depth-known_s),
       lower-fixed,last-prev,last-recent[:,1],last-recent[:,0],last-normal]
    history=ranked.reshape(n,-1)
    age=allb[:,:,0]
    # Use seat trajectories in order of most recent rival quote, invariant to seat rotation.
    order=np.argsort(opponents[np.arange(n),np.maximum(0,round_id-2)],axis=1)
    traj=np.take_along_axis(opponents,order[:,None,:],axis=2)
    f+=[d[:,60:66],groups[:,1:],history,age,traj[:,:3].reshape(n,-1),
        np.eye(7)[d[:,4].astype(int)],np.eye(6)[round_id][:,1:],
        np.eye(12)[d[:,5].astype(int)],(scans[:,None]>>np.arange(6))&1,
        np.take_along_axis(z['players'][:,1:,1],order,axis=1),
        np.log1p(z['prices'].clip(min=0).max(1))]
    return np.column_stack(f).astype('f')

class Forecast(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(n,160),nn.SiLU(),nn.Linear(160,112),nn.SiLU(),
                                 nn.Linear(112,80),nn.SiLU())
        self.bid=nn.Linear(80,K)
        # Mean residual and a nonlinear curve for its conditional expectation.
        self.value=nn.Linear(80,5)
        self.register_buffer('center',torch.zeros(n))
        self.register_buffer('div',torch.ones(n))
    def forward(self,x):
        h=self.trunk(((x-self.center)/self.div).clamp(-5,5))
        l=self.bid(h)
        a=self.value(h)
        return l,a
    def estimates(self,x):
        l,a=self(x)
        grid=torch.arange(K,device=x.device)[None,:]*STEP+STEP/2
        prob=l.softmax(1)
        center=(grid*prob).sum(1,keepdim=True).detach()
        delta=(grid-center).clamp(-.85,.9)
        curve=(a[:,1:2]*delta+a[:,2:3]*delta.abs()+a[:,3:4]*torch.tanh(5*delta)
              +a[:,4:5]*torch.relu(delta-.16))
        avg=x[:,0:1]+a[:,0:1]
        conditional=avg+curve-(curve*prob.detach()).sum(1,keepdim=True)
        return l,prob,avg,conditional
    def objective(self,x,y,h):
        l,p,v,c=self.estimates(x)
        k=(h/STEP).long().clamp(0,K-1)
        y=y.clamp(0,5)
        vc=c.gather(1,k[:,None]).squeeze(1)
        reg=F.smooth_l1_loss(v[:,0],y,beta=.85)+F.smooth_l1_loss(vc,y,beta=.75)
        return reg*5+F.cross_entropy(l,k)+.065*torch.mean(
            (p.cumsum(1)-(torch.arange(K,device=h.device)[None,:]>=k[:,None]).float()).square().sum(1))


@lru_cache(None)
def equipment():
    mapping=np.zeros((len(KITS),7),dtype=np.int64)
    for i,key in enumerate(KITS):
        for j,(_,kind,n,target,fee) in enumerate(PACKS[key][1]):
            if target=='all':
                mapping[i,('full','quality','shape').index(kind)]=j+1
            elif target=='largest':mapping[i,3]=j+1
            elif target=='top':mapping[i,4]=j+1
            elif kind=='total':mapping[i,5]=j+1
    return mapping

class Model(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.cfg=config
        self.nets=nn.ModuleList([Forecast(128) for _ in range(config.get('members',2))])
    def tool(self,d,turn):
        kit=d[:,5].astype(int)
        schedule=self.cfg.get('tools',[0,1,2,-1,-1])
        kind=schedule[turn-1]
        if kind<0:return np.zeros(len(d),np.int64)
        slots=equipment()[kit,kind]
        if kind>=3:
            slots=np.where(slots>0,slots,equipment()[kit,0 if turn==1 else 6])
        return np.where(d[np.arange(len(d)),14+slots]>0,slots,0)
    def select(self,x,r):
        cfg=self.cfg
        pred=[net.estimates(x) for net in self.nets]
        mass=sum(a[1] for a in pred)/len(pred)
        cond=sum(a[1]*a[3] for a in pred)/len(pred)/mass.clamp_min(1e-10)
        ordinary=sum(a[2] for a in pred)/len(pred)
        ratio=(0,2.,1.6,1.3,1.1,1.)[r]
        h=(torch.arange(K,device=x.device)[None,:]+1)*STEP
        price=ratio*h
        tail=x[:,1:2].clamp(0,1.9)*cfg.get('stages',[cfg.get('tail',.72)]*5)[r-1]
        lo=x[:,3:4]
        value=torch.maximum(cond+tail+x[:,2:3]+cfg.get('correction',[0.]*5)[r-1],lo)
        bonus=.10*(h-value).relu()
        continuation=0.
        if r<5:
            # Approximate the option of reaching the next stage with more clues.
            keep=cfg.get('keep',[.62,.6,.53,.37])[r-1]
            benefit=keep*(value-h*1.04).relu()+cfg.get('option',.035)
            survival=((h*ratio*ratio)/STEP).round().long().clamp(max=K)
            continuation=F.pad((mass*benefit).cumsum(1),(1,0))[:,survival[0]]
            continuation=continuation-(mass*benefit).cumsum(1)
        scores=(mass*(value-bonus)).cumsum(1)-mass.cumsum(1)*price+continuation
        score,k=scores.max(1)
        offer=(k+1)*STEP*ratio
        expected=(ordinary+x[:,2:3]+tail)[:,0]
        if r<4:
            guard=cfg.get('guard',[.57,.69,.84])[r-1]
            anchor=torch.full_like(offer,guard)
            anchor=anchor+cfg.get('response',.42)*(x[:,4]-.98).clamp(-.26,.85)
            # Keep most early bids private until a clear opportunity is seen.
            cap=cfg.get('threshold',[2.12,1.88,1.60])[r-1]
            offer=torch.where(expected>cap,offer,torch.minimum(offer,anchor))
            offer=torch.maximum(offer,anchor.clamp(max=guard*1.12)*.75)
        elif r==4:
            offer=torch.where(score>cfg.get('min4',.023),offer,torch.full_like(offer,.46))
        else:
            offer=torch.where(score>cfg.get('min5',.008),offer,torch.zeros_like(offer))
        # The final bin combines all outliers. Only extrapolate for a confirmed floor.
        high=(x[:,3]>3.1)
        extra=torch.maximum(offer,torch.maximum(offer.new_full(offer.shape,2.75),x[:,4]*ratio*1.08))
        offer=torch.where(high,torch.minimum(x[:,3]*.94,extra),offer)
        return torch.where(offer>0,(offer*S).round().long()+7,torch.zeros_like(offer,dtype=torch.long))
    def forward(self,obs,memory=None):
        d=obs['dense'].detach().cpu().numpy()
        r=int(d[0,2])
        device=obs['dense'].device
        if d[0,1]:
            return {'action':torch.as_tensor(self.tool(d,r),device=device,dtype=torch.long)}
        if r==6:
            return {'action':obs['minimum'].long()}
        z={key:val.detach().cpu().numpy() for key,val in obs.items()}
        f=torch.as_tensor(encode(z),device=device)
        with torch.no_grad():
            out={'action':self.select(f,r)}
        if self.training and r==5:out['sample']=f
        return out
    def accumulate_settled(self,steps,values,rivals):
        for rows,f in steps:
            # Censor unobserved extreme events during optional in-Arena updates.
            y=values[rows].float()/S-f[:,2]
            h=rivals[rows].amax(1).float()/S
            for net in self.nets:
                net.objective(f,y,h).backward()
    def update(self,optimizer):
        if all(p.grad is None for p in self.parameters()):return False
        torch.nn.utils.clip_grad_norm_(self.parameters(),1.)
        optimizer.step()
        return True

