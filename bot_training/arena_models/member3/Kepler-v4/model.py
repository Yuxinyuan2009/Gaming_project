"""Kepler-v4. Offline spatial valuation and opponent calibration on the Kepler-v2 backbone."""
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

def relative(z):
    # Each row is a single opponent's visible history, from the player's perspective.
    quote=z['bids'][:,:4,1:].transpose(0,2,1)
    price=(quote/S).astype('f')
    own=(z['bids'][:,:4,0:1].transpose(0,2,1)/S).astype('f')
    tools=z['tools'][:,:4,1:].transpose(0,2,1)
    person=z['players'][:,1:,:]
    role=np.eye(7,dtype='f')[person[:,:,0]]
    first=tools[:,:,0:1]
    a=[price,(price-price.max(1,keepdims=True)),price-own,np.diff(price,axis=2),
       (price>0), (quote==888888), (quote==1),role,
       person[:,:,1:2],tools>0,(first==0),(first==2),(first==4),(first==8),(first==10),(first==17),(first==19)]
    return np.concatenate(a,axis=2).astype('f')

class OpponentNet(nn.Module):
    """A shared seat encoder, aggregation over the three players and joint forecasts."""
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',torch.zeros(128))
        self.register_buffer('sd',torch.ones(128))
        self.register_buffer('pm',torch.zeros(46))
        self.register_buffer('ps',torch.ones(46))
        self.seat=nn.Sequential(nn.Linear(46,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.local=nn.Linear(32,1)
        self.shared=nn.Sequential(nn.Linear(192,144),nn.SiLU(),nn.Linear(144,96),nn.SiLU(),nn.Linear(96,80),nn.SiLU())
        self.bins=nn.Linear(80,K)
        self.gain=nn.Linear(80,6)
        self.tail=nn.Sequential(nn.Linear(80,24),nn.SiLU(),nn.Linear(24,4))
    def forward(self,x,seat):
        u=self.seat(((seat-self.pm)/self.ps).clamp(-5,5))
        h=self.shared(torch.cat([((x-self.mu)/self.sd).clamp(-5,5),u.mean(1),u.amax(1)],1))
        logits=self.bins(h)
        p=logits.softmax(1)
        grid=(torch.arange(K,device=x.device)[None,:]+.5)*STEP
        center=(grid*p).sum(1,keepdim=True).detach()
        diff=(grid-center).clamp(-.85,1.25)
        a=self.gain(h)
        curve=diff*a[:,1:2]+diff.abs()*a[:,2:3]+torch.tanh(6*diff)*a[:,3:4]+(diff-.22).relu()*a[:,4:5]+(-diff-.22).relu()*a[:,5:6]
        avg=x[:,:1]+a[:,:1]
        normal=avg+curve-(curve*p.detach()).sum(1,keepdim=True)
        b=self.tail(h.detach())
        adj=(b[:,:1]+diff*b[:,1:2]+diff.abs()*b[:,2:3]+torch.tanh(6*diff)*b[:,3:4]).clamp(-3.2,2.2)
        return logits,p,avg,normal,adj,self.local(u).squeeze(-1)
    def loss(self,x,seat,v,rare,bid):
        logits,p,avg,normal,adj,local=self(x,seat)
        k=(bid.max(1).values/STEP).long().clamp(0,K-1)
        def pick(y):return y.gather(1,k[:,None]).squeeze(1)
        actual=(v-rare).clamp(0,5)
        cond=pick(normal)
        error=F.smooth_l1_loss(avg[:,0],actual,beta=.90)+F.smooth_l1_loss(cond,actual,beta=.9)
        residual=(rare-x[:,2]).clamp(min=0)
        logmult=pick(adj)
        expected=x[:,1].clamp(.005,1.9)*logmult.exp()
        poisson=(expected-residual*logmult+.027*logmult.square()).mean()
        aux=F.smooth_l1_loss(local,bid.clamp(max=3),beta=.18)
        return F.cross_entropy(logits,k)+5*error+poisson+.65*aux


@lru_cache(None)
def shape_priors():
    fac=WarehouseFactory()
    n=len(CATEGORIES)
    sums=np.zeros((6,6,7,n+(1<<n),5),dtype=np.float64)
    for it,weight in zip(fac.items,fac.weights):
        q=1+QUALITY_IDS.index(it.quality)
        c=CATEGORIES.index(it.category)
        codes=np.r_[c,n+np.flatnonzero((np.arange(1<<n)&(1<<c))==0)]
        value=it.value/1000000.
        ordinary=.32 if value>4 else value
        stat=np.array([1,ordinary,value-ordinary,it.area,q==6])*weight
        for k in (0,q):
            sums[it.width,it.height,k,codes]+=stat
    return [(int(w),int(h),sums[w,h]) for w,h in zip(*np.where(sums[...,0].sum((2,3))>0))]

def prefix2(a):
    b=np.zeros((len(a),a.shape[1]+1,a.shape[2]+1),dtype=np.int16)
    b[:,1:,1:]=a.cumsum(1,dtype=np.int16).cumsum(2,dtype=np.int16)
    return b

def spatial(z,x):
    # Place only visible rectangles and single-cell markers.
    n=len(x)
    j=z['owners'].astype(np.int64,copy=False)
    u,v,w,h,q,c,m=z['items'][:,:7].T
    d=z['dense']
    diff=np.zeros((n,26,11),dtype=np.int16)
    right=u+np.maximum(w,1)
    bottom=v+np.maximum(h,1)
    for yy,xx,val in ((v,u,1),(v,right,-1),(bottom,u,-1),(bottom,right,1)):
        np.add.at(diff,(j,yy,xx),val)
    occ=diff.cumsum(1,dtype=np.int16).cumsum(2,dtype=np.int16)[:,:25,:10]>0
    I=prefix2(occ)
    unknown=(w<0)&(m<0)
    idx=j[unknown]
    a=u[unknown]
    b=v[unknown]
    quality=q[unknown]+1
    red=quality==6
    gold=quality==5
    cat=np.where(c[unknown]>=0,c[unknown],len(CATEGORIES)+d[idx,10].astype(np.int64))
    prior=np.zeros((len(idx),5))
    matched=np.zeros_like(prior)
    uniform=np.zeros_like(prior)
    depth=x[:,13].astype(int)
    area=occ.sum((1,2))
    free=depth*10-area
    total=lambda y:np.bincount(idx,weights=y,minlength=n)
    result=[area,free,area/np.maximum(10*depth,1),d[:,8]-area]
    for W,H,tab in shape_priors():
        boxes=I[:,H:,W:]+I[:,:-H,:-W]-I[:,H:,:-W]-I[:,:-H,W:]
        if (W,H) in ((5,5),(4,4),(3,3),(2,2),(3,1),(2,1)):
            valid=(boxes==0).sum(2)
            cells=valid.cumsum(1)
            gaps=np.where(depth>=H,cells[np.arange(n),np.maximum(0,depth-H)],0)
            result.extend([np.log1p(gaps),gaps>0])
        # Count all placements containing a given marker and no other visible square.
        J=prefix2(boxes==1)
        y0=np.maximum(0,b-H+1)
        x0=np.maximum(0,a-W+1)
        y1=np.minimum(b+1,26-H)
        x1=np.minimum(a+1,11-W)
        count=J[idx,y1,x1]+J[idx,y0,x0]-J[idx,y1,x0]-J[idx,y0,x1]
        stat=tab[quality,cat]
        prior+=stat
        matched+=stat*(count/(W*H))[:,None]
        uniform+=stat*(count>0)[:,None]
        if W==H and W>=2:
            result.extend((total(red*(count>0)),total(red*count/(W*H)),total(gold*(count>0))))
    base=prior[:,1:]/np.maximum(1e-8,prior[:,:1])
    for table in (matched,uniform):
        adj=table[:,1:]/np.maximum(1e-8,table[:,:1])
        shift=adj-base
        peak=np.zeros(n)
        np.maximum.at(peak,idx,adj[:,1])
        result.extend([total(col) for col in shift.T])
        result.extend([total(shift[:,0]*red),total(shift[:,0]*gold),peak,total(adj[:,1])])
    result.extend([total(red*b),total(red*(a==0)),total(red*(b==0)),total(red*(a==9)),
                   total(red*(b>=depth[idx]-2)),total(gold*b)])
    # Composition of precisely sized objects, including category-restricted estimates.
    codes=np.where(c>=0,c,len(CATEGORIES)+d[j,10].astype(np.int64))
    aa,bb,ar,var,pr,pg,pt,_=distribution()[w.clip(0,5),h.clip(0,5),q+1,codes].T
    acc=lambda y:np.bincount(j,weights=y,minlength=n)
    for mask in ((w>0)&(q==5),(w>0)&(q<0),(w>0)&(q==4),(w<0)&(q==5)):
        mask=mask&(m<0)
        result.extend((acc(aa*mask),acc(bb*mask),acc(var*mask)**.5,acc(mask*ar),acc(mask)))
    for Q in (5,4,3):
        result.extend((acc((q==Q)&(m>=0)),acc((q==Q)*m.clip(min=0))/1e6))
    for side in (2,3,4,5):
        mask=(w==side)&(h==side)&(m<0)
        result.extend([acc(mask*(q==5)),acc(mask*(q<0)),acc(mask*bb)])
    result.extend((d[:,68:74],np.maximum(d[:,9]-d[:,63:66].sum(1),0),z['fortune']==6))
    return np.column_stack(result).astype('f')


def context4(x,sp):
    # Archived input and geometry only. Neither the final price nor the warehouse value is an input.
    size=x[:,13]
    count=x[:,41]
    area=x[:,42]
    seen=x[:,44]
    nred=x[:,26]
    prior=x[:,1]
    r=x[:,5].astype(int)
    hist=x[:,69:81].reshape(-1,4,3)
    row=np.arange(len(x))
    last=hist[row,r-2]
    before=hist[row,r-3]
    gap=last[:,2]-last[:,1]
    frac=x[:,3]/np.maximum(.15,x[:,0]+prior+x[:,2])
    body=x[:,0]
    small=sp[:,29]/(.06+prior)
    c1=sp[:,53]
    c2=sp[:,58]
    hot=(sp[:,76:88:3].sum(1))
    # Feature order is fixed by the catalogue and the seat protocol.
    basic=np.column_stack([r==5,body,prior,x[:,3].clip(0,3),x[:,4],x[:,6:18],x[:,18:37],
       x[:,40:53],x[:,53:59],x[:,59:69],x[:,94:101],sp,frac,body-last[:,2],gap,last[:,0],
       last[:,1]-before[:,1],last[:,2]-before[:,2],last.mean(1),np.maximum(last[:,2]-1,0),
       nred/np.maximum(1,seen), area/np.maximum(1,count),sp[:,0]/np.maximum(1,area),
       np.maximum(0,area-sp[:,0]),size*10-x[:,9],x[:,12]*x[:,38],size*10-x[:,12]*x[:,38]-x[:,9],
       small,sp[:,37]/(.06+prior),hot,c1,c2,
       np.minimum(x[:,41]-seen,1),x[:,41]==seen,sp[:,29]*np.minimum(nred,3)])
    tail=np.column_stack([small,sp[:,37]/(.06+prior),prior,body,x[:,3].clip(max=2.5),x[:,8]/(.06+prior),
        sp[:,51]/(.06+prior),sp[:,56]/(.06+prior),sp[:,66]/(.06+prior),
        sp[:,78:88:3]/(.06+prior[:,None]),x[:,26],x[:,19],x[:,12],x[:,46],
        x[:,4]-body,gap,x[:,4],nred>0,sp[:,2],(x[:,41]==seen),x[:,5]==5,
        x[:,94:101],np.maximum(0,area-sp[:,0]),sp[:,0],sp[:,4:12:2],
        x[:,3]-x[:,6],x[:,22],sp[:,40],sp[:,42],x[:,9]-sp[:,0],
        sp[:,16:28:3],sp[:,17:28:3],sp[:,29],sp[:,37],sp[:,94]])
    return basic.astype('f'),tail.astype('f')

def project4(x,sp,head):
    ordinary,rare=context4(x,sp)
    def apply(a,coef):
        return ((a-coef[0])*coef[1]).clip(-4,4)@coef[2]+coef[3][0]
    residual=apply(ordinary,head['body']).clip(-.25,.25)
    mult=np.exp(apply(rare,head['rare']).clip(-1.5,1.1))
    return residual,mult


def rivals4(x,side):
    # Price and tool history for completed rounds only.
    hist=side[:,:,:4].astype('d')
    last=np.sort(hist[:,:,3],axis=1)
    a,b,c=last.T
    start=hist[:,:,0]
    h=hist[:,:,3]
    mx=lambda v:np.max(np.where(v,h,0),axis=1)
    first=np.rint(start*1e6).astype('i8')
    stepped=(np.rint(h*1e6).astype('i8')%4000==7)
    linear=(np.rint(h*1e6).astype('i8')%50000==13)
    low=(h<.05)
    fixed=(first==888888)
    one=first<=1
    prior=np.max(hist[:,:,2],axis=1)
    return np.column_stack([a,b,c,c-b,b-a,prior,c-prior,(c-1.4).clip(0,.8),(c-1.05).clip(-.4,.4),
        (c-1.80).clip(0,.7),np.std(h,1),np.max(h-hist[:,:,2],1),np.min(h-hist[:,:,2],1),
        low.sum(1),fixed.sum(1),stepped.sum(1),linear.sum(1),one.sum(1),mx(stepped),mx(linear),
        mx(one),mx(fixed),mx(first==650013),mx(first==460807),mx(h==.460007),
        x[:,0],x[:,1],x[:,3].clip(0,2),x[:,0]-c,x[:,22],x[:,26],x[:,12],x[:,46],
        x[:,94:101],(side[:,:,35:39]>0).sum((1,2)),(h<.55).sum(1)])

def calibrate4(x,side,p,cfg):
    a=rivals4(x,side)
    bias,scale,mat=cfg['adapt']
    u=np.column_stack((((a-bias)*scale).clip(-3.5,3.5),np.ones(len(a))))@mat
    correction=u[:,0].clip(-.22,.12)
    # Fit a monotone transform on the cumulative probabilities. Saturate at both ends.
    q=np.clip(np.cumsum(p.astype('d'),axis=1)[:,:-1],1.e-6,1-1.e-6)
    logits=np.log(q/(1-q))
    shift=u[:,1:2].clip(-1.1,1.1)
    width=1+u[:,2:3].clip(-.24,.8)
    cdf=1/(1+np.exp(-(logits-shift)/width))
    prob=np.diff(cdf,axis=1,prepend=0.,append=1.)
    return correction,prob


def regime4(side,spec=None):
    # Estimate how much the earlier quotes resemble the two populations used for calibration.
    # Avoid own quotes, model labels, and seat identifiers.
    h=side[:,:,:4].astype('d')
    k=np.rint(h*1e6).astype('i8')
    slopes=np.diff(h,axis=2)
    features=np.column_stack([np.sort(h,axis=1).reshape(len(h),-1),h.std(1),
        (k==1).sum(1),(k==888888).sum(1),(k==0).sum(1),(k%4000==7).sum(1),
        (k%50000==13).sum(1),(k==460807).sum(1),(k==650013).sum(1),
        (k==460007).sum(1),(h<.2).sum(1), (slopes<-.15).sum(1),
        (slopes>.35).sum(1),np.abs(slopes).mean(1), (side[:,:,35:39]>0).sum(1)])
    if spec is None:return features
    center,inv,coef=spec['domain']
    score=((features-center)*inv).clip(-4,4)@coef[:-1]+coef[-1]
    return 1/(1+np.exp(-score.clip(-15,15)))


def finalize4(x,p,body,extra,old,updates,weights):
    residual,mult,correction,prob=updates
    a,b,c,d=weights
    grid=np.arange(1,74,dtype='f')[None,:]*.04
    mass=p+(prob-p)*d
    # The geometry estimate is fitted on a different population. Center its ordinary residual.
    shift=a*(residual+.026)+c*correction
    estimate=body+shift[:,None]+x[:,2:3]+extra*(1+b*(mult[:,None]-1))
    value=np.maximum(estimate,x[:,3:4])
    bonus=.1*np.maximum(0,grid-value)
    score=np.cumsum(mass*(value-bonus),axis=1,dtype='d')-np.cumsum(mass,axis=1,dtype='d')*grid
    k=score.argmax(1)
    # Break common last-round grid ties with a small positive tick.
    offer=(k+1)*40000+23
    # If passing, keep a low quote below the seat's guaranteed bound.
    safe=np.maximum(0,np.rint(x[:,3].astype('d')*1e6).astype(np.int64)-16)
    offer=np.where(score.max(1)>.008,offer,safe)
    preserve=(x[:,3]>3.1)|(x[:,2]>.1)
    return np.where(preserve,old,offer).astype(np.int64)


def update_terms4(x,side,p,head,sp=None):
    if sp is None:
        residual,mult=np.full(len(x),-.026),np.ones(len(x))
    else:
        residual,mult=project4(x,sp,head)
    correction,prob=calibrate4(x,side,p,head)
    lower=head['mix_floor']
    weight=lower+(1-lower)*regime4(side,head)
    return residual,mult,correction*weight,p+(prob-p)*weight[:,None]
def predict4(x,side,p,body,extra,old,head,sp=None):
    updates=update_terms4(x,side,p,head,sp)
    return finalize4(x,p,body,extra,old,updates,head['blend'])


class Model(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.cfg=config
        self.late=OpponentNet()
        self.nets=nn.ModuleList([Forecast(128) for _ in range(config.get('members',2))])
    def tool(self,d,turn):
        kit=d[:,5].astype(int)
        schedule=self.cfg.get('tools',[0,1,2,-1,-1])
        kind=schedule[turn-1]
        if kind<0:return np.zeros(len(d),np.int64)
        slots=equipment()[kit,kind]
        if kind>=3:
            slots=np.where(slots>0,slots,equipment()[kit,0 if turn==1 else 6])
        ok=d[np.arange(len(d)),14+slots]>0
        if turn>=2:
            ok &= d[np.arange(len(d)),30+slots]<=self.cfg.get('cost',10000)
        return np.where(ok,slots,0)
    def select(self,x,r,seats=None,observed=None):
        cfg=self.cfg
        pred=[net.estimates(x) for net in self.nets]
        mass=sum(a[1] for a in pred)/len(pred)
        cond=sum(a[1]*a[3] for a in pred)/len(pred)/mass.clamp_min(1e-10)
        ordinary=sum(a[2] for a in pred)/len(pred)
        scale=1.
        if r>=3 and seats is not None:
            share=cfg.get("late_weight",[.75,.85,.85])[r-3]
            _,prob,mean,curve,tail_log,_=self.late(x,seats)
            if share:
                joint=(1-share)*mass*cond+share*prob*curve
                mass=(1-share)*mass+share*prob
                cond=joint/mass.clamp_min(1e-10)
                ordinary=(1-share)*ordinary+share*mean
                scale=1+cfg.get('tail_weight',.4)*(tail_log.exp().clamp(.2,3.5)-1)
        ratio=(0,2.,1.6,1.3,1.1,1.)[r]
        h=(torch.arange(K,device=x.device)[None,:]+1)*STEP
        price=ratio*h
        tail=x[:,1:2].clamp(0,1.9)*cfg.get('stages',[cfg.get('tail',.72)]*5)[r-1]
        tail=tail*scale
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
        expected=(ordinary+x[:,2:3]+(tail*mass).sum(1,keepdim=True))[:,0]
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
            # Optional light correction for high estimates with simultaneous strong quotes.
            d=(expected-x[:,4]).clamp(0,.85)
            bonus4=cfg.get('closing',0.)
            if bonus4:
                inc=(d-.24).relu()*bonus4
                offer=torch.where(offer>.46,torch.minimum(offer+inc,torch.maximum(expected,offer)),offer)
        else:
            offer=torch.where(score>cfg.get('min5',.008),offer,torch.zeros_like(offer))
        # The final bin combines all outliers. Only extrapolate for a confirmed floor.
        high=(x[:,3]>3.1)
        extra=torch.maximum(offer,torch.maximum(offer.new_full(offer.shape,2.75),x[:,4]*ratio*1.08))
        offer=torch.where(high,torch.minimum(x[:,3]*.94,extra),offer)
        original=torch.where(offer>0,(offer*S).round().long()+7,torch.zeros_like(offer,dtype=torch.long))
        if r!=5 or seats is None:
            return original
        # Round five only. The v2 preset uses the seat model at full weight.
        fx=x.detach().cpu().numpy()
        sx=seats.detach().cpu().numpy()
        geometry=spatial(observed,fx) if observed is not None else None
        bid=predict4(fx,sx,prob.detach().cpu().numpy(),curve.detach().cpu().numpy(),
                     tail.detach().cpu().numpy(),original.detach().cpu().numpy(),cfg['kepler4'],geometry)
        return torch.as_tensor(bid,device=x.device,dtype=torch.long)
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
            side=torch.as_tensor(relative(z),device=device) if r>=3 else None
            out={'action':self.select(f,r,side,z)}
        if self.training and r==5:out['sample']=(f,side)
        return out
    def accumulate_settled(self,steps,values,rivals):
        for rows,(f,side) in steps:
            # Censor unobserved extreme events during optional in-Arena updates.
            y=values[rows].float()/S-f[:,2]
            h=rivals[rows].amax(1).float()/S
            # Arena reports final value but not the largest item. During continuation
            # update the common value and quote heads only on bounded observations.
            valid=y<4
            if valid.any():
                use=f[valid]
                quotes=rivals[rows][valid].float()/S
                logits,p,avg,conditional,_,local=self.late(use,side[valid])
                labels=y[valid].clamp(0,4)
                bins=(h[valid]/STEP).long().clamp(0,K-1)
                value=conditional.gather(1,bins[:,None]).squeeze(1)
                loss=F.cross_entropy(logits,bins)+F.smooth_l1_loss(value,labels)+F.smooth_l1_loss(avg[:,0],labels)
                loss.backward()
    def update(self,optimizer):
        if all(p.grad is None for p in self.parameters()):return False
        torch.nn.utils.clip_grad_norm_(self.parameters(),1.)
        optimizer.step()
        return True

