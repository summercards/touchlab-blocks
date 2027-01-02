"""Live volume-constrained grip. All solver coordinates are normalized to the gel radius."""
import io, pkgutil
from functools import lru_cache
import numpy as np
from . import clay_cycle

MM=74.
HAND_UNIT=.0335/1.55
OFFSET=np.array([-.012,.01,.026,.046,-.034])
TARGET=2.065
UP=np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
NAMES=('食指','中指','无名指','小指','拇指')

def world(coords):
    return (coords@UP*MM).astype('f')

def smooth(u):
    u=np.clip(u,0.,1.)
    return u*u*(3.-2.*u)

def drive(t):
    # Brace, yield, sustained squeeze, short give before closure.
    a=t-.846
    return (.43+.26*smooth(a/.143)-.19*smooth((a-.143)/.115)
            +.50*smooth((a-.25)/.30)-.23*smooth((t-1.454)/.088)+.23*smooth((t-1.548)/.025))

def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-10)

def volume(points,faces):
    a,b,c=points.astype(float,copy=False)[faces.T]
    return np.einsum('ij,ij->',a,np.cross(b,c))/6.

class Surface:
    def __init__(self):
        with np.load(io.BytesIO(pkgutil.get_data(__package__,'palm_input.npz'))) as z:
            self.direction=z['d'].astype(float)
            self.faces=z['faces']
            self.age=z['age']
            self.rotation=z['rotation']
            self.rest=z['spread']
            self.tight=z['clench']
        a=self.faces.ravel()
        b=np.roll(self.faces,-1,axis=1).ravel()
        self.neighbors=b[np.argsort(a,kind='stable')]
        self.degree=np.bincount(a)
        self.start=np.r_[0,self.degree.cumsum()[:-1]]
        self.digit=np.repeat(np.arange(5),12)
        self.distal=np.arange(60)%12>=8
        self.tip_gain=np.array([1.30,1.12,.97,1.03,.79])[self.digit[self.distal]]
        self.pad=np.where(self.digit<4,.14,.177)

    def spread(self,x,count):
        v=x.astype('f')
        for _ in range(count):
            total=np.add.reduceat(v[self.neighbors],self.start,dtype=float)
            v=(v*.21+total*(.79/self.degree)).astype('f')
        return v.astype(float)

    def solve(self,roots,tips,plane,load,rate,roll=1.,target=TARGET):
        k=np.clip((load-.425)/.575,0,1)
        center=np.array([-.009,.211-.056*k,.004+.008*k])
        axes=np.array([.99-.037*k,.695-.025*k-.009*rate,.873-.012*k])
        base=self.direction*axes
        length=np.linalg.norm(base,axis=1)
        direction=base/length[:,None]
        chain=np.concatenate((roots[:,None],tips.reshape(5,3,3)),axis=1)
        samples=chain[:,:-1,None]+np.diff(chain,axis=1)[:,:,None]*np.arange(1,5)[None,None,:,None]*.25
        pads=samples.reshape(60,3)-center
        dist=np.linalg.norm(pads,axis=1)
        axes_p=unit(pads)
        angle=1.-np.einsum('ij,kj->ik',direction,axes_p)
        width=.223+.126*(1.-np.minimum(1.,dist))
        falloff=np.exp(-angle/width**2)
        falloff[angle>.55]=0.
        depth=np.maximum(0.,length[:,None]-dist+self.pad)
        indent=.356*falloff*np.tanh(depth/.32)
        dent=.687*np.sum(indent**4,axis=1)**.25
        shade=np.max(falloff*smooth((depth+.19)/.34),axis=1)
        tip_depth=np.maximum(0.,depth[:,self.distal]-.34*self.pad[self.distal])
        close=angle[:,self.distal]
        edge=.316*self.tip_gain*np.tanh(tip_depth/.32)*np.exp(-close/.034)
        edge[close>.55]=0.
        relief=self.spread(edge.max(axis=1),3)
        spaces=unit(axes_p[[5,17]]+axes_p[[17,29]])
        rollup=np.exp((direction@spaces.T-1.)/.038).sum(axis=1)
        radial=self.spread(1.-dent/length+roll*(.078-.038*k)*rollup,8)
        x,_,z=self.direction.T
        free=1.05-.435*smooth(z+.45)-.272*smooth(abs(x))+.166*smooth(x+.45)*smooth(-z-.09)
        mobile=self.spread((.45+.55*(1.-shade))*free,10)
        def inflate(p):
            multiplier=radial+mobile*p-relief*(.40+.58*p)
            points=center+base.astype('f').astype(float)*multiplier[:,None]
            gap=points@plane[:3]+plane[3]
            points-=.5*(gap+np.sqrt(gap**2+.012))[:,None]*plane[:3]
            points=points.astype('f')
            return volume(points,self.faces),points
        last=0.
        v0=inflate(last)[0]
        p=.08
        v,points=inflate(p)
        for _ in range(6):
            if abs(v-target)<1.e-5 or abs(v-v0)<1.e-10:break
            last,p=p,float(np.clip(p+(target-v)*(p-last)/(v-v0),-.25,.90))
            v0=v
            v,points=inflate(p)
        # Re-evaluate proximity after pressure compensation, using actual fingertip positions.
        xyz=points.astype(float)-center
        distances=(xyz*xyz).sum(1)[:,None]+dist**2-2.*np.einsum('ij,kj->ik',xyz,pads)
        near=np.sqrt(np.maximum(0.,distances.min(1)))
        self.occlusion=self.spread(np.minimum(1.,.48*self.spread(shade,1)+.68*(1.-smooth((near-.106)/.238))),1)
        # Read-only diagnostics. Measure displacement against the free, pressurised
        # surface, including the palm's unilateral correction. Keep the raw
        # contact contribution even where a neighbouring fold rolls upwards.
        pad_loss=length*(self.spread(dent/length,8)+relief*(.40+.58*p))
        before=center+base*(radial+mobile*p-relief*(.40+.58*p))[:,None]
        gap=before@plane[:3]+plane[3]
        support=.5*(gap+np.sqrt(gap*gap+.012))
        self.compression_mm=np.hypot(pad_loss,support)*MM
        self.chains=world(chain)
        return points,dict(pressure=float(p),volume=float(v),error=abs(v/target-1.),
                           effort=float(load),span_mm=float(np.ptp(points[:,0]))*MM)

class Grip:
    def __init__(self,flow,fixed):
        self.surface=Surface()
        self.fixed=fixed
        self.top=clay_cycle._get_topo(flow,fixed)
        self.roots=np.round([part[0] for part in self.top.parts],3)
        self.lengths=np.round([part[2] for part in self.top.parts],3)
        self.hand=self.top.bind.copy()
        self.layers=[]
        for part in self.top.parts:
            # Reuse Fixed's actual joint subsets, including each pad and proximal sphere.
            self.layers.append([fixed.subset(part,np.flatnonzero(part[8][:,j]>.5)) for j in range(3)])

    def evaluate(self,frame,force=1.,manual=False,roll=1.,weights=(1.,)*5,include_hand=True,curl=0.,target=TARGET):
        s=self.surface
        i=int(np.clip(frame-1,0,len(s.age)-1))
        t=s.age[i]
        force=np.clip(force,0.,1.)
        if manual:
            load=.43+.57*force
            rate=0.
            local=np.full(5,load)
        else:
            load=.43+(drive(t)-.43)*force
            rate=100.*(drive(t)-drive(t-.01))*force
            local=.43+(drive(t+OFFSET)-.43)*force
        local=.43+(local-.43)*np.clip(weights,0.,1.)
        self.added=np.clip((local-.43)/.57,0.,1.)
        amount=smooth((local-.41)/.59)
        directions=unit(s.rest+(s.tight-s.rest)*amount[:,None,None])
        if curl:
            # Extra flexion commanded after the reference grip for the rupture experiment.
            # Angle about the transverse axis in each digit's bending plane.
            a=np.asarray([.21,.48,.78])*curl
            side=unit(np.column_stack([self.roots[:,1]-76.,-self.roots[:,0],np.zeros(5)]))
            side[-1]=unit(np.array([-.9,-.36,0.]))
            axis=side[:,None,:]
            directions=unit(directions*np.cos(a)[None,:,None]-np.cross(axis,directions)*np.sin(a)[None,:,None]
                 +axis*np.sum(directions*axis,axis=2,keepdims=True)*(1.-np.cos(a)[None,:,None]))
        H=s.rotation[i]
        anchor=np.array([0.,76.-3.*load,-28.+5.8*load])
        def transform(p):return ((p-anchor)*(.78*HAND_UNIT))@H.T
        roots=transform(self.roots)
        tips=transform(self.roots[:,None]+np.cumsum(self.lengths[:,:,None]*directions,axis=1))
        plane=np.r_[H[:,2],-transform(np.array([0.,75.,-15.2]))@H[:,2]]
        points,stats=s.solve(roots,tips,plane,load,rate,roll,target)
        hand=None
        if include_hand:
            for d,layers in enumerate(self.layers):
                origin=self.roots[d].copy()
                for j,part in enumerate(layers):
                    y=directions[d,j]
                    x=unit(np.array([y[1],-y[0],0.]))
                    z=np.cross(x,y)
                    self.hand[part[9]]=(origin+part[5][:,None]*x+part[3][:,j,None]*y+part[4][:,j,None]*z)
                    origin+=self.lengths[d,j]*y
            hand=transform(self.hand)
        return points,hand,stats,roots,tips.reshape(-1,3),plane

@lru_cache(maxsize=1)
def solver(flow,fixed):
    return Grip(flow,fixed)

