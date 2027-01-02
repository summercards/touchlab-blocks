"""Mounted tissue in a translating support frame. SI, no prescribed vertex animation."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import math
if __package__:
    from . import wave_ball as wave, pickup
else:
    import wave_ball as wave, pickup
norm,unit,RAD,smooth=wave.norm,wave.unit,wave.RAD,wave.smooth
FPS=30
END=106
ANGLES=(0.,90.,110.,180.)
ORIENT=('平放','竖直','斜置','倒挂')
TASK=('摇板','包握','重揉','握住摇板','摇板重揉')
def title(i):
    if i>=20:return ('香蕉 · 轻触滑动','香蕉 · 握压滑动')[i-20]
    return ORIENT[i%4]+' · '+TASK[i//4]
@dataclass(frozen=True)
class Settings:
    index:int=0
    angle:float=0.
    g:float=9.81
    mass:float=.32
    stiffness:float=1.
    damping:float=1.
    grip:float=1.
    friction:float=.62
    amplitude:float=.012
    rate:float=3.35
    stroke:float=.012
    offset:float=0.
    @property
    def fruit(self):return self.index>=20
    @property
    def task(self):return self.index//4
def preset(i):
    if i>=20:return Settings(i,mass=.51,stroke=.061)
    return Settings(i,angle=ANGLES[i%4])

def orientation(c):
    if c.fruit:return np.array([[0.,0.,1.],[0.,-1.,0.],[1.,0.,0.]])
    a=math.radians(c.angle)
    return np.array([[1.,0.,0.],[0.,math.cos(a),math.sin(a)],[0.,-math.sin(a),math.cos(a)]])

def shake(t,c):
    if c.task not in (0,3,4):return np.zeros(3)
    start=.24 if c.task==0 else .97
    if t<=start or t>=2.68:return np.zeros(3)
    u=t-start
    ramp=smooth(u/.20)*smooth((2.68-t)/.23)
    a=math.tau*c.rate*u
    return c.amplitude*ramp*np.array([.24*math.sin(a),math.sin(a),.44*math.sin(a+.84)])

def cross(a,b):
    return np.stack((a[:,1]*b[:,2]-a[:,2]*b[:,1],a[:,2]*b[:,0]-a[:,0]*b[:,2],a[:,0]*b[:,1]-a[:,1]*b[:,0]),1)
def volume(x,faces):
    a,b,c=x[faces.T]
    return np.einsum('ij,ij->',a,cross(b,c))/6.

def hemi():
    # Start from an octahedron. The boundary circle is also the inner edge of the plate.
    p=[[0.,0.,1.]]+[[math.cos(a),math.sin(a),0.] for a in np.arange(4)*math.pi/2]
    f=[(0,i+1,(i+1)%4+1) for i in range(4)]
    for _ in range(4):
        mid={}
        def split(i,j):
            key=tuple(sorted((i,j)))
            if key not in mid:
                mid[key]=len(p)
                p.append(unit(np.add(p[i],p[j])))
            return mid[key]
        new=[]
        for i,j,k in f:
            a,b,d=split(i,j),split(j,k),split(k,i)
            new.extend([(i,a,d),(a,j,b),(b,k,d),(a,b,d)])
        f=new
    rest=np.array(p)*.064
    pin=rest[:,2]<1.e-7
    ring=np.flatnonzero(pin)
    ring=ring[np.argsort(np.arctan2(rest[ring,1],rest[ring,0]))]
    return rest,np.array(f),pin,ring

def banana():
    # Arc length axis X, five soft longitudinal ridges, neck and terminal stalk.
    x=np.linspace(-.164,.164,45)
    t=x/.164
    r=.043*(1.-.22*t*t)
    r*=np.interp(t,[-1,-.98,-.94,-.83,-.63,.60,.73,.82,.89,.97,1],
                   [.12,.36,.7,.92,1.,1.,.92,.67,.33,.27,.3])
    n=26
    a=np.arange(n)*math.tau/n
    radius=r[:,None]*(1.+.035*np.cos(5*a))
    y=radius*np.cos(a)
    z=.047*t[:,None]**2+radius*np.sin(a)
    pts=np.stack((np.broadcast_to(x[:,None],y.shape),y,z),2).reshape(-1,3)
    f=[]
    for i in range(len(x)-1):
        for j in range(n):
            a=i*n+j;b=i*n+(j+1)%n
            f.extend([(a,b,a+n),(b,b+n,a+n)])
    for j in range(1,n-1):
        a=len(pts)-n
        f.extend([(0,j+1,j),(a,a+j,a+j+1)])
    return pts,np.array(f),abs(pts[:,0])>=.155,np.array([],int)

@lru_cache(maxsize=2)
def geometry(fruit):
    y,f,pin,ring=banana() if fruit else hemi()
    e=np.unique(np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    a,b=np.vstack([e,e[:,::-1]]).T
    deg=np.bincount(a,minlength=len(y))
    adj=np.tile(np.arange(len(y))[:,None],(1,deg.max()))
    order=np.argsort(a)
    adj[a[order],np.arange(len(a))-np.repeat(np.cumsum(deg)-deg,deg)]=b[order]
    i,j,k=y[f.T]
    normal=cross(j-i,k-i)
    def accum(values):return np.column_stack([np.bincount(f.ravel(),np.repeat(v,3),minlength=len(y)) for v in values.T])
    grad=accum(normal)/6.
    grad[pin]=0.
    v0=volume(y,f)
    assert v0>0
    return y,f,pin,ring,adj,grad,v0

class Grip(wave.Hand):
    def __init__(self,roots,lengths,fruit):
        super().__init__(roots,lengths)
        if fruit:
            center=np.array([0.,.064,-.060])
            self.wrist+=self.center-center
            self.roots+=self.center-center
            self.center=center
            self.around=unit(self.around+np.array([0.,-.08,-.06]))
            self.closed=unit(np.array([[[.04,.15,-1],[0,-.53,-1],[.02,-1,-.1]],
                [[.01,.14,-1],[0,-.65,-1],[.01,-1,.12]],
                [[.0,.22,-1],[.04,-.54,-1],[.07,-1,.06]],
                [[.14,.29,-1],[.1,-.41,-1],[0,-1,-.11]],
                [[-.24,.03,-1],[.6,.23,-1],[.79,.75,-.35]]]))
            self.table=self.make(np.linspace(0,1.25,1251))

    def pose(self,q,p,fruit):
        chain=self.chain(q)+p
        if not fruit:
            # Lift the proximal joint to provide clearance for the middle link.
            # At the distal stop, flex towards the palm before the tip reaches
            # the plate. Avoid switching IK branches at vertical links.
            a,b,d,tip=chain.transpose(1,0,2)
            floor=RAD[:,1]+.0018
            dz=np.maximum(b[:,2],floor-(d[:,2]-b[:,2]))-a[:,2]
            dz=np.clip(dz,-self.lengths[:,0],self.lengths[:,0])
            lifted=unit(b[:,:2]-a[:,:2])*np.sqrt(np.maximum(0.,self.lengths[:,0]**2-dz*dz))[:,None]
            chain[:,1:]+=(a+np.column_stack((lifted,dz))-b)[:,None,:]
            free=tip-d
            inward=unit(-d[:,:2])
            w=np.clip((.034-tip[:,2])/.025,0.,1.)[:,None]
            free=unit(free+w*np.column_stack((.022*inward,np.zeros(5))))
            dz=np.clip(np.maximum(self.lengths[:,2]*free[:,2],RAD[:,2]+.0016-d[:,2]),-self.lengths[:,2],self.lengths[:,2])
            xy=unit(free[:,:2])*np.sqrt(np.maximum(0.,self.lengths[:,2]**2-dz*dz))[:,None]
            chain[:,3]=d+np.column_stack((xy,dz))
        return chain

def command(t,c):
    ready=smooth(t/.75)
    close=smooth((t-.27)/.58)
    if c.fruit:
        u=smooth((t-.79)/2.39)
        x=-c.stroke*math.sin(2*math.pi*u)
        d=.047*(x/.164)**2
        firm=c.index==21
        p=np.array([x,0.,.044*(1.-ready)+d-(.010 if firm else .004)*ready+c.offset])
        return p,c.grip*close*(.965 if firm else .755)
    rub=c.task in (2,4)
    gain=smooth((t-.84)/.32)*smooth((3.20-t)/.40) if rub else 0.
    a=math.tau*1.61*(t-.84)
    load=gain*(.58+.42*math.sin(a))
    p=np.array([.65*c.stroke*gain*math.sin(a),c.stroke*gain*math.cos(a),
                .047*(1.-ready)-.010*ready-.009*load+c.offset])
    return p,c.grip*(.825*close+.14*load)

class Run:
    rot=np.eye(3)
    def __init__(self,model,cfg,sub=8):
        self.model,self.cfg=model,cfg
        self.rest,self.faces,self.pin,self.ring,self.adj,self.grad,self.V=geometry(cfg.fruit)
        self.axes=orientation(cfg)
        self.gravity=-self.axes[2]*cfg.g
        self.sub=sub
        self.dt=1./(FPS*self.sub)
        self.u=np.zeros_like(self.rest)
        self.v=self.u.copy()
        self.mem=self.u.copy()
        self.last=np.full(len(self.u),-1,int)
        self.q=np.zeros(5)
        self.force=np.zeros(5)
        self.prev=None
        self.mass=cfg.mass/(~self.pin).sum()
        self.history=[]
        self.N=len(self.u)
        # First six neighbors except at the fixed caps.
        self.near=self.adj[:,:6]
        i,j,k=self.rest[self.faces.T]
        self.ref_area=cross(j-i,k-i)
        self.ref_norm=unit(self.ref_area)
        self.min_area=.28*norm(self.ref_area)
        self.grad_sq=(self.grad**2).sum()
        self.pads=np.r_[RAD.ravel(),np.full(3,.016)]
        self.digits=np.r_[np.repeat(np.arange(5),3),[5,5,5]]
        self.restnormal=unit(self.grad)
        for _ in range(round(.64/self.dt)):self.step(0,False,True)
        self.step(0,True)

    def contacts(self,chain,p,pts,dt):
        a,b=self.model.edges(chain)
        z=-self.model.center[2]-.004*self.q.mean()
        pads=np.array([[-.019,-.022,z],[0.,-.026,z],[.019,-.022,z]])+p
        a=np.vstack([a,pads]);b=np.vstack([b,pads+[0.,.046,0.]])
        edge=b-a
        if self.prev is None:self.prev=a,edge
        pa,pe=self.prev
        self.prev=a,edge
        # AABB cull then exact distances to swept capsules.
        i,j=np.nonzero(((pts[:,0,None]>=np.minimum(a[:,0],b[:,0])-self.pads)&
                        (pts[:,0,None]<=np.maximum(a[:,0],b[:,0])+self.pads)&
                        (pts[:,1,None]>=np.minimum(a[:,1],b[:,1])-self.pads)&
                        (pts[:,1,None]<=np.maximum(a[:,1],b[:,1])+self.pads)&
                        (pts[:,2,None]>=np.minimum(a[:,2],b[:,2])-self.pads)&
                        (pts[:,2,None]<=np.maximum(a[:,2],b[:,2])+self.pads)))
        u=edge[j]
        h=np.clip(((pts[i]-a[j])*u).sum(1)/(u*u).sum(1),0,1)[:,None]
        d=pts[i]-a[j]-u*h
        gap=norm(d)-self.pads[j]
        active=(gap<0)&(~self.pin[i])
        i,j,h,d,gap=i[active],j[active],h[active],d[active],gap[active]
        # One deepest contact per node avoids double-counting neighboring pads.
        best=np.lexsort((gap-.0015*(self.last[i]==j),i))
        keep=best[np.r_[True,np.diff(i[best])!=0]] if len(i) else best
        i,j,h,d,gap=i[keep],j[keep],h[keep],d[keep],gap[keep]
        self.mem[i[self.last[i]!=j]]=0.
        self.last.fill(-1)
        self.last[i]=j
        n=unit(d)
        speed=self.v[i]-(a[j]-pa[j]+(edge[j]-pe[j])*h)/dt
        vn=(speed*n).sum(1)
        kt=32.
        normal=np.maximum(0.,-64.*gap-.115*vn)
        vt=speed-vn[:,None]*n
        shear=self.mem[i]+vt*dt
        shear-=(shear*n).sum(1)[:,None]*n
        friction=-kt*shear-.035*vt
        limit=self.cfg.friction*normal
        slip=norm(friction)>limit
        friction*=np.minimum(1.,limit/np.maximum(norm(friction),1.e-10))[:,None]
        self.mem.fill(0.)
        self.mem[i]=-(friction+.035*vt)/kt
        return i,j,n*normal[:,None],friction,normal,slip

    def step(self,t,save,settle=False):
        c,dt=self.cfg,self.dt
        base=shake(t,c)
        acc=(shake(t+dt,c)+shake(t-dt,c)-2*base)/(dt*dt)
        u,v=self.u,self.v
        pts=self.rest+u
        # Restoring shear between neighboring nodes and compliant attachment to the core.
        lap=(u[self.adj[:,:6]].sum(1)-6*u)/6.
        freq=50. if c.fruit else 24.
        scale=(.51 if c.fruit else .32)/c.mass
        f=self.gravity-acc+scale*c.stiffness*(38000.*lap-freq**2*u)
        f+=105.*(v[self.near].mean(1)-v)
        f-=c.damping*(15.*v+5.*np.minimum(1.,norm(v)/.3)[:,None]*v)
        p,drive=command(t,c)
        if not settle and c.task!=0:
            self.q+=dt/.033*(drive*np.array([1.,1.,1.,1.06,1.03])-self.q-self.force/32.)
            self.q=np.clip(self.q,0.,1.10)
            chain=self.model.pose(self.q,p-base,c.fruit)+base
            i,j,fn,ft,normal,slip=self.contacts(chain-base,p-base,pts,dt)
            self.force+=dt/.014*(np.bincount(self.digits[j],normal,minlength=6)[:5]-self.force)
            contact=np.zeros_like(v)
            contact[i]=(fn+ft)/self.mass
            f+=.38*contact+.62*contact[self.near].mean(1)
        else:
            chain=self.model.chain(self.q)+p
            i=j=np.empty(0,int);fn=ft=np.empty((0,3));normal=slip=np.empty(0)
        if save:
            self.history.append(dict(t=t,base=base,p=p,drive=drive,chain=chain-p,points=pts.copy(),
                velocity=v.copy(),i=i,j=j,fn=fn,ft=ft,normal=normal,slip=slip,q=self.q.copy()))
        v+=dt*f
        u+=dt*v
        u[self.pin]=0.
        if not c.fruit:u[:,2]=np.maximum(u[:,2],-self.rest[:,2])
        # Near-incompressible tissue: pressure is obtained from the actual triangle volume.
        before=u.copy()
        diff=self.V-volume(self.rest+u,self.faces)
        u+=self.grad*(.77*diff/self.grad_sq)
        if not c.fruit:u[:,2]=np.maximum(u[:,2],-self.rest[:,2])
        # Barrier on signed projected area. Keep compressed elements from reversing.
        for _ in range(8):
            a,b,d=(self.rest+u)[self.faces.T]
            area=np.einsum('ij,ij->i',cross(b-a,d-a),self.ref_norm)
            bad=area<self.min_area
            if not bad.any():break
            i,j,k=self.faces[bad].T
            n=self.ref_norm[bad]
            g1=cross(d[bad]-a[bad],n)
            g2=cross(n,b[bad]-a[bad])
            g=np.stack((-g1-g2,g1,g2),axis=1)
            g[self.pin[self.faces[bad]]]=0
            correction=(self.min_area[bad]-area[bad])/np.maximum(1.e-10,(g*g).sum((1,2)))
            np.add.at(u,self.faces[bad],.72*correction[:,None,None]*g)
        if not c.fruit:u[:,2]=np.maximum(u[:,2],-self.rest[:,2])
        v+=(u-before)/dt
        v[self.pin]=0.
    def at(self,frame):
        frame=min(END,max(1,frame))
        for i in range((len(self.history)-1)*self.sub+1,(frame-1)*self.sub+1):
            self.step(i*self.dt,i%self.sub==0)
        return self.history[frame-1]

