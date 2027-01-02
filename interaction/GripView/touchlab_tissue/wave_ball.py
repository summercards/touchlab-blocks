"""SI two-layer radial soft body with free translation, spin and unilateral contacts."""
import math
from dataclasses import dataclass
import numpy as np
if __package__:
    from . import pickup
else:
    import pickup
norm,unit,smooth,RAD=pickup.norm,pickup.unit,pickup.smooth,pickup.RAD

R=.064
FPS=60
END=241
UP=np.array([0.,0.,1.])
@dataclass(frozen=True)
class Settings:
    mass:float=.46
    grip:float=1.
    mu:float=1.14
    g:float=9.81
    stiffness:float=1450.
    height:float=.118
    tension:float=1.
    damping:float=1.
    coupling:float=1.
    release:bool=True
    drop:bool=False
    speed:float=1.
    slow:bool=False

def grid():
    # Two refinements of an icosahedron. Construct connectivity from the shortest edges.
    t=(1.+math.sqrt(5.))/2.
    a=unit(np.array([np.roll([0,i,j*t],k) for i in (-1,1) for j in (-1,1) for k in range(3)]))
    for level in range(2):
        g=a@a.T
        g[np.diag_indices(len(a))]=0.
        i,j=np.nonzero(np.triu(g>(.78 if level else .4),1))
        a=np.vstack((a,unit(a[i]+a[j])))
    g=a@a.T
    adj=(g>.934)&(g<.999)
    assert set(adj.sum(1))=={5,6}
    lap=(adj.astype(float)-np.diag(adj.sum(1)))/6.
    return a,lap
DIR,LAP=grid()
NN=len(DIR)
# Remove displacement modes already covered by rigid translation and volume.
Q=np.column_stack((np.ones(NN)/math.sqrt(NN),DIR*math.sqrt(3./NN)))
def free(par):
    return par-(par@Q)@Q.T

class Layers:
    def __init__(self,cfg):
        self.cfg=cfg
        self.y=np.zeros((2,NN))
        self.v=np.zeros_like(self.y)
        self.node_mass=np.array([1.12,1.6])[:,None]*cfg.mass/NN
        self.k=np.array([14.,24.])[:,None]*cfg.tension
        self.diffuse=np.array([154.,225.])[:,None]*cfg.tension
        self.c=cfg.coupling*42.
        self.loss=np.array([15.,25.])[:,None]*cfg.damping
    def step(self,load,dt):
        y,v=self.y,self.v
        f=self.diffuse*np.einsum('ij,kj->ki',LAP,y)-self.k*y
        bridge=self.c*(y[1]-y[0])
        f[0]+=bridge+load
        f[1]-=bridge
        v+=dt*free(f)/self.node_mass
        v/=1.+dt*self.loss
        y+=dt*v

class Hand(pickup.Hand):
    center=np.array([0.,.065,-.079])
    def __init__(self,roots,lengths):
        super().__init__(roots,lengths)
        self.roots+=pickup.CENTER-self.center
        self.wrist+=pickup.CENTER-self.center
        self.ready=unit(np.array([[[-.38,1,-.05],[-.3,1,-.3],[0,.65,-.75]],
            [[-.06,1,-.04],[0,1,-.3],[0,.6,-.8]],[[.17,1,-.05],[.1,1,-.39],[0,.5,-.85]],
            [[.51,1,-.14],[.45,.98,-.39],[0,.55,-.83]],
            [[-.95,-.5,-.2],[-.62,-.8,-.29],[.08,-.5,-.9]]]))
        self.around=unit(np.array([[[-.51,.69,-.68],[-.13,.3,-1],[.15,-.16,-1]],
            [[-.11,.95,-.73],[-.04,.5,-1],[.01,-.12,-1]],
            [[.22,.91,-.72],[.04,.46,-1],[-.03,-.08,-1]],
            [[.7,.62,-.58],[.48,.52,-.89],[.12,-.06,-1]],
            [[-.78,-.73,-.69],[-.04,-.31,-.95],[.48,.2,-.84]]]))
        self.closed=unit(np.array([[[-.32,.34,-.86],[.07,-.11,-1],[.47,-.62,-.83]],
            [[-.04,.52,-.78],[.05,-.24,-1],[.05,-.72,-.7]],
            [[.19,.48,-.85],[.01,-.17,-1],[-.16,-.64,-.76]],
            [[.55,.38,-.78],[.06,-.07,-1],[-.45,-.31,-.89]],
            [[-.33,-.34,-1],[.62,-.04,-.86],[.92,.29,-.48]]]))
        self.table=self.make(np.linspace(0,1.25,1251))

def wrist(t,cfg):
    down=smooth(t*cfg.speed/.67)
    lift=smooth((t-1.09)/.88)
    retreat=smooth((t-2.38)/.73) if cfg.release else 0.
    p=np.array([0.,-.003*(1-down)-.255*retreat,.143-.096*down+cfg.height*lift+.034*retreat])
    if cfg.drop:p=np.array([0.,-.44,.30])
    release=smooth((t-2.20)/.205) if cfg.release else 0.
    goal=cfg.grip*(.33*smooth(t*cfg.speed/.72)+.66*smooth((t-.61)/.46))*(1.-release)
    return p,goal

class Run:
    radius=R
    floor=0.
    rot=np.eye(3)
    up=UP
    def __init__(self,model,cfg,sub=12):
        self.model,self.cfg=model,cfg
        # Explicit springs/dashpots require a smaller step for low inertia.
        stability=(.46/cfg.mass)*max(cfg.tension/1.8,cfg.damping,1.,cfg.stiffness/1650.)
        self.sub=max(sub,12*math.ceil(stability/1.28))
        self.dt=1./(FPS*self.sub)
        self.q=np.zeros(5)
        self.nload=np.zeros(5)
        self.ks=np.array([cfg.stiffness]*15+[1.25*cfg.stiffness])
        self.damping=np.array([5.]*15+[8.])*math.sqrt(cfg.mass/.46)
        self.x=UP*(R+(cfg.height if cfg.drop else 0.))
        self.v=np.zeros(3)
        self.w=np.zeros(3)
        self.spin=np.eye(3)
        self.mem=np.zeros((17,3))
        self.layers=Layers(cfg)
        self.history=[]
        self.stride=self.sub//4 if cfg.slow else self.sub
        self.start=round(2.30*FPS*self.sub) if cfg.slow and not cfg.drop else 0
        self.prev=None
        self.grip_weights=np.array([1.04,.95,.97,1.04,1.08])
        self.sigma=np.array([.024]*15+[.075])[:,None]
        self.peaks=[]
        # Let gravity and the free plane reach equilibrium before the hand arrives.
        if not cfg.drop:
            for _ in range(int(1.15/self.dt)):self.step(0,False,True)
        for i in range(self.start):self.step(i*self.dt,False)
        self.step(self.start*self.dt,True)
    def step(self,t,save,settle=False):
        dt,cfg=self.dt,self.cfg
        p,goal=wrist(t,cfg)
        self.q+=dt/.035*(goal*self.grip_weights-self.q-self.nload/52.)
        self.q=np.clip(self.q,0.,1.12)
        chain=self.model.chain(self.q)+p
        a,b=self.model.edges(chain)
        plane=p+UP*(.0636-.0045*self.q.mean())
        x,v,w=self.x,self.v,self.w
        u=b-a
        h=np.clip(((x-a)*u).sum(1)/(u*u).sum(1),0.,1.)[:,None]
        pts=a+u*h
        off=x-pts
        n=np.empty((17,3))
        n[:15]=unit(off)
        n[15]=-UP
        n[16]=UP
        nodes=DIR@self.spin.T
        weight=np.exp((-1.-n[:16]@nodes.T)/self.sigma)
        weight/=np.maximum(1.e-12,weight.sum(1,keepdims=True))
        outer,velocity=self.layers.y[0],self.layers.v[0]
        r0=R+weight@outer
        depth=np.empty(17)
        depth[:15]=r0[:15]+RAD.ravel()-norm(off)
        local=x-plane
        depth[15]=r0[15]+local[2] if norm(local[:2])<.038 and local[2]<0. else -1.
        surf=np.zeros((17,3))
        if self.prev is not None:
            pa,pu,op=self.prev
            surf[:15]=(pts-pa-pu*h)/dt
            surf[15]=(plane-op)/dt
        self.prev=a,u,plane
        arm=np.zeros((17,3))
        arm[:16]=-n[:16]*(r0-np.maximum(0.,depth[:16]))[:,None]
        # Distributed floor pressure on moving material samples. No centre clamp.
        nodal_arm=nodes*(R+outer)[:,None]
        z=nodal_arm[:,2]+x[2]
        vz=v[2]+w[0]*nodal_arm[:,1]-w[1]*nodal_arm[:,0]+velocity*nodes[:,2]
        floor=np.where(z<0.,np.maximum(0.,-148.*z-1.92*cfg.damping*vz),0.)
        depth[16]=-z.min()
        normal=np.zeros(17)
        normal[16]=floor.sum()
        if normal[16]>0:
            arm[16]=floor@nodal_arm/normal[16]
            arm[16,2]=-x[2]
        rel=v+np.cross(w,arm)-surf
        rel[:16]-=(weight@velocity)[:,None]*n[:16]
        vn=(rel*n).sum(1)
        normal[:16]=np.where(depth[:16]>0.,np.maximum(0.,self.ks*depth[:16]-self.damping*vn[:16]),0.)
        fn=normal[:,None]*n
        self.nload+=dt/.007*(normal[:15].reshape(5,3).sum(1)-self.nload)
        vt=rel-vn[:,None]*n
        self.mem+=vt*dt
        self.mem-=n*(self.mem*n).sum(1)[:,None]
        kt=.73*cfg.stiffness
        ft=-kt*self.mem-3.*vt
        cap=normal*cfg.mu
        cap[16]=normal[16]*.62
        mag=norm(ft)
        slip=mag>cap
        ft*=np.where(slip,.82*cap/np.maximum(mag,1.e-12),1.)[:,None]
        self.mem[slip]=(-(ft+3.*vt)/kt)[slip]
        self.mem[normal<=0]=0.
        net=(fn+ft).sum(0)-UP*cfg.g*cfg.mass
        torque=np.cross(arm,ft).sum(0)+np.cross(arm[16],fn[16])
        torque-=w*min(.009,normal[16]*.002)
        load=floor*nodes[:,2]-normal[:16]@weight
        if not settle:self.peaks.append((t,normal[16],v[2],norm(self.layers.v[0]),x[2]))
        if save:
            self.history.append(dict(time=t,x=x.copy(),v=v.copy(),spin=self.spin.copy(),w=w.copy(),
                normal=normal,fn=fn,ft=ft,pos=x+arm,delta=depth,net=net,slip=slip,grip=goal/.99,
                clamped=False,origin=p,rotation=self.rot,chain=chain-p,q=self.q.copy(),plane=plane,
                y=self.layers.y.copy(),vel=self.layers.v.copy(),load=load.copy(),floor=floor.copy()))
        self.layers.step(load,dt)
        v+=net*(dt/cfg.mass)
        x+=v*dt
        w+=torque*(dt/(.4*cfg.mass*R**2))
        angle=norm(w)*dt
        if angle>1.e-12:
            i,j,k=w*(dt/angle)
            K=np.array([[0,-k,j],[k,0,-i],[-j,i,0]])
            self.spin+=(math.sin(angle)*K+(1.-math.cos(angle))*(K@K))@self.spin
    def at(self,frame):
        frame=min(END,max(1,frame))
        for i in range((len(self.history)-1)*self.stride+1,(frame-1)*self.stride+1):
            self.step((i+self.start)*self.dt,i%self.stride==0)
        return self.history[frame-1]

