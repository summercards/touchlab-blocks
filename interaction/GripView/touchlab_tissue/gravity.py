"""SI contact dynamics. Local hand coordinates have palm normal -Z."""
from dataclasses import dataclass
import numpy as np
import math

R=.046
CENTER=np.array([0.,.065,-.062])
FLOOR=-.161
RELEASE=.35
FPS=60
END=121
RAD=np.array([[9.2,7.4,6.3],[9.6,7.8,6.6],[9,7.4,6.2],[7.9,6.5,5.5],[12.8,9.2,7.9]])*.001
# Nominal fraction of actuator effort. Oppose four fingers with one thumb.
SHARE=np.array([.135,.16,.15,.115,.44])
@dataclass(frozen=True)
class Settings:
    angle:float=180.
    mass:float=.31
    grip:float=16.
    mu:float=.37
    g:float=9.81
    stiffness:float=1150.
    gains:tuple=(1.,)*5

def norm(a):return np.sqrt((a*a).sum(axis=-1))
def unit(a):return a/np.maximum(norm(a)[...,None],1.e-12)
def smooth(t):
    x=min(1.,max(0.,t))
    return x*x*(3.-2.*x)

class Model:
    def __init__(self,roots,lengths):
        self.roots=np.array(roots)*.001-CENTER
        self.lengths=np.array(lengths)*.001
        angles=np.radians([-48.,-16.,16.,48.,180.])
        self.out=np.stack((np.sin(angles),np.cos(angles),np.zeros(5)),axis=1)
        self.final=unit(-self.out*np.array([1.12,1.5,1.34,.75,.75])[:,None]+[0.,0.,-1.])
        self.final[4]=unit(np.array([.84,.48,-.28]))
        self.pole=self.out.copy()
        self.pole[4]=[-.87,-.65,.0]
        self.tip=self.lengths[:,2]-RAD[:,2]+.001
        self.wrist=np.array([[-12,6,0],[-4,5,0],[4,5,0],[12,6,0],[-15,6,-2]])*.001-CENTER
        self.metalen=norm(self.roots-self.wrist)
        self.cup=np.array([[0.,0.,-3.],[-.3,0.,-2.],[0.,0.,-5.],[-1.,0.,-10.],[-5.,0.,-7.]])*.001
        flex=np.radians([[85,181,242],[88,187,248],[91,190,249],[92,193,250]])
        self.fist=np.zeros((5,3,3))
        self.fist[:4,:,1]=np.cos(flex)
        self.fist[:4,:,2]=-np.sin(flex)
        self.fist[4]=unit(np.array([[-.52,.62,-.61],[.34,.70,-.72],[.85,.42,-.2]]))
        self.ready=unit(np.array([[[-.17,1,-.28],[-.08,.8,-.7],[.03,.37,-.98]],
            [[-.045,1,-.18],[0,.8,-.61],[.02,.39,-.98]],[[.07,1,-.28],[.02,.8,-.73],[-.07,.24,-1]],
            [[.24,1,-.36],[.12,.65,-.78],[-.15,.19,-1]],[[-.82,-.13,-.6],[-.23,.27,-.94],[.44,.33,-.78]]]))
    def chain(self,q):
        # q is distal-pad travel, not ball position. Two-link IK with bend poles.
        close=np.clip((q-.012)/.044,0.,1.)
        close=close*close*(3.-2.*close)
        cup=np.clip((q+.029)/.033,0.,1.)*.60+.40*close
        roots=self.wrist+unit(self.roots-self.wrist+cup[:,None]*self.cup)*self.metalen[:,None]
        target=self.out*(R+RAD[:,2]-np.clip(q,-.008,.012))[:,None]
        p2=target-self.final*self.tip[:,None]
        vec=p2-roots
        d=norm(vec)
        e=unit(vec)
        l,h=self.lengths[:,:2].T
        d=np.minimum(d,l+h-1.e-8)
        x=(l*l-h*h+d*d)/(2*d)
        y=np.sqrt(np.maximum(0.,l*l-x*x))
        pole=unit(self.pole-e*(e*self.pole).sum(1)[:,None])
        p1=roots+e*x[:,None]+pole*y[:,None]
        p2=roots+e*d[:,None]
        directions=np.stack((unit(p1-roots),unit(p2-p1),self.final),axis=1)
        opening=np.clip((-.008-q)/.021,0.,1.)[:,None,None]
        opening=opening*opening*(3.-2.*opening)
        directions=unit(directions*(1.-opening)+self.ready*opening)
        blend=close[:,None,None]
        directions=unit(directions*(1.-blend)+self.fist*blend)
        return np.concatenate([roots[:,None],roots[:,None]+np.cumsum(directions*self.lengths[:,:,None],1)],1)
    def segments(self,chain):
        a=chain[:,:-1].reshape(15,3)
        b=chain[:,1:].copy()
        b[:,2]-=unit(b[:,2]-chain[:,2])*(RAD[:,2,None]-.001)
        return a,b.reshape(15,3)

class Run:
    def __init__(self,model,cfg,sub=16):
        self.model=model
        self.cfg=cfg
        self.sub=sub
        self.dt=1./(FPS*sub)
        a=math.radians(cfg.angle)
        # Local +Y runs wrist to fingers; local -Z points out of the palm.
        self.rot=np.array([[-math.cos(a),0.,-math.sin(a)],[0.,1.,0.],[math.sin(a),0.,-math.cos(a)]])
        self.up=self.rot[2]
        self.t=0
        self.x=np.zeros(3)
        self.v=np.zeros(3)
        self.w=np.zeros(3)
        self.spin=np.eye(3)
        self.q=np.full(5,-.029)
        self.dq=np.zeros(5)
        self.xi=np.zeros((17,3))
        self.radii=np.r_[RAD.ravel(),.060,0.]
        self.prev=self.model.chain(self.q)
        self.history=[]
        self.lost=None
        self.hit=None
        self.maxratio=0.
        self.maxres=0.
        self.peak=0.
    def contacts(self,chain):
        m=self.model
        a,b=m.segments(chain)
        a0,b0=m.segments(self.prev)
        u=b-a
        h=np.clip(((self.x-a)*u).sum(1)/(u*u).sum(1),0.,1.)[:,None]
        nearest=a+h*u
        other=a0+h*(b0-a0)
        centers=np.empty((17,3))
        centers[:15]=nearest
        centers[15]=[0.,0.,.060+R]
        centers[16]=self.x+(FLOOR-self.x@self.up)*self.up
        gap=self.x-centers
        n=unit(gap)
        n[16]=self.up
        delta=R+self.radii-norm(gap)
        delta[16]=R+FLOOR-self.x@self.up
        # Finite palm support, limited by the palm silhouette.
        if (self.x[0]/.049)**2+((self.x[1]+.013)/.056)**2>1.:delta[15]=-1.
        arm=-n*(R-np.maximum(delta,0.))[:,None]
        rel=self.v+np.cross(self.w,arm)
        rel[:15]-=(nearest-other)/self.dt
        vn=(rel*n).sum(1)
        vt=rel-vn[:,None]*n
        k=self.cfg.stiffness
        kn=np.full(17,float(k))
        kn[-1]=4800.
        damping=np.full(17,5.)
        damping[-2:]=.84*np.sqrt(kn[-2:]*self.cfg.mass)
        normal=np.where(delta>0.,np.maximum(0.,kn*delta-damping*vn),0.)
        # Cundall-Strack tangential spring with Coulomb yield and return mapping.
        kt=kn*.7
        mu=np.full(17,float(self.cfg.mu))
        mu[-1]=.58
        xi=self.xi-n*(n*self.xi).sum(1)[:,None]+vt*self.dt
        trial=-kt[:,None]*xi-4.*vt
        cap=normal*mu
        slip=norm(trial)>cap+1.e-10
        ft=np.where(slip[:,None],-.78*cap[:,None]*unit(vt),trial)
        ft[cap<=0]=0.
        xi[slip]=-(ft[slip]+4.*vt[slip])/kt[slip,None]
        xi[normal<=0]=0.
        return delta,n,normal,ft,arm,xi,slip
    def step(self,save=False):
        t=self.t*self.dt
        dt=self.dt
        cfg=self.cfg
        chain=self.model.chain(self.q)
        delta,n,normal,ft,arm,xi,slip=self.contacts(chain)
        fn=n*normal[:,None]
        f=fn+ft
        grip=cfg.grip*smooth((t-.13)/.16)
        net=f.sum(0)-cfg.mass*cfg.g*self.up
        torque=np.cross(arm,ft).sum(0)
        # Viscous rolling resistance on the test bench only.
        if normal[16]>0.:
            torque-=.035*normal[16]*R*R*self.w
        clamped=t<RELEASE-1.e-9
        ratio=norm(ft[:16])-cfg.mu*normal[:16]
        self.maxratio=max(self.maxratio,float(ratio.max()))
        self.peak=max(self.peak,float(normal[:16].sum()))
        if not clamped and normal[:16].sum()<1.e-6 and self.lost is None:self.lost=t
        if normal[16]>0 and self.hit is None:self.hit=t
        if save:
            self.history.append(dict(time=t,x=self.x.copy(),v=self.v.copy(),w=self.w.copy(),spin=self.spin.copy(),chain=chain,
                q=self.q.copy(),grip=grip,normal=normal,fn=fn,ft=ft,pos=self.x+arm,slip=slip,delta=delta,net=net,clamped=clamped))
        if not clamped:
            v0=self.v.copy()
            self.v+=net*(dt/cfg.mass)
            self.maxres=max(self.maxres,float(norm((self.v-v0)*cfg.mass/dt-net)))
            self.x+=self.v*dt
            self.w+=torque*(dt/(.4*cfg.mass*R*R))
            r=self.w*dt
            angle=norm(r)
            if angle>1.e-12:
                x,y,z=r/angle
                K=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
                self.spin=(np.eye(3)+math.sin(angle)*K+(1.-math.cos(angle))*K@K)@self.spin
        # Compliant drive. Contact reactions oppose closure, even at fixed command.
        oppose=-(f[:15].reshape(5,3,3).sum(1)*self.model.out).sum(1)
        command=grip*SHARE*np.array(cfg.gains)
        # Force-controlled tendon drive. Low passive stiffness allows the fingers
        # to flex all the way into a fist when the load is removed.
        rest=-.029+.0285*smooth(t/.18)
        spring=np.where(self.q<rest,620.,17.)
        self.dq+=dt*(.78*command-oppose-spring*(self.q-rest)-10.*self.dq)/.045
        self.dq=np.clip(self.dq,-.32,.255)
        self.q+=dt*self.dq
        limited=np.clip(self.q,-.029,.056)
        # Thumb opposition follows the outer surface of the curled fingers.
        limited[4]=min(limited[4],.014+.75*max(0.,limited[:4].mean()))
        self.dq[limited!=self.q]=0.
        self.q=limited
        self.prev=chain
        self.xi=xi
        self.t+=1
    def at(self,frame):
        while len(self.history)<frame:
            self.step(self.t%self.sub==0)
        return self.history[frame-1]

