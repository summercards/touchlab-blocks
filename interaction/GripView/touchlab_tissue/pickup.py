"""Table pickup in SI units. Only wrist trajectory and tendon targets are prescribed."""
from dataclasses import dataclass
import numpy as np
import math
if __package__:
    from .gravity import norm,unit,smooth,RAD
else:
    from gravity import norm,unit,smooth,RAD

R=.032
CENTER=np.array([0.,.068,-.051])
FPS=60
END=181

@dataclass(frozen=True)
class Settings:
    mass:float=.18
    grip:float=1.
    mu:float=.68
    g:float=9.81
    stiffness:float=1180.
    height:float=.082
    turn:float=83.
    release:bool=False
    offset:float=0.

def wrist(t,cfg):
    descend=smooth(t/.66)
    lift=smooth((t-1.18)/1.03)
    show=smooth((t-1.77)/.94)
    roll=math.radians(cfg.turn)*show
    cs,sn=math.cos(roll),math.sin(roll)
    rot=np.array([[cs,0.,sn],[0.,1.,0.],[-sn,0.,cs]])
    xyz=np.array([cfg.offset,-.016*(1.-descend)-.019*lift,R+.079*(1.-descend)-.003*descend+cfg.height*lift])
    return xyz,rot

class Hand:
    def __init__(self,roots,lengths):
        self.roots=np.array(roots)*.001-CENTER
        self.lengths=np.array(lengths)*.001
        self.wrist=np.array([[-12,6,0],[-4,5,0],[4,5,0],[12,6,0],[-15,6,-2]])*.001-CENTER
        self.meta=self.roots-self.wrist
        self.cup=np.array([[1,0,-9],[0,0,-7],[-.6,0,-11],[-1.,0,-16],[-5,0,-8]])*.001
        self.ready=unit(np.array([[[-.14,1,-.25],[-.08,.8,-.7],[0.,.38,-1.]],
            [[-.035,1,-.16],[0,.8,-.61],[.02,.4,-.98]],[[.08,1,-.23],[.02,.8,-.73],[-.04,.3,-1]],
            [[.19,1,-.36],[.1,.65,-.78],[-.1,.24,-1]],[[-.9,.14,-.5],[-.39,.28,-.9],[.4,.3,-1]]]))
        self.around=unit(np.array([[[-.32,.54,-1],[.06,-.12,-1],[.4,-.48,-.72]],
             [[-.09,.55,-1],[0.,-.17,-1],[.08,-.84,-.6]],
             [[.14,.58,-1],[-.09,-.18,-1],[-.27,-.84,-.62]],
             [[.44,.47,-1],[-.14,-.24,-1],[-.55,-.59,-.62]],
             [[-.46,-.38,-1.],[.55,.18,-1.],[.93,.35,-.28]]]))
        self.closed=unit(np.array([[[.035,-.15,-1],[.09,-.115,-1],[.28,-.96,-.22]],
             [[-.036,-.19,-1],[.05,-.39,-.95],[.08,-1,.17]],
             [[.019,-.108,-1],[-.04,-.33,-.97],[-.07,-1,.13]],
             [[.024,-.12,-1],[-.12,-.19,-1],[-.34,-1,-.15]],
             [[-.08,.35,-1],[.38,.17,-.88],[.94,.39,.135]]]))
        self.fist=unit(np.array([[[.02,.06,-1],[0,-.99,-.23],[0,-.7,.65]],
             [[0,0,-1],[0,-1,.06],[.02,-.45,.9]],
             [[0,.03,-1],[0,-1,.12],[-.04,-.5,.85]],
             [[0,-.04,-1],[0,-1,-.04],[0,-.56,.78]],
             [[-.09,.58,-1],[.55,.65,-.4],[.95,.4,.2]]]))
        self.table=self.make(np.linspace(0,1.25,1251))
        self.ids=np.arange(5)
    def make(self,s):
        u=np.clip(s[:,None,None],0,1)
        roots=self.wrist+unit(self.meta+self.cup*u)*norm(self.meta)[:,None]
        v=s[:,None,None,None]
        a=np.clip(v/.55,0.,1.)
        b=np.clip((v-.55)/.45,0.,1.)
        f=np.clip((v-1.)/.25,0.,1.)
        d=unit(self.ready*(1-a)+self.around*a)
        d=unit(d*(1-b)+self.closed*b)
        d=unit(d*(1-f)+self.fist*f)
        return np.concatenate([roots[:,:,None],roots[:,:,None]+np.cumsum(d*self.lengths[:,:,None],2)],2)
    def chain(self,q):
        x=q*1000
        i=np.minimum(x.astype(int),1249)
        return self.table[i,self.ids]+(self.table[i+1,self.ids]-self.table[i,self.ids])*(x-i)[:,None,None]
    def edges(self,chain):
        a=chain[:,:-1]
        b=chain[:,1:].copy()
        b[:,2]-=(b[:,2]-a[:,2])*((RAD[:,2]-.001)/self.lengths[:,2])[:,None]
        return a.reshape(-1,3),b.reshape(-1,3)


    center=CENTER
    def posed(self,q,p,rot):
        # Hard planar stop. Redirect a blocked link along the table with
        # constant phalanx length, and propagate the correction to its children.
        chain=self.chain(q)@rot.T+p
        if p[2]<.066:
            for j in (0,1,2):
                bottom=RAD[:,j]+.001
                b=chain[:,j+1]
                hit=b[:,2]<bottom
                if not hit.any():continue
                a=chain[hit,j]
                dz=bottom[hit]-a[:,2]
                xy=unit(b[hit,:2]-a[:,:2])*np.sqrt(np.maximum(0,self.lengths[hit,j]**2-dz**2))[:,None]
                shift=np.column_stack((xy,dz))+a-b[hit]
                chain[hit,j+1:]+=shift[:,None,:]
        return chain

class Run:
    radius=R
    floor=0.
    rot=np.eye(3)
    up=np.array([0.,0.,1.])
    def __init__(self,model,cfg,sub=16):
        self.model,self.cfg=model,cfg
        self.sub=sub
        self.dt=1./(FPS*sub)
        self.q=np.zeros(5)
        self.nload=np.zeros(5)
        self.ks=np.array([cfg.stiffness]*15+[1.2*cfg.stiffness,5500.])
        self.damping=np.array([6.]*15+[11.,32.])*math.sqrt(cfg.mass/.18)
        self.mu=np.array([cfg.mu]*16+[.54])
        self.x=self.up*(R-cfg.g*cfg.mass/self.ks[-1])
        self.v=np.zeros(3)
        self.w=np.zeros(3)
        self.spin=np.eye(3)
        self.mem=np.zeros((17,3))
        self.history=[]
        self.prev=None
        self.step(0,True)
    def step(self,t,save):
        dt,cfg=self.dt,self.cfg
        p,rot=wrist(t,cfg)
        # Tendon drive is compliant under each digit's reaction load.
        release=1.-smooth((t-2.22)/.35) if cfg.release else 1.
        drive=cfg.grip*release
        goal=(.51*smooth(t/.66)+.54*smooth((t-.64)/.49))*drive
        target=goal*np.array([1.045,.91,.90,1.,1.035])
        self.q+=dt/.030*(target-self.q-self.nload/38.)
        self.q=np.clip(self.q,0.,1.25)
        chain=self.model.posed(self.q,p,rot)
        # Opposition rotates the thumb across the folded fingers after seating.
        opp=smooth((t-1.18)/.68)*min(1.,goal)*smooth((p[2]-.041)/.028)*smooth(self.q[4]/.87)
        if opp>0.:
            a0=chain[4].copy()
            opposed=unit(np.array([[-.13,.24,-1.],[.18,.295,-.96],[.59,.85,-.046]]))@rot.T
            dirs=unit((1-opp)*unit(np.diff(a0,axis=0))+opp*opposed)
            chain[4,1:]=a0[0]+np.cumsum(dirs*self.model.lengths[4,:,None],0)
        a,b=self.model.edges(chain)
        palm_z=.0356-.0045*self.q.mean()
        plane=p+rot[:,2]*palm_z
        x,v,w=self.x,self.v,self.w
        u=b-a
        h=np.clip(((x-a)*u).sum(1)/(u*u).sum(1),0.,1.)[:,None]
        pts=a+u*h
        off=x-pts
        n=np.empty((17,3))
        n[:15]=unit(off)
        n[15]=-rot[:,2]
        n[16]=self.up
        depth=np.empty(17)
        depth[:15]=R+RAD.ravel()-norm(off)
        local=(x-plane)@rot
        depth[15]=R+local[2] if norm(local[:2])<.035 and local[2]<0. else -1.
        depth[16]=R-x[2]
        surf=np.zeros((17,3))
        if self.prev is not None:
            pa,pu,op,orot=self.prev
            surf[:15]=(pts-pa-pu*h)/dt
            surf[15]=(plane-op+(rot[:,:2]-orot[:,:2])@local[:2])/dt
        self.prev=a,u,plane,rot
        arm=-n*(R-np.maximum(0.,depth))[:,None]
        rel=v+np.cross(w,arm)-surf
        vn=(rel*n).sum(1)
        normal=np.where(depth>0,np.maximum(0,self.ks*depth-self.damping*vn),0.)
        fn=normal[:,None]*n
        self.nload+=dt/.006*(normal[:15].reshape(5,3).sum(1)-self.nload)
        vt=rel-vn[:,None]*n
        self.mem+=vt*dt
        self.mem-=n*(self.mem*n).sum(1)[:,None]
        kt=.65*self.ks[:,None]
        ft=-kt*self.mem-2.*vt
        cap=normal*self.mu
        mag=norm(ft)
        slip=mag>cap
        ft*=np.where(slip,.82*cap/np.maximum(mag,1.e-12),1.)[:,None]
        self.mem[slip]=(-(ft+2.*vt)/kt)[slip]
        self.mem[normal<=0]=0.
        net=(fn+ft).sum(0)-self.up*cfg.g*cfg.mass
        torque=np.cross(arm,ft).sum(0)
        if save:
            self.history.append(dict(time=t,x=x.copy(),v=v.copy(),spin=self.spin.copy(),w=w.copy(),
               normal=normal,fn=fn,ft=ft,pos=x+arm,delta=depth,net=net,slip=slip,grip=goal/1.05,
               clamped=False,origin=p,rotation=rot,chain=(chain-p)@rot,q=self.q.copy(),plane=plane))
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
        for i in range((len(self.history)-1)*self.sub+1,(frame-1)*self.sub+1):
            self.step(i*self.dt,i%self.sub==0)
        return self.history[frame-1]
