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
    seat:float=.00135
    wave_speed:float=1.28
    @property
    def fruit(self):return self.index>=20
    @property
    def task(self):return self.index//4
def preset(i):
    if i>=20:return Settings(i,mass=.51,stroke=.061)
    return Settings(i,angle=ANGLES[i%4])

def orientation(c):
    if c.fruit:return np.array([[0.,0.,-1.],[0.,-1.,0.],[-1.,0.,0.]])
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

class Grip(wave.Hand):
    def __init__(self,roots,lengths,fruit):
        super().__init__(roots,lengths)
        if fruit:
            center=np.array([0.,.067,-.051])
            self.wrist+=self.center-center
            self.roots+=self.center-center
            self.center=center
            self.around=unit(self.around+np.array([0.,-.08,-.06]))
            self.closed=unit(np.array([[[.04,.12,-1],[0,-.58,-1],[.02,-1,-.08]],
                [[.01,.012,-1],[0,-.60,-1],[.01,-1,.18]],
                [[.0,.11,-1],[.04,-.49,-1],[.07,-1,.12]],
                [[.14,.36,-1],[.1,-.29,-1],[0,-1,-.21]],
                [[-.16,.075,-1],[.055,.38,-1],[-.39,.94,-.32]]]))
            self.table=self.make(np.linspace(0,1.25,1251))

    def pose(self,q,p,fruit):
        chain=self.chain(q)+p
        if not fruit:
            # Lift the proximal joint to provide clearance for the middle link.
            # At the distal stop, flex towards the palm before the tip reaches
            # the plate. Avoid switching IK branches at vertical links.
            a,b,d,tip=chain.transpose(1,0,2)
            floor=RAD[:,1]+.011
            dz=np.maximum(b[:,2],floor-(d[:,2]-b[:,2]))-a[:,2]
            dz=np.clip(dz,-self.lengths[:,0],self.lengths[:,0])
            lifted=unit(b[:,:2]-a[:,:2])*np.sqrt(np.maximum(0.,self.lengths[:,0]**2-dz*dz))[:,None]
            chain[:,1:]+=(a+np.column_stack((lifted,dz))-b)[:,None,:]
            free=tip-d
            inward=unit(-d[:,:2])
            w=np.clip((.034-tip[:,2])/.025,0.,1.)[:,None]
            free=unit(free+w*np.column_stack((.022*inward,np.zeros(5))))
            dz=np.clip(np.maximum(self.lengths[:,2]*free[:,2],RAD[:,2]+.0085-d[:,2]),-self.lengths[:,2],self.lengths[:,2])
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
        # The user squeezes twice during the common stroke. Only the input
        # drive changes. Propagation along the tissue has no animation track.
        beat=(smooth((t-.88)/.12)-smooth((t-1.24)/.23)
              +smooth((t-1.91)/.12)-smooth((t-2.31)/.28)) if firm else 0.
        p=np.array([x,0.,.044*(1.-ready)+d-(.007 if firm else .002)*ready-.006*beat+c.offset])
        return p,c.grip*close*((.932 if firm else .794)+.061*beat)
    rub=c.task in (2,4)
    gain=smooth((t-.84)/.32)*smooth((3.20-t)/.40) if rub else 0.
    a=math.tau*1.61*(t-.84)
    load=gain*(.58+.42*math.sin(a))
    p=np.array([.65*c.stroke*gain*math.sin(a),c.stroke*gain*math.cos(a),
                .047*(1.-ready)-.010*ready-.009*load+c.offset])
    return p,c.grip*(.825*close+.14*load)

# Sampling of the actual Fixed hand. Sparse substeps and full displayed frames
# share identical skinning coordinates and joint segmentation.
@lru_cache(maxsize=1)
def material():
    import io,pkgutil
    if __package__:src=io.BytesIO(pkgutil.get_data(__package__,'template.npz'))
    else:
        from pathlib import Path
        src=Path(__file__).with_name('template.npz')
    with np.load(src) as d:
        bind=d['bind'].astype(float)*.001
        seg=np.full(len(bind),15,int)
        local=np.zeros_like(bind)
        for i in range(5):
            part=[d[f'part{i}_{j}'] for j in range(10)]
            for j in range(3):
                mask=part[8][:,j]>.5
                ids=part[9][mask]
                seg[ids]=3*i+j
                local[ids]=np.stack((part[5][mask],part[3][mask,j],part[4][mask,j]),1)*.001
    return bind,local,seg

class Skin:
    def __init__(self,model):
        bind,local,self.seg=material()
        self.model=model
        self.n=int(np.argmax(self.seg!=15))
        self.palm=bind[:self.n]-model.center
        v=self.palm[:,None]-model.wrist
        axis=model.roots-model.wrist
        t=np.clip((v*axis).sum(2)/(axis*axis).sum(1),0.,1.)
        weight=np.exp(-.5*(norm(v-t[:,:,None]*axis)/.010)**2)
        self.weights=weight*t**2/np.maximum(weight.sum(1)[:,None],1.e-10)
        self.arrays=[]
        for skip in (1,3):
            ids=np.arange(self.n,len(bind),skip)
            self.arrays.append((local[ids],self.seg[ids],np.arange(0,self.n,skip),np.r_[np.arange(0,self.n,skip),ids]))
    def sample(self,chain,coarse):
        xyz,seg,ids,idx=self.arrays[coarse]
        a=chain[:,:-1].reshape(-1,3)
        y=unit(chain[:,1:].reshape(-1,3)-a)
        x=unit(np.column_stack((y[:,1],-y[:,0],np.zeros(15))))
        R=np.stack((x,y,cross(x,y)),1)
        palm=self.palm[ids]+self.weights[ids]@(chain[:,0]-self.model.roots)
        fingers=np.einsum('ij,ijk->ik',xyz,R[seg])+a[seg]
        return np.vstack((palm,fingers)),idx

def grid(fruit):
    # rows progress towards the pole or along the curved fruit. Cylindrical
    # cells map the whole skin to faces, so no vertex must enter a capsule.
    rows,n=(97,64) if fruit else (32,128)
    ang=np.arange(n)*math.tau/n
    c,s=np.cos(ang),np.sin(ang)
    if fruit:
        ax=np.linspace(-.164,.164,rows)
        t=-ax/.164
        r=.0344*(1.-.22*t*t)*np.interp(t,[-1,-.98,-.94,-.83,-.63,.60,.73,.82,.89,.97,1],
                    [.12,.36,.7,.92,1.,1.,.92,.67,.33,.27,.30])
        rad=(r[:,None]*(1.+.035*np.cos(5*ang))).ravel()
        curve=.047*t*t
        origin=np.column_stack((ax,ax*0.,curve))
        D=np.tile(np.column_stack((c*0,c,s)),(rows,1))
        pin=np.repeat(abs(ax)>.158,n)
        ring=np.empty(0,int)
        area=rad*(ax[1]-ax[0])*math.tau/n
        extra=[]
        for j in range(1,n-1):
            a=(rows-1)*n
            extra.extend([(0,j+1,j),(a,a+j,a+j+1)])
    else:
        lat=np.arange(rows)*math.pi/(2*rows)
        cs=np.cos(lat)[:,None]
        D=np.stack((cs*c,cs*s,np.broadcast_to(np.sin(lat)[:,None],(rows,n))),2).reshape(-1,3)
        D=np.vstack((D,[0.,0.,1.]))
        origin=np.zeros((1,3))
        rad=np.full(len(D),.064)
        pin=np.arange(len(D))<n
        area=.064**2*(math.pi/(2*rows))*(math.tau/n)*np.r_[np.repeat(cs.ravel(),n),.5]
        ring=np.arange(n)
        extra=[((rows-1)*n+j,(rows-1)*n+(j+1)%n,rows*n) for j in range(n)]
    a=np.arange((rows-1)*n)
    b=a-a%n+(a+1)%n
    f=np.vstack((np.column_stack((a,b,b+n)),np.column_stack((a,b+n,a+n)),extra))
    return rows,n,D,rad,origin,pin,ring,f,area

def blur(x,n,rounds,pole=False):
    # Each iteration limits the surface curvature across a contact footprint.
    y=x[:-1].reshape(-1,n) if pole else x.reshape(-1,n)
    for _ in range(rounds):
        t=.50*y+.25*(np.roll(y,1,1)+np.roll(y,-1,1))
        y[1:-1]=.5*t[1:-1]+.25*(t[2:]+t[:-2])
        if pole:
            y[-1]=.5*t[-1]+.25*(x[-1]+t[-2])
            x[-1]=y[-1].mean()
    return x

class Run:
    rot=np.eye(3)
    def __init__(self,model,cfg,sub=2):
        self.model,self.cfg=model,cfg
        self.skin=Skin(model)
        self.axes=orientation(cfg)
        self.gravity=-self.axes[2]*cfg.g
        self.sub=sub
        self.dt=1./(FPS*sub)
        self.rows,self.n,self.D,self.rad,self.origin,self.pin,self.ring,self.faces,self.area=grid(cfg.fruit)
        self.N=len(self.rad)
        self.rest=self.mesh(self.rad,self.origin)
        self.V=volume(self.rest,self.faces)
        self.digits=np.minimum(np.arange(16)//3,5)
        self.q=np.zeros(5)
        self.force=np.zeros(6)
        self.mem=np.zeros((16,3))
        self.history=[]
        self.prev=None
        self.lag=np.zeros(self.N)
        self.drag=np.zeros(3)
        self.rod=np.zeros((self.rows,3))
        self.drod=np.zeros_like(self.rod)
        self.external=np.zeros_like(self.rod)
        self.wave=np.zeros(self.N)
        self.rate=np.zeros(self.N)
        self.E=np.empty((0,3))
        if cfg.fruit:
            self.window=np.clip((.158-abs(self.origin[:,0]))/.031,0.,1.)
            self.ax=self.origin[:,0].copy()
            self.mob=np.repeat(self.window,self.n)
        else:
            self.mob=np.clip(self.D[:,2]*3.4,0.,1.)
        self.mob[self.pin]=0.
        # Equilibrium of the same damped modes under constant gravity.
        for _ in range(int(.86/self.dt)):self.advance(self.gravity)
        self.step(0.,True)
        self.equilibrium=self.history[0]['points'].copy()

    def mesh(self,radius,origin):
        return self.D*radius[:,None]+(np.repeat(origin,self.n,0) if self.cfg.fruit else origin)

    def advance(self,acc):
        c=self.cfg
        # Axial pressure and bending travel as damped waves between slices.
        # For the hemisphere, project body acceleration onto the radial modes.
        dt=self.dt/20
        if c.fruit:
            linear=self.rod
            v=self.drod
            dx=.328/(self.rows-1)
            tension=(c.wave_speed/dx)**2
            mass=c.mass/self.rows
            load=self.external/mass
            for _ in range(20):
                lap=linear[2:]+linear[:-2]-2*linear[1:-1]
                f=tension*lap+load[1:-1] - linear[1:-1]*np.array([1000.,295.,295.])
                f[:,0]+=acc[0]
                visc=96.*(v[2:]+v[:-2]-2*v[1:-1])
                v[1:-1]+=dt*(c.stiffness*f+c.damping*(visc-13.*v[1:-1]))
                linear+=dt*v
                linear[[0,1,-2,-1]]=0.
                v[[0,1,-2,-1]]=0.
        else:
            goal=self.D@acc*self.mob
            for _ in range(20):
                self.rate+=dt*(goal-self.wave*680*c.stiffness*.32/c.mass-15*c.damping*self.rate)
                self.wave+=dt*self.rate

    def prepare(self):
        if not self.cfg.fruit:return self.rad+self.wave,self.origin
        bend=self.rod.copy()
        bend[:,0]=0.
        bend[:,1:]=.015*np.tanh(bend[:,1:]/.015)
        # Stationary ends. Axial compression and gravity increase the radius.
        swelling=-.46*np.gradient(self.rod[:,0],self.ax)
        for _ in range(8):swelling[1:-1]=.5*swelling[1:-1]+.25*(swelling[:-2]+swelling[2:])
        ring=self.rad*(1+np.repeat(.25*np.tanh(swelling/.25),self.n)*self.mob)
        return ring,self.origin+bend

    def cells(self,x,origin):
        n,rows=self.n,self.rows
        if self.cfg.fruit:
            row=(x[:,0]+.164)*((rows-1)/.328)
            y=x[:,1]-np.interp(x[:,0],self.ax,origin[:,1])
            z=x[:,2]-np.interp(x[:,0],self.ax,origin[:,2])
            angle=np.arctan2(z,y)
            radial=np.hypot(y,z)
        else:
            planar=np.hypot(x[:,0],x[:,1])
            row=np.arctan2(x[:,2],planar)*(2*rows/math.pi)
            angle=np.arctan2(x[:,1],x[:,0])
            radial=np.hypot(planar,x[:,2])
        col=angle*(n/math.tau)
        return row,col,radial

    def limit(self,h,ids,origin):
        # Conservative rasterization of actual palm and finger samples onto
        # both triangles of each cell. A buried pad remains a constraint.
        cfg=self.cfg
        if cfg.fruit:
            valid=(abs(h[:,0])<.155)&(abs(h[:,1])<.070)&(abs(h[:,2])<.11)
        else:valid=(h[:,2]>0.)&((h*h).sum(1)<.099**2)
        vtx=np.flatnonzero(valid)
        row,col,r=self.cells(h[vtx],origin)
        ind=np.flatnonzero(r<(.065 if cfg.fruit else .098))
        vtx=vtx[ind]
        r,row,col=r[ind],row[ind],col[ind]
        ir=row.astype(int)
        ic=np.floor(col).astype(int)
        n=self.n
        k=ir*n+ic%n
        l=ir*n+(ic+1)%n
        cells=np.minimum(np.array([k,l,k+n,l+n]),self.N-1)
        cap=np.full(self.N,.2)
        owner=np.full(self.N,-1,dtype=int)
        # Sub-millimetre quadrature correction from sample to cell corner.
        for a in cells:np.minimum.at(cap,a,r)
        for a in cells:
            mask=cap[a]==r
            owner[a[mask]]=ids[vtx[mask]]
        if not cfg.fruit:
            # All polar faces share the same apex.
            cap[-1]=min(cap[-1],cap[-n-1:-1].min())
        return cap,owner

    def seat(self,t,base,origin,full):
        c=self.cfg
        target,drive=command(t,c)
        self.q+=min(1.,self.dt/.043)*(drive*np.array([1.,1.,1.,1.025,1.025])-self.q-self.force[:5]/20.)
        self.q=np.clip(self.q,0.,1.02)
        # Compliant wrist. Reaction is transmitted by the whole palm.
        p=target+self.drag
        if not c.fruit:
            p[2]=max(p[2],base[2]-.0175)
        chain=self.model.pose(self.q,p-base,c.fruit)-(p-base)
        h,ids=self.skin.sample(chain,not full)
        h+=p-base
        return h,ids,p,chain,drive
    def step(self,t,save):
        c,dt=self.cfg,self.dt
        base=shake(t,c)
        acc=(shake(t+dt,c)+shake(t-dt,c)-2*base)/(dt*dt)
        self.advance(self.gravity-acc)
        free,origin=self.prepare()
        if c.task:
            h,ids,p,chain,drive=self.seat(t,base,origin,save)
            cap,owner=self.limit(h,ids,origin)
        else:
            cap=np.full(self.N,.2)
            owner=np.full(self.N,-1,int)
            p=np.zeros(3)
            drive=0.
            chain=self.model.chain(self.q)
        # A force-dependent, strictly positive seating depth remains after projection.
        need=np.maximum(free-cap,0.)
        allowance=c.seat*(.32+.68*np.tanh(need/.007))
        stop=cap+allowance
        stop[self.pin]=.2
        # Bridging the concave notch between close pads keeps thin spikes out.
        load=np.maximum(0.,free-stop)
        u=np.maximum(load,self.lag)
        # Bridge only a one-cell gap when the two sides have different
        # owners. Preserve both contacts, never assign force to the bridge.
        dig=np.where(owner>=0,self.skin.seg[owner]//3,-1)
        for shift in (1,self.n):
            l,r=np.roll(dig,shift),np.roll(dig,-shift)
            inside=(l>=0)&(r>=0)&(l<5)&(r<5)&(l!=r)&(dig<0)
            inside[:self.n]=False
            inside[-self.n:]=False
            if shift==1:
                inside[::self.n]=False
                inside[self.n-1::self.n]=False
            u[inside]=np.maximum(u[inside],np.minimum(np.roll(load,shift),np.roll(load,-shift))[inside])
        for _ in range(4):
            mean=blur(u.copy(),self.n,2,not c.fruit)
            u=np.maximum(load,mean)
        u[self.pin]=0.
        self.lag=u*math.exp(-22*c.damping*dt)
        mobility=self.mob*np.clip((stop-free+.004)/.010,0.,1.)
        shape=free-u
        # Free shoulders accommodate displaced volume. Enforce the contact
        # bound at every pressure iteration, including the final surface.
        pressure=0.
        denom=max(1.e-7,float(self.area@mobility))
        prev=None
        for _ in range(7):
            radius=np.minimum(shape+pressure*mobility,stop)
            radius[self.pin]=self.rad[self.pin]
            xyz=self.mesh(radius,origin)
            err=volume(xyz,self.faces)-self.V
            if abs(err)<self.V*.00009:break
            if prev and abs(pressure-prev[0])>1.e-10:denom=max((err-prev[1])/(pressure-prev[0]),1.e-7)
            prev=(pressure,err)
            pressure=np.clip(pressure-err/denom,-.018,.022)
        velocity=(xyz-self.prev)/dt if self.prev is not None else np.zeros_like(xyz)
        self.prev=xyz
        i=np.flatnonzero((owner>=0)&(stop-radius<.00055)&(~self.pin))
        j=self.skin.seg[owner[i]]
        n=-self.D[i]
        # Reaction from the restricted radial springs. The force drives the
        # hand servo, axial wave and distributed bending in the next step.
        squeeze=np.maximum(free[i]+pressure*self.mob[i]-cap[i],0.)
        normal=squeeze*self.area[i]*(172000.*c.stiffness)
        fn=n*normal[:,None]
        landmarks=np.vstack((chain[:,1:].reshape(15,3),np.zeros(3)))+p-base
        motion=(landmarks-getattr(self,'past',landmarks))/dt
        self.past=landmarks
        vt=motion[j]-velocity[i]
        vt-=(vt*n).sum(1)[:,None]*n
        shear=self.mem[j]+dt*vt
        shear-=(shear*n).sum(1)[:,None]*n
        ft=(22000.*shear+90.*vt)*self.area[i,None]
        limit=c.friction*normal
        slip=norm(ft)>limit
        ft*=np.minimum(1.,limit/np.maximum(norm(ft),1.e-12))[:,None]
        self.mem.fill(0.)
        np.add.at(self.mem,j,ft)
        self.mem/=np.maximum(np.bincount(j,self.area[i],minlength=16)*22000.,1.e-8)[:,None]
        reaction=np.bincount(self.digits[j],normal,minlength=6)
        self.force+=.44*(reaction-self.force)
        force=(fn+ft).sum(0)
        yield_to=-force*np.array([.0009,.0012,.0010])
        self.drag+=.35*(np.clip(yield_to,-.005,.007)-self.drag)
        if c.fruit:
            # Each section receives transverse reaction and tangential pulling.
            # Pressure pushes its neighbors apart, inducing remote bulging.
            self.external.fill(0.)
            np.add.at(self.external,i//self.n,fn+ft)
            pressure_line=np.bincount(i//self.n,normal,minlength=self.rows)
            for _ in range(4):
                pressure_line[1:-1]=.5*pressure_line[1:-1]+.25*(pressure_line[:-2]+pressure_line[2:])
            self.external[:,0]*=.51
            self.external[:,0]-=1.6*np.gradient(pressure_line)
            self.external[:,1:]*=.48
        if save:
            self.history.append(dict(t=t,base=base,p=p,drive=drive,chain=chain,points=xyz,
                velocity=velocity,i=i,j=j,fn=fn,ft=ft,normal=normal,slip=slip,q=self.q.copy(),
                pressure=pressure,restricted=load.max(),rod=self.rod.copy()))
    def at(self,frame):
        frame=min(END,max(1,frame))
        for i in range((len(self.history)-1)*self.sub+1,(frame-1)*self.sub+1):
            self.step(i*self.dt,i%self.sub==0)
        return self.history[frame-1]
