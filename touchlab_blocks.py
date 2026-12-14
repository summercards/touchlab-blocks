bl_info = {
    'name':'TouchLab Blocks | 简模手 · 接触与 IK', 'author':'TouchLab', 'version':(2,9,0),
    'blender':(4,5,0), 'category':'Animation', 'location':'3D View > N > TouchLab',
    'description':'拖动手或物体，杯子、苹果、香蕉、软圆柱、软球与水面即时响应。支持关键帧，不使用接触烘焙。',
}

import bpy
import numpy as np
import math
from mathutils import Euler, Vector
from time import perf_counter

RIG = 'TL.Hand.R'
SKIN = 'TL.Skin'
HARD = 'TL.01 | Ridge'
SOFT = 'TL.02 | Cushion'
WATER = 'TL.03 | Water'
ROOT = 'Palm.R'
DIGITS = ('Index','Middle','Ring','Little','Thumb')
RAD = math.pi/180
# All geometry is in millimetres. Target dimensions are shared with the builder.
HALF, RADIUS, AXIS_Z, BEVEL = 94., 56., 14., 6.
SA, SB, SZ = 97., 75., 54.
WR, WZ = 100., 42.

def bone(i,j): return f'{DIGITS[i]}.{j+1:02d}.R'

def mesh_points(mesh):
    a = np.empty(len(mesh.vertices)*3, np.float32)
    mesh.vertices.foreach_get('co',a)
    return a.reshape(-1,3).astype(np.float64)

def smooth(x):
    x = min(1.,max(0.,x))
    return x*x*(3-2*x)

def outer_water(x,y):
    r=np.hypot(x,y)
    # Leave a shoulder on either side of the physical lip, so a fingertip
    # approaching from above is lifted before it can cross the thin rim.
    blend=np.clip(np.minimum((r-WR+18.)/17.,(WR+23.-r)/17.),0.,1.)
    return np.where(r<WR+23.,8.25+(WZ+2.6-8.25)*blend*blend*(3.-2.*blend),0.)

def rot_z(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])

def rig_parts(rig,skin):
    p = mesh_points(skin.data)
    ids = {skin.vertex_groups[bone(i,j)].index: (i,j) for i in range(5) for j in range(3)}
    weights = np.zeros((len(p),3)); owner=np.full(len(p),-1)
    for v in skin.data.vertices:
        for g in v.groups:
            if g.group in ids and g.weight>0:
                i,j=ids[g.group]
                if owner[v.index] not in (-1,i): raise ValueError('蒙皮权重跨越不同手指，请使用原始分区')
                weights[v.index,j]=g.weight; owner[v.index]=i
    parts=[]
    for i in range(5):
        bones=[rig.data.bones[bone(i,j)] for j in range(3)]
        root = np.array(bones[0].head_local)
        rest = np.array(bones[0].matrix_local.to_3x3())
        lengths=np.array([b.length for b in bones]); start=np.r_[0.,np.cumsum(lengths)[:-1]]
        mask=(owner==i)
        w = weights[mask]; q = (p[mask]-root) @ rest
        # Exact linear blend skinning in each finger's flexion plane. Each
        # proximal segment also transports every more distal joint head.
        a = w*(q[:,1:2]-start) + lengths*(w.sum(1,keepdims=True)-np.cumsum(w,axis=1))
        b = w*q[:,2:3]
        u = w.sum(1)*q[:,0]; fixed = q*(1.-w.sum(1,keepdims=True))
        parts.append((root, rest, lengths, a,b,u,fixed,w*q[:,0:1],w,np.flatnonzero(mask)))
    return parts,p[owner==-1]

def finger_xyz(part,origin,basis,angles,twist):
    root,rest,lengths,a,b,u,fixed=part[:7]
    ca=np.cumsum(angles); c=np.cos(ca); s=np.sin(ca)
    flex=np.column_stack((u,a@c-b@s,a@s+b@c))
    mat=basis@rest
    if twist: flex=flex@rot_z(twist).T
    return (fixed+flex)@mat.T + (origin+basis@root)

class Pressure:
    """A height field in the cushion's local XY plane, sampled on the real mesh."""
    def __init__(self,dt,release):
        self.fall=math.exp(-dt/release)
        self.xx,self.yy=np.meshgrid(np.arange(-100,101,2.),np.arange(-80,81,2.))
        self.depth=np.zeros(self.xx.shape)
    def update(self,stamps):
        target=np.zeros_like(self.depth); swell=np.zeros_like(target)
        for x,y,h in stamps:
            r2=(self.xx-x)**2+(self.yy-y)**2
            # broad compliant pad under each pulp; no double compression at seams
            peak=h*np.exp(-r2/(2*11.6**2))
            target=np.maximum(target,peak)
            swell=np.maximum(swell,.102*h*np.exp(-((np.sqrt(r2)-24.)/6.5)**2))
        edge=np.clip((1.-(self.xx/SA)**2-(self.yy/SB)**2)*3.8,0.,1.)
        elastic=(target-swell*np.exp(-target/2.8))*edge
        self.depth=np.where(elastic>=self.depth,elastic,elastic+(self.depth-elastic)*self.fall)
        if not stamps and np.abs(self.depth).max()<.012: self.depth.fill(0.)
    def sample(self,x,y):
        u=np.clip((x+100)*.5,0.,99.999); v=np.clip((y+80)*.5,0.,79.999)
        i=u.astype(np.int32); j=v.astype(np.int32); u-=i; v-=j; d=self.depth
        return (1-v)*((1-u)*d[j,i]+u*d[j,i+1])+v*((1-u)*d[j+1,i]+u*d[j+1,i+1])
    def height(self,x,y): return soft_height(x,y)-self.sample(x,y)

class Wake:
    def __init__(self,x,y,dt):
        self.x=x; self.y=y; self.dt=dt; self.time=0.; self.ripples=[]
        self.edge=np.clip((WR-np.hypot(x,y))*.22,0.,1.)
    def tick(self,contacts,amount):
        t=self.time; self.time+=self.dt
        dz=np.zeros_like(self.x)
        for x,y,deep,speed in contacts:
            d=np.hypot(self.x-x,self.y-y)
            dz+=deep*(1.25*np.exp(-((d-8.)/3.8)**2)-1.3*np.exp(-(d/6.)**2))
            if speed>0.04:
                self.ripples.append((t,x,y,min(1.1,speed)*.68))
        self.ripples=[r for r in self.ripples if t-r[0]<1.25]
        for birth,x,y,gain in self.ripples[-32:]:
            age=t-birth
            rr=np.hypot(self.x-x,self.y-y)-8.-age*93.
            dz+=gain*math.exp(-age*3.15)*np.cos(.35*rr)*np.exp(-(rr/10.)**2)
        return amount*self.edge*(3.1*np.tanh(dz/3.1))



from mathutils import Matrix
def thumb_axes(direction,up):
    f=Vector(direction).normalized();u=f.cross(Vector(up)).normalized();n=u.cross(f)
    return Matrix((u,f,n)).transposed().to_quaternion()


def opposed_xyz(part,axes,origin,basis):
    root,rest,L,a,b,u,fixed=part[:7]
    # First column per segment is the local cross-axis contribution.
    return (fixed@rest.T + part[7]@axes[:,:,0]+a@axes[:,:,1]+b@axes[:,:,2])@basis.T+(origin+basis@root)


CONTACT='Live.Pads'

def setup_contact(live,w):
    live.rest=mesh_points(w.data).astype('f');live.pads_active=True;live.bands=0
    live.segments=[];live.pad_masks=[];live.skin_axes=[]
    for i,p in enumerate(live.parts):
        t=live.axial[i];l=p[2];ends=[8.,l[0],l[:2].sum(),200.] if i<4 else [51.,74.,200.]
        bands=[(t>=a)&(t<b) for a,b in zip(ends,ends[1:])]
        live.pad_masks.append(bands)
        live.segments.append([subset(p,np.flatnonzero(mask)[::5]) for mask in bands])
        local=(live.rest[p[9]]-p[0])@p[1]
        live.skin_axes.append(local)


def set_contact(w,arr):
    keys=w.data.shape_keys
    keys.key_blocks[CONTACT].data.foreach_set('co',arr.ravel());keys.update_tag();w.data.update()


def clear_contact(live,w):
    if live.pads_active:
        set_contact(w,live.rest);live.pads_active=False
    live.bands=0


def bend_axes(p,a,yaw):
    # Columns are the deformed axes of the three bones in wrist space.
    acc=-np.cumsum(a);axes=np.zeros((3,3,3));axes[:,0,0]=1.
    axes[:,1,1]=axes[:,2,2]=np.cos(acc);axes[:,2,1]=np.sin(acc);axes[:,1,2]=-np.sin(acc)
    return (p[1]@rot_z(yaw))@axes


FRUIT='TL.04 | Banana'
GX=920.
MID=119.
SHAPE_Z=np.array([0.,2.,4.,6.,10.,17.,25.,39.,60.,82.,102.,123.,143.,163.,183.,198.,210.,216.,221.,225.,229.,236.,245.,249.,251.])
SHAPE_R=np.array([2.4,4.,4.6,6.,10.,14.4,17.,19.3,20.1,20.6,20.8,20.7,20.2,19.8,18.7,17.1,14.,11.,8.,6.1,5.7,5.9,6.6,7.3,7.2])

def fruit_x(z):
    h=z-118.
    return .00305*h*h+.039*h+.000002*h*h*h

def fruit_radius(z,theta):
    return np.interp(z,SHAPE_Z,SHAPE_R)*(1.+.031*np.cos(5*theta+.004*z+.2)+.009*np.cos(10*theta+.008*z+.4))

def fruit_d(q):
    z=q[:,2];x=q[:,0]-fruit_x(z);y=q[:,1]
    return np.maximum(np.hypot(x,y)-fruit_radius(z,np.arctan2(y,x)),np.maximum(-z,z-251.))

def grip_home(item):
    loc,R,sc=prepare_matrix(item)
    # Thumb uppermost, four fingers stacked vertically, palm facing +Y.
    B=np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    return loc+R@np.array([-80.,-35.2*sc[1],MID*sc[2]]),Matrix(R@B).to_euler('XYZ')


THUMB_OPEN=[thumb_axes(d,(-.32,-1.,.18)) for d in ((-.72,-.06,-.69),(-.71,.22,-.66),(-.62,.53,-.58))]
def fruit_escape(points,sc,gap,axis,side):
    """Return the correction along a horizontal ray only if actual contact
    exists. The swept capping radius is an upper bound for every peel ridge.
    Take the nearest *consistent* side for the entire hand, not per vertex.
    """
    z=points[:,2]/sc[2];inside=(z>=-gap)&(z<=251.+gap)
    if not inside.any():return 0.
    q=points[inside]/sc;z=q[:,2];q[:,0]-=fruit_x(z)
    u=axis/sc[:2];scale=np.linalg.norm(u);u=u/scale
    across=q[:,0]*u[1]-q[:,1]*u[0];along=(q[:,0]*u[0]+q[:,1]*u[1])*side
    bound=np.interp(z,SHAPE_Z,SHAPE_R)*1.04+gap+.03
    mask=(np.abs(across)<bound)&(along<bound)
    if not mask.any():return 0.
    c=across[mask];a=along[mask];b=bound[mask];z=z[mask]
    r=fruit_radius(z,np.arctan2(q[mask,1],q[mask,0]))+gap
    if not (c*c+a*a<r*r).any():return 0.
    # For each vertical section intersect the projected ray with the ribs.
    end=np.sqrt(np.maximum(0.,b*b-c*c))
    for _ in range(4):
        theta=np.arctan2(u[1]*side*end-u[0]*c,u[0]*side*end+u[1]*c)
        radius=fruit_radius(z,theta)+gap+.035
        end=np.sqrt(np.maximum(0.,radius*radius-c*c))
    ok=(end>0.)|(c*c+a*a<r*r)
    return max(0.,float(np.max((end-a)[ok]))/scale)


# Real-time palmar support: independent phalanx constraints, plus a single
# transient correction on the skin. All distances are measured in mm.
CONTACT='Live.Pads'

THUMB_FINAL=[thumb_axes(d,n) for d,n in zip(((-.342,.557,-.76),(-.35,.55,-.75),(-.175,.98,-.013)),((-.2,-1.,.15),(-.14,-.58,-.85),(-.11,.1,-1.)))]

def opposition(part,t,offsets):
    prev=Matrix(part[1]);local=[];axes=[];extra=Matrix.Identity(3)
    for j,(begin,end) in enumerate(zip(THUMB_OPEN,THUMB_FINAL)):
        rot=begin.slerp(end,min(1.,t)).to_matrix()
        if offsets[j]:extra=extra@rot@Matrix.Rotation(-offsets[j],3,'X')@rot.transposed()
        mat=extra@rot;local.append((prev.transposed()@mat).to_euler('XYZ'));prev=mat
        axes.append(np.array(mat))
    return local,np.array(axes)


def seat_thumb(live,origin,basis,sc,axes,limit):
    # Two supports on the actual skin. Follow the fruit's changing radius and
    # centre independently at the base and tip, without moving the wrist.
    part=live.parts[4]; bands=live.segments[4]; h=np.zeros(4)
    def turn(u):
        c,s=math.cos(u[0]),math.sin(u[0]);rot=np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
        c,s=math.cos(u[3]),math.sin(u[3]);rot=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])@rot_z(u[1])@rot
        result=rot@axes;c,s=math.cos(u[2]),math.sin(u[2]);result[2]=np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])@result[2]
        return result
    # Keep the thumb above the index instead of solving both onto the same side.
    near=fruit_d(opposed_xyz(bands[0],axes,origin,basis)/sc).min()
    level=(basis@part[0])[2]+33.+11.*smooth((-near-1.)/7.)
    limit=np.r_[limit,level]
    def gaps(u):
        mats=turn(u)
        end=basis@(part[0]+part[2]@mats[:,:,1])
        return np.array([*[fruit_d(opposed_xyz(p,mats,origin,basis)/sc).min() for p in bands],end[2]])
    for k in range(6):
        d=gaps(h);e=limit-d
        if np.max(abs(e))<.025:break
        J=np.stack([(gaps(h+step)-d)/.002 for step in np.eye(4)*.002],axis=1)
        weights=np.array([1.,.48,1.2,1.]);P=J.T*weights[:,None]
        delta=P@np.linalg.solve(J@P+np.eye(3)*1.2,e)
        h=np.clip(h+delta/max(1.,np.max(abs(delta))/.165),[-.34,-.39,-.65,-.45],[.41,.39,.65,.45])
    mats=turn(h);q=opposed_xyz(part,mats,origin,basis)
    if fruit_d(q/sc).min() < -2.15:return None
    prev=Matrix(part[1]);pose=[]
    for mat in mats:
        curr=Matrix(mat);pose.append((prev.transposed()@curr).to_euler('XYZ'));prev=curr
    return pose,mats,q


def wrap(live,i,t,w,origin,basis,sc,allow,enabled):
    part=live.parts[i];key=CTRL[i];offsets=np.array([w[key+str(j)] for j in range(3)])*RAD
    if i==4:
        def evaluate(x,p):
            pose,axes=opposition(part,x,offsets);q=opposed_xyz(p,axes,origin,basis)
            return float(fruit_d(q/sc).min()),pose,axes,q
        x=min(1.,t);d,pose,axes,q=evaluate(x,part);limit=allow[2]
        if enabled and x>=.98 and d<18. and allow[2]<0.:
            fit=seat_thumb(live,origin,basis,sc,axes,allow[1:])
            if fit is not None:return (*fit,x)
        if enabled and d<limit:
            lo=0.;hi=x
            for _ in range(10):
                mid=(lo+hi)*.5
                if evaluate(mid,live.coarse[i])[0]<limit:hi=mid
                else:lo=mid
            x=lo;d,pose,axes,q=evaluate(x,part)
            if d<limit-.06:
                x=max(0.,x-(limit-d)/54.);d,pose,axes,q=evaluate(x,part)
        return pose,axes,q,x
    yaw=w['spread']*(.155,.048,-.055,-.17)[i]+smooth(t)*(-.04,-.008,.065,.196)[i]
    start=np.array([4.,10.,5.]);end=np.array([(70.,71.,42.),(85.,72.,51.),(80.,72.,47.),(59.,59.,45.)][i])
    drive=start+(end-start)*np.array([t,t*(.65+.35*t),t*(.35+.65*t)])
    a=np.clip(drive*RAD+offsets,[-.225,-.066,-.066],[1.52,1.77,1.25])
    if enabled:
        # A blocked pad only limits its own hinge. Moving a more distal
        # joint cannot dislodge the support already found closer to the palm.
        for j,p in enumerate(live.segments[i]):
            def distance(angle):
                a[j]=angle;return float(fruit_d(finger_xyz(p,origin,basis,-a,yaw)/sc).min())
            limit=allow[j];hi=float(a[j]);lo=min(hi,(-.185,.008,.008)[j])
            if distance(hi)>=limit:continue
            if distance(lo)<limit:continue
            for _ in range(9):
                mid=(lo+hi)*.5
                if distance(mid)<limit:hi=mid
                else:lo=mid
            a[j]=lo
    pose=[(-a[j],0.,yaw if not j else 0.) for j in range(3)]
    return pose,bend_axes(part,a,yaw),finger_xyz(part,origin,basis,-a,yaw),float(a[0])


def pad_correction(live,i,q,axes,basis,sc,gap,pressure,output):
    # Correct the actual, posed skin, then pull this displacement back through
    # the exact blended bone transform before writing the single live key.
    # The input rest mesh, angles, wrist, banana and nails are never displaced.
    p=live.parts[i];local=live.skin_axes[i];h=q/sc;d=fruit_d(h);z=h[:,2]
    width=3.45*pressure;support=(local[:,1]>(8. if i<4 else 47.))&(local[:,2]<-.5)
    # The thumb webbing spans longer triangles when opposed. Give only
    # that transition a chord allowance, not the load-bearing pads.
    guard=np.clip((14.-z)/11.,0.,1.)*.38+np.clip((z-210.)/18.,0.,1.)*.32
    if i==4:
        weights=p[8].sum(1);u=np.clip((1.-weights)*6.,0.,1.)
        guard+=1.68*u*u*(3.-2.*u)*np.clip(weights*8.,0.,1.)
    idx=np.flatnonzero(((d<gap+guard)|((d<gap+width)&support))&(z>=-.35)&(z<=251.35))
    if len(idx):
        h=h[idx];z=h[:,2];x=h[:,0]-fruit_x(z);y=h[:,1];r=np.maximum(.001,np.hypot(x,y))
        d[idx]=r-fruit_radius(z,np.arctan2(y,x))
        delta=d[idx]-gap-guard[idx]
        # Smooth roll-off across the fleshy pad. Inside the loaded contact
        # patch the skin follows the actual five ribs, not a bounding cylinder.
        u=np.clip(delta/max(.001,width),0.,1.);fade=u*u*(3.-2.*u)
        shift=-delta*(1.-fade)
        step=(np.column_stack((x/r,y/r,np.zeros(len(r))))*(shift[:,None]*sc))@basis
        weights=p[8][idx];skin_mat=(weights@axes.reshape(3,9)).reshape(-1,3,3)@p[1].T
        skin_mat+=(1.-weights.sum(1))[:,None,None]*np.eye(3)
        unpose=np.linalg.solve(skin_mat,step[:,:,None])[:,:,0]
        output[p[9][idx]]+=unpose.astype('f');d[idx]+=shift
    count=sum(int(np.count_nonzero(mask&(d<gap+.155))>=8) for mask in live.pad_masks[i])
    return count,float(d.min()),len(idx)


def grasp(live,s,loc,B,frame_time):
    o=s.objects;w=o[SKIN];rig=o[RIG];enabled=bool(s['TL_enabled'])
    floc,R,sc=prepare_matrix(o[FRUIT]);origin=R.T@(loc-floc);basis=R.T@B
    gap=max(.06,float(rig['peel_gap']));firm=float(rig['pad_fit'])
    live.station=5;live.busy_tail=False;live.tail_end=0.;live.t=frame_time
    live.maxpad=0.;live.water_count=0
    live.hist=[None]*5;live.lift=live.dent=live.drag=0.
    axis=basis[:2,2].copy();length=np.linalg.norm(axis)
    if length<.01:axis=np.array([0.,-1.])
    else:axis/=length
    correction=np.zeros(3)
    if enabled:
        p=live.grip_palm@basis.T+origin
        side=1. if np.dot(axis,origin[:2])>=0. else -1.
        x=p[:,0]/sc[0];y=p[:,1]/sc[1];p=p[(np.abs(y)<25.)&(x>-26.)&(x<91.)]
        if len(p):
            step=fruit_escape(p,sc,max(.16,gap),axis,side)
            correction[:2]=axis*(step*side);origin+=correction
    rig.location=w.location;rig.rotation_euler=w.rotation_euler
    drive=float(w['grip']);live.closures=[];clouds=[];matrices=[];loads=[];deficit=0.
    for i in range(5):
        onset=(.06,.025,0.,.015,.42)[i];t=max(0.,min(1.,(drive-onset)/(1.-onset)))
        t=max(0.,min(1.1,t+float(w[CTRL[i]])*.46+(w['curl']-.93)*.33))
        if w['use_'+CTRL[i]]>.5:
            a,yaw=drive_ik(s,i,None,0.);t=min(1.,max(0.,float(a.sum())/2.8))
        pressure=smooth((t-.55)/.44)*firm*(.78+.22*power(w,i)) if enabled else 0.
        allow=gap-pressure*np.array([1.02 if i!=3 else .55,1.39,1.62])
        pose,axes,q,x=wrap(live,i,t,w,origin,basis,sc,allow,enabled)
        for j,e in enumerate(pose):rig.pose.bones[bone(i,j)].rotation_euler=e
        live.closures.append(x);clouds.append(q);matrices.append(axes);loads.append(pressure)
        if enabled:
            d=fruit_d(q/sc);deficit=max(deficit,gap-float(d.min())-max(.25,pressure*2.22))
    if enabled and deficit>0.:
        # Pinned open chains require palm escape. Compare both sides along
        # both horizontal directions, independent of playback history.
        pts=np.vstack([live.palm@basis.T+origin,*clouds]);offset=np.zeros(3)
        perp=np.array([-axis[1],axis[0]])
        for _ in range(2):
            moves=[]
            for direction in (axis,perp):
                for side in (-1.,1.):
                    dist=fruit_escape(pts,sc,gap,direction,side)
                    if dist>0.:moves.append((dist,direction*side))
            if not moves:break
            dist,direction=min(moves,key=lambda pair:pair[0]);delta=direction*(dist+.08)
            pts[:,:2]+=delta;offset[:2]+=delta
            if fruit_d(pts/sc).min()>=gap-.01:break
        correction+=offset;clouds=[q+offset for q in clouds]
    rig.pose.bones[ROOT].location=tuple(basis.T@correction)
    live.lift=float(np.linalg.norm(correction));live.bands=0;live.hits=0;live.finger_gap=[]
    if enabled:
        out=live.rest.copy();n=0
        for i,q in enumerate(clouds):
            count,d,moved=pad_correction(live,i,q,matrices[i],basis,sc,gap,loads[i],out)
            live.finger_gap.append(d);live.bands+=count;live.hits+=int(count>0);n+=moved
        if n:set_contact(w,out);live.pads_active=True
        else:clear_contact(live,w)
    else:clear_contact(live,w)




ITEMS=('01 | Cup','02 | Apple','03 | Foam Cylinder','04 | Soft Ball')
NAMES=(*ITEMS,WATER,FRUIT)
LABELS_OBJ=('硬杯','苹果','软圆柱','软球','水盘','香蕉')
RADII=(34.,40.,41.,75.)
LEVEL=(58.,46.,72.,75.)
BGRIP=np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])

def apple_r(z):
    u=(z-39.)/39.
    return 40.*np.maximum(0.,1.-abs(u)**2.35)**.45*(1.+.115*u)

def distance3(i,q):
    x,y,z=q.T;rho=np.hypot(x,y)
    if i==3:return np.hypot(rho,z-75.)-75.
    if i==1:
        # Superellipsoid with broad shoulders, tapered base and five subtle lobes.
        u=(z-39.)/39.;w=rho/(40.*(1.+.115*np.clip(u,-1.,1.))*(1.+.019*np.cos(5.*np.arctan2(y,x))))
        return 18.*(w**(1/.45)+abs(u)**2.35-1.)
    h=56. if i==0 else 72.;edge=1.8 if i==0 else 5.2
    r=25.+.109*z if i==0 else 41.
    side=rho-r+edge;cap=np.abs(z-h)-h+edge
    return np.minimum(np.maximum(side,cap),0.)+np.hypot(np.maximum(side,0.),np.maximum(cap,0.))-edge

def gradient(i,q):
    n=np.stack([distance3(i,q+e)-distance3(i,q-e) for e in .05*np.eye(3)],1)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-6)

def softmap(live,s,i,stamps,dt):
    # Sample the same compact pressure field on the hand and on the deformable skin.
    base,normal,old=live.foam[i];target=np.zeros(len(base))
    for j,(pt,depth) in enumerate(stamps):
        width=5400. if i==3 and j==0 and live.palm_depth>.01 else (1800. if i==3 else 1240.)
        d=base-pt;v=np.einsum('ij,ij->i',d,d);patch=np.maximum(0.,1.-v/width)**3
        np.maximum(target,depth*patch,out=target)
    h=np.maximum(target,old*math.exp(-dt/max(.03,s.objects[RIG]['recovery'])))
    if not stamps and h.max()<.01:h.fill(0.)
    if np.max(abs(old-h))>.0005 or (not h.any() and old.any()):
        key=s.objects[ITEMS[i]].data.shape_keys
        key.key_blocks['Live.Contact'].data.foreach_set('co',(base-normal*h[:,None]).astype('f').ravel());key.update_tag();old[:]=h
    return float(h.max()),bool(np.max(h-target)>.01)

def thumb_pose(part,t):
    # Opposition on the far side: sweep around the body from an open C to a pincer.
    dirs=[(-.24+.62*t,1.,-.04),(.43+.49*t,.94,-.03),(.78+.22*t,.50-1.14*t,.1)]
    mats=np.array([np.array(thumb_axes(BGRIP.T@d,n).to_matrix()) for d,n in zip(dirs,((-.2,-1.,.15),(-.14,-.58,-.85),(-.11,.1,-1.)))])
    prev=Matrix(part[1]);pose=[]
    for mat in mats:
        cur=Matrix(mat);pose.append((prev.transposed()@cur).to_euler('XYZ'));prev=cur
    return pose,mats

def hold(live,s,i,loc,B,dt):
    w=s.objects[SKIN];rig=s.objects[RIG];ob=s.objects[ITEMS[i]];enabled=s['TL_enabled'];base,R,sc=prepare_matrix(ob)
    origin=R.T@(loc-base);basis=R.T@B;gap=.28;soft=i>=2;drive=w['grip'];pinch=w['pinch'];firm=rig['pad_fit']
    rig.location=w.location;rig.rotation_euler=w.rotation_euler;root=rig.pose.bones[ROOT];root.rotation_euler=(0.,0.,0.)
    correction=np.zeros(3);live.lift=live.dent=live.drag=0.;live.hits=live.bands=0;live.finger_gap=[];live.busy_tail=False;live.water_count=0
    if enabled:
        palm_limit=gap
        if i==3 and abs(B[2,0])<.65:palm_limit=.56-8.5*float(w['finger_force'])
        q=live.grip_palm@basis.T+origin
        for _ in range(4):
            d=distance3(i,q/sc);j=d.argmin()
            if d[j]>=palm_limit:break
            n=gradient(i,q[j:j+1]/sc)[0];v=n*sc*min(20.,palm_limit-d[j]+.08);q+=v;origin+=v;correction+=v
    root.location=tuple(basis.T@correction);live.lift=np.linalg.norm(correction)
    out=live.rest.copy();jobs=[];stamps=[];live.closures=[]
    palm_active=enabled and i==3 and abs(B[2,0])<.65
    if palm_active:
        palm=(live.palm@basis.T+origin)/sc
        pd=distance3(3,palm);contact=pd.argmin()
        if pd[contact]<.56:
            live.palm_depth=min(8.5*float(w['finger_force']),.56-float(pd[contact]))
            patch_idx=np.flatnonzero(pd<pd[contact]+1.8)
            center=palm[patch_idx].mean(0);delta=center-np.array([0.,0.,75.]);center+=delta*(75./np.linalg.norm(delta)-1.)
            if live.palm_depth>.01:stamps.append((center,live.palm_depth))
    for k,p in enumerate(live.parts):
        name=CTRL[k];offset=np.array([w[name+str(j)] for j in range(3)])*RAD
        t=float(np.clip(drive*(1.-pinch*(0.,.85,.92,.98,0.)[k])+w[name]*.45+(w['curl']-.93)*.26,0.,1.))
        load=power(w,k)*smooth((t-.36)/.54);press=(8. if i==2 else 10.)*load if soft else 0.
        allow=gap-.95*load-press if enabled else -1e6
        if i==3 and abs(B[2,0])<.65:
            # Top sweep. The open reference and the tendon target stay fixed while the wrist slides.
            yaw=w['spread']*(.155,.048,-.055,-.17,.34)[k]
            initial=np.array([-.38,.04,.025]) if k<4 else np.array([-.42,-.08,-.08])
            a=(np.array([.47,.56,.39]) if k<4 else np.array([.03,.08,.02]))*t+offset
            if w['use_'+name]>.5:a,yaw=drive_ik(s,k,a,yaw)
            def evaluate(x,part):
                aa=initial+(a-initial)*x;return [(-aa[j],0.,yaw if not j else 0.) for j in range(3)],bend_axes(p,aa,yaw),finger_xyz(part,origin,basis,-aa,yaw)
        elif k==4:
            def evaluate(x,part):
                pose,axes=thumb_pose(p,x);q=opposed_xyz(part,axes,origin,basis);return pose,axes,q
        else:
            yaw=(.155,.048,-.055,-.17)[k]*w['spread']+(-.085,-.02,.055,.155)[k]*smooth(t)
            if enabled and i==1:
                # Fan the outer digits back toward the equator as they reach the curved shoulders.
                joint_z=(origin+basis@p[0])[2]/sc[2]
                yaw+=smooth(t)*(.24*smooth((18.-joint_z)/23.)-.28*smooth((joint_z-65.)/23.))
            initial=np.array([-.13,.14,.09]);end=np.array([1.35,1.35,.95]);a=initial+t*(end-initial)+offset
            if w['use_'+name]>.5:a,yaw=drive_ik(s,k,a,yaw)
            def evaluate(x,part):
                aa=initial+(a-initial)*x;return [(-aa[j],0.,yaw if not j else 0.) for j in range(3)],bend_axes(p,aa,yaw),finger_xyz(part,origin,basis,-aa,yaw)
        lim=t if k==4 else 1.;pose,axes,q=evaluate(lim,p);d=distance3(i,q/sc)
        if enabled and d.min()<allow:
            lo=0.;hi=lim
            for _ in range(10):
                mid=(hi+lo)*.5;qq=evaluate(mid,live.coarse[k])[2]
                if distance3(i,qq/sc).min()<allow:hi=mid
                else:lo=mid
            lim=lo;pose,axes,q=evaluate(lim,p);d=distance3(i,q/sc)
        for j,e in enumerate(pose):rig.pose.bones[bone(k,j)].rotation_euler=e
        live.closures.append(lim);near=d.argmin();depth=min(press,max(0.,gap-d[near]-.35)) if enabled else 0.
        if depth>.02:
            pt=q[near:near+1]/sc;pt=pt-gradient(i,pt)*d[near];stamps.append((pt[0],depth))
        jobs.append((k,p,axes,q/sc,d,load))
    if soft:
        live.dent,live.busy_tail=softmap(live,s,i,stamps,dt);live.last_foam=i
    if not enabled:clear_contact(live,w);return
    peak=0.;count=0
    if palm_active:
        ids=np.flatnonzero(pd<2.8)
        if ids.size:
            pts=palm[ids];normals=gradient(i,pts);lookup=live.near_surface[i](pts-normals*pd[ids,None]);depth=live.foam[i][2][lookup]
            err=pd[ids]+depth-.46;alpha=np.clip(err/2.15,0.,1.);step=-err*(1.-alpha*alpha*(3.-2.*alpha))
            out[live.palm_idx[ids]]+=((normals*step[:,None]*sc)@basis).astype('f');count+=len(ids)
            live.palm_touch=bool(np.min(err+step)<.45);peak=float(np.max(abs(step)))
    for k,p,axes,q,d,load in jobs:
        idx=np.flatnonzero(d<gap+3.)
        if len(idx):
            pts=q[idx];n=gradient(i,pts);surf=pts-n*d[idx,None];dent=np.zeros(len(idx))
            if soft:
                base,normal,h=live.foam[i];inds=live.near_surface[i](surf);dent=h[inds]
            guard=gap+(.30 if soft else .05)+np.clip(1.-p[8][idx].sum(1),0.,1.)*.8
            if i==0 and k==4:guard+=np.clip((54.-live.axial[k][idx])/12.,0.,1.)*1.3
            err=d[idx]+dent-guard;width=2.6*firm*load
            a=np.clip(err/max(.001,width),0.,1.);step=-err*(1.-a*a*(3.-2.*a));peak=max(peak,float(abs(step).max()))
            wt=p[8][idx];M=(wt@axes.reshape(3,9)).reshape(-1,3,3)@p[1].T+(1.-wt.sum(1))[:,None,None]*np.eye(3)
            shift=(n*step[:,None]*sc)@basis;out[p[9][idx]]+=np.linalg.solve(M,shift[:,:,None])[:,:,0].astype('f');count+=len(idx);d[idx]+=step+dent
        live.finger_gap.append(float(d.min()));live.hits+=int(d.min()<.95)
        live.bands+=sum(int(np.count_nonzero(mask&(d<.95))>=6) for mask in live.pad_masks[k])
    live.maxpad=peak
    if count:set_contact(w,out);live.pads_active=True
    else:clear_contact(live,w)

def foam_init(live,s):
    live.foam={};live.near_surface={};live.last_foam=None;live.maxpad=0.
    for i in (2,3):
        ob=s.objects[ITEMS[i]];base=mesh_points(ob.data);nr=ob['slices'];nrings=len(base)//nr
        profile=base[::nr];arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(profile,axis=0),axis=1))]
        def nearest(q,kind=i,arc=arc,nr=nr,nrings=nrings):
            rho=np.hypot(q[:,0],q[:,1]);theta=np.arctan2(q[:,1],q[:,0]);ring=np.rint(np.arctan2(rho,75.-q[:,2])/np.pi*(nrings-1)) if kind==3 else np.rint(np.interp(q[:,2],profile2[:,2],np.arange(nrings)))
            return np.clip(ring.astype(int),0,nrings-1)*nr+(np.rint(theta*(nr/(2.*np.pi))).astype(int)%nr)
        if i==2:profile2=profile.copy()
        live.near_surface[i]=nearest;live.foam[i]=(base,gradient(i,base),np.ones(len(base))*.0001)
        key=ob.data.shape_keys;key.key_blocks['Live.Contact'].data.foreach_set('co',base.astype('f').ravel());key.update_tag();live.foam[i][2].fill(0.)

# ---- Live runtime. No frame range, output keys, render pass or bake operator. ----
from bpy.app.handlers import persistent
from mathutils import Matrix
import traceback
import time

LABELS=('食指','中指','无名指','小指','拇指')
CTRL=('index','middle','ring','little','thumb')
LIMITS=(.46,.06,.035)
MARK='tl_blocks_v29'
_live=None
_busy=False
_error=''


def subset(part,indices):
    return (*part[:3],*(v[indices] for v in part[3:]))


def prepare_matrix(ob):
    loc=np.array(ob.location);rot=np.array(ob.rotation_euler.to_matrix());scale=np.array(ob.scale)
    if np.min(scale)<.05 or abs(rot[2,2]-1.)>.00001:
        raise ValueError('接触物需要正缩放、顶面朝上；可平移或绕 Z 轴旋转。')
    return loc,rot,scale


def prop(o,key,value,lo,hi,desc):
    o[key]=float(value);o.id_properties_ui(key).update(min=lo,max=hi,soft_min=lo,soft_max=hi,default=float(value),description=desc,precision=2)


def frame_view(sp,loc):
    v=sp.region_3d;v.view_perspective='ORTHO';v.view_location=(loc[0],loc[1]+101.,48.)
    v.view_rotation=Vector((.70,-.58,-.53)).to_track_quat('-Z','Y');v.view_distance=344.


ARCH='TL.05 | Arch'
DRIVER='TL.IK'
GOALS=['IK.'+k for k in DIGITS]
POLES=['Pole.'+k for k in DIGITS]
FORCE=['force_'+n for n in CTRL]

def power(w,i):
    return min(1.,max(0.,w['finger_force']*w[FORCE[i]]))

def mode(s,name):
    o=s.objects;s['display_mode']=name
    o[DRIVER].hide_set(name!='IK')
    for i,k in enumerate(CTRL):
        visible=name=='IK' and o[SKIN]['use_'+k]>.5
        for n in (GOALS[i],POLES[i]):o[n].hide_set(not visible)
        for j in range(3):o[DRIVER].data.bones[bone(i,j)].hide=not visible
    o[RIG].hide_set(name!='BONES');o[RIG].data.bones[ROOT].hide=True
    for area in bpy.context.screen.areas if bpy.context.screen else []:
        if area.type!='VIEW_3D':continue
        v=area.spaces.active;v.show_gizmo=False;z=v.overlay;z.show_overlays=name!='CLEAN'
        for k in ('floor','axis_x','axis_y','axis_z','cursor','relationship_lines','outline_selected','text','stats','object_origins','annotation'):
            if hasattr(z,'show_'+k):setattr(z,'show_'+k,False)
        z.show_extras=name=='IK';z.show_bones=True

class TLBK_OT_view(bpy.types.Operator):
    bl_idname='touchlab_blocks.view';bl_label='切换显示'
    view:bpy.props.StringProperty()
    def execute(self,context):
        mode(context.scene,self.view)
        if self.view!='IK':pick(context,context.scene.objects[SKIN])
        return {'FINISHED'}

class TLBK_OT_ik(bpy.types.Operator):
    bl_idname='touchlab_blocks.ik';bl_label='接管 / 释放 IK';bl_options={'UNDO'}
    index:bpy.props.IntProperty(min=0,max=4)
    def execute(self,context):
        s=context.scene;o=s.objects;i=self.index;w=o[SKIN];key='use_'+CTRL[i];target=o[GOALS[i]]
        activate=w[key]<.5
        if activate:target.location=o[RIG].pose.bones[bone(i,2)].tail
        w[key]=float(activate);mode(s,'IK');pick(context,target if activate else w)
        context.view_layer.update();dispatch(s);return {'FINISHED'}


def drive_ik(s,i,free,yaw):
    # Native IK armature is parented to the wrist. Read the solved local segment
    # directions, not the target as an FK slider. No feedback from deformation rig.
    arm=s.objects[DRIVER];chain=arm.pose.bones
    rest=arm.data.bones[bone(i,0)].matrix_local.to_3x3().transposed()
    directions=np.array([tuple(rest@(chain[bone(i,j)].tail-chain[bone(i,j)].head).normalized()) for j in range(3)])
    yaw=float(np.clip(math.atan2(-directions[0,0],directions[0,1]),-.9,.9))
    along=directions@np.array([-math.sin(yaw),math.cos(yaw),0.]);angles=np.unwrap(np.arctan2(-directions[:,2],along))
    return np.clip(np.diff(np.r_[0.,angles]),[-.45,-.08,-.08],[1.38,1.64,1.28]),yaw

def signature(s):
    o=s.objects;skin=o[SKIN];r=o[RIG]
    x=[s.frame_current_final,*skin.location,*skin.rotation_euler,skin['curl'],skin['spread'],skin['grip'],s['TL_enabled']]
    for k in CTRL:x.extend((skin[k],skin[k+'0'],skin[k+'1'],skin[k+'2']))
    for k in ('pad_fit','peel_gap','gap','softness','depth','recovery','viscosity','waves'):x.append(r[k])
    x.extend([skin['finger_force'],skin['pinch'],r['soft_gap']])
    for i,k in enumerate(CTRL):
        x.extend((skin[FORCE[i]],skin['use_'+k]))
        if skin['use_'+k]>.5:
            x.extend(o[GOALS[i]].location);x.extend(o[POLES[i]].location)
            for j in range(3):x.extend(o[DRIVER].pose.bones[bone(i,j)].tail)
    for key in NAMES:
        ob=o[key];x.extend(ob.location);x.extend(ob.rotation_euler);x.extend(ob.scale)
    return tuple(x)


def put_surface(obj,base,z):
    key=obj.data.shape_keys.key_blocks['Live.Contact']
    arr=base.copy();arr[:,2]+=z
    key.data.foreach_set('co',arr.ravel());obj.data.shape_keys.update_tag();obj.data.update()


class Live:
    def __init__(self,s):
        self.ptr=s.as_pointer();self.sig=None;self.t=perf_counter();self.station=-1
        self.busy_tail=False;self.ticks=0;self.ms=0.;self.hits=0;self.lift=0.;self.drag=0.;self.dent=0.
        self.tail_end=0.;self.finger_gap=[];self.water_count=0
        o=s.objects;self.parts,self.palm=rig_parts(o[RIG],o[SKIN])
        mask=np.ones(len(o[SKIN].data.vertices),dtype=bool)
        for part in self.parts:mask[part[9]]=False
        self.palm_idx=np.flatnonzero(mask);self.palm_depth=0.;self.palm_touch=False
        self.axial=[p[3].sum(1)+p[6][:,1] for p in self.parts]
        self.mobile=[subset(p,np.flatnonzero(t>12.)[::4]) for p,t in zip(self.parts,self.axial)]
        self.distal=[subset(p,np.flatnonzero(t>p[2][0]-5.)[::3]) for p,t in zip(self.parts,self.axial)]
        self.grip_palm=np.vstack([self.palm]+[finger_xyz(subset(p,t<6.),np.zeros(3),np.eye(3),np.zeros(3),0.) for p,t in zip(self.parts[:4],self.axial)])
        setup_contact(self,o[SKIN])
        self.coarse=[]
        for p in self.parts:
            # A fast broad pass, followed by an exact fit on the entire digit.
            sel=np.arange(0,len(p[3]),6)
            self.coarse.append(subset(p,sel))
        foam_init(self,s);self.waterbase=mesh_points(o[WATER].data).astype('f');self.reset()
    def reset(self):
        self.pitch=self.error_mm=0.;wa=self.waterbase;self.wake=Wake(wa[:,0],wa[:,1],1/24.)
        self.hist=[None]*5;self.busy_tail=False;self.tail_end=0.
    def update(self,s,sig,now,timer=False):
        T=perf_counter();o=s.objects;skin=o[SKIN];rig=o[RIG]
        enabled=bool(s['TL_enabled']);loc=np.array(skin.location);B=np.array(skin.rotation_euler.to_matrix())
        targets=[prepare_matrix(o[key]) for key in NAMES]
        self.palm_depth=0.;self.palm_touch=False
        side=abs(B[2,0])>.65
        center=loc+B@np.array([0.,79.,-46.] if side else [0.,149.,-16.])
        st=min((0,1,2,3,5) if side else (3,4),key=lambda j:np.linalg.norm((center-targets[j][0])[:2]))
        delta=sig[0]-self.sig[0] if self.sig is not None else 0.
        if st!=self.station or not enabled or delta<0 or delta>4:
            self.reset()
        self.station=st
        if s.get('display_mode')=='IK' and any(o[GOALS[i]].hide_get()==(skin['use_'+k]>.5) for i,k in enumerate(CTRL)):mode(s,'IK')
        dt=delta*s.render.fps_base/s.render.fps if 0<delta<=4 else min(.085,max(1/140.,now-self.t))
        self.t=now;self.sig=sig
        self.pitch=0.;self.error_mm=0.;rig.pose.bones[ROOT].rotation_euler=(0.,0.,0.)
        if not timer:self.tail_end=now+max(1.36,7.*rig['recovery'])
        if self.last_foam!=None and self.last_foam!=st:
            softmap(self,s,self.last_foam,[],5.);self.last_foam=None
        if st!=4:
            if getattr(self,'wet',True):put_surface(o[WATER],self.waterbase,0.);self.wet=False
            if st==5:grasp(self,s,loc,B,now)
            else:hold(self,s,st,loc,B,dt)
            self.ms=(perf_counter()-T)*1000.;self.ticks+=1;return
        clear_contact(self,skin);self.wet=True;targets[2]=targets[4];st=2
        obj_loc,R,sc=targets[st];origin=R.T@(loc-obj_loc);basis=R.T@B
        def world_height(fn):
            if tuple(sc)==(1.,1.,1.):return fn
            return lambda x,y:fn(x/sc[0],y/sc[1])*sc[2]
        height=world_height(outer_water);gap=float(rig['gap']);drag=float(rig['viscosity']);wave_amp=float(rig['waves']);curl=float(skin['curl']);lift=0.
        if enabled:
            pp=self.palm@basis.T+origin;lift=max(0.,gap-float(np.min(pp[:,2]-height(pp[:,0],pp[:,1]))));origin[2]+=lift
        poses=[];stamps=[];touches=[];gaps=[];delay=0.;speed_left=0.
        def distance(p,a,yaw,surface):
            q=finger_xyz(p,origin,basis,-a,yaw)
            ds=q[:,2]-surface(q[:,0],q[:,1]);k=int(ds.argmin());return float(ds[k]),q[k]
        def fit(i,angles,yaw,surface,limit):
            p=self.parts[i];small=self.coarse[i]
            d,v=distance(p,angles,yaw,surface)
            if d>=limit-.0001:return angles,d,v
            step=np.array([.84,.65,.39]);low=0.;high=1.65
            mins=np.minimum(angles,np.array([-.46,.025,.012]))
            def flex(x):return np.maximum(angles-step*x,mins)
            for _ in range(10):
                mid=.5*(low+high);dd,_=distance(small,flex(mid),yaw,surface)
                if dd<limit:low=mid
                else:high=mid
            a=flex(high);d,v=distance(p,a,yaw,surface)
            # Recheck full-resolution fingertip and middle phalanx. The last
            # small offset is resolved on the palm if joint limits are reached.
            if d<limit-.015:
                for _ in range(3):
                    high+=min(.25,(limit-d+.025)/max(15.,sum(p[2])*.84));a=flex(high)
                    d,v=distance(p,a,yaw,surface)
                    if d>=limit-.015:break
            return a,d,v
        for i,p in enumerate(self.parts):
            k=CTRL[i];v=skin[k];spread=skin['spread']
            if i<4:
                c=curl*(1.,.91,1.08,1.24)[i]
                free=np.array([4.+8.*c,7.+15.*c,4.+9.*c])+v*np.array([29.,45.,28.])
                yaw=spread*(.155,.048,-.055,-.17)[i]
            else:
                free=np.array([5.+4.*curl,9.+9.*curl,6.+9.*curl])+v*np.array([14.,32.,31.]);yaw=.24*spread
                if enabled and st==2:free-=np.array([16.,10.,4.])*smooth((130.-origin[2]/sc[2])/47.)
            free+=np.array([skin[k+str(j)] for j in range(3)])
            free=np.clip(free,[-26.,-5.,-5.],[69.,83.,66.])*RAD
            if skin['use_'+k]>.5:free,yaw=drive_ik(s,i,free,yaw)
            if enabled and st==4 and i<4 and skin['use_'+k]<.5:
                free+=np.array([.03,.48,.32])
            if not enabled:poses.append((free,yaw));gaps.append(1e3);continue
            if st==2:
                q=finger_xyz(self.coarse[i],origin,basis,-free,yaw);goal=q[q[:,2].argmin()];prev=self.hist[i]
                wet=smooth((WZ-goal[2]/sc[2]+.5)/14.)*smooth((WR-np.linalg.norm(goal[:2]/sc[:2]))/9.)
                a=free.copy();lag=0.;bend=0.;lever=.89*sum(p[2])
                if prev is not None and drag>0 and wet>0:
                    delta_pos=goal-prev[1];memory=math.exp(-dt/(.008+drag*.125*wet))*min(1.,wet*2.)
                    lag=float(np.clip(memory*(prev[2]+np.dot(delta_pos,basis@p[1][:,0])/lever),-.24,.24))
                    bend=float(np.clip(memory*(prev[3]+delta_pos[2]/lever),-.17,.18))
                    yaw+=lag;a[0]+=bend
                a,d,vtx=fit(i,a,yaw,height,gap)
                deep=smooth((WZ-vtx[2]/sc[2]+.5)/11.)*smooth((WR-np.linalg.norm(vtx[:2]/sc[:2]))/7.)
                if deep>.002:
                    speed=np.linalg.norm(vtx-prev[0])/max(.006,dt) if prev is not None else 0.
                    touches.append((*list(vtx[:2]/sc[:2]),deep,deep*min(1.2,speed*.009)))
                    delay=max(delay,lever*math.hypot(lag,bend))
                self.hist[i]=(vtx,goal,lag,bend);speed_left=max(speed_left,abs(lag),abs(bend))
            poses.append((a,yaw));gaps.append(d)
        self.busy_tail=False;self.dent=0.;self.water_count=len(touches);self.drag=delay
        if enabled:
            self.wake.dt=dt;z=self.wake.tick(touches,wave_amp)*(self.waterbase[:,2]>WZ-.1);self.busy_tail=speed_left>.0003 or bool(self.wake.ripples)
            put_surface(o[WATER],self.waterbase,z)
        else:put_surface(o[WATER],self.waterbase,0.)
        if enabled:
            extra=max(0.,gap-min(gaps));lift+=extra
            gaps=[x+extra for x in gaps]
        # In armature space, flexion is X, spread is Z. World-space wrist
        # correction is applied ONLY to the palm, never to a keyed input.
        rig.location=skin.location;rig.rotation_euler=skin.rotation_euler
        palm=rig.pose.bones[ROOT];palm.location=tuple(B.T@np.array([0.,0.,lift]))
        for i,(a,yaw) in enumerate(poses):
            for j in range(3):rig.pose.bones[bone(i,j)].rotation_euler=(-a[j],0.,yaw if j==0 else 0.)
        self.finger_gap=gaps;self.lift=lift;self.hits=sum(d<gap+.7 for d in gaps) if st!=2 else len(touches)
        self.ms=(perf_counter()-T)*1000.;self.ticks+=1


def dispatch(s,timer=False):
    global _live,_error,_busy
    if _busy or not s or not s.get(MARK) or _error:return False
    _busy=True
    try:
        o=s.objects
        if not all(k in o for k in (RIG,SKIN,*NAMES)):return False
        if any(o[k].mode!='OBJECT' for k in (RIG,SKIN,*NAMES)):return False
        now=perf_counter();sig=signature(s)
        if _live is None or _live.ptr!=s.as_pointer():_live=Live(s)
        if sig==_live.sig and not (timer and _live.busy_tail and now<_live.tail_end):return False
        _live.update(s,sig,now,timer);return True
    except Exception as ex:
        _error=str(ex);traceback.print_exc();return False
    finally:_busy=False


@persistent
def _graph(s,dg):
    if dg.mode=='VIEWPORT':dispatch(s)

@persistent
def _frame(s,dg=None):
    if dg is None or dg.mode=='VIEWPORT':dispatch(s)

@persistent
def _reset(*args):
    global _live,_error
    _live=None;_error=''


def _time_step():
    # A main-thread timer allows recovery, residual drag and travelling waves
    # to continue with playback stopped. No background thread ever writes RNA.
    s=bpy.context.scene
    if s is None or not s.get(MARK) or _error:return .22
    if bpy.app.is_job_running('RENDER') or (bpy.context.screen and bpy.context.screen.is_animation_playing):return .05
    if dispatch(s,True):return .016
    return .045


def pick(ctx,obj):
    if ctx.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
    for x in list(ctx.selected_objects):x.select_set(False)
    obj.hide_set(False);obj.select_set(True);ctx.view_layer.objects.active=obj


class TLBK_OT_home(bpy.types.Operator):
    bl_idname='touchlab_blocks.home';bl_label='把手移到接触位置';bl_options={'UNDO'}
    bl_description='移动手到所选工位，保持当前帧，不插入关键帧'
    station:bpy.props.IntProperty(min=0,max=5)
    def execute(self,context):
        scene=context.scene;w=scene.objects[SKIN];i=self.station
        item=scene.objects[NAMES[i]];loc,R,sc=prepare_matrix(item)
        pick(context,w);_reset()
        for k in CTRL:
            w['use_'+k]=0.;w[k]=0.
            for j in range(3):w[k+str(j)]=0.
        w['pinch']=0.;w['curl']=.93;w['spread']=0.;w['grip']=1.
        if i==5:w.location,w.rotation_euler=grip_home(item)
        elif i==3:
            w.location=loc+R@np.array([0.,-58.,163.]);w.rotation_euler=(0.,0.,0.);w['spread']=.24;w['finger_force']=.76
        elif i<3:
            w.location=loc+R@np.array([-91.,-RADII[i]-16.,LEVEL[i]]);w.rotation_euler=Matrix(R@BGRIP).to_euler('XYZ')
        else:
            w.location=loc+R@np.array([0.,-147.,108.]);w.rotation_euler=(-17.*RAD,-4.*RAD,0);w['curl']=.63;w['spread']=.6;w['grip']=0.;w['thumb']=-.16
        for a in context.screen.areas if context.screen else []:
            if a.type=='VIEW_3D':
                v=a.spaces.active.region_3d;v.view_perspective='ORTHO';v.view_location=loc+np.array([-20.,0.,55.]);v.view_distance=295.;v.view_rotation=Vector((-.45,-1.,-.44)).to_track_quat('-Z','Y')
        dispatch(scene);return {'FINISHED'}

class TLBK_OT_control(bpy.types.Operator):
    bl_idname='touchlab_blocks.control';bl_label='选择手';bl_options={'UNDO'}
    def execute(self,context):pick(context,context.scene.objects[SKIN]);return {'FINISHED'}

class TLBK_OT_restart(bpy.types.Operator):
    bl_idname='touchlab_blocks.restart';bl_label='重置接触历史';bl_options={'UNDO'}
    def execute(self,context):
        _reset();dispatch(context.scene)
        if _error:self.report({'ERROR'},_error);return {'CANCELLED'}
        return {'FINISHED'}

class TLBK_OT_toggle(bpy.types.Operator):
    bl_idname='touchlab_blocks.toggle';bl_label='切换实时接触';bl_options={'UNDO'}
    def execute(self,context):
        s=context.scene;s['TL_enabled']=not s['TL_enabled'];_reset();dispatch(s);return {'FINISHED'}

class TLBK_OT_key(bpy.types.Operator):
    bl_idname='touchlab_blocks.key';bl_label='记录当前手势';bl_options={'UNDO'}
    bl_description='只给手的位置、旋转和手势滑条插关键帧。接触结果不打帧'
    def execute(self,context):
        s=context.scene;ob=s.objects[SKIN]
        for k in ('location','rotation_euler'):ob.keyframe_insert(data_path=k,frame=s.frame_current,group='Wrist')
        for k in ('grip','curl','spread','finger_force','pinch',*FORCE,*CTRL,*(n+str(i) for n in CTRL for i in range(3))):
            ob.keyframe_insert(data_path='["'+k+'"]',frame=s.frame_current,group='Fingers')
        for i,k in enumerate(CTRL):
            ob.keyframe_insert(data_path='["use_'+k+'"]',frame=s.frame_current,group='IK')
            if ob['use_'+k]>.5:
                for n in (GOALS[i],POLES[i]):s.objects[n].keyframe_insert(data_path='location',frame=s.frame_current)
        self.report({'INFO'},'已记录第 %d 帧的手势输入'%s.frame_current);return {'FINISHED'}

class TLBK_PT_panel(bpy.types.Panel):
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='TouchLab';bl_label='TouchLab  /  简模手 · 接触与 IK';bl_idname='TLBK_PT_live'
    def draw(self,context):
        l=self.layout;s=context.scene;o=s.objects
        if not s.get(MARK) or not all(x in o for x in (RIG,SKIN,*NAMES)):
            l.label(text='请打开 TouchLab_Blocks.blend',icon='INFO');return
        on=s['TL_enabled'];w=o[SKIN];r=o[RIG]
        if _error:l.label(text=_error[:40],icon='ERROR')
        l.operator('touchlab_blocks.toggle',text='实时接触  /  开启' if on else '实时接触  /  已关闭',depress=on,icon='CHECKMARK' if on else 'PAUSE')
        row=l.row(align=True)
        for j in (0,1,5,2,3,4):
            if j==2:row=l.row(align=True)
            row.operator('touchlab_blocks.home',text=LABELS_OBJ[j]).station=j
        row=l.row(align=True);row.operator('touchlab_blocks.control',icon='HAND');row.operator('touchlab_blocks.restart',text='',icon='FILE_REFRESH')
        line=l.row(align=True)
        for name,title in [('CLEAN','灰模'),('IK','IK 控制'),('BONES','指骨')]:line.operator('touchlab_blocks.view',text=title,depress=s.get('display_mode')==name).view=name
        if _live and _live.station==3:
            box=l.box();box.label(text=('掌心贴合' if _live.palm_touch else '掌心离开')+f'  /  掌压 {_live.palm_depth:.1f} mm')
        if _live and _live.station in (0,1,5):
            box=l.box();box.label(text='只移手腕  /  G → Z');box.prop(w,'location',index=2,text='腕高')
        box=l.box();box.prop(w,'["grip"]',text='抓握',slider=True);box.prop(w,'["pinch"]',text='拇食指拿捏',slider=True);box.prop(w,'["finger_force"]',text='手指力道',slider=True)
        if _live:box.label(text=f'{LABELS_OBJ[_live.station]}  ·  {_live.hits} 指接触   压陷 {_live.dent:.1f} mm')
        for i,k in enumerate(CTRL):
            row=box.row(align=True);row.prop(w,'["'+FORCE[i]+'"]',text=LABELS[i]+'力道',slider=True)
            row.operator('touchlab_blocks.ik',text='释放' if w['use_'+k]>.5 else 'IK',depress=w['use_'+k]>.5).index=i
        box=l.box();box.label(text='手势输入');box.prop(w,'["curl"]',text='整体弯曲',slider=True);box.prop(w,'["spread"]',text='张开',slider=True)
        for n,k in zip(LABELS,CTRL):box.prop(w,'["'+k+'"]',text=n,slider=True)
        row=l.row();row.scale_y=1.3;row.operator('touchlab_blocks.key',icon='KEY_HLT')
        if _live:
            label=LABELS_OBJ[_live.station];l.label(text=f'{label}  ·  {_live.hits} 指接触  ·  {_live.ms:.1f} ms')

class TLBK_PT_details(bpy.types.Panel):
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='TouchLab';bl_label='指节微调  /  度';bl_idname='TLBK_PT_details';bl_parent_id='TLBK_PT_live';bl_options={'DEFAULT_CLOSED'}
    @classmethod
    def poll(cls,context):return bool(context.scene.get(MARK) and SKIN in context.scene.objects)
    def draw(self,context):
        w=context.scene.objects[SKIN];l=self.layout
        for name,k in zip(LABELS,CTRL):
            l.label(text=name);row=l.row(align=True)
            for j,text in enumerate(('根','中','末')):row.prop(w,'["'+k+str(j)+'"]',text=text)

class TLBK_PT_settings(bpy.types.Panel):
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='TouchLab';bl_label='接触参数';bl_idname='TLBK_PT_settings';bl_parent_id='TLBK_PT_live'
    @classmethod
    def poll(cls,context):return bool(context.scene.get(MARK) and RIG in context.scene.objects)
    def draw(self,context):
        l=self.layout;r=context.scene.objects[RIG]
        for k,t in [('pad_fit','指腹贴合'),('gap','盘沿间隙 mm'),('recovery','回弹 s'),('viscosity','水中阻力'),('waves','水面波幅')]:l.prop(r,'["'+k+'"]',text=t,slider=True)

classes=(TLBK_OT_view,TLBK_OT_ik,TLBK_OT_home,TLBK_OT_control,TLBK_OT_restart,TLBK_OT_toggle,TLBK_OT_key,TLBK_PT_panel,TLBK_PT_details,TLBK_PT_settings)
hooks=(('depsgraph_update_post',_graph),('frame_change_post',_frame),('load_post',_reset),('undo_post',_reset),('redo_post',_reset))

def register():
    for c in classes:bpy.utils.register_class(c)
    for event,fn in hooks:
        h=getattr(bpy.app.handlers,event)
        if fn not in h:h.append(fn)
    if not bpy.app.background and not bpy.app.timers.is_registered(_time_step):bpy.app.timers.register(_time_step,first_interval=.05,persistent=True)
    _reset()

def unregister():
    if bpy.app.timers.is_registered(_time_step):bpy.app.timers.unregister(_time_step)
    for event,fn in hooks:
        h=getattr(bpy.app.handlers,event)
        if fn in h:h.remove(fn)
    for c in reversed(classes):bpy.utils.unregister_class(c)
    _reset()

if __name__=='__main__':register();dispatch(bpy.context.scene)
