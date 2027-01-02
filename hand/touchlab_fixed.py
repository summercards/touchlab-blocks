bl_info = {
    'name':'TouchLab Fixed | 固定表面贴合', 'author':'TouchLab', 'version':(2,5,1),
    'blender':(4,5,0), 'category':'Animation', 'location':'3D View > N > TouchLab',
    'description':'拖动手或物体，香蕉抓握、波浪板、软垫与水面即时响应。可独立新建场景，支持关键帧与动画渲染。',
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

def ridge(x):
    return 49.+10.8*np.cos(x*(2.*math.pi/80.)) + 2.*np.sin(x*.044)

def hard_height(x,y):
    return np.where((np.abs(x)<=115.)&(np.abs(y)<=39.),ridge(x),0.)

def soft_relief(x,y):
    r2=(x/SA)**2+(y/SB)**2
    return 7.8*np.cos(x*(2.*math.pi/84.))*np.clip((1.-r2)*1.55,0.,1.)**2

def soft_height(x,y):
    r2 = (x/SA)**2+(y/SB)**2
    return np.where(r2<=1., 20.+soft_relief(x,y)+(SZ-20.)*np.sqrt(np.maximum(0.,1.-r2*r2)),np.where(r2<1.1,12.7,0.))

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



# Vertical fruit is swept along a bent centreline. The same section/rib
# function is used for the mesh and for testing the posed skin in fruit space.
from mathutils import Matrix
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


def fruit_view(sp,item):
    v=sp.region_3d;v.view_perspective='ORTHO'
    v.view_location=item.location+item.rotation_euler.to_matrix()@Vector((-48.,0.,124.))
    v.view_rotation=item.rotation_euler.to_quaternion()@Vector((-.26,-1.,-.21)).to_track_quat('-Z','Y')
    v.view_distance=394.


def thumb_axes(direction,up):
    f=Vector(direction).normalized();u=f.cross(Vector(up)).normalized();n=u.cross(f)
    return Matrix((u,f,n)).transposed().to_quaternion()


# An already abducted thumb in the open hand keeps the web on the opposite
# side of the fruit, even when closing the grip at a stationary wrist.
THUMB_OPEN=[thumb_axes(d,(-.32,-1.,.18)) for d in ((-.72,-.06,-.69),(-.71,.22,-.66),(-.62,.53,-.58))]
def opposed_xyz(part,axes,origin,basis):
    root,rest,L,a,b,u,fixed=part[:7]
    # First column per segment is the local cross-axis contribution.
    return (fixed@rest.T + part[7]@axes[:,:,0]+a@axes[:,:,1]+b@axes[:,:,2])@basis.T+(origin+basis@root)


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

def enable_fit(s):
    if s.get(MARK):return
    assert s.get('tl_grip_v21') and s.objects[SKIN].data.shape_keys is None
    w=s.objects[SKIN];r=s.objects[RIG]
    w.shape_key_add(name='Basis',from_mix=False)
    k=w.shape_key_add(name=CONTACT,from_mix=False);k.value=1.;k.slider_min=0.;k.slider_max=1.
    prop(r,'pad_fit',1.,0.,1.,'指腹受力后局部压平，接触范围随握紧程度变化')
    prop(r,'peel_gap',.07,.06,1.2,'香蕉表面的安全间距，单位毫米。与其他工位分开调整。')
    s['tl_grip_v21']=False;s[MARK]=True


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
    o=live.o;w=o[SKIN];rig=o[RIG];enabled=bool(s['TL_enabled'])
    floc,R,sc=prepare_matrix(o[FRUIT]);origin=R.T@(loc-floc);basis=R.T@B
    gap=max(.06,float(rig['peel_gap']));firm=float(rig['pad_fit'])
    live.station=3;live.busy_tail=False;live.tail_end=0.;live.t=frame_time
    live.clear_surface(s,0);live.clear_surface(s,1)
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
        pressure=smooth((t-.55)/.44)*firm if enabled else 0.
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



def arch_fit(live,i,free,yaw,origin,basis,height,gap):
    # Gate segments by distance from MCP. A point behind the knuckle cannot
    # be cleared by levering all three joints backwards. Drape the last two
    # joints independently once the proximal segment is supported.
    p=live.parts[i];coarse=live.coarse[i];L=p[2];position=live.axial[i]
    def clearance(part,angles,mask=None):
        q=finger_xyz(part,origin,basis,-angles,yaw)
        if mask is not None:q=q[mask]
        ds=q[:,2]-height(q[:,0],q[:,1]);j=ds.argmin();return float(ds[j]),q[j]
    def limit_chain(part,a,b):
        lo=0.;hi=1.
        if clearance(part,b)[0]>=gap:return b
        if clearance(part,a)[0]<gap:return a
        for _ in range(9):
            t=.5*(lo+hi);d,_=clearance(part,a+(b-a)*t)
            if d>=gap:lo=t
            else:hi=t
        return a+(b-a)*lo
    if clearance(p,free)[0]>gap:return free,*clearance(p,free)
    # First approximate the tendon path while limiting MCP extension. Then
    # allow distal flexion to keep following the convex far side of the arch.
    safe=np.minimum(free,[-.155,.025,.012]);a=limit_chain(live.mobile[i],safe,free)
    b=a.copy();b[1:]=np.maximum(a[1:],free[1:]);a=limit_chain(live.distal[i],a,b)
    # Resolve the last fractions of a millimetre on the full-resolution
    # finger instead of letting the palm float with the coarse sampling.
    d,v=clearance(p,a)
    if d<gap+.012:
        for _ in range(3):
            test=a+(safe-a)*.04;step=clearance(p,test)[0]-d
            if step<.0001:break
            a=a+(safe-a)*min(1.,max(0.,.04*(gap+.018-d)/step))
            d,v=clearance(p,a)
            if d>=gap:break
    return a,d,v


# ---- Live contact and frame evaluation ----
from bpy.app.handlers import persistent


NAMES=(HARD,SOFT,WATER,FRUIT)
LABELS=('食指','中指','无名指','小指','拇指')
CTRL=('index','middle','ring','little','thumb')
LIMITS=(.46,.06,.035)
MARK='tl_fixed_v24'
# Stable roles survive a rename and are copied with a Blender full scene copy.
# Keep the legacy scene flag so old work files upgrade on first use.
ROLE = 'touchlab_fixed_role'
ROLES = (RIG, SKIN, *NAMES)
STATIONS = ('波浪板', '软垫', '水盘', '香蕉')
_RIG_PARAMS = {
    'gap': (.40, .22, 2., '安全间隙 mm'),
    'softness': (.83, 0., 1., '软垫让位比例'),
    'depth': (12., 0., 16., '按压深度上限 mm'),
    'recovery': (.137, .02, .35, '软垫回弹时间 s'),
    'viscosity': (1.32, 0., 2.5, '水中阻力'),
    'waves': (1.54, 0., 1.65, '水面波幅'),
    'pad_fit': (1., 0., 1., '握紧时指腹形变'),
    'peel_gap': (.07, .06, 1.2, '果皮间隙 mm'),
}
_HAND_PARAMS = {
    'finger_force': (1., 0., 1., '软垫施力，0 仅保留防穿透，1 使用软垫全部让位能力'),
    'curl': (.93, 0., 1.8, '整体弯曲'),
    'spread': (0., -1., 1., '张开'),
    'grip': (1., 0., 1., '握紧'),
}
for _key, _name in zip(CTRL, LABELS):
    _HAND_PARAMS[_key] = (0., -1., 1.35, _name)
    for _j in range(3):
        _HAND_PARAMS[_key + str(_j)] = (0., -35., 55., _name + '指节角度')
_live = None  # last active instance, kept for scripts using the 2.4 API
_busy = False
_error = ''
_instances = {}
_faults = {}
_rendering = set()


def objects(s, bind=False):
    """Resolve only within this scene. Never rename Blender data or use global lookups."""
    result = {}
    candidates = {}
    for ob in s.objects:
        role = ob.get(ROLE)
        if role not in ROLES:
            # Untagged 2.4 assets, including Blender's automatic .001 suffix.
            name = ob.name
            base, _, suffix = name.rpartition('.')
            role = name if name in ROLES else (base if suffix.isdigit() else '')
            if role not in ROLES:
                continue
            rank = 1 if name == role else 0
        else:
            rank = 3 if ob.name == role else 2
        if ob.type != ('ARMATURE' if role == RIG else 'MESH'):
            continue
        if rank > candidates.get(role, -1):
            result[role] = ob
            candidates[role] = rank
    if bind:
        for role, ob in result.items():
            if ob.get(ROLE) != role and ob.is_editable:
                ob[ROLE] = role
    return result


def _inputs(s, o):
    if not (SKIN in o and RIG in o):
        raise ValueError('缺少手腕或骨架，请重新绑定')
    if not any(n in o for n in NAMES):
        raise ValueError('未找到可用的接触工位')
    if 'TL_enabled' not in s:
        s['TL_enabled'] = True
    for ob, params in ((o[SKIN], _HAND_PARAMS), (o[RIG], _RIG_PARAMS)):
        for name, spec in params.items():
            if name not in ob:
                prop(ob, name, *spec)
    for role, key in ((SKIN, CONTACT), (SOFT, 'Live.Contact'), (WATER, 'Live.Contact')):
        if role not in o:
            continue
        mesh = o[role].data
        if not mesh.shape_keys or key not in mesh.shape_keys.key_blocks:
            raise ValueError(role + ' 缺少形态键 ' + key)


def _identity(o):
    return tuple((ob.session_uid, ob.data.session_uid,
                  len(ob.data.vertices) if ob.type == 'MESH' else len(ob.data.bones))
                 if (ob := o.get(name)) else None for name in ROLES)


def _ready(s):
    if not s or not s.get(MARK) or s.get('tl_blocks_v29') or s.get('ballflow_ready'):
        return False
    o = objects(s)
    return RIG in o and SKIN in o and any(k in o for k in NAMES)


def _action_curves(ob):
    ad = ob.animation_data
    if not ad or not ad.action:
        return ()
    action = ad.action
    if not action.is_action_layered:
        return action.fcurves
    slot = ad.action_slot
    if not slot:
        return ()
    return [fc for layer in action.layers for strip in layer.strips
            if hasattr(strip, 'channelbag') and (bag := strip.channelbag(slot))
            for fc in bag.fcurves]


def _tracks(o):
    """Only sample supported input channels. Leave output bones and unrelated animation alone."""
    tracks = []
    for role, ob in o.items():
        props = _HAND_PARAMS if role == SKIN else _RIG_PARAMS if role == RIG else {}
        for fc in _action_curves(ob):
            path = fc.data_path
            if fc.mute or (fc.group and fc.group.mute):
                continue
            if path in ('location', 'rotation_euler', 'scale') and role != RIG and fc.array_index < 3:
                tracks.append((ob, path, fc.array_index, fc))
            elif path.startswith('["') and path.endswith('"]') and path[2:-2] in props:
                tracks.append((ob, path[2:-2], None, fc))
    return tracks


def _sample(tracks, frame):
    for ob, key, axis, fc in tracks:
        val = fc.evaluate(frame)
        if axis is None:
            ob[key] = val
        else:
            getattr(ob, key)[axis] = val


def _station(o):
    skin = o[SKIN]
    centre = np.array(skin.location) + np.array(skin.rotation_euler.to_matrix()) @ (0., 149., -16.)
    return min((j for j, n in enumerate(NAMES) if n in o),
               key=lambda j: np.linalg.norm((centre - np.array(o[NAMES[j]].location))[:2]))


def _recover_history(s, live, frame):
    """Warm only the current soft/water segment on discontinuous time changes."""
    o = live.o
    station = _station(o)
    if station not in (1, 2):
        return
    tracks = _tracks(o)
    if not tracks:
        return
    # Rendering a subrange must not erase earlier contact input keys.
    start=min([s.frame_start]+[math.floor(fc.keyframe_points[0].co.x)
                              for ob,key,i,fc in tracks if fc.keyframe_points])
    if frame <= start:return
    saved = [(ob, key, i, ob[key] if i is None else getattr(ob, key)[i])
             for ob, key, i, fc in tracks]
    try:
        first = int(frame)
        # The response has a finite tail. A long hold must not replay an entire movie.
        seconds = max(6.0 if station==2 else 3.5, float(o[RIG]['recovery']) * 12.)
        limit = max(start, first - math.ceil(seconds * s.render.fps / s.render.fps_base))
        for f in range(first - 1, limit - 1, -1):
            _sample(tracks, f)
            if _station(o) != station:
                break
            first = f
        for f in range(first, int(frame)):
            _sample(tracks, f)
            live.update(s, (float(f),), perf_counter())
    finally:
        for ob, key, i, val in saved:
            if i is None:
                ob[key] = val
            else:
                getattr(ob, key)[i] = val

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


def signature(s,o=None):
    o=o or objects(s);skin=o[SKIN];r=o[RIG]
    x=[s.frame_current_final,*skin.location,*skin.rotation_euler,skin['curl'],skin['spread'],skin['grip'],skin['finger_force'],s['TL_enabled']]
    for k in CTRL:x.extend((skin[k],skin[k+'0'],skin[k+'1'],skin[k+'2']))
    for k in ('pad_fit','peel_gap','gap','softness','depth','recovery','viscosity','waves'):x.append(r[k])
    for key in NAMES:
        if key not in o:continue
        ob=o[key];x.extend(ob.location);x.extend(ob.rotation_euler);x.extend(ob.scale)
    return tuple(x)


def put_surface(obj,base,z):
    key=obj.data.shape_keys.key_blocks['Live.Contact']
    arr=base.copy();arr[:,2]+=z
    key.data.foreach_set('co',arr.ravel());obj.data.shape_keys.update_tag();obj.data.update()


class Live:
    def __init__(self, s, o=None):
        self.o=o=objects(s, bind=True) if o is None else o
        self.uid=s.session_uid
        self.identity=_identity(o)
        self.ptr=s.as_pointer();self.sig=None;self.t=perf_counter();self.station=-1
        self.busy_tail=False;self.ticks=0;self.ms=0.;self.hits=0;self.lift=0.;self.drag=0.;self.dent=0.
        self.tail_end=0.;self.finger_gap=[];self.water_count=0
        self.parts,self.palm=rig_parts(o[RIG],o[SKIN])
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
        self.base=[mesh_points(o[n].data).astype('f') if n in o else np.empty((0,3),'f') for n in (SOFT,WATER)]
        self.masks=[np.clip((self.base[0][:,2]-20.)*.15,0.,1.),(self.base[1][:,2]>WZ-.1).astype('f')]
        self.changed=[True,True];self.reset()
    def reset(self):
        self.field=Pressure(1/24.,.1)
        wa=self.base[1];self.wake=Wake(wa[:,0],wa[:,1],1/24.)
        self.hist=[None]*5;self.busy_tail=False;self.tail_end=0.
    def clear_surface(self,s,j):
        if self.changed[j]:
            ob=self.o.get((SOFT,WATER)[j])
            if ob:put_surface(ob,self.base[j],0.)
            self.changed[j]=False
    def update(self,s,sig,now,timer=False):
        T=perf_counter();o=self.o;skin=o[SKIN];rig=o[RIG]
        enabled=bool(s['TL_enabled']);loc=np.array(skin.location);B=np.array(skin.rotation_euler.to_matrix())
        st=_station(o)
        delta=sig[0]-self.sig[0] if self.sig is not None else 0.
        if st!=self.station or not enabled or delta<0 or delta>4:
            self.reset()
        self.station=st
        dt=(delta if delta else 1.)*s.render.fps_base/s.render.fps if self.sig is None or 0<delta<=4 else min(.085,max(1/140.,now-self.t))
        self.t=now;self.sig=sig
        if st==3:
            grasp(self,s,loc,B,now)
            self.ms=(perf_counter()-T)*1000.;self.ticks+=1;return
        clear_contact(self,skin)
        obj_loc,R,sc=prepare_matrix(o[NAMES[st]]);origin=R.T@(loc-obj_loc);basis=R.T@B
        def world_height(fn):
            if tuple(sc)==(1.,1.,1.):return fn
            return lambda x,y:fn(x/sc[0],y/sc[1])*sc[2]
        height=world_height((hard_height,soft_height,outer_water)[st]);pad=self.field
        gap=float(rig['gap']);deform=float(rig['softness']);depth_max=float(rig['depth'])
        drag=float(rig['viscosity']);wave_amp=float(rig['waves']);curl=float(skin['curl'])
        if not timer:self.tail_end=now+max(1.36,7.*rig['recovery'])
        force=min(1.,max(0.,float(skin['finger_force'])))
        depth_max*=force
        deform*=force
        # Pre-project the palm if the user's pose goes below the solid surface.
        lift=0.;pp=(self.grip_palm if st==0 else self.palm)@basis.T+origin
        stamps=[]
        if enabled:
            use=pp[:,2] < (72.,64.,47.)[st]*sc[2]+gap
            if use.any():
                q=pp[use]
                deficit=gap+height(*q[:,:2].T)-q[:,2]
                lift=max(0.,float(deficit.max()))
                if st==1 and lift>0. and depth_max>0. and deform>0.:
                    # Let the cushion take the palm load first. Evaluate its
                    # actual bounded footprint before moving the entire hand.
                    x,y=q[int(deficit.argmax()),:2]/sc[:2]
                    if (x/SA)**2+(y/SB)**2<1.:
                        stamps.append((x,y,min(depth_max,lift*deform/sc[2])))
                        trial=Pressure(dt,.1)
                        trial.update(stamps)
                        lift=max(0.,float((deficit-trial.sample(*(q[:,:2]/sc[:2]).T)*sc[2]).max()))
                origin[2]+=lift
        poses=[];touches=[];gaps=[];delay=0.;speed_left=0.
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
            elif st==1:
                d,vtx=distance(p,free,yaw,height)
                depth=min(depth_max*sc[2],max(0.,gap-d)*deform)
                a,d,vtx=fit(i,free,yaw,height,gap-depth)
                x,y=vtx[:2]/sc[:2]
                if depth>.001 and (x/SA)**2+(y/SB)**2<1.:stamps.append((x,y,depth/sc[2]))
            else:a,d,vtx=arch_fit(self,i,free,yaw,origin,basis,height,gap)
            poses.append((a,yaw));gaps.append(d)
        self.busy_tail=False;self.dent=0.;self.water_count=len(touches);self.drag=delay
        if st==1 and enabled:
            pad.fall=math.exp(-dt/max(.02,rig['recovery']));old=pad.depth
            pad.update(stamps);self.dent=float(pad.depth.max())
            self.busy_tail=float(np.max(np.abs(pad.depth-old)))>.0007
            if np.max(np.abs(pad.depth))>.001:
                h=world_height(pad.height)
                # Include the final multi-contact rim in the palm clearance.
                gaps_palm=pp[:,2]+lift-h(*pp[:,:2].T)
                adjust=max(0.,gap-float(gaps_palm.min()))
                lift+=adjust;origin[2]+=adjust
                for i,(a,yaw) in enumerate(poses):
                    a,d,vtx=fit(i,a,yaw,h,gap);poses[i]=(a,yaw);gaps[i]=d
                pts=self.base[0];z=-pad.sample(pts[:,0],pts[:,1])*self.masks[0]
                put_surface(o[SOFT],pts,z);self.changed[0]=True
            else:self.clear_surface(s,0)
        else:self.clear_surface(s,0)
        if st==2 and enabled:
            self.wake.dt=dt;z=self.wake.tick(touches,wave_amp)*self.masks[1]
            self.busy_tail=speed_left>.0003 or bool(self.wake.ripples)
            if np.abs(z).max()>.001:put_surface(o[WATER],self.base[1],z);self.changed[1]=True
            else:self.clear_surface(s,1)
        else:self.clear_surface(s,1)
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


def _prune():
    alive = {sc.as_pointer() for sc in bpy.data.scenes if sc.get(MARK)}
    for cache in (_instances, _faults):
        for key in cache.keys() - alive:
            cache.pop(key, None)


def dispatch(s, timer=False, render=False):
    global _live, _error, _busy
    if _busy or not s or not s.get(MARK) or s.get('tl_blocks_v29') or s.get('ballflow_ready'):
        return False
    ptr = s.as_pointer()
    if ptr in _rendering and not render:
        return False
    _busy = True
    try:
        _prune()
        o = objects(s, bind=True)
        if any(ob.mode != 'OBJECT' for ob in o.values()):
            return False
        _inputs(s, o)
        identity = _identity(o)
        v = _instances.get(ptr)
        if v is None or v.identity != identity or v.uid != s.session_uid:
            v = Live(s, o)
            _instances[ptr] = v
        _live = v
        if render:
            _sample(_tracks(o), s.frame_current_final)
        sig = signature(s, o)
        now = perf_counter()
        _faults.pop(ptr, None)
        _error = ''
        if sig == v.sig and not (timer and v.busy_tail and now < v.tail_end):
            return False
        if not timer and (v.sig is None or sig[0] < v.sig[0] or sig[0] - v.sig[0] > 1.001):
            v.reset()
            v.sig = None
            _recover_history(s, v, sig[0])
        v.update(s, sig, perf_counter(), timer)
        return True
    except (ValueError, KeyError, RuntimeError, TypeError, ReferenceError, IndexError, AttributeError) as exc:
        _error = str(exc)
        _faults[ptr] = _error
        _instances.pop(ptr, None)
        _live = None
        return False
    finally:
        _busy = False


@persistent
def _graph(s,dg):
    if dg.mode == 'VIEWPORT':
        dispatch(s)


@persistent
def _render_init(s,*args):
    if s.get(MARK):
        _rendering.add(s.as_pointer())
        _instances.pop(s.as_pointer(), None)


@persistent
def _before_frame(s,dg=None):
    # Populate output transforms and contact shapes BEFORE Blender evaluates
    # the render graph. Changing original bones in a post handler is too late.
    if s.as_pointer() in _rendering:
        dispatch(s, render=True)


@persistent
def _frame(s,dg=None):
    if dg is None or dg.mode == 'VIEWPORT':
        dispatch(s)


@persistent
def _render_end(s,*args):
    _rendering.discard(s.as_pointer())


@persistent
def _reset(*args):
    global _live, _error
    _instances.clear()
    _rendering.clear()
    _faults.clear()
    _live = None
    _error = ''


def _time_step():
    s = bpy.context.scene
    if bpy.app.is_job_running('RENDER') or (bpy.context.screen and bpy.context.screen.is_animation_playing):
        return .05
    _prune()
    if not s or not s.get(MARK):
        return .22
    return .016 if dispatch(s, True) else .055


class _Bound:
    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and _ready(context.scene)


class TLF_OT_bind(bpy.types.Operator):
    bl_idname = 'touchlab_fixed.bind'
    bl_label = '重新识别本场景'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return bool(context.scene and context.scene.get(MARK) and context.mode == 'OBJECT')

    def execute(self, context):
        s = context.scene
        o = objects(s, bind=True)
        _instances.pop(s.as_pointer(), None)
        dispatch(s)
        missing = [role for role in ROLES if role not in o]
        if missing or _error:
            self.report({'WARNING'}, '缺少 ' + '、'.join(missing) if missing else _error)
        else:
            self.report({'INFO'}, '手与四个工位已重新绑定')
        return {'FINISHED'}

def pick(ctx,obj):
    if ctx.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
    for x in list(ctx.selected_objects):x.select_set(False)
    obj.hide_set(False);obj.select_set(True);ctx.view_layer.objects.active=obj


def _new_hand_scene(s, context):
    """Build the editable Fixed rig without opening another file or running text blocks."""
    import bmesh
    from math import sin, cos, sqrt, exp, tau

    s.render.engine = 'BLENDER_WORKBENCH'
    s.render.fps = 24
    s.frame_end = 480
    s.sync_mode = 'NONE'
    s.unit_settings.system = 'METRIC'
    s.unit_settings.scale_length = .001
    s.unit_settings.length_unit = 'MILLIMETERS'
    s.display.shading.color_type = 'OBJECT'
    s.render.use_lock_interface = True

    def link(name, data):
        ob = bpy.data.objects.new(name, data)
        s.collection.objects.link(ob)
        if name in ROLES:
            ob[ROLE] = name
        return ob

    def mesh(name, points, faces, tone=.4):
        data = bpy.data.meshes.new(name)
        data.from_pydata(points, [], faces)
        data.update()
        bm = bmesh.new()
        try:
            bm.from_mesh(data)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bm.to_mesh(data)
        finally:
            bm.free()
        data.polygons.foreach_set('use_smooth',np.ones(len(data.polygons),dtype=bool))
        ob = link(name, data)
        ob.color = (tone, tone, tone, 1.)
        return ob

    def loft(rings, caps=True):
        n = len(rings[0])
        vertices = [tuple(v) for ring in rings for v in ring]
        faces = []
        for k in range(len(rings)-1):
            for i in range(n):
                a, b = k*n+i, k*n+(i+1)%n
                faces.append((a, b, b+n, a+n))
        if caps:
            faces.extend([tuple(reversed(range(n))),tuple(range(len(vertices)-n,len(vertices)))])
        return vertices, faces

    # Right palm down, dorsal side +Z, fingertips +Y. Thumb metacarpal is opposable.
    profiles=[((-29.2,98.2,-.4),-.082,(40.,24.,17.),9.58,8.68,4.),
              ((-8.3,102.,1.),-.014,(45.,26.,18.),9.94,9.1,0.),
              ((12.1,98.1,.25),.065,(42.,25.,17.),9.25,8.45,-3.),
              ((30.2,89.8,-1.85),.168,(33.,19.,15.),8.18,7.68,-7.),
              ((-23.,30.,-3.8),-.605,(43.,31.,23.),11.46,10.46,-41.)]
    info=[]
    for i,(root,dx,L,w,h,roll) in enumerate(profiles):
        v=Vector((dx,sqrt(1-dx*dx),-.057 if i==4 else 0.)).normalized()
        ex=v.cross(Vector((0,0,1))).normalized();ez=ex.cross(v)
        R=Matrix((ex,v,ez)).transposed()@Matrix.Rotation(math.radians(roll),3,'Y')
        info.append((Vector(root),R,L,w,h))
    rig=link(RIG,bpy.data.armatures.new('TouchLab | 16 deform bones'))
    rig.show_in_front=True;rig.data.display_type='STICK';rig['touchlab']='1.0'
    pick(context,rig);bpy.ops.object.mode_set(mode='EDIT');eb=rig.data.edit_bones
    p=eb.new(ROOT);p.head=(0,0,0);p.tail=(0,85,0);p.align_roll(Vector((0,0,1)))
    for i,(root,R,L,w,h) in enumerate(info):
        pp=p
        for j,l in enumerate(L):
            b=eb.new(bone(i,j));b.head=root+R.col[1]*sum(L[:j]);b.tail=b.head+R.col[1]*l;b.align_roll(R.col[2]);b.parent=pp;b.use_connect=j>0;pp=b
    bpy.ops.object.mode_set(mode='OBJECT')
    for b in rig.data.bones:
        b.color.palette='THEME04' if b.name==ROOT else 'THEME03' if 'Thumb' in b.name else 'THEME09'
    for i,(root,R,L,w,h) in enumerate(info):
        assert np.max(np.abs(np.array(rig.data.bones[bone(i,0)].matrix_local.to_3x3())-np.array(R)))<1e-5

    # A loft with a slightly hollow palm, dorsal extensor ridges and a thenar pad.
    rawV=[];rawF=[]
    def add_part(rings):
        V,F=loft(rings);n=len(rawV);rawV.extend(V);rawF.extend([tuple(n+i for i in face) for face in F])

    def spow(a,p):return math.copysign(abs(a)**p,a)

    def gauss(x,c,w):return exp(-((x-c)/w)**2)

    sections=[(-126,1.,36.,23.,-.2),(-60,0.,30.,20.,0.),(-25,-1.,28.,18.,0.),(-8,-1.,27.2,16.9,0.),(1,-.8,27.6,16.,.1),(12,-.6,30.8,15.7,.2),(28,-.75,35.4,15.6,.2),(42,-1.4,38.8,15.4,.2),(59,-.2,40.,14.,.1),(75,.3,40.2,13.35,.5),(88,.25,40.1,12.45,.6),(96,0.,39.3,11.,.35),(102,-.3,36.,8.25,.12),(106,-.3,31.,4.75,.15),(108,-.45,24.,1.,.3)]
    rings=[]
    for y0 in np.linspace(-126,108,129):
        cx,rx,rz,cz=[float(np.interp(y0,[a[0] for a in sections],[a[k] for a in sections])) for k in range(1,5)]
        ring=[]
        for a in np.arange(88)*tau/88:
            xx=spow(cos(a),.78);zz=spow(sin(a),.76);x=xx*rx+cx
            y=y0-(4.2*xx+6.6*xx*xx)*smooth((y0-61)/43)
            z=cz+rz*zz-(2.8*xx*xx+1.*xx)*smooth((y+9)/74)
            if zz<0:
                z-=(5.7*gauss(x,-20,14)*gauss(y,40,26)+3.7*gauss(x,24,12)*gauss(y,47,34)-3.6*gauss(x,1,14)*gauss(y,62,28))*(-zz)
            else:
                z+=sum((.93*gauss(x,root.x*(.33+.67*y/98.),2.6)*gauss(y,60,38)+1.32*gauss(x,root.x,7.)*gauss(y,root.y-6.,9.2))*zz for root,R,L,w,h in info[:4])
                z+=1.5*gauss(x,21,7)*gauss(y,1,11)
            ring.append((x,y,z))
        rings.append(ring)
    add_part(rings)

    def ellipse_pad(center,sc,R):
        rings=[]
        for u in np.linspace(-1.55,1.55,32):
            rings.append([Vector(center)+R@Vector((sc[0]*cos(a)*cos(u),sc[1]*sin(u),sc[2]*sin(a)*cos(u))) for a in np.arange(44)*tau/44])
        add_part(rings)
    ellipse_pad((-31,38,-5.5),(18.,37.,14.),Matrix.Rotation(.51,3,'Z'))

    def shape(i,t):
        root,R,L,w,h=info[i];end=sum(L);p1=L[0];p2=sum(L[:2]);thumb=i==4
        knots=[-19,0,10,p1-7,p1,p1+8,p2-5,p2,p2+4,end-7,end-3,end-1,end-.12]
        fw=[1.02,1.09,1.01,.907,.954,.862,.824,.846,.812,.798,.656,.42,.15]
        fh=[1.04,1.1,.992,.895,.925,.835,.803,.815,.779,.739,.584,.351,.117]
        if thumb: fw[:4]=[1.2,1.42,1.52,1.09];fh[:4]=[1.06,1.35,1.38,1.06]
        return w*np.interp(t,knots,fw),h*np.interp(t,knots,fh),-.56*smooth((t-p2)/10.)+.59*gauss(t,p1,4.5)+.26*gauss(t,p2,4.)

    for i,(root,R,L,w,h) in enumerate(info):
        rings=[];end=sum(L)
        for t in sorted(list(np.arange(-16.,end-4.,1.15))+[end-4,end-3,end-2,end-1,end-.45,end-.12]):
            rx,rz,zc=shape(i,t);ring=[]
            for a in np.arange(44)*tau/44:
                xx=spow(cos(a),.92);zz=spow(sin(a),.91)
                z=zc+zz*rz
                if zz>0:
                    z-=zz*sum((.39*gauss(t,p-.8,.84)+.29*gauss(t,p+1.4,.61)) for p in (L[0],sum(L[:2])))
                else:z+=(-zz)*sum(.58*gauss(t,p+1,1.1) for p in (L[0],sum(L[:2])))
                ring.append(root+R@Vector((xx*rx,t,z)))
            rings.append(ring)
        add_part(rings)
    body=mesh(SKIN,rawV,rawF,.54);pick(context,body)
    body.data.remesh_voxel_size=1.02;body.data.remesh_voxel_adaptivity=0.
    bpy.ops.object.voxel_remesh()
    mo=body.modifiers.new('Organic blend','SMOOTH');mo.factor=.66;mo.iterations=5
    bpy.ops.object.modifier_apply(modifier=mo.name)
    body.data.polygons.foreach_set('use_smooth',np.ones(len(body.data.polygons),bool))
    pts=mesh_points(body.data)
    def smootharr(a):
        a=np.clip(a,0.,1.);return a*a*(3.-2.*a)
    # Match each sample to its closest anatomical axis. Feather across each hinge.
    local=[(pts-np.array(r))@np.array(R) for r,R,L,w,h in info]
    sc=[]
    for i,q in enumerate(local):
        t=q[:,1];w=info[i][3];d=np.sqrt(q[:,0]**2+q[:,2]**2)/w
        score=d+np.maximum(-t,0.)*.115
        if i==4:score+=np.maximum(30.-t,0.)*.018+np.maximum(0.,q[:,0]-9.)*.06
        sc.append(score)
    owner=np.argmin(np.array(sc),axis=0);weights=np.zeros((len(pts),16))
    for i,q in enumerate(local):
        mask=owner==i; t=q[:,1]; L=info[i][2];w=info[i][3]
        fade=smootharr((t+8.)/20.) if i!=4 else smootharr((t-4.)/33.)*smootharr((-pts[:,0]-21.)/17.)
        if i!=4:fade*=smootharr((pts[:,1]-75.)/12.)
        # Cross-fade at the webbing, not across the outer side of each digit.
        margin=np.min([x for j,x in enumerate(sc) if j!=i],axis=0)-sc[i]
        if i==4:
            fade*=smootharr((margin+.01)/1.15)*smootharr((-pts[:,0]-22.)/24.)
        else:
            f=smootharr((t-5.)/13.)
            fade*=f+(1.-f)*smootharr(margin/.45)
        fade=fade*mask
        p=smootharr((t-L[0]+6.4)/12.8);d=smootharr((t-sum(L[:2])+5.2)/10.4)
        weights[:,1+3*i:4+3*i]=np.column_stack((1-p,p-d,d))*fade[:,None]
    weights[:,0]=1.-np.sum(weights,axis=1)
    for j,name in enumerate([ROOT]+[bone(i,j) for i in range(5) for j in range(3)]):
        g=body.vertex_groups.new(name=name);ids=np.flatnonzero(weights[:,j]>.999999).tolist()
        if ids:g.add(ids,1,'REPLACE')
        for idx in np.flatnonzero((weights[:,j]>1e-6)&(weights[:,j]<=.999999)):g.add([int(idx)],float(weights[idx,j]),'REPLACE')

    mod = body.modifiers.new('TouchLab / skin','ARMATURE')
    mod.object = rig
    mod.use_deform_preserve_volume = False
    body.shape_key_add(name='Basis', from_mix=False)
    body.shape_key_add(name=CONTACT, from_mix=False).value = 1.
    for b in rig.pose.bones:
        b.rotation_mode = 'XYZ'
    rig.hide_render = True
    rig.hide_set(True)

    def disk(name, x0, rx, ry, n, radial, skirt):
        a = np.arange(n)*tau/n
        x, y = rx*np.cos(a), ry*np.sin(a)
        fills = []
        for t in np.linspace(1./radial, 1., radial):
            if name == WATER:
                z = np.full_like(x, WZ)
            else:
                z = 20.+(SZ-20.)*sqrt(max(0.,1.-t**4))+soft_relief(x*t,y*t)
            fills.append(list(zip(x*t, y*t, z)))
        for t,z in skirt:
            fills.append(list(zip(x*t, y*t, np.full_like(x,z))))
        vs,fs = loft(fills,False)
        center = len(vs)
        vs.append((0.,0.,WZ if name == WATER else float(soft_height(0.,0.))))
        fs.extend((center,j,(j+1)%n) for j in range(n))
        fs.append(tuple(reversed(range(center-n,center))))
        ob = mesh(name, vs, fs, .36)
        ob.location.x = x0
        ob.shape_key_add(name='Basis',from_mix=False)
        ob.shape_key_add(name='Live.Contact',from_mix=False).value=1.
        return ob

    pad = disk(SOFT, 0., SA, SB, 196, 83, ((.994,15.),(.96,11.),(.90,8.)))
    water = disk(WATER, 760., WR, WR, 182, 75, ((1.,7.05),))
    for target, shape, yscale in (
        (water, [(95,1),(101,1),(104,5),(105.5,11),(105.5,40),(105,43),(104,44.3),
                 (101,44.3),(100,43),(100,10),(98,7)], 1.),
        (pad, [(92,0),(96,1),(100,5),(101,9),(100,12),(98,12.6),(93,11)], .78)):
        rings = [[(r*cos(a),yscale*r*sin(a),z) for a in np.arange(160)*tau/160] for r,z in shape]
        mesh('TouchLab / 底座', *loft(rings), .26).parent = target

    rings = [[(x,-39.,0.),(x,39.,0.),(x,39.,float(ridge(x))),(x,-39.,float(ridge(x)))]
             for x in np.linspace(-115.,115.,231)]
    plate = mesh(HARD, *loft(rings), .34)
    plate.location.x = -760.
    bevel = plate.modifiers.new('Rounded edges','BEVEL')
    bevel.width = .85
    bevel.segments = 5
    bevel.angle_limit = .55
    a = np.arange(100)*tau/100
    rings = []
    for z in np.unique(np.r_[np.linspace(0.,251.,252),SHAPE_Z]):
        rad = fruit_radius(z,a)
        rings.append(list(zip(fruit_x(z)+rad*np.cos(a),rad*np.sin(a),np.full_like(a,z))))
    banana = mesh(FRUIT, *loft(rings), .39)
    banana.location.x = 1520.
    body.location, body.rotation_euler = grip_home(banana)
    cam = s.camera = link('TouchLab / Camera', bpy.data.cameras.new('TouchLab / Camera'))
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = 505.
    cam.data.clip_end = 5000.
    target = Vector((1478,0,126))
    cam.location = target + Vector((-.46,-1.,-.105)).normalized()*680.
    cam.rotation_euler = (target-cam.location).to_track_quat('-Z','Y').to_euler()
    s[MARK] = True
    _inputs(s, objects(s))
    for area in context.screen.areas if context.screen else ():
        if area.type == 'VIEW_3D':
            sp = area.spaces.active
            sp.shading.type = 'SOLID'
            sp.shading.color_type = 'OBJECT'
            sp.clip_end = max(sp.clip_end, 5000.)
            sp.overlay.show_floor = False
            sp.overlay.show_extras = False
            fruit_view(sp, banana)
    pick(context, body)


class TLF_OT_create(bpy.types.Operator):
    bl_idname = 'touchlab_fixed.create'
    bl_label = '新建独立手部工作台'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.window is not None and context.mode == 'OBJECT'

    def execute(self, context):
        global _busy
        prev = context.scene
        s = bpy.data.scenes.new('TouchLab Fixed / 手部工作台')
        _busy = True
        try:
            context.window.scene = s
            _new_hand_scene(s, context)
            context.view_layer.update()
        except Exception as exc:
            if context.mode != 'OBJECT' and bpy.ops.object.mode_set.poll():
                bpy.ops.object.mode_set(mode='OBJECT')
            context.window.scene = prev
            for ob in list(s.objects):
                bpy.data.objects.remove(ob, do_unlink=True)
            bpy.data.scenes.remove(s)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        finally:
            _busy = False
        dispatch(s)
        if _error:
            self.report({'ERROR'}, _error)
            return {'CANCELLED'}
        context.view_layer.update()
        return {'FINISHED'}

class TLF_OT_home(_Bound,bpy.types.Operator):
    bl_idname='touchlab_fixed.home';bl_label='把手移到接触位置';bl_options={'UNDO'}
    bl_description='移动手到所选工位，保持当前帧，不插入关键帧'
    station:bpy.props.IntProperty(min=0,max=3)
    def execute(self,context):
        scene=context.scene;o=objects(scene);w=o[SKIN];i=self.station
        item=o.get(NAMES[i])
        if not item:
            self.report({'WARNING'},'缺少目标工位，请重新绑定')
            return {'CANCELLED'}
        try:loc,R,sc=prepare_matrix(item)
        except ValueError as exc:
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}
        pick(context,w);_instances.pop(scene.as_pointer(),None)
        if i==3:
            pos,ang=grip_home(item);w.location=tuple(pos);w.rotation_euler=ang;w['grip']=1.
        else:
            xyz=np.array([(-12.,-126.,184.),(-7.,-166.,78.),(-14.,-162.,76.)][i])
            xyz[2]+=(sc[2]-1.)*(70.,54.,42.)[i]
            w.location=tuple(loc+R@xyz);w.rotation_euler=(math.radians((-2.,-3.,-4.)[i]),0.,item.rotation_euler.z)
        w['curl']=.93;w['spread']=0.
        for k in CTRL:
            w[k]=0.
            for j in range(3):w[k+str(j)]=0.
        for a in context.screen.areas if context.screen else []:
            if a.type=='VIEW_3D':
                if i==3:fruit_view(a.spaces.active,item)
                else:frame_view(a.spaces.active,w.location)
        if i==0:
            w.rotation_euler=(-36.*RAD,-26.*RAD,item.rotation_euler.z);w['curl']=.63;w['spread']=.16
            for key,val in zip(CTRL,(.19,1.34,1.35,1.34,.22)):w[key]=val
        dispatch(scene);return {'FINISHED'}

class TLF_OT_control(_Bound,bpy.types.Operator):
    bl_idname='touchlab_fixed.control';bl_label='选择手';bl_options={'UNDO'}
    def execute(self,context):pick(context,objects(context.scene)[SKIN]);return {'FINISHED'}

class TLF_OT_restart(_Bound,bpy.types.Operator):
    bl_idname='touchlab_fixed.restart';bl_label='重置接触历史';bl_options={'UNDO'}
    def execute(self,context):
        _instances.pop(context.scene.as_pointer(),None);dispatch(context.scene)
        if _error:self.report({'ERROR'},_error);return {'CANCELLED'}
        return {'FINISHED'}

class TLF_OT_toggle(_Bound,bpy.types.Operator):
    bl_idname='touchlab_fixed.toggle';bl_label='切换实时接触';bl_options={'UNDO'}
    def execute(self,context):
        s=context.scene;s['TL_enabled']=not s['TL_enabled'];_instances.pop(s.as_pointer(),None);dispatch(s);return {'FINISHED'}

class TLF_OT_key(_Bound,bpy.types.Operator):
    bl_idname='touchlab_fixed.key';bl_label='记录当前手势';bl_options={'UNDO'}
    bl_description='只给手的位置、旋转和手势滑条插关键帧。接触结果不打帧'
    def execute(self,context):
        s=context.scene;ob=objects(s)[SKIN]
        for k in ('location','rotation_euler'):ob.keyframe_insert(data_path=k,frame=s.frame_current,group='Wrist')
        for k in ('grip','finger_force','curl','spread',*CTRL,*(n+str(i) for n in CTRL for i in range(3))):
            ob.keyframe_insert(data_path='["'+k+'"]',frame=s.frame_current,group='Fingers')
        self.report({'INFO'},'已记录第 %d 帧的手势输入'%s.frame_current);return {'FINISHED'}

class TLF_PT_panel(bpy.types.Panel):
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='TouchLab';bl_label='TouchLab  /  固定表面贴合';bl_idname='TLF_PT_live'
    def draw(self,context):
        l=self.layout;s=context.scene
        l.operator('touchlab_fixed.create',icon='ADD')
        if not s.get(MARK):
            return
        o=objects(s)
        l.operator('touchlab_fixed.bind',icon='FILE_REFRESH')
        if not _ready(s):
            l.label(text='请检查手部、骨架和工位绑定',icon='ERROR')
            return
        _live=_instances.get(s.as_pointer())
        _error=_faults.get(s.as_pointer(),'')
        on=s.get('TL_enabled', True);w=o[SKIN];r=o[RIG]
        if _error:l.label(text=_error[:40],icon='ERROR')
        l.operator('touchlab_fixed.toggle',text='实时接触  /  开启' if on else '实时接触  /  已关闭',depress=on,icon='CHECKMARK' if on else 'PAUSE')
        row=l.row(align=True)
        for j,t in enumerate(STATIONS):
            col=row.column()
            col.enabled=NAMES[j] in o
            col.operator('touchlab_fixed.home',text=t).station=j
        row=l.row(align=True);row.operator('touchlab_fixed.control',icon='HAND');row.operator('touchlab_fixed.restart',text='',icon='FILE_REFRESH')
        l.label(text='G 移动手或物体  ·  R 旋转手')
        box=l.box();box.label(text='香蕉  /  对握',icon='HAND');row=box.row();row.scale_y=1.45
        row.prop(w,'["grip"]',text='握紧',slider=True)
        if _live and _live.station==3:
            box.prop(r,'["pad_fit"]',text='指腹贴合',slider=True)
            box.prop(r,'["peel_gap"]',text='果皮间隙 mm',slider=True)
            if on:box.label(text='贴合指节   %d / 14'%_live.bands)
        box=l.box();box.label(text='手势输入');box.prop(w,'["curl"]',text='整体弯曲',slider=True);box.prop(w,'["spread"]',text='张开',slider=True)
        if 'finger_force' in w:
            box.prop(w,'["finger_force"]',text='软垫施力',slider=True)
            if _live and _live.station==1 and on:
                box.label(text=f'下陷 {_live.dent:.2f} mm   掌移 {_live.lift:.2f} mm')
        for n,k in zip(LABELS,CTRL):box.prop(w,'["'+k+'"]',text=n,slider=True)
        row=l.row();row.scale_y=1.3;row.operator('touchlab_fixed.key',icon='KEY_HLT')
        if _live:
            label=('波浪板','软垫','水盘','香蕉')[_live.station];l.label(text=f'{label}  ·  {_live.hits} 指接触  ·  {_live.ms:.1f} ms')

class TLF_PT_details(bpy.types.Panel):
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='TouchLab';bl_label='指节微调  /  度';bl_idname='TLF_PT_details';bl_parent_id='TLF_PT_live';bl_options={'DEFAULT_CLOSED'}
    @classmethod
    def poll(cls,context):return _ready(context.scene)
    def draw(self,context):
        w=objects(context.scene)[SKIN];l=self.layout
        for name,k in zip(LABELS,CTRL):
            l.label(text=name);row=l.row(align=True)
            for j,text in enumerate(('根','中','末')):row.prop(w,'["'+k+str(j)+'"]',text=text)

class TLF_PT_settings(bpy.types.Panel):
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='TouchLab';bl_label='接触参数';bl_idname='TLF_PT_settings';bl_parent_id='TLF_PT_live'
    @classmethod
    def poll(cls,context):return _ready(context.scene)
    def draw(self,context):
        l=self.layout;r=objects(context.scene)[RIG]
        for k,t in [('gap','其他工位间隙 mm'),('softness','柔软度'),('depth','下陷上限 mm'),('recovery','回弹 s'),('viscosity','水中阻力'),('waves','水面波幅')]:l.prop(r,'["'+k+'"]',text=t,slider=True)

classes = (TLF_OT_create, TLF_OT_bind, TLF_OT_home, TLF_OT_control, TLF_OT_restart,
           TLF_OT_toggle, TLF_OT_key, TLF_PT_panel, TLF_PT_details, TLF_PT_settings)
hooks = (('depsgraph_update_post', _graph), ('frame_change_pre', _before_frame),
         ('frame_change_post', _frame), ('load_post', _reset), ('undo_post', _reset),
         ('redo_post', _reset), ('render_init', _render_init),
         ('render_cancel', _render_end), ('render_complete', _render_end))


def register():
    tag = 'TouchLabFixedV25'
    old = bpy.app.driver_namespace.get(tag)
    # Installed add-on and the embedded text share the same registration.
    if getattr(bpy.types, 'TLF_PT_live', None):
        if not old or old is unregister or __name__ == '__main__':
            return
        old()
    for cls in classes:
        bpy.utils.register_class(cls)
    for event, fn in hooks:
        h = getattr(bpy.app.handlers,event)
        if fn not in h:
            h.append(fn)
    if not bpy.app.background and not bpy.app.timers.is_registered(_time_step):
        bpy.app.timers.register(_time_step, first_interval=.05, persistent=True)
    bpy.app.driver_namespace[tag] = unregister
    _reset()
    dispatch(getattr(bpy.context, 'scene', None))


def unregister():
    if bpy.app.timers.is_registered(_time_step):
        bpy.app.timers.unregister(_time_step)
    for event, fn in hooks:
        h = getattr(bpy.app.handlers, event)
        if fn in h:
            h.remove(fn)
    for cls in reversed(classes):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
    if bpy.app.driver_namespace.get('TouchLabFixedV25') is unregister:
        bpy.app.driver_namespace.pop('TouchLabFixedV25')
    _reset()


if __name__ == '__main__':
    register()
