bl_info = {
    'name':'TouchLab Live | 实时手部接触', 'author':'TouchLab', 'version':(2,0,0),
    'blender':(4,5,0), 'category':'Animation', 'location':'3D View > N > TouchLab',
    'description':'拖动手或物体，五指、软垫与水面即时响应。支持关键帧，不使用接触烘焙。',
}

import bpy
import numpy as np
import math
from mathutils import Euler, Vector
from time import perf_counter

RIG = 'TL.Hand.R'
SKIN = 'TL.Skin'
HARD = 'TL.01 | Arch'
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

def hard_height(x,y):
    # Analytic envelope of the extruded arch, including the rolled end caps.
    dx = np.maximum(np.abs(x) - (HALF-BEVEL),0.)
    r = RADIUS-BEVEL + np.sqrt(np.maximum(0., BEVEL*BEVEL-dx*dx))
    base=np.where((np.abs(x)<99.)&(np.abs(y)<61.),12.4,0.)
    return np.where((dx<=BEVEL)&(np.abs(y)<=r), AXIS_Z+np.sqrt(np.maximum(0.,r*r-y*y)),base)

def soft_height(x,y):
    r2 = (x/SA)**2+(y/SB)**2
    return np.where(r2<=1., 20.+(SZ-20.)*np.sqrt(np.maximum(0.,1.-r2*r2)),np.where(r2<1.1,12.7,0.))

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
        parts.append((root, rest, lengths, a,b,u,fixed))
    return parts,p[owner==-1]

def finger_xyz(part,origin,basis,angles,twist):
    root,rest,lengths,a,b,u,fixed=part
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


# ---- Live runtime. No frame range, output keys, render pass or bake operator. ----
from bpy.app.handlers import persistent
from mathutils import Matrix
import traceback
import time

NAMES=(HARD,SOFT,WATER)
LABELS=('食指','中指','无名指','小指','拇指')
CTRL=('index','middle','ring','little','thumb')
LIMITS=(.46,.06,.035)
MARK='tl_live_v2'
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


def convert(scene):
    """Create a non-animated authoring workspace, preserving original rest geometry."""
    if scene.get(MARK):return
    o=scene.objects;rig=o[RIG];skin=o[SKIN];w=o['TL.Wrist']
    if rig.animation_data and rig.animation_data.action and not rig.animation_data.action.name.startswith('TL.out.'):
        raise ValueError('非示例动画，请在原示例的副本上创建实时文件。')
    for ob in (o[SOFT],o[WATER]):
        sk=ob.data.shape_keys
        if sk and any(not k.name.startswith('TL.') for k in list(sk.key_blocks)[1:]):raise ValueError('含自定义形态键，停止转换')
    if bpy.context.mode!='OBJECT':raise ValueError('请先退出编辑模式')
    for ob in (o[SOFT],o[WATER]):
        sk=ob.data.shape_keys
        if sk:
            sk.animation_data_clear()
            for k in list(sk.key_blocks)[1:][::-1]:ob.shape_key_remove(k)
        else:ob.shape_key_add(name='Basis',from_mix=False)
        k=ob.shape_key_add(name='Live.Contact',from_mix=False);k.value=1.
    rig.animation_data_clear();rig.data.pose_position='POSE';rig.show_in_front=True
    for b in rig.pose.bones:b.rotation_mode='XYZ';b.matrix_basis=Matrix.Identity(4)
    # The visible skin is itself the wrist handle. Rig and skin share one
    # world transform. Only contact corrections live on the deformation rig.
    skin.parent=None;skin.rotation_mode='XYZ';skin.lock_scale=(True,True,True)
    skin.location=w.location.copy();skin.rotation_euler=w.rotation_euler.copy()
    rig.rotation_mode='XYZ';rig.location=skin.location;rig.rotation_euler=skin.rotation_euler
    rig.hide_select=True;rig.hide_set(True);rig.hide_render=False
    for name in NAMES:
        item=o[name];item.lock_rotation=(True,True,False);item.hide_select=False
        for ch in item.children:ch.hide_select=True
    for obj in rig.children:obj.hide_select=True
    skin.hide_select=False;skin.hide_set(False)
    for obj in scene.objects:
        if obj.name.startswith('Studio   /') or obj.type in {'CAMERA','LIGHT'}:obj.hide_select=True
    # No animated example is active in the live workspace.
    if scene.camera:
        scene.camera.animation_data_clear();scene.camera.data.animation_data_clear()
    bpy.data.objects.remove(w,do_unlink=True)
    for act in list(bpy.data.actions):
        if not act.users and act.name.startswith(('TL.out.','IN  /  Wrist','Camera  /  Follow')):bpy.data.actions.remove(act)
    scene.timeline_markers.clear();scene.frame_start=1;scene.frame_end=250;scene.frame_set(1)
    prop(skin,'curl',.93,0.,1.8,'手指整体自然弯曲，可以设关键帧')
    prop(skin,'spread',0.,-1.,1.,'手指张开或收拢')
    for i,n in enumerate(CTRL):
        prop(skin,n,0.,-1.,1.35,LABELS[i]+'独立屈伸，负值伸直，正值弯曲')
        for j in range(3):prop(skin,n+str(j),0.,-35.,55.,LABELS[i]+'第'+str(j+1)+'节的额外屈曲角，单位度')
    scene[MARK]=True;scene['TL_enabled']=True
    scene.name='TouchLab Live  /  实时接触'
    scene['Guide']='N > TouchLab | 拖动手部 G / R · 位置、旋转、手指滑条可以关键帧化'
    for ob in list(bpy.context.selected_objects):ob.select_set(False)
    skin.select_set(True);bpy.context.view_layer.objects.active=skin
    for scr in bpy.data.screens:
        for area in scr.areas:
            if area.type=='VIEW_3D':
                sp=area.spaces.active;sp.overlay.show_overlays=True;sp.overlay.show_extras=False
                sp.overlay.show_relationship_lines=False;sp.overlay.show_outline_selected=True
                sp.overlay.show_floor=False;sp.overlay.show_axis_x=False;sp.overlay.show_axis_y=False;sp.overlay.show_cursor=False
                sp.clip_start=.5;sp.clip_end=10000.;sp.shading.type='SOLID';sp.shading.color_type='MATERIAL';sp.show_region_ui=True
                frame_view(sp,skin.location)
    scene.tool_settings.use_keyframe_insert_auto=False


def frame_view(sp,loc):
    v=sp.region_3d;v.view_perspective='ORTHO';v.view_location=(loc[0],loc[1]+101.,48.)
    v.view_rotation=Vector((.70,-.58,-.53)).to_track_quat('-Z','Y');v.view_distance=344.


def signature(s):
    o=s.objects;skin=o[SKIN];r=o[RIG]
    x=[s.frame_current_final,*skin.location,*skin.rotation_euler,skin['curl'],skin['spread'],s['TL_enabled']]
    for k in CTRL:x.extend((skin[k],skin[k+'0'],skin[k+'1'],skin[k+'2']))
    for k in ('gap','softness','depth','recovery','viscosity','waves'):x.append(r[k])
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
        self.coarse=[]
        for p in self.parts:
            # A fast broad pass, followed by an exact fit on the entire digit.
            sel=np.arange(0,len(p[3]),6)
            self.coarse.append(subset(p,sel))
        self.base=[mesh_points(o[n].data).astype('f') for n in (SOFT,WATER)]
        self.masks=[np.clip((self.base[0][:,2]-20.)*.15,0.,1.),(self.base[1][:,2]>WZ-.1).astype('f')]
        self.changed=[True,True];self.reset()
    def reset(self):
        self.field=Pressure(1/24.,.1)
        wa=self.base[1];self.wake=Wake(wa[:,0],wa[:,1],1/24.)
        self.hist=[None]*5;self.busy_tail=False;self.tail_end=0.
    def clear_surface(self,s,j):
        if self.changed[j]:
            put_surface(s.objects[(SOFT,WATER)[j]],self.base[j],0.)
            self.changed[j]=False
    def update(self,s,sig,now,timer=False):
        T=perf_counter();o=s.objects;skin=o[SKIN];rig=o[RIG]
        enabled=bool(s['TL_enabled']);loc=np.array(skin.location);B=np.array(skin.rotation_euler.to_matrix())
        targets=[prepare_matrix(o[key]) for key in NAMES]
        center=loc+B@np.array([0.,149.,-16.])
        st=min(range(3),key=lambda j: np.linalg.norm((center-targets[j][0])[:2]))
        delta=sig[0]-self.sig[0] if self.sig is not None else 0.
        if st!=self.station or not enabled or delta<0 or delta>4:
            self.reset()
        self.station=st
        dt=delta*s.render.fps_base/s.render.fps if 0<delta<=4 else min(.085,max(1/140.,now-self.t))
        self.t=now;self.sig=sig
        obj_loc,R,sc=targets[st];origin=R.T@(loc-obj_loc);basis=R.T@B
        def world_height(fn):
            if tuple(sc)==(1.,1.,1.):return fn
            return lambda x,y:fn(x/sc[0],y/sc[1])*sc[2]
        height=world_height((hard_height,soft_height,outer_water)[st]);pad=self.field
        gap=float(rig['gap']);deform=float(rig['softness']);depth_max=float(rig['depth'])
        drag=float(rig['viscosity']);wave_amp=float(rig['waves']);curl=float(skin['curl'])
        if not timer:self.tail_end=now+max(1.36,7.*rig['recovery'])
        # Pre-project the palm if the user's pose goes below the solid surface.
        lift=0.;pp=self.palm@basis.T+origin
        if enabled:
            use=pp[:,2] < (72.,57.,47.)[st]*sc[2]+gap
            if use.any():
                q=pp[use];lift=max(0.,gap-float(np.min(q[:,2]-height(q[:,0],q[:,1]))));origin[2]+=lift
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
                if enabled and st==0:
                    y=(origin+basis@(p[0]+p[1][:,1]*sum(p[2])))[1]/sc[1]
                    free*=1.-.45*smooth((-y-21.)/24.)*smooth((116.-origin[2]/sc[2])/26.)
                    free+=np.array([-2.,17.,13.])*smooth((y-16.)/40.)*smooth((120.-origin[2]/sc[2])/30.)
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
            else:a,d,vtx=fit(i,free,yaw,height,gap)
            poses.append((a,yaw));gaps.append(d)
        self.busy_tail=False;self.dent=0.;self.water_count=len(touches);self.drag=delay
        if st==1 and enabled:
            pad.fall=math.exp(-dt/max(.02,rig['recovery']));old=pad.depth
            pad.update(stamps);self.dent=float(pad.depth.max())
            self.busy_tail=float(np.max(np.abs(pad.depth-old)))>.0007
            if np.max(np.abs(pad.depth))>.001:
                h=world_height(pad.height)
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
        if enabled:lift+=max(0.,gap-min(gaps))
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


class TLL_OT_home(bpy.types.Operator):
    bl_idname='touchlab_live.home';bl_label='把手放到物体上方';bl_options={'UNDO'}
    bl_description='移动手到所选工位，保持当前帧，不插入关键帧'
    station:bpy.props.IntProperty(min=0,max=2)
    def execute(self,context):
        scene=context.scene;w=scene.objects[SKIN];i=self.station
        item=scene.objects[NAMES[i]];loc,R,sc=prepare_matrix(item)
        pick(context,w);_reset()
        xyz=np.array([(0.,-168.,86.),(-7.,-166.,78.),(-14.,-162.,76.)][i])
        xyz[2]+=(sc[2]-1.)*(70.,54.,42.)[i]
        w.location=tuple(loc+R@xyz);w.rotation_euler=(math.radians((-2.,-3.,-4.)[i]),0.,item.rotation_euler.z)
        w['curl']=.93;w['spread']=0.
        for k in CTRL:
            w[k]=0.
            for j in range(3):w[k+str(j)]=0.
        for a in context.screen.areas if context.screen else []:
            if a.type=='VIEW_3D':frame_view(a.spaces.active,w.location)
        dispatch(scene);return {'FINISHED'}

class TLL_OT_control(bpy.types.Operator):
    bl_idname='touchlab_live.control';bl_label='选择手';bl_options={'UNDO'}
    def execute(self,context):pick(context,context.scene.objects[SKIN]);return {'FINISHED'}

class TLL_OT_restart(bpy.types.Operator):
    bl_idname='touchlab_live.restart';bl_label='重置接触历史';bl_options={'UNDO'}
    def execute(self,context):
        _reset();dispatch(context.scene)
        if _error:self.report({'ERROR'},_error);return {'CANCELLED'}
        return {'FINISHED'}

class TLL_OT_toggle(bpy.types.Operator):
    bl_idname='touchlab_live.toggle';bl_label='切换实时接触';bl_options={'UNDO'}
    def execute(self,context):
        s=context.scene;s['TL_enabled']=not s['TL_enabled'];_reset();dispatch(s);return {'FINISHED'}

class TLL_OT_key(bpy.types.Operator):
    bl_idname='touchlab_live.key';bl_label='记录当前手势';bl_options={'UNDO'}
    bl_description='只给手的位置、旋转和手势滑条插关键帧。接触结果不打帧'
    def execute(self,context):
        s=context.scene;ob=s.objects[SKIN]
        for k in ('location','rotation_euler'):ob.keyframe_insert(data_path=k,frame=s.frame_current,group='Wrist')
        for k in ('curl','spread',*CTRL,*(n+str(i) for n in CTRL for i in range(3))):
            ob.keyframe_insert(data_path='["'+k+'"]',frame=s.frame_current,group='Fingers')
        self.report({'INFO'},'已记录第 %d 帧的手势输入'%s.frame_current);return {'FINISHED'}

class TLL_PT_panel(bpy.types.Panel):
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='TouchLab';bl_label='TouchLab  /  实时接触';bl_idname='TLL_PT_live'
    def draw(self,context):
        l=self.layout;s=context.scene;o=s.objects
        if not s.get(MARK) or not all(x in o for x in (RIG,SKIN,*NAMES)):
            l.label(text='请打开 TouchLab_Live.blend',icon='INFO');return
        on=s['TL_enabled'];w=o[SKIN];r=o[RIG]
        if _error:l.label(text=_error[:40],icon='ERROR')
        l.operator('touchlab_live.toggle',text='实时接触  /  开启' if on else '实时接触  /  已关闭',depress=on,icon='CHECKMARK' if on else 'PAUSE')
        row=l.row(align=True)
        for j,t in enumerate(('硬拱','软垫','水盘')):row.operator('touchlab_live.home',text=t).station=j
        row=l.row(align=True);row.operator('touchlab_live.control',icon='HAND');row.operator('touchlab_live.restart',text='',icon='FILE_REFRESH')
        l.label(text='G 移动手或物体  ·  R 旋转手')
        box=l.box();box.label(text='手势输入');box.prop(w,'["curl"]',text='整体弯曲',slider=True);box.prop(w,'["spread"]',text='张开',slider=True)
        for n,k in zip(LABELS,CTRL):box.prop(w,'["'+k+'"]',text=n,slider=True)
        row=l.row();row.scale_y=1.3;row.operator('touchlab_live.key',icon='KEY_HLT')
        if _live:
            label=('硬拱','软垫','水盘')[_live.station];l.label(text=f'{label}  ·  {_live.hits} 指接触  ·  {_live.ms:.1f} ms')

class TLL_PT_details(bpy.types.Panel):
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='TouchLab';bl_label='指节微调  /  度';bl_idname='TLL_PT_details';bl_parent_id='TLL_PT_live';bl_options={'DEFAULT_CLOSED'}
    @classmethod
    def poll(cls,context):return bool(context.scene.get(MARK) and SKIN in context.scene.objects)
    def draw(self,context):
        w=context.scene.objects[SKIN];l=self.layout
        for name,k in zip(LABELS,CTRL):
            l.label(text=name);row=l.row(align=True)
            for j,text in enumerate(('根','中','末')):row.prop(w,'["'+k+str(j)+'"]',text=text)

class TLL_PT_settings(bpy.types.Panel):
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='TouchLab';bl_label='接触参数';bl_idname='TLL_PT_settings';bl_parent_id='TLL_PT_live'
    @classmethod
    def poll(cls,context):return bool(context.scene.get(MARK) and RIG in context.scene.objects)
    def draw(self,context):
        l=self.layout;r=context.scene.objects[RIG]
        for k,t in [('gap','间隙 mm'),('softness','柔软度'),('depth','下陷上限 mm'),('recovery','回弹 s'),('viscosity','水中阻力'),('waves','水面波幅')]:l.prop(r,'["'+k+'"]',text=t,slider=True)

classes=(TLL_OT_home,TLL_OT_control,TLL_OT_restart,TLL_OT_toggle,TLL_OT_key,TLL_PT_panel,TLL_PT_details,TLL_PT_settings)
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

if __name__=='__main__':register()
