bl_info = {
    'name': 'TouchLab | 手部接触', 'author': 'TouchLab', 'version': (1, 0, 0),
    'blender': (4, 5, 0), 'location': '3D View > N > TouchLab',
    'description': '从腕部轨迹求解五指贴合、软垫形变和水中阻力，写入可编辑动画',
    'category': 'Animation',
}

import bpy
import numpy as np
import math
from mathutils import Euler, Vector
from time import perf_counter

RIG = 'TL.Hand.R'
SKIN = 'TL.Skin'
INPUT = 'TL.Wrist'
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
KEY = 'TL.out.'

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
    return np.where((dx<=BEVEL)&(np.abs(y)<=r), AXIS_Z+np.sqrt(np.maximum(0.,r*r-y*y)), 0.)

def soft_height(x,y):
    r2 = (x/SA)**2+(y/SB)**2
    return np.where(r2<=1., 20.+(SZ-20.)*np.sqrt(np.maximum(0.,1.-r2*r2)),0.)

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
        for birth,x,y,gain in self.ripples:
            age=t-birth
            rr=np.hypot(self.x-x,self.y-y)-8.-age*93.
            dz+=gain*math.exp(-age*2.95)*np.cos(.35*rr)*np.exp(-(rr/10.)**2)
        return amount*self.edge*(3.1*np.tanh(dz/3.1))

def action_for(ob,tag):
    ob.animation_data_create(); old=ob.animation_data.action
    if old and not old.name.startswith(KEY):
        raise ValueError(ob.name+' 有自定义动作；请先在动作编辑器中暂存并解除关联')
    act=bpy.data.actions.new(KEY+tag)
    slot=act.slots.new(id_type=ob.id_type,name=tag)
    ob.animation_data.action=act
    ob.animation_data.action_slot=slot
    if old and not old.users: bpy.data.actions.remove(old)
    act.name=KEY+tag
    return act

def write_curve(action,path,index,frames,vals,group):
    fc=action.fcurves.new(path,index=index,action_group=group)
    fc.keyframe_points.add(len(frames)); pts=fc.keyframe_points
    pts.foreach_set('co',np.column_stack((frames,vals)).astype('f').ravel())
    for p in pts: p.interpolation='LINEAR'
    fc.update()

def deform_keys(obj,positions,base,tag):
    keys=obj.data.shape_keys
    if not keys:
        obj.shape_key_add(name='Basis',from_mix=False); keys=obj.data.shape_keys
    keys.use_relative=True
    act=action_for(keys,tag)
    for k in list(keys.key_blocks)[1:][::-1]: obj.shape_key_remove(k)
    for f,z in positions:
        k=obj.shape_key_add(name=f'TL.{f:03d}',from_mix=False)
        arr=base.copy(); arr[:,2]+=z
        k.data.foreach_set('co',arr.astype('f').ravel())
        write_curve(act,k.path_from_id('value'),0,[f-1,f,f+1],[0,1,0],tag)
    obj.data.update()

def read_controls(control,frames):
    if control.parent or control.constraints: raise ValueError('TL.Wrist 必须使用独立的物体变换关键帧')
    ad=control.animation_data
    curves={} if not (ad and ad.action) else {(c.data_path,c.array_index):c for c in ad.action.fcurves if not c.mute}
    def sample(name,i,default,f):
        c=curves.get((name,i)); return c.evaluate(f) if c else default
    for f in frames:
        pos=np.array([sample('location',i,control.location[i],f) for i in range(3)])
        rot=[sample('rotation_euler',i,control.rotation_euler[i],f) for i in range(3)]
        yield f,pos,rot,sample('["curl"]',0,control['curl'],f)

def validate(scene):
    o=scene.objects
    if not all(n in o for n in (RIG,SKIN,INPUT,HARD,SOFT,WATER)) or not o[RIG].get('touchlab'):
        raise ValueError('请打开 TouchLab 专用工程。')
    for name in (HARD,SOFT,WATER):
        item=o[name]
        if item.parent or item.animation_data or max(abs(v) for v in item.rotation_euler)>1e-5 or max(abs(v-1) for v in item.scale)>1e-5:
            raise ValueError('三个接触面只支持静态平移，请勿缩放、旋转或设关键帧。')
    for name in (SOFT,WATER):
        sk=o[name].data.shape_keys
        if sk and any(not k.name.startswith('TL.') for k in list(sk.key_blocks)[1:]):
            raise ValueError(name+' 有其他形态键，已停止以免覆盖')
    for ob in (o[RIG],o[SOFT].data.shape_keys,o[WATER].data.shape_keys):
        ad=ob.animation_data if ob else None
        if ad and ad.action and not ad.action.name.startswith(KEY):
            raise ValueError(ob.name+' 上有其他动作，已停止以免覆盖')
    if not 1<=scene.frame_end-scene.frame_start<=1200: raise ValueError('请将计算范围设为 2–1201 帧')
    if any(o[n].mode=='EDIT' for n in (RIG,SKIN,HARD,SOFT,WATER)):
        raise ValueError('请退出编辑模式后再计算。')
    if o[INPUT].rotation_mode!='XYZ' or o[RIG].parent or o[RIG].constraints:
        raise ValueError('请使用原始骨架层级和手腕的 XYZ 欧拉角关键帧。')
    if max(abs(v-1) for v in o[RIG].scale)>1e-5 or max(abs(v) for v in o[RIG].rotation_euler)>1e-5:
        raise ValueError('不要直接旋转或缩放骨架对象，请编辑 TL.Wrist。')
    if any(o[n].get('tl_vertex_count',len(o[n].data.vertices))!=len(o[n].data.vertices) for n in (SKIN,HARD,SOFT,WATER)):
        raise ValueError('接触网格拓扑已改变，请恢复工程原始网格。')

def bake(scene):
    validate(scene); t0=perf_counter(); objs=scene.objects
    rig,skin,src,soft,water=(objs[n] for n in (RIG,SKIN,INPUT,SOFT,WATER))
    frames=list(range(scene.frame_start,scene.frame_end+1))
    dt=scene.render.fps_base/scene.render.fps
    parts,palm=rig_parts(rig,skin)
    offset=np.array([tuple(objs[n].location) for n in (HARD,SOFT,WATER)])
    softp=mesh_points(soft.data); watp=mesh_points(water.data)
    field=Pressure(dt,max(.02,rig['recovery'])); wake=Wake(watp[:,0],watp[:,1],dt)
    # The outer lip and underside do not follow the moving surface.
    softmask=np.clip((softp[:,2]-20.)*.15,0.,1.)
    watmask=(watp[:,2]>WZ-.1).astype(float)
    skin_gap=rig['gap']; pliancy=rig['softness']; maxdepth=rig['depth']
    drag=rig['viscosity']; waves=rig['waves']
    outputs=[]; soft_frames=[]; wave_frames=[]; histories=[None]*5
    metrics={'contact':[0,0,0],'max_dent':0.,'drag_mm':0.,'palm_lift':0.}
    for f,pos,rot,curl in read_controls(src,frames):
        basis=np.array(Euler(rot,'XYZ').to_matrix())
        centers=(pos+basis@np.array([0.,144.,0.]))-offset
        station=int(np.argmin((centers[:,:2]**2).sum(axis=1)))
        start=pos-offset[station]; height=(hard_height,soft_height,outer_water)[station]
        pp=palm@basis.T+start
        # Raise the palm only if an independent finger correction is impossible.
        lift=max(0.,float((height(pp[:,0],pp[:,1])-pp[:,2]).max())+skin_gap)
        start[2]+=lift; pos[2]+=lift; metrics['palm_lift']=max(metrics['palm_lift'],lift)
        poses=[]; stamps=[]; contacts=[]; touching=False
        for i,part in enumerate(parts):
            # DIP follows the PIP; the thumb has a lower flexion budget.
            if i==4:
                # The thumb splays away from the rim as the hand approaches the water.
                free=np.array([5.+4.*curl,9.+9.*curl,6.+9.*curl])*RAD
                if station==2: free-=np.array([16.,10.,4.])*RAD*smooth((130.-start[2])/47.)
            else:
                c=curl*(1.,.91,1.08,1.24)[i]
                free=np.array([4.+8.*c,7.+15.*c,4.+9.*c])*RAD
            free=np.clip(free,[-.17,0.,0.],1.2); twist=0.
            if station==0 and i<4:
                # Anticipate the near, steep tangent with a less curled little
                # finger, then wrap the two distal joints over the far side.
                ytip=(start+basis@(part[0]+part[1][:,1]*sum(part[2])))[1]
                free*=1.-.55*smooth((-ytip-21.)/24.)*smooth((116.-start[2])/26.)
                wrap=smooth((ytip-16.)/40.)*smooth((120.-start[2])/30.)
                free+=np.array([-.03,.32,.24])*wrap
            def points(a): return finger_xyz(part,start,basis,(-a[0],-a[1],-a[2]),twist)
            def distance(a,surface):
                q=points(a); gap=q[:,2]-surface(q[:,0],q[:,1]); k=int(np.argmin(gap))
                return float(gap[k]),q[k]
            def correct(a,surface,limit):
                # Uncurl via a coupled tendon path. Project to the first safe
                # contact, retaining a bend in the distal joints on slopes.
                g,v=distance(a,surface)
                if g>=limit: return a,g,v
                high=1.; low=0.; step=np.array([.84,.65,.39])
                def relax(t): return np.maximum(a-step*t,[-.46,.025,.012])
                best=relax(high); gb,vb=distance(best,surface)
                if gb<limit: return best,gb,vb
                for _ in range(12):
                    mid=(low+high)*.5; trial=relax(mid); g,v=distance(trial,surface)
                    if g<limit: low=mid
                    else: high=mid; best=trial; gb=g; vb=v
                return best,gb,vb
            if station==2:
                q=points(free); goal=q[np.argmin(q[:,2])]; prev=histories[i]
                wet=smooth((WZ-goal[2]+.5)/15.)*smooth((WR-np.linalg.norm(goal[:2]))/9.)
                a=free.copy()
                if prev is not None:
                    last,lastgoal,old_twist,old_bend=prev
                    delta=goal-lastgoal
                    alpha=1.-math.exp(-dt/(.012+drag*.115*wet))
                    across=basis@part[1][:,0]; lever=sum(part[2])*.88
                    yaw=old_twist+float(np.dot(delta,across))/lever
                    twist=float(np.clip((1.-alpha)*yaw,-.245,.245)) if drag>0 else 0.
                    a[0]+=float(np.clip((1.-alpha)*(old_bend+delta[2]/lever),-.16,.18)) if drag>0 else 0.
                wet_bend=a[0]-free[0]
                a,g,v=correct(a,height,skin_gap)
                q=points(a); actual=q[np.argmin(q[:,2])]
                deep=smooth((WZ-actual[2]+.7)/11.)*smooth((WR-np.linalg.norm(actual[:2]))/7.)
                if deep>0.:
                    speed=np.linalg.norm(actual-prev[0]) if prev is not None else 0.
                    contacts.append((*actual[:2],deep,deep*min(1.2,speed*.29)))
                    metrics['drag_mm']=max(metrics['drag_mm'],float(np.linalg.norm(actual-goal)))
                    touching=True
                histories[i]=(actual,goal,twist,wet_bend); poses.append((a,twist))
            else:
                histories[i]=None
                g,v=distance(free,height)
                depth=min(maxdepth,max(0.,skin_gap-g)*pliancy) if station==1 else 0.
                a,g,v=correct(free,height,skin_gap-depth)
                if g<=skin_gap+.05: touching=True
                if depth>.005 and (v[0]/SA)**2+(v[1]/SB)**2<1.:
                    stamps.append((*v[:2],depth))
                poses.append((a,0.))
        field.update(stamps)
        if np.max(np.abs(field.depth))>.001:
            dent=field.sample(softp[:,0],softp[:,1])*softmask
            soft_frames.append((f,-dent)); metrics['max_dent']=max(metrics['max_dent'],float(dent.max()))
        if station==1 and np.max(np.abs(field.depth))>.001:
            # Refit against the combined surface, not independent summed dents.
            for i,part in enumerate(parts):
                twist=0.; a=poses[i][0]; a,g,v=correct(a,field.height,skin_gap)
                poses[i]=(a,0.)
        # A very low edited wrist can exhaust a joint's extension range.
        # In that case project the whole chain out of the surface as a unit.
        final_height=field.height if station==1 and stamps else height
        residual=0.
        for i,part in enumerate(parts):
            a,twist=poses[i];gap,_=distance(a,final_height)
            residual=max(residual,skin_gap-gap)
        if residual>.0001:
            pos[2]+=residual
            metrics['palm_lift']=max(metrics['palm_lift'],lift+residual)
        dz=wake.tick(contacts,waves)*watmask
        if np.abs(dz).max()>.003: wave_frames.append((f,dz))
        if touching: metrics['contact'][station]+=1
        outputs.append([*pos,*rot,*[x for a,t in poses for x in (-a[0],0.,t,-a[1],0.,0.,-a[2],0.,0.)]])
    # No data is modified until the complete solution is available.
    values=np.array(outputs).T; act=action_for(rig,'Fingers')
    for j in range(3): write_curve(act,'location',j,frames,values[j],'Wrist')
    names=[ROOT]+[bone(i,j) for i in range(5) for j in range(3)]
    for k,name in enumerate(names):
        pb=rig.pose.bones[name]; pb.rotation_mode='XYZ'
        for j in range(3):
            write_curve(act,pb.path_from_id('rotation_euler'),j,frames,values[3+k*3+j],name)
    deform_keys(soft,soft_frames,softp,'Press'); deform_keys(water,wave_frames,watp,'Wake')
    scene.frame_set(scene.frame_current); metrics['seconds']=round(perf_counter()-t0,2)
    return metrics

class TL_OT_bake(bpy.types.Operator):
    bl_idname='touchlab.solve'; bl_label='计算并烘焙接触'; bl_options={'REGISTER','UNDO'}
    bl_description='用 TL.Wrist 的轨迹替换生成的 TL.out 动画和 TL. 形态键。手改输出前请先另存'
    def execute(self,context):
        try:
            stats=bake(context.scene)
        except Exception as e:
            import traceback; traceback.print_exc(); self.report({'ERROR'},str(e)); return {'CANCELLED'}
        self.report({'INFO'},'完成：硬面 %d 帧，软垫 %d 帧，入水 %d 帧（%.1f s）'%(*stats['contact'],stats['seconds']))
        return {'FINISHED'}

class TL_OT_jump(bpy.types.Operator):
    bl_idname='touchlab.goto'; bl_label='查看接触'
    frame:bpy.props.IntProperty()
    def execute(self,context): context.scene.frame_set(self.frame); return {'FINISHED'}

class TL_OT_select(bpy.types.Operator):
    bl_idname='touchlab.select_input'; bl_label='选择手腕轨迹'
    def execute(self,context):
        if context.mode!='OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
        ob=context.scene.objects[INPUT]
        for o in list(context.selected_objects): o.select_set(False)
        ob.hide_set(False); ob.select_set(True); context.view_layer.objects.active=ob
        for a in context.screen.areas:
            if a.type=='VIEW_3D': a.spaces.active.overlay.show_overlays=True
        return {'FINISHED'}

class TL_PT_panel(bpy.types.Panel):
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='TouchLab'
    bl_idname='TL_PT_hand_contact'; bl_label='TouchLab  /  手部接触'
    def draw(self,context):
        l=self.layout; o=context.scene.objects; s=context.scene
        if not all(i in o for i in (RIG,INPUT,HARD,SOFT,WATER)) or not o[RIG].get('touchlab'):
            l.label(text='请打开 TouchLab.blend',icon='INFO'); return
        row=l.row(align=True)
        for name,f in [('圆拱',52),('软垫',156),('液体',260)]: row.operator('touchlab.goto',text=name).frame=f
        box=l.box();box.label(text='01   动画输入');box.operator('touchlab.select_input',icon='EMPTY_AXIS')
        box.prop(o[INPUT],'["curl"]',text='自然弯曲',slider=True)
        box.label(text='移动手腕，按 I 插入关键帧')
        box=l.box();box.label(text='02   接触设置')
        for k,title in [('gap','安全间隙 mm'),('softness','软垫柔软度'),('depth','按压上限 mm'),('recovery','回弹时间 s'),('viscosity','水中阻力'),('waves','涟漪强度')]:
            box.prop(o[RIG],'["'+k+'"]',text=title,slider=True)
        l.label(text=f'范围  {s.frame_start} – {s.frame_end}  ·  替换生成动画')
        row=l.row();row.scale_y=1.5;row.operator('touchlab.solve',icon='ACTION')
        l.label(text='修改后重新计算，再播放。',icon='INFO')

classes=(TL_OT_bake,TL_OT_jump,TL_OT_select,TL_PT_panel)
def register():
    for cls in classes: bpy.utils.register_class(cls)
def unregister():
    for cls in reversed(classes): bpy.utils.unregister_class(cls)
if __name__=='__main__': register()
