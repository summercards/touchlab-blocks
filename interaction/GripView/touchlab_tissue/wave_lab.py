"""Live two-layer grip, release and impact. No body position keys."""
import bpy,numpy as np
from mathutils import Vector
from . import wave_ball as w,gravity_lab as lab,pickup_lab as table,cushion as c,palm,monitor,grav_rig

SPECS=[('mass','质量 kg',.22,.85),('g','重力 m/s²',0.,14.),
 ('height','提起行程 / 落差 m',.04,.18),('grip','合手驱动',0.,1.),
 ('mu','手部静摩擦系数',0.,1.5),('stiffness','接触刚度 N/m',850.,2100.),
 ('tension','组织硬度',.65,2.4),('damping','阻尼倍率',.5,2.5),
 ('coupling','表层与深层耦合',0.,2.),('speed','手掌下压速度倍率',.85,2.2)]
FIELDS=['径向位移 · 20 mm','径向速度 · 0.6 m/s','接触压强 · 4 kPa','深层位移 · 10 mm']
_runs={}
def clear():_runs.clear()
def config(s):
    return w.Settings(**{k:float(np.clip(s['tw_'+k],lo,hi)) for k,_,lo,hi in SPECS},
                       release=bool(s['tw_release']),drop=bool(s['tw_drop']),slow=bool(s['tw_slow']))
def solve(s,sim):
    key=s.as_pointer()
    cfg=config(s)
    old=_runs.get(key)
    if not old or old[0].cfg!=cfg:
        old=_runs[key]=[w.Run(w.Hand(sim.roots,sim.lengths),cfg),None,None]
    return old

def shape(surf,run,r,field):
    if not hasattr(run,'samples'):
        a=np.exp((surf.direction@w.DIR.T-1.)/.019)
        run.samples=a/a.sum(1,keepdims=True)
        run.target=c.volume(surf.direction,surf.faces)*w.R**3
    d=surf.direction@r['spin'].T
    y=np.einsum('ij,j->i',run.samples,r['y'][0])
    depth=w.R+y
    # Resolve the local compliant contact left below the 162-node discretization.
    ids=np.flatnonzero(r['normal'][:16]>0)
    mobility=np.ones(len(d))
    shear=np.zeros_like(d)
    if len(ids):
        n=-w.unit(r['fn'][ids])
        diff=1.-d@n.T
        patch=np.exp(-diff/np.where(ids==15,.052,.022))
        target=w.norm(r['pos'][ids]-r['x'])
        depth-=(patch*np.maximum(0,depth[:,None]-target[None,:])).max(1)
        mobility-=patch.max(1)
        shear=patch@(r['ft'][ids]/(1.3*run.cfg.stiffness))
        shear-=d*(shear*d).sum(1)[:,None]
    # Project against the plane and recover the triangle volume by expanding free areas.
    z=r['x'][2]
    spread=mobility*(1.-.7*d[:,2]**2)
    pressure=0.
    for _ in range(12):
        rel=d*(depth+spread*pressure)[:,None]+shear
        rel[:,2]=np.maximum(-z,rel[:,2])
        err=c.volume(rel,surf.faces)/run.target-1.
        if abs(err)<.000008:break
        pressure-=w.R*err/(3.*max(.3,spread.mean()))
    xyz=(rel+r['x'])*1000.
    if field==0:heat=abs(w.norm(rel)-w.R)/.020
    else:
        values=(None,r['vel'][0]/.6,r['load']*w.NN/(4000.*4*np.pi*w.R**2),r['y'][1]/.010)[field]
        heat=abs(np.einsum('ij,j->i',run.samples,values))
    return xyz.astype('f'),np.clip(heat,0.,1.),err

def display(s,sim,cache):
    run=cache[0]
    frame=min(w.END,max(1,s.frame_current))
    field=int(np.clip(s['tw_field'],0,3))
    if cache[1] is None or cache[1]['frame']!=frame or cache[1]['field']!=field:
        r=run.at(frame)
        xyz,heat,err=shape(sim.surface,run,r,field)
        info=lab.measure(run,r,'双层软球 · 128 mm')
        normal=r['normal']
        forces=normal[:15].reshape(5,3).sum(1)
        if normal[16]>0:
            status='触地压缩' if normal[16]>run.cfg.mass*run.cfg.g*1.25 else '地面支撑'
            if normal[:16].sum()>.01:status='掌心下压'
        elif normal[:16].sum()>.01:status='包握提起'
        elif abs(r['v'][2])<.02:status='无接触'
        else:status='向下落' if r['v'][2]<0 else '向上回弹'
        floor_point=r['pos'][16]*1000. if normal[16]>0 else None
        info.update(status=status,palm=normal[15],floor=normal[16],field=FIELDS[field],
            height=max(0.,float(xyz[:,2].min())),drive=r['grip'],rest=128.,
            size_x=float(np.ptp(xyz[:,0])),size_z=float(np.ptp(xyz[:,2])),floor_point=floor_point)
        origin=r['origin']*1000
        bones=np.concatenate([run.model.wrist[:,None],r['chain']],1)*1000+origin
        cache[1]=dict(frame=frame,field=field,info=info,xyz=xyz,heat=heat,volume_error=err,
                      bones=bones,added=np.clip(forces/6.,0.,1.))
    return cache[1]
def state(s):
    from . import flow,fixed
    sim=c.solver(flow,fixed)
    return display(s,sim,solve(s,sim))
def update(s,sim,roles):
    from . import flow
    cache=solve(s,sim)
    data=display(s,sim,cache)
    sig=(data['frame'],roles['hand'].data.as_pointer(),roles['gel'].data.as_pointer())
    if sig==cache[2]:return
    run=cache[0]
    r=run.at(data['frame'])
    origin=r['origin']*1000
    h=lab.hand_mesh(sim,run,r)+origin
    flow.put(roles['hand'].data,h,moving=True)
    flow.put(roles['gel'].data,data['xyz'],moving=True)
    grav_rig.pose(roles.get('rig'),data['bones'])
    if roles.get('sleeve'):
        sleeve=table.SLEEVE+1000.*(w.pickup.CENTER-w.Hand.center)
        flow.put(roles['sleeve'].data,sleeve+origin,moving=True)
    cache[2]=sig

def build(ctx):
    cfg=w.Settings()
    s=table.build(ctx)
    s.name='双层软球 · 包握与落地'
    for k,label,lo,hi in SPECS:
        s['tw_'+k]=float(getattr(cfg,k))
        s.id_properties_ui('tw_'+k).update(min=lo,max=hi,description=label)
    s['tw_release']=True
    s['tw_drop']=False
    s['tw_slow']=False
    s['tw_field']=0
    s.id_properties_ui('tw_field').update(min=0,max=3)
    s.frame_end=w.END
    s.render.fps=w.FPS
    s.timeline_markers.clear()
    for name,frame in [('自重平衡',1),('下压',36),('收指',51),('上提',67),('松开指令',133)]:
        s.timeline_markers.new(name,frame=frame)
    cam=s.camera
    focus=Vector((0.,-30.,139.))
    cam.location=focus+Vector((-900.,252.,158.))
    cam.rotation_euler=(focus-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.data.ortho_scale=493.
    s['tl_wave']=True
    s.frame_set(1)
    palm.changed(s)
    return s

class TL_OT_wave(bpy.types.Operator):
    bl_idname='tlt.wave_ball'
    bl_label='新建 128 mm 软球 · 包握与落地'
    bl_options={'REGISTER','UNDO'}
    def execute(self,ctx):
        build(ctx)
        return {'FINISHED'}

class TL_OT_field(bpy.types.Operator):
    bl_idname='tlt.wave_field'
    bl_label='选择监测量'
    field:bpy.props.IntProperty(min=0,max=3)
    def execute(self,ctx):
        s=ctx.scene
        s['tw_field']=self.field
        s.tl_inspect.enabled=True
        s.tl_inspect.heat=True
        ctx.area.tag_redraw() if ctx.area else None
        return {'FINISHED'}

def panel(l,s):
    monitor.panel(l,s)
    for i,label in enumerate(('表层位移','表层速度','接触压强','深层位移')):
        if i%2==0:row=l.row(align=True)
        row.operator('tlt.wave_field',text=label,depress=s['tw_field']==i).field=i
    info=state(s)['info']
    l.label(text='球高 %.1f mm    横宽 %.1f mm'%(info['size_z'],info['size_x']))
    l.label(text='掌心 %.2f N    地面 %.2f N'%(info['palm'],info['floor']))
    l.prop(s,'["tw_slow"]',text='落地慢放 · 240 次/秒采样')
    if s['tw_slow']:l.label(text='时间以画面读数为准，忽略动作标记')
    l.prop(s,'["tw_drop"]',text='独立自由落体')
    if not s['tw_drop']:l.prop(s,'["tw_release"]',text='抬起后松手')
    for k,label,lo,hi in SPECS:
        if not s['tw_drop'] or k not in ('grip','mu','stiffness','speed'):
            l.prop(s,'["tw_'+k+'"]',text=label,slider=True)
    l.label(text='参数变更后从初始状态重算')
def hooks(install):
    clear()
    for cls in (TL_OT_wave,TL_OT_field):
        if install:bpy.utils.register_class(cls)
        else:bpy.utils.unregister_class(cls)

