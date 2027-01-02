"""Blender binding for the gravity experiment. No pose, force or motion keys."""
import bpy,numpy as np
from mathutils import Vector
from bpy.app.handlers import persistent
from . import gravity as g,cushion as c,palm,monitor,grav_rig
from .gravity import Settings,Run,Model,norm
PRESETS=[
 ('01 朝上 · 基准',Settings(angle=0)),
 ('02 横握 · 基准',Settings(angle=90)),
 ('03 朝下 · 基准',Settings()),
 ('04 朝下 · 增摩',Settings(mu=.85)),
 ('05 朝下 · 加力',Settings(grip=38.)),
 ('06 朝下 · 轻球',Settings(mass=.12))]
SPECS=[('angle','掌心角度 °',0.,180.),('mass','球质量 kg',.08,.75),('grip','握力指令 N',0.,45.),
 ('mu','静摩擦系数',0.,1.3),('g','重力 m/s²',0.,15.),('stiffness','接触刚度 N/m',700.,2200.)]
_runs={}
def clear():
    _runs.clear()
    from . import pickup_lab
    pickup_lab.clear()
    from . import wave_lab
    wave_lab.clear()
    from . import mount_lab
    mount_lab.clear()
def config(s):
    return Settings(**{k:float(np.clip(s['tg_'+k],lo,hi)) for k,_,lo,hi in SPECS},
                    gains=tuple(float(np.clip(s['tg_f%d'%i],0,1)) for i in range(5)))
def solve(s,sim):
    key=s.as_pointer()
    cfg=config(s)
    old=_runs.get(key)
    if not old or old[0].cfg!=cfg:
        old=_runs[key]=[Run(Model(sim.roots,sim.lengths),cfg),None,None]
    return old
def status(run,r):
    if r['clamped']:return '夹具定位'
    if r['normal'][16]>0:return '落台'
    if not np.any(r['normal'][:16]>0):return '脱手'
    if norm(r['v'])<.002 and norm(r['net'])<.03:return '平衡'
    if np.any(r['slip'][:16] & (r['normal'][:16]>0)):return '滑动中'
    return '受载中'
def measure(run,r,name):
    cfg=run.cfg
    hits=[dict(pos=run.rot@r['pos'][i]*1000,fn=run.rot@r['fn'][i],ft=run.rot@r['ft'][i],
               digit=int(i//3),slip=bool(r['slip'][i]),segment=int(i)) for i in np.flatnonzero(r['normal'][:16]>0)]
    return dict(name=name,time=r['time'],mass=cfg.mass,g=cfg.g,grip=r['grip'],mu=cfg.mu,center=run.rot@r['x']*1000,
        normal=float(r['normal'][:16].sum()),friction=float(norm(r['ft'][:16]).sum()),
        drop=float(-1000*r['x']@run.up),speed=float(norm(r['v'])),status=status(run,r),contacts=hits)

def shell(sim,run,r):
    radius=getattr(run,'radius',g.R)
    floor=getattr(run,'floor',g.FLOOR)
    surf=sim.surface
    d=surf.direction@r['spin'].T
    active=np.flatnonzero(r['normal']>0.)
    dent=np.zeros(len(d))
    heat=dent.copy()
    shear=np.zeros_like(d)
    if len(active):
        n=-g.unit(r['fn'][active])
        radial=1.-d@n.T
        depth=np.maximum(0,r['delta'][active])/radius
        spread=np.where(active>=15,.095,.038)+depth*.15
        patch=np.exp(-radial/spread)
        dent=(patch*depth).max(1)
        heat=np.clip(patch@r['normal'][active]/4.,0,1)
        shear=patch@(r['ft'][active]/(.7*run.cfg.stiffness*radius))
        shear-=d*(shear*d).sum(1)[:,None]
        shear/=np.maximum(1,norm(shear)[:,None]/.14)
    # Restore volume on the uncompressed surface only.
    free=np.clip(1.-dent/.095,0.,1.)
    target=c.volume(surf.direction,surf.faces)
    p=0.
    for _ in range(6):
        xyz=d*(1.-dent+free*p)[:,None]+shear
        xyz+=(np.maximum(0.,(floor-r['x']@run.up)/radius-xyz@run.up))[:,None]*run.up
        err=c.volume(xyz,surf.faces)/target-1.
        if abs(err)<1.e-5:break
        p-=err/(3.*max(.25,free.mean()))
    return ((xyz*radius+r['x'])@run.rot.T*1000).astype('f'),heat,err

def hand_mesh(sim,run,r):
    h=sim.top.bind.copy()*.001-getattr(run.model,'center',g.CENTER)
    model=run.model
    if not hasattr(model,'skin'):
        n=min(int(layers[0][9].min()) for layers in sim.layers)
        v=h[:n,None]-model.wrist
        axis=model.roots-model.wrist
        t=np.clip((v*axis).sum(2)/(axis*axis).sum(1),0.,1.)
        dist=norm(v-t[:,:,None]*axis)
        weight=np.exp(-.5*(dist/.010)**2)
        model.skin=weight*t**2/np.maximum(weight.sum(1)[:,None],1.e-10)
    h[:len(model.skin)]+=model.skin@(r['chain'][:,0]-model.roots)
    for i,layers in enumerate(sim.layers):
        for j,part in enumerate(layers):
            a,b=r['chain'][i,j:j+2]
            y=c.unit(b-a)
            x=c.unit(np.array([y[1],-y[0],0.]))
            z=np.cross(x,y)
            h[part[9]]=a+.001*(part[5][:,None]*x+part[3][:,j,None]*y+part[4][:,j,None]*z)
    return (h@run.rot.T*1000).astype('f')
def display(s,sim,cache):
    run=cache[0]
    frame=min(g.END,max(1,s.frame_current))
    if cache[1] is None or cache[1]['frame']!=frame:
        r=run.at(frame)
        xyz,heat,err=shell(sim,run,r)
        info=measure(run,r,s.name if run.cfg==PRESETS[s['tg_case']][1] else '自定 · %.1f°'%run.cfg.angle)
        cache[1]=dict(frame=frame,info=info,xyz=xyz,heat=heat,volume_error=err,
            bones=np.concatenate([run.model.wrist[:,None],r['chain']],1)@run.rot.T*1000,
            added=np.clip(r['normal'][:15].reshape(5,3).sum(1)/5.,0.,1.))
    return cache[1]
def state(s):
    if s.get('tl_mount'):
        from . import mount_lab
        return mount_lab.state(s)
    if s.get('tl_wave'):
        from . import wave_lab
        return wave_lab.state(s)
    if s.get('tl_pickup'):
        from . import pickup_lab
        return pickup_lab.state(s)
    from . import flow,fixed
    sim=c.solver(flow,fixed)
    return display(s,sim,solve(s,sim))
def update(s,sim,roles):
    if s.get('tl_mount'):
        from . import mount_lab
        return mount_lab.update(s,sim,roles)
    if s.get('tl_wave'):
        from . import wave_lab
        return wave_lab.update(s,sim,roles)
    if s.get('tl_pickup'):
        from . import pickup_lab
        return pickup_lab.update(s,sim,roles)
    from . import flow
    cache=solve(s,sim)
    data=display(s,sim,cache)
    sig=(data['frame'],roles['hand'].data.as_pointer(),roles['gel'].data.as_pointer())
    if sig==cache[2]:return
    run=cache[0]
    flow.put(roles['hand'].data,hand_mesh(sim,run,run.at(data['frame'])),moving=True)
    flow.put(roles['gel'].data,data['xyz'],moving=True)
    grav_rig.pose(roles.get('rig'),data['bones'])
    cache[2]=sig
def build(ctx,i):
    from . import flow
    s=palm.build(ctx)
    s.name,cfg=PRESETS[i]
    s['tg_case']=i
    for k,label,lo,hi in SPECS:
        s['tg_'+k]=float(getattr(cfg,k))
        s.id_properties_ui('tg_'+k).update(min=lo,max=hi,description=label)
    for j in range(5):
        s['tg_f%d'%j]=1.
        s.id_properties_ui('tg_f%d'%j).update(min=0.,max=1.)
    s.frame_end=g.END
    s.render.fps=g.FPS
    s.render.resolution_x=1268
    s.render.resolution_y=822
    s.display.shading.color_type='MATERIAL'
    s.timeline_markers.clear()
    s.timeline_markers.new('夹具定位 · 合手',frame=1)
    s.timeline_markers.new('撤去夹具',frame=22)
    s.timeline_markers.new('末半秒观测',frame=91)
    floor=g.FLOOR*1000
    flow.mesh(s,'bench','Test bench',[(-550,-550,floor),(550,-550,floor),(550,550,floor),(-550,550,floor)],[(0,1,2,3)],(.075,.096,.13,1.),smooth=False)
    cam=s.camera
    focus=Vector((-18.,-20.,-32.))
    cam.location=focus+Vector((716.,-560.,241.))
    cam.rotation_euler=(focus-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.data.ortho_scale=436.
    cam.data.passepartout_alpha=0.
    for area in ctx.screen.areas if ctx.screen else []:
        if area.type=='VIEW_3D':
            v=area.spaces.active
            v.overlay.show_overlays=False
            v.shading.color_type='MATERIAL'
            v.shading.show_shadows=True
            v.shading.shadow_intensity=.27
            v.shading.background_type='WORLD'
            v.region_3d.view_camera_zoom=23.
    s['tl_gravity']=True
    s.frame_set(1)
    palm.changed(s)
    grav_rig.build(ctx,s,state(s)['bones'])
    return s
class TL_OT_gravity(bpy.types.Operator):
    bl_idname='tlt.gravity_lab'
    bl_label='新建重力抓握试验'
    bl_options={'REGISTER','UNDO'}
    test:bpy.props.EnumProperty(name='条件',items=[(str(i),p[0],'') for i,p in enumerate(PRESETS)],default='2')
    def invoke(self,ctx,event):return ctx.window_manager.invoke_props_dialog(self)
    def execute(self,ctx):
        build(ctx,int(self.test))
        return {'FINISHED'}
def panel(l,s):
    monitor.panel(l,s)
    l.label(text='朝上 0°   横握 90°   朝下 180°')
    for k,label,lo,hi in SPECS:l.prop(s,'["tg_'+k+'"]',text=label,slider=True)
    l.label(text='单指驱动比例')
    for i,label in enumerate(c.NAMES):l.prop(s,'["tg_f%d"]'%i,text=label,slider=True)
    l.label(text='第 22 帧撤去定位夹具')
    l.label(text='修改参数从首帧重算')
def hooks(install):
    clear()
    if install:bpy.utils.register_class(TL_OT_gravity)
    else:bpy.utils.unregister_class(TL_OT_gravity)

