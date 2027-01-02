"""Free ball, table and actively flexing hand. SI physics, mm for Blender."""
import bpy,numpy as np
from mathutils import Vector
from . import pickup as p,gravity_lab as lab,cushion as c,palm,monitor,grav_rig
from .pickup import Settings,Run,Hand
SPECS=[('grip','合手驱动比例',0.,1.),('mass','球质量 kg',.08,.75),
 ('mu','静摩擦系数',0.,1.3),('g','重力 m/s²',0.,15.),('stiffness','接触刚度 N/m',700.,2200.),
 ('height','上提行程 m',.07,.12),('turn','转腕角度 °',0.,95.),('offset','横向偏移 m',-.08,.08)]
_runs={}
def clear():_runs.clear()
def config(s):
    return Settings(**{k:float(np.clip(s['tp_'+k],lo,hi)) for k,_,lo,hi in SPECS},
                    release=bool(s['tp_release']))
def solve(s,sim):
    key=s.as_pointer()
    cfg=config(s)
    old=_runs.get(key)
    if not old or old[0].cfg!=cfg:
        old=_runs[key]=[Run(Hand(sim.roots,sim.lengths),cfg),None,None]
    return old
def display(s,sim,cache):
    run=cache[0]
    frame=min(p.END,max(1,s.frame_current))
    if cache[1] is None or cache[1]['frame']!=frame:
        r=run.at(frame)
        xyz,heat,err=lab.shell(sim,run,r)
        info=lab.measure(run,r,'桌面取球 · 包握')
        normal=r['normal']
        forces=normal[:15].reshape(5,3).sum(1)
        status='桌面静置' if normal[16]>0 else '自由运动'
        if normal[15]>0:status='掌心贴合'
        if forces.any():status='合指包握' if normal[16]>0 else '手指接触'
        wrapped=normal[15]>0 and (forces>.01).all()
        if wrapped:status='掌心包握' if normal[16]>0 else '整手托住'
        info.update(status=status,palm=normal[15],floor=normal[16],
                    height=max(0.,float(xyz[:,2].min())),drive=r['grip'])
        rot=r['rotation']
        origin=r['origin']*1000
        bones=np.concatenate([run.model.wrist[:,None],r['chain']],1)@rot.T*1000+origin
        cache[1]=dict(frame=frame,info=info,xyz=xyz,heat=heat,volume_error=err,bones=bones,
            added=np.clip(forces/5.,0.,1.))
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
    rot=r['rotation']
    origin=r['origin']*1000
    h=lab.hand_mesh(sim,run,r)@rot.T+origin
    flow.put(roles['hand'].data,h,moving=True)
    flow.put(roles['gel'].data,data['xyz'],moving=True)
    grav_rig.pose(roles.get('rig'),data['bones'])
    if roles.get('sleeve'):
        flow.put(roles['sleeve'].data,SLEEVE@rot.T+origin,moving=True)
    cache[2]=sig
SECTION=[(-340,44,38),(-102,42,32),(-56,37,29),(-53,35,26),(-51,33,24),
         (-32,33,24),(-30,32,23),(-29,30,21),(-29,26,16),(-36,23,14)]
SLEEVE=np.array([[w*np.cos(a),y,h*np.sin(a)] for y,w,h in SECTION
    for a in np.arange(64)*np.pi/32.])-p.CENTER*1000+[0.,37.,0.]
def build(ctx):
    from . import flow
    s=palm.build(ctx)
    s.name='桌面取球 · 掌心包握'
    cfg=Settings()
    for k,label,lo,hi in SPECS:
        s['tp_'+k]=float(getattr(cfg,k))
        s.id_properties_ui('tp_'+k).update(min=lo,max=hi,description=label)
    s['tp_release']=False
    s.frame_end=p.END
    s.render.fps=p.FPS
    s.render.resolution_x=1268
    s.render.resolution_y=822
    s.display.shading.color_type='MATERIAL'
    s.timeline_markers.clear()
    for name,frame in [('张手下探',1),('掌心下压',40),('手指回扣',55),('抬腕',72),('翻掌',108),('保持',164)]:
        s.timeline_markers.new(name,frame=frame)
    flow.mesh(s,'bench','Table · z = 0',[(-650,-650,0),(650,-650,0),(650,650,0),(-650,650,0)],[(0,1,2,3)],(.102,.14,.195,1.),smooth=False)
    faces=[[i,i-j+(j+1)%64,i-j+(j+1)%64+64,i+64] for i in range(len(SLEEVE)-64) for j in [i%64]]
    sleeve=flow.mesh(s,'sleeve','Wrist | Cuff',SLEEVE.tolist(),faces,(.035,.16,.24,1.))
    sleeve['palm620']='sleeve'
    roles=palm.objects(s)
    hand=roles['hand']
    hand.data.materials[1].diffuse_color=(.87,.59,.39,1.)
    # Graduations at 25 mm intervals on the static table.
    vertices,quads=[],[]
    for k in range(-24,25):
        a=k*25
        for flip in (0,1):
            l=len(vertices)
            for x,y in [(a-.22,-610),(a+.22,-610),(a+.22,610),(a-.22,610)]:
                vertices.append((y,x,.035) if flip else (x,y,.03))
            quads.append((l,l+1,l+2,l+3))
    flow.mesh(s,'ticks','Table | 25 mm',vertices,quads,(.15,.194,.247,1.),smooth=False)
    cam=s.camera
    focus=Vector((0.,-15.,87.))
    cam.location=focus+Vector((-830.,249.,248.))
    cam.rotation_euler=(focus-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.data.ortho_scale=336.
    cam.data.passepartout_alpha=0.
    for area in ctx.screen.areas if ctx.screen else []:
        if area.type=='VIEW_3D':
            v=area.spaces.active
            v.overlay.show_overlays=False
            v.shading.color_type='MATERIAL'
            v.shading.show_shadows=True
            v.shading.shadow_intensity=.33
            v.shading.background_type='WORLD'
            v.region_3d.view_camera_zoom=23.
    s['tl_pickup']=True
    s['tl_gravity']=True
    s.frame_set(1)
    palm.changed(s)
    grav_rig.build(ctx,s,state(s)['bones'])
    return s

class TL_OT_pickup(bpy.types.Operator):
    bl_idname='tlt.table_pickup'
    bl_label='新建桌面取球 · 掌心包握'
    bl_options={'REGISTER','UNDO'}
    def execute(self,ctx):
        build(ctx)
        return {'FINISHED'}
def panel(l,s):
    monitor.panel(l,s)
    info=state(s)['info']
    l.label(text='掌心 %.2f N    桌面 %.2f N'%(info['palm'],info['floor']))
    l.label(text='球底离桌 %.1f mm'%info['height'])
    for k,label,lo,hi in SPECS:l.prop(s,'["tp_'+k+'"]',text=label,slider=True)
    l.prop(s,'["tp_release"]',text='抬起后松手')
    l.label(text='修改参数从首帧重算')
def hooks(install):
    clear()
    if install:bpy.utils.register_class(TL_OT_pickup)
    else:bpy.utils.unregister_class(TL_OT_pickup)

