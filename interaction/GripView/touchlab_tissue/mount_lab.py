"""Blender adapter for the bonded hemisphere and end-supported banana."""
import bpy,numpy as np
from mathutils import Vector
from . import mount as m,gravity_lab as lab,pickup_lab as table,cushion as c,palm,monitor,grav_rig
SPECS=[('angle','安装角度 °',0.,180.),('g','重力 m/s²',0.,13.),('mass','质量 kg',.25,.65),
 ('stiffness','组织刚度倍率',.8,1.25),('damping','阻尼倍率',.7,1.6),
 ('grip','合手倍率',0.,1.08),('friction','摩擦系数',0.,1.),
 ('amplitude','摇板振幅 m',0.,.016),('rate','频率 Hz',1.,4.),
 ('stroke','揉动或滑动半程 m',0.,.07),('offset','手掌退让 m',-.003,.09),('seat','贴合深度 m',.00065,.00165),('wave_speed','轴向波速 m/s',.9,2.)]
FIELDS=['相对原形位移 · 25 mm','相对速度 · 0.5 m/s','节点法向力 · 0.25 N']
_runs={}
def clear():_runs.clear()
def config(s):
    return m.Settings(int(s['tm_case']),**{k:float(np.clip(s.get('tm_'+k,getattr(m.preset(int(s['tm_case'])),k)),lo,hi)) for k,_,lo,hi in SPECS})
def support(run):
    if run.cfg.fruit:return np.empty((0,3)),[]
    ring=run.ring
    y=run.rest[ring]
    outer=y/np.max(abs(y[:,:2])/[.089,.089],axis=1)[:,None]
    sections=[outer,outer-[0.,0.,.008]]
    faces=[]
    for n in range(2):
        nextrow=run.N+n*len(y)+np.arange(len(y))
        for a,b,d,e in zip(ring,np.roll(ring,-1),nextrow,np.roll(nextrow,-1)):
            faces.append((a,d,e,b))
        ring=nextrow
    faces.append(tuple(ring[::-1]))
    return np.vstack(sections),faces

def solve(s,sim):
    key=s.as_pointer()
    cfg=config(s)
    old=_runs.get(key)
    if not old or old[0].cfg!=cfg:
        run=m.Run(m.Grip(sim.roots,sim.lengths,cfg.fruit),cfg)
        run.board,run.side=support(run)
        old=_runs[key]=[run,None,None]
    return old

def display(s,sim,cache):
    run,data,_=cache
    frame=min(m.END,max(1,s.frame_current))
    field=int(np.clip(s['tm_field'],0,2))
    if data and (data['frame'],data['field'])==(frame,field):return data
    r=run.at(frame)
    cfg=run.cfg
    pts,base,p=r['points'],r['base'],r['p']
    rot=run.axes.T
    xyz=(np.vstack((pts,run.board))+base)@rot*1000.
    bones=(np.concatenate((run.model.wrist[:,None],r['chain']),axis=1)+p)@rot*1000.
    disp=m.norm(pts-(run.equilibrium if cfg.fruit else run.rest))
    speed=m.norm(r['velocity'])
    load=np.zeros(run.N)
    load[r['i']]=r['normal']
    heat=[disp/(.020 if cfg.fruit else .025),speed/.50,load/.25][field]
    contacts=[]
    for j in np.unique(r['j']):
        mask=r['j']==j
        force=r['normal'][mask]
        if force.sum()<1.e-7:continue
        contacts.append(dict(digit=int(j//3),segment=min(15,int(j)),
          pos=np.average(xyz[r['i'][mask]],axis=0,weights=force),load=force.sum(),
          fn=r['fn'][mask].sum(0)@rot,ft=r['ft'][mask].sum(0)@rot,slip=bool(r['slip'][mask].any())))
    forces=np.bincount(run.digits[r['j']],r['normal'],minlength=6)
    status='接触' if contacts else '未接触'
    if cfg.task==0:status='惯性余振' if r['t']>=2.68 else '摇板中' if r['t']>.24 else '自重平衡'
    elif contacts:status=('握压滑动' if cfg.index==21 else '轻触滑动') if cfg.fruit else m.TASK[cfg.task]
    err=m.volume(pts,run.faces)/run.V-1.
    info=dict(name='%02d  '%(cfg.index+1)+m.title(cfg.index),status=status,time=r['t'],contacts=contacts,
        mass=cfg.mass,g=cfg.g,mounted=True,field='相对平衡形位移 · 20 mm' if field==0 and cfg.fruit else FIELDS[field],floor=0.,height=0.,
        center=xyz[:run.N].mean(0),normal=forces.sum(),friction=m.norm(r['ft']).sum(),palm=forces[5],
        speed=speed.max(),peak=disp.max()*1000.,anchor=disp[run.pin].max()*1000.,
        movement=(p[0] if cfg.fruit else base[1])*1000.,fruit=cfg.fruit)
    data=cache[1]=dict(frame=frame,field=field,info=info,xyz=xyz,soft_count=run.N,volume_error=err,
        bones=bones,heat=np.pad(np.clip(heat,0.,1.),(0,len(run.board))),added=np.clip(forces[:5]/2.,0.,1.))
    return data

def state(s):
    from . import flow,fixed
    sim=c.solver(flow,fixed)
    return display(s,sim,solve(s,sim))

def update(s,sim,roles):
    from . import flow
    if 'tm_seat' not in s:return
    cache=solve(s,sim)
    run=cache[0]
    data=display(s,sim,cache)
    sig=(data['frame'],roles['hand'].data.as_pointer(),roles['gel'].data.as_pointer())
    if sig==cache[2] or len(roles['gel'].data.vertices)!=len(data['xyz']):return
    r=run.at(data['frame'])
    flow.put(roles['gel'].data,data['xyz'],moving=True)
    if run.cfg.task:
        origin=r['p']*1000
        h=(lab.hand_mesh(sim,run,r)+origin)@run.axes.T
        flow.put(roles['hand'].data,h,moving=True)
        grav_rig.pose(roles.get('rig'),data['bones'])
        if roles.get('sleeve'):
            sleeve=table.SLEEVE+1000.*(m.pickup.CENTER-run.model.center)
            sleeve[:64,1]-=300.
            flow.put(roles['sleeve'].data,(sleeve+origin)@run.axes.T,moving=True)
    cache[2]=sig

def camera(cam,cfg):
    ax=m.orientation(cfg)
    if cfg.fruit:
        look=Vector((900.,-243.,12.))
        focus=Vector((-14.,-53.,0.))
        scale=560.
    else:
        look=Vector((900.,255.,80.))+Vector(ax[:,2])*315.
        focus=Vector(ax@np.array([0.,0.,36. if cfg.task else 12.]))+Vector((0.,-42.,0.))
        scale=409. if cfg.task else 373.
    cam.location=focus+look
    cam.rotation_euler=(-look).to_track_quat('-Z','Y').to_euler()
    cam.data.ortho_scale=scale
    cam.data.passepartout_alpha=0.

def build(ctx,idx):
    from . import flow,fixed
    cfg=m.preset(idx)
    s=palm.build(ctx)
    s.name='%02d  /  '%(idx+1)+m.title(idx)
    for k,label,lo,hi in SPECS:
        s['tm_'+k]=float(getattr(cfg,k))
        s.id_properties_ui('tm_'+k).update(min=lo,max=hi,description=label)
    s['tm_case']=idx
    s['tm_field']=0
    s.id_properties_ui('tm_field').update(min=0,max=2)
    s.frame_end=m.END
    s.render.fps=m.FPS
    s.render.resolution_x=1268
    s.render.resolution_y=822
    s.display.shading.color_type='MATERIAL'
    s.timeline_markers.clear()
    if cfg.task:s.timeline_markers.new('合手',frame=10)
    if cfg.task in (0,3,4):
        s.timeline_markers.new('开始摇板',frame=9 if not cfg.task else 31)
        s.timeline_markers.new('停板',frame=82)
    if cfg.task in (2,4,5):s.timeline_markers.new('开始滑动' if cfg.fruit else '开始重揉',frame=26)
    roles=palm.objects(s)
    hand,gel=roles['hand'],roles['gel']
    for k,col in enumerate((.46,.33)):hand.data.materials[k].diffuse_color=(col,col,col,1.)
    if cfg.task:
        faces=[[i,i-j+(j+1)%64,i-j+(j+1)%64+64,i+64] for i in range(len(table.SLEEVE)-64) for j in [i%64]]
        sleeve=flow.mesh(s,'sleeve','Wrist | Cuff',table.SLEEVE.tolist(),faces,(.097,.112,.13,1.))
        sleeve['palm620']='sleeve'
    else:hand.hide_viewport=hand.hide_render=True
    sim=c.solver(flow,fixed)
    if 'tm_seat' not in s:return
    cache=solve(s,sim)
    run=cache[0]
    gel.name='香蕉 · 两端约束' if cfg.fruit else '半球与底板 · 共边'
    mesh=gel.data
    mesh.clear_geometry()
    mesh.from_pydata(display(s,sim,cache)['xyz'].tolist(),[],run.faces.tolist()+run.side)
    mesh.materials[0].diffuse_color=(.78,.78,.78,1.)
    mat=bpy.data.materials.new('固定位置')
    mat.diffuse_color=(.17,.20,.235,1.)
    mesh.materials.append(mat)
    for face in mesh.polygons:
        face.use_smooth=face.index<len(run.faces)
        if not face.use_smooth or (cfg.fruit and np.all(run.pin[run.faces[face.index]])):face.material_index=1
    mesh.update()
    camera(s.camera,cfg)
    for a in ctx.screen.areas if ctx.screen else []:
        if a.type=='VIEW_3D':
            v=a.spaces.active
            v.overlay.show_overlays=False
            v.shading.color_type='MATERIAL'
            v.shading.show_shadows=True
            v.shading.shadow_intensity=.27
            v.shading.background_type='WORLD'
            v.region_3d.view_camera_zoom=26.
    s['tl_mount']=True
    s['tl_gravity']=True
    s.frame_set(1)
    palm.changed(s)
    if cfg.task:grav_rig.build(ctx,s,state(s)['bones'])
    return s

class TL_OT_mount(bpy.types.Operator):
    bl_idname='tlt.mount'
    bl_label='新建固定半球或香蕉实验'
    bl_options={'REGISTER','UNDO'}
    case:bpy.props.EnumProperty(name='预设',items=[(str(i),'%02d  '%(i+1)+m.title(i),'') for i in range(22)])
    def invoke(self,ctx,event):return ctx.window_manager.invoke_props_dialog(self)
    def execute(self,ctx):
        build(ctx,int(self.case))
        return {'FINISHED'}

def panel(l,s):
    if 'tm_seat' not in s:
        l.label(text='旧版网格，请新建 1.27 实验')
        return
    monitor.panel(l,s)
    cfg=config(s)
    info=state(s)['info']
    l.label(text=m.title(cfg.index))
    l.label(text='法向 %.2f N   摩擦 %.2f N'%(info['normal'],info['friction']))
    l.label(text='固定位偏移 %.4f mm'%info['anchor'])
    l.prop(s,'["tm_field"]',text='热图 0 位移 / 1 速度 / 2 法向力')
    for k,label,lo,hi in SPECS:
        if (cfg.fruit and k=='angle') or (k in ('rate','amplitude') and cfg.task not in (0,3,4)):continue
        if k=='wave_speed' and not cfg.fruit:continue
        if k=='stroke' and cfg.task not in (2,4,5):continue
        if not cfg.task and k in ('grip','friction','offset'):continue
        l.prop(s,'["tm_'+k+'"]',text=label,slider=True)
    l.label(text='角度为相对水平面安装角，参数修改后重算')
def hooks(install):
    clear()
    if install:bpy.utils.register_class(TL_OT_mount)
    else:bpy.utils.unregister_class(TL_OT_mount)

