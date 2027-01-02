"""Independent live V6.20 grip scene. Never update existing demos."""
import bpy,numpy as np
from mathutils import Vector
from bpy.app.handlers import persistent
from . import cushion as c,clay_cycle,monitor

_cache={}
_busy=False
PROPS=(('palm620_force','握力',1.,0.,1.),('palm620_roll','指缝鼓出',1.,0.,1.65),
       *(('palm620_d%d'%i,name,1.,0.,1.) for i,name in enumerate(c.NAMES)))

def cfg(s):
    f,roll,*weights=[float(s[k]) for k,*_ in PROPS]
    return f,bool(s['palm620_manual']),roll,tuple(weights)

def objects(s):
    return {o.get('palm620'):o for o in s.objects if o.get('palm620')}

def studio(s):
    s.world=bpy.data.worlds.new('Grip Studio')
    s.world.color=(.024,.030,.043)
    s.render.engine='BLENDER_WORKBENCH'
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.compression=10
    s.render.resolution_percentage=100
    s.render.resolution_x=1080
    s.render.resolution_y=1080
    s.render.fps=24
    s.display.render_aa='16'
    sh=s.display.shading
    sh.color_type='VERTEX'
    sh.background_type='WORLD'
    sh.show_cavity=True
    sh.cavity_type='WORLD'
    s.display.matcap_ssao_distance=9.
    s.display.matcap_ssao_samples=24
    s.view_settings.view_transform='Standard'
    s.view_settings.look='None'
    s.view_settings.exposure=.45
    s.unit_settings.system='METRIC'
    s.unit_settings.scale_length=.001

def paint(obj,colors):
    attrs=obj.data.color_attributes
    layer=attrs.get('TouchLab')
    if layer is None:
        layer=attrs.new(name='TouchLab',type='FLOAT_COLOR',domain='POINT')
        attrs.active_color=layer
    layer.data.foreach_set('color',np.ascontiguousarray(colors,'f').ravel())
    obj.data.update()

def color_gel(obj,sim):
    ao=sim.surface.occlusion
    color=np.tile([1.26,.217,.41,1.],(len(ao),1))
    color[:,:3]*=1.-.44*ao[:,None]
    paint(obj,color)

def build(context):
    from . import flow,fixed
    sim=c.solver(flow,fixed)
    scene=bpy.data.scenes.new('Tissue  /  V6.20 掌中握压')
    context.window.scene=scene
    studio(scene)
    scene.render.use_lock_interface=True
    scene.frame_start=1
    scene.frame_end=len(sim.surface.age)
    scene['palm620_manual']=False
    for key,label,value,low,high in PROPS:
        scene[key]=value
        scene.id_properties_ui(key).update(min=low,max=high,description=label)
    pos,hand,stats,*_=sim.evaluate(1)
    def mesh(role,name,points,faces,color):
        o=flow.mesh(scene,role,name,c.world(points).tolist(),faces.tolist(),color)
        o['palm620']=role
        o.hide_select=False
        return o
    gel=mesh('gel','Tissue | Palm 6.20',pos,sim.surface.faces,(1.,.212,.422,1.))
    gel.data.materials[0].roughness=.31
    hand=mesh('hand','Fixed | Hand.R',hand,sim.top.faces,(1.,.74,.55,1.))
    joint=np.zeros(len(hand.data.vertices),bool)
    for layers in sim.layers:
        for layer in layers:joint[layer[9][:23*32]]=True
    ceramic=bpy.data.materials.new('Joints')
    ceramic.diffuse_color=(.56,.30,.208,1.)
    hand.data.materials.append(ceramic)
    hand.data.polygons.foreach_set('material_index',joint[sim.top.faces[:,0]].astype(np.int32))
    tint=np.where(joint[:,None],np.array([.52,.285,.19,1.]),np.array([1.,.73,.54,1.]))
    paint(hand,tint)
    color_gel(gel,sim)
    camera=flow.object_for(scene,'palm_camera','Palm | Inspection',bpy.data.cameras.new('Palm Camera'))
    scene.camera=camera
    camera.location=(0.,-380.,710.)
    camera.rotation_euler=(Vector((0.,0.,8.))-camera.location).to_track_quat('-Z','Y').to_euler()
    camera.data.type='ORTHO'
    camera.data.ortho_scale=231.
    camera.data.clip_start=50.
    camera.data.clip_end=5000.
    for key,t in [('慢握',1),('第一次握紧',10),('保持接触',23),('持续加力',42),('最大握压',60),('爆裂前回力',76)]:
        scene.timeline_markers.new(key,frame=t)
    scene['palm620']=True
    for a in context.screen.areas if context.screen else []:
        if a.type=='VIEW_3D':
            v=a.spaces.active
            v.shading.color_type='VERTEX'
            v.shading.show_cavity=True
            v.shading.cavity_type='WORLD'
            v.clip_start=1.
            v.clip_end=5000.
            v.region_3d.view_perspective='CAMERA'
    scene.frame_set(1)
    changed(scene)
    return scene

@persistent
def clear(*args):
    _cache.clear()
    monitor.clear()
    from . import gravity_lab
    gravity_lab.clear()

@persistent
def changed(s,dg=None):
    global _busy
    if _busy or not s or not s.get('palm620') or s.get('palm620_baked'):return
    from . import flow,fixed
    roles=objects(s)
    if not all(k in roles for k in ('hand','gel')):return
    hand,gel=roles['hand'],roles['gel']
    if any(o.mode!='OBJECT' or o.data.users!=1 or o.data.shape_keys for o in (hand,gel)):return
    sim=c.solver(flow,fixed)
    if (not s.get('tl_mount') and len(gel.data.vertices)!=len(sim.surface.direction)) or len(hand.data.vertices)!=len(sim.hand):return
    args=cfg(s)
    key=s.as_pointer()
    sig=(s.frame_current,args,hand.data.as_pointer(),gel.data.as_pointer())
    if not s.get('tl_gravity') and key in _cache and sig==_cache[key][0]:return
    _busy=True
    try:
        if s.get('tl_gravity'):
            from . import gravity_lab
            gravity_lab.update(s,sim,roles)
            return
        points,h,stats,*_=sim.evaluate(s.frame_current,*args)
        flow.put(hand.data,c.world(h),moving=True)
        flow.put(gel.data,c.world(points),moving=True)
        color_gel(gel,sim)
        monitor.record(s,sim,stats,points)
        _cache[key]=(sig,stats)
    finally:_busy=False

class TLT_OT_palm620(bpy.types.Operator):
    bl_idname='tlt.palm620'
    bl_label='新建 V6.20 掌中握压'
    bl_options={'REGISTER','UNDO'}
    def execute(self,context):
        build(context)
        return {'FINISHED'}

def panel(layout,scene):
    monitor.panel(layout,scene)
    layout.label(text='V6.20   双段握压')
    if scene.get('palm620_baked'):
        layout.label(text='原生动画 · 新建场景可实时调节')
        layout.label(text='峰值指令 %.0f%%  阈值 %.3f'%(100*scene['palm620_force'],scene['palm620_threshold']))
        return
    layout.label(text='0 保持包裹，1 最大加力')
    layout.prop(scene,'["palm620_manual"]',text='手动控制握力')
    for key,label,*_ in PROPS:
        layout.prop(scene,'["'+key+'"]',text=label,slider=True)
    if scene.as_pointer() in _cache:
        _,stats=_cache[scene.as_pointer()]
        layout.label(text='握压 %.1f%%    横宽 %.1f mm'%(100*stats['effort'],stats['span_mm']))
        layout.label(text='体积误差 %.5f%%'%(100*stats['error']))

def hooks(install):
    clear()
    monitor.hooks(install)
    c.solver.cache_clear()
    if install:bpy.utils.register_class(TLT_OT_palm620)
    for attr,fn in [('frame_change_post',changed),('depsgraph_update_post',changed),
                    ('load_pre',clear),('undo_pre',clear),('redo_pre',clear)]:
        events=getattr(bpy.app.handlers,attr)
        if install and fn not in events:events.append(fn)
        if not install and fn in events:events.remove(fn)
    if not install:bpy.utils.unregister_class(TLT_OT_palm620)

