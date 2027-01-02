"""Read-only, scene-local diagnostics for V6.20. No saved viewer geometry."""
import bpy
import numpy as np
from bpy.app.handlers import persistent
from . import cushion as c

_states={}
_handles=[]
_legacy={}
SCALE=6.6

def redraw(self,context):
    if getattr(context,'screen',None):
        for area in context.screen.areas:
            if area.type=='VIEW_3D':area.tag_redraw()

def flag(name,on=True):
    return bpy.props.BoolProperty(name=name,default=on,update=redraw)

class TLViewOptions(bpy.types.PropertyGroup):
    enabled:flag('实时受力显示')
    surface:flag('软球网格')
    skin:flag('手部网格',False)
    heat:flag('球面受压')
    bones:flag('指骨线条')
    legend:flag('状态与色标')
    contacts:flag('碰撞点')
    arrows:flag('接触力箭头')
    alpha:bpy.props.FloatProperty(name='网格浓度',min=.05,max=1.,default=.48,update=redraw)

def record(s,sim,stats,points):
    mm=sim.surface.compression_mm
    # Fixed scale, deliberately never auto-range per frame.
    heat=np.clip(mm*max(0.,stats['pressure'])/SCALE,0.,1.)
    item=dict(bones=sim.surface.chains.copy(),added=sim.added.copy(),
              heat=heat,xyz=c.world(points),stats=stats,frame=s.frame_current)
    _states[s.as_pointer()]=item
    return item

def forget(s):
    _states.pop(s.as_pointer(),None)

def state(s):
    from . import palm,flow,fixed,rupture
    if not s or not s.get('palm620'):return
    if s.get('tl_gravity'):
        from . import gravity_lab
        return gravity_lab.state(s)
    key=s.as_pointer()
    item=_states.get(key)
    if not s.get('palm620_baked'):
        if item and item['frame']==s.frame_current:return item
        # Blender may have already evaluated the saved mesh before the add-on
        # was enabled. Populate the overlay without writing to the depsgraph.
        sim=c.solver(flow,fixed)
        p,h,stats,*_=sim.evaluate(s.frame_current,*palm.cfg(s),include_hand=False)
        return record(s,sim,stats,p)
    frame=min(rupture.LAST,max(1,s.frame_current))
    if item and item['frame']==s.frame_current:return item
    amounts=s.get('tl_discharge_ml',_legacy.get(key))
    if amounts is None and frame>77:return
    loss=0. if frame<=77 else amounts[frame-2]*1000.
    sim=c.solver(flow,fixed)
    p,h,stats,*_=rupture.pose(sim,frame,float(s['palm620_force']),loss,include_hand=False)
    return record(s,sim,stats,p)

class TL_OT_inspect_old(bpy.types.Operator):
    bl_idname='tlt.recover_load'
    bl_label='计算旧版捏爆受力'
    bl_description='重新求解 1.21 破裂排水历史，仅保存在内存中'
    def execute(self,context):
        from . import flow,fixed,rupture
        s=context.scene
        t=rupture.Test(c.solver(flow,fixed),flow,s['palm620_threshold'],s['palm620_force'])
        _legacy[s.as_pointer()]=[t.step(i)[2]['out_ml'] for i in range(1,rupture.LAST+1)]
        redraw(None,context)
        return {'FINISHED'}

def panel(layout,s):
    o=s.tl_inspect
    box=layout.box()
    box.prop(o,'enabled',icon='OVERLAY',toggle=True)
    if not o.enabled:return
    for a,b in [('surface','skin'),('heat','bones')]:
        row=box.row(align=True)
        row.prop(o,a,toggle=True)
        row.prop(o,b,toggle=True)
    if o.surface or o.skin:box.prop(o,'alpha',slider=True)
    box.prop(o,'legend')
    if s.get('palm620_baked') and 'tl_discharge_ml' not in s and s.as_pointer() not in _legacy:
        box.operator('tlt.recover_load')
    if s.get('tl_gravity'):
        row=box.row(align=True)
        row.prop(o,'contacts',toggle=True)
        row.prop(o,'arrows',toggle=True)
        if s.get('tl_mount'):box.label(text='指骨为法向力，组织热图可切换')
        elif s.get('tl_wave'):box.label(text='指骨显示法向力，球面读数可切换')
        else:box.label(text='指骨为法向力，球面为接触分布')
    else:box.label(text='指骨表示加力，球面表示相对受压')
    box.label(text='蓝 → 青 → 黄 → 红，逐渐增强')

@persistent
def clear(*args):
    _states.clear()
    _legacy.clear()

def hooks(install):
    clear()
    types=(TLViewOptions,TL_OT_inspect_old)
    if install:
        for cls in types:bpy.utils.register_class(cls)
        bpy.types.Scene.tl_inspect=bpy.props.PointerProperty(type=TLViewOptions)
        if not bpy.app.background:
            from . import overlay
            for cb,stage in [(overlay.surface,'POST_VIEW'),(overlay.lines,'POST_PIXEL')]:
                _handles.append(bpy.types.SpaceView3D.draw_handler_add(cb,(),'WINDOW',stage))
    else:
        while _handles:bpy.types.SpaceView3D.draw_handler_remove(_handles.pop(),'WINDOW')
        del bpy.types.Scene.tl_inspect
        for cls in reversed(types):bpy.utils.unregister_class(cls)
    redraw(None,bpy.context)

