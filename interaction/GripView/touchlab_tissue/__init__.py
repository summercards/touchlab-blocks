bl_info={'name':'TouchLab Tissue | 重力与抓握碰撞','author':'TouchLab','version':(1,26,0),'blender':(4,5,0),'category':'Physics','location':'3D View > N > Tissue','description':'掌中握压实时网格、指骨与受压热图，灰模揉压、果冻与流体'}
import bpy, sys
import numpy as np
from . import clay_cycle, dome, jelly_finish, squeeze, jelly_face, pair, strawberry
from . import handbridge, tissue_solver, jelly_bridge, palm, rupture, gravity_lab, pickup_lab, wave_lab, mesh_impact, mount_lab

flow=fixed=None
_owned=[]
_orig=None
PARAMS=(('tissue_creep',.48,.0,.85,'慢层形变比例'),('tissue_relax',.32,.06,.9,'慢层回弹时间（秒）'),('tissue_bulge',.84,0.,1.,'邻近组织代偿隆起'),('tissue_stiff',.38,0.,1.,'大变形时的非线性增硬'),('tissue_traction',.85,0.,1.,'接触面跟随手的横移幅度，湿润时减弱'),('tissue_jelly',.32,0.,1.,'边长与体积约束在接触面中的比例'))
def configure(s,enabled=True):
    s['tissue_enabled']=enabled
    s['flow_fixed_hand']=True
    s['flow_fixed_weight']=.8
    s.id_properties_ui('flow_fixed_weight').update(min=0.,max=1.)
    for k,initial,lo,hi,desc in PARAMS:
        flow.prop(s,k,initial,lo,hi,desc)
    s.update_tag()

def settings(s):
    return tuple(min(high,max(low,float(s.get(k,d)))) for k,d,low,high,_ in PARAMS)

def _compress(field,pos,B,force,op,dt):
    if not getattr(field.soft,'tissue_guard',False):
        return _orig[4](field,pos,B,force,op,dt)
    tissue_solver.compress(flow,field,dt)

def _palm(field,pos,B,force,dt):
    if getattr(field.soft,'tissue_guard',False):
        force=float(field.soft.tissue_load[5])
    return _orig[5](field,pos,B,force,dt)

def _restore(s,data):
    field=_orig[6](s,data)
    if getattr(field.soft,'dome_enabled',False):
        field.grip_effort=getattr(field.soft,'grip_effort',0.)
        field.soft.contact_roof=dome.contact_roof(flow.SPHERE-field.soft.dent)
    if field.soft and s.get('tissue_enabled'):
        # Flow restores squeeze values, but the derived finger geometry must
        # be rebuilt before the first pressure sample on the next frame.
        tissue_solver.restore_pads(flow,field)
        field.contact_key.data.foreach_get('co',field.output.ravel())
    return field

def _surface(soft,x,y):
    if not getattr(soft,'dome_enabled',False):
        return _orig[9](soft,x,y)
    # The load-bearing shoulder can extend past the original 75 mm disk.
    if not hasattr(soft,'contact_roof'):
        soft.contact_roof=dome.contact_roof(flow.SPHERE-soft.dent)
    return flow.sample(soft.contact_roof,x,y,-10000.)

def _floor(field,x,y):
    floor=_orig[3](field,x,y)
    if getattr(field.soft,'dome_enabled',False):
        floor=np.where(x*x+y*y<=getattr(field.soft,'foot_radius',75.)**2,np.maximum(floor,75.15),floor)
        if getattr(field.soft,'_thumb_clear',False):floor+=.62
    if field.soft is not None and getattr(field.soft,'tissue_guard',False) and not field.hand_up:
        # Keep interpolated triangles clear between fingertip sample points.
        return floor+.16
    return floor

def _signature(s,o):
    sig=_orig[1](s,o)
    if not s.get('tissue_enabled'):return sig
    return (*sig,True,113,bool(s.get('jelly_face')),float(s.get('jelly_bounce',0.)),float(s.get('jelly_angle',0.)),float(s.get('jelly_react',0.)),float(s.get('dome_foot',75.)),float(s.get('tissue_drive',0)),float(s.get('tissue_push',0.)),float(s.get('tissue_stroke',0.)),*settings(s),bool(s.get('tissue_dome')),float(s.get('dome_weight',1.)),float(s.get('dome_follow',.94)),float(s.get('tissue_surround',1.)),float(s.get('tissue_resistance',1.)),float(s.get('tissue_transition',.90)),float(s.get('tissue_spread',.85)))

def _tick(soft,field,dt):
    # Only enabled tissue objects use the compliant contact model.
    s=soft.ball.users_scene[0] if len(soft.ball.users_scene)==1 else None
    soft.tissue_guard=bool(s and s.get('tissue_enabled'))
    if not soft.tissue_guard:
        return _orig[0](soft,field,dt)
    for spec in PARAMS[-2:]:
        if spec[0] not in s:flow.prop(s,*spec)
    if s.get('tissue_dome') and 'tissue_resistance' not in s:
        flow.prop(s,'tissue_resistance',1.,0.,1.,'多点受力反馈权重')
    if s.get('tissue_dome') and 'tissue_surround' not in s:
        flow.prop(s,'tissue_surround',1.,0.,1.,'让指腹挤开的组织优先向接触边缘移动')
    if s.get('tissue_dome'):
        if 'tissue_transition' not in s:
            flow.prop(s,'tissue_transition',.90,0.,1.,'控制指腹边缘到自由表面的圆滑程度')
        if 'tissue_spread' not in s:
            flow.prop(s,'tissue_spread',.85,0.,1.,'越大越向远处摊开，深压时影响更明显')
    dome.start(flow,soft,field,s,dt)
    tissue_solver.update(flow,soft,field,dt,settings(s))
    if soft.dome_enabled and s.get('jelly_face'):jelly_face.reaction(flow,soft,field,dt,s)

def _digit(field,i,pos,B,p,a,d,yaw):
    if getattr(field,'grip_effort',0.)>0. and getattr(field.soft,'dome_enabled',False):
        from . import grasp
        return grasp.seat(flow,field,i,pos,B,a,yaw)
    # Reject virtual loads caused by a free curl that the knuckle or another
    # digit has already arrested. Test the uncompressed pad at its final pose.
    e=field.soft
    if getattr(e,'tissue_guard',False) and (field.squeeze[i] or e.tissue_load[i]):
        q=flow.finger_xyz(field.rest_parts[i],pos,B,-a,yaw)
        gap=float((q[:,2]-e.surface(*q[:,:2].T)).min())
        if gap>.85:
            e.tissue_load[i]=0.
            field.squeeze[i]=0.
            field.cushions[i][0].value=0.
            tissue_solver.set_pad(flow,field,i,0.)
    old=field.squeeze[i]
    if i==4 and getattr(e,'dome_enabled',False):
        e._thumb_clear=True
    try:point,gap=_orig[7](field,i,pos,B,p,a,d,yaw)
    finally:
        if e:e._thumb_clear=False
    if (getattr(e,'dome_enabled',False) and (e.dome_follow>1. or getattr(e,'surround',0.)>0.)
            and field.digit_skin is not None):
        # At larger shear, the crown can rise between a pair of finger
        # vertices. Project the interior too, in the same phalanx basis.
        q,clearance=field.digit_skin
        part=field.parts[i]
        if not hasattr(field,'_digit_faces'):
            mesh=field.o['hand'].data
            ids=np.empty(len(mesh.loop_triangles)*3,dtype=np.int32)
            mesh.loop_triangles.foreach_get('vertices',ids)
            field._digit_faces=[]
            for seg in field.parts:
                lut=np.full(len(mesh.vertices),-1,dtype=np.int32)
                lut[seg[9]]=np.arange(len(seg[9]))
                t=lut[ids.reshape(-1,3)]
                field._digit_faces.append(t[t.min(axis=1)>=0])
        t=field._digit_faces[i]
        t=t[clearance[t].min(axis=1)<5.]
        if len(t):
            pts=q[t]
            probes=np.concatenate((pts.mean(axis=1,keepdims=True),.5*(pts+np.roll(pts,1,axis=1))),axis=1)
            x,y,z=probes.reshape(-1,3).T
            need=(field.hand_floor(x,y)+.18-z).reshape(-1,4).max(axis=1)
            if need.max()>0.:
                lift=np.zeros(len(q))
                np.maximum.at(lift,t,need[:,None])
                j=int(np.argmin(((q-point)**2).sum(axis=1)))
                rest=part[1]
                row=(B@rest@flow.rot_z(yaw))[2]
                ang=-np.cumsum(a)
                cs,sn=np.cos(ang),np.sin(ang)
                basis=np.column_stack((np.full(3,row[0]),row[1]*cs+row[2]*sn,-row[1]*sn+row[2]*cs))@rest.T
                field.output[part[9]]+=lift[:,None]*basis[field.phalanx[i]]
                q[:,2]+=lift
                clearance+=lift
                field.clearances[i]=float(clearance.min())
                field.fit_mm=max(field.fit_mm,float(lift.max()))
                point,gap=q[j].copy(),float(clearance[j])
    if getattr(e,'dome_enabled',False):squeeze.shares(e)
    return point,gap

def _heel(field,pos,B):
    e=field.soft
    if getattr(e,'tissue_guard',False) and (field.palm_press or e.tissue_load[5]):
        q=field.palm_rest[field.bottom]@B.T+pos
        if float((q[:,2]-e.surface(*q[:,:2].T)).min())>3.2:
            field.palm=field.palm_rest
            field.palm_key.value=field.palm_press=e.tissue_load[5]=0.
    result=_orig[8](field,pos,B)
    if getattr(e,'dome_enabled',False) and field.palm_nodes:
        # Palm triangles can bridge a rising shoulder even when all three
        # vertices are clear. Also seat their edge midpoints and centroids.
        if not hasattr(field,'_dome_facets'):
            m=field.o['hand'].data
            t=np.empty(len(m.loop_triangles)*3,dtype=np.int32)
            m.loop_triangles.foreach_get('vertices',t)
            t=t.reshape(-1,3)
            field._dome_facets=t[np.max(t,axis=1)<len(field.palm)]
        t=field._dome_facets
        p=field.palm@B.T+pos
        t=t[p[t,2].min(axis=1)<162.]
        if len(t):
            pts=p[t]
            probes=np.concatenate([pts.mean(axis=1,keepdims=True),.5*(pts+np.roll(pts,1,axis=1))],axis=1)
            x,y,z=probes.reshape(-1,3).T
            needed=(field.hand_floor(x,y)+.135-z).reshape(-1,4).max(axis=1)
            if needed.max()>0.:
                lift=np.zeros(len(p))
                np.maximum.at(lift,t,needed[:,None])
                field.palm=field.palm+lift[:,None]*B[2]
                field.output[:len(p)]+=lift[:,None]*B[2]
    return result

class TLT_OT_dome(bpy.types.Operator):
    bl_idname='tlt.dome'
    bl_label='新建固定半球'
    bl_options={'REGISTER','UNDO'}
    def execute(self,context):
        if bpy.ops.flowball.create()!={'FINISHED'}:return {'CANCELLED'}
        s=context.scene
        configure(s)
        dome.setup(flow,s)
        strawberry.apply(flow,s)
        flow.reset(s)
        return {'FINISHED'}

class TLT_OT_enable(bpy.types.Operator):
    bl_idname='tlt.enable'
    bl_label='启用软组织联动'
    bl_options={'REGISTER','UNDO'}
    def execute(self,context):
        s=context.scene
        if not s.get('ballflow_ready') or s.get('flow_external'):
            bpy.ops.flowball.create()
            s=context.scene
        if 'tissue_enabled' not in s:configure(s)
        else:s['tissue_enabled']=not s['tissue_enabled']
        flow.rebuild(s)
        return {'FINISHED'}

class TLT_OT_material(bpy.types.Operator):
    bl_idname='tlt.material'
    bl_label='切换球体求解方式'
    bl_options={'REGISTER','UNDO'}
    weight:bpy.props.FloatProperty(default=.32,min=0.,max=1.)
    def execute(self,context):
        s=context.scene
        s['tissue_jelly']=float(self.weight)
        s.update_tag()
        flow.rebuild(s)
        return {'FINISHED'}

class TLT_OT_profile(bpy.types.Operator):
    bl_idname='tlt.profile'
    bl_label='应用软组织预设'
    bl_options={'REGISTER','UNDO'}
    style:bpy.props.IntProperty(min=0,max=2)
    def execute(self,context):
        s=context.scene
        if not s.get('tissue_dome'):return {'CANCELLED'}
        dome.apply(flow,s,self.style)
        flow.rebuild(s)
        return {'FINISHED'}

class TLT_OT_jelly(bpy.types.Operator):
    bl_idname='tlt.jelly'
    bl_label='添加果冻表情'
    bl_options={'REGISTER','UNDO'}
    def execute(self,context):
        s=context.scene
        if not s.get('tissue_dome'):return {'CANCELLED'}
        jelly_face.setup(flow,s)
        flow.rebuild(s)
        return {'FINISHED'}

class TLT_OT_strawberry(bpy.types.Operator):
    bl_idname='tlt.strawberry'
    bl_label='应用草莓粉透光凝胶'
    bl_description='仅替换当前场景的果冻和表情材质，保留动作与求解参数'
    bl_options={'REGISTER','UNDO'}
    def execute(self,context):
        if not strawberry.apply(flow,context.scene):
            self.report({'WARNING'}, '请切换到半球场景')
            return {'CANCELLED'}
        return {'FINISHED'}

class TLT_PT_live(bpy.types.Panel):
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='Tissue'
    bl_label='TouchLab   /   软组织交互'
    def draw(self,context):
        s=context.scene;l=self.layout
        l.operator('tlt.mount',icon='HAND')
        if s.get('tl_mount'):return mount_lab.panel(l,s)
        l.operator('tlt.wave_ball',icon='PHYSICS')
        mesh_impact.panel(l,s)
        if s.get('tl_wave'):return wave_lab.panel(l,s)
        l.operator('tlt.table_pickup',icon='HAND')
        if s.get('tl_pickup'):return pickup_lab.panel(l,s)
        l.operator('tlt.gravity_lab',icon='PHYSICS')
        if s.get('tl_gravity'):return gravity_lab.panel(l,s)
        l.operator('tlt.palm620',icon='HAND')
        if s.get('palm620'):
            l.operator('tlt.crush620')
            return palm.panel(l,s)
        l.operator('tlt.grip_lab',icon='HAND')
        l.operator('tlt.clay_cycle')
        l.operator('tlt.inverted_dome')
        if s.get('tl_clay_scene') or s.get('jelly_pair') or s.get('tissue_dome'):
            l.operator('tlt.clay_material')
            if s.get('tl_clay_scene'):
                l.operator('tlt.strawberry')
                return clay_cycle.panel(l,s)
            l.operator('tlt.strawberry',icon='MATERIAL')
        if s.get("jelly_pair"):return pair.panel(l,s)
        if not s.get('tissue_dome'):l.operator('tlt.dome',icon='MESH_UVSPHERE')
        if not s.get('ballflow_ready'):
            l.operator('tlt.enable',text='新建软组织与水流实验台')
            return
        v=flow._states.get(s.as_pointer())
        k=int(s.get('trio_id',0))
        if s.get('tissue_dome'):
            l.label(text='固定半球  /  重力与弹性',icon='MOD_PHYSICS')
            if s.get('jelly_face') and jelly_face.find(flow.roles(s)['ball']):
                box=l.box()
                if v and v.soft:box.label(text='果冻表情    '+jelly_face.mood_name(v.soft),icon='FUND')
                for key,name in (('jelly_bounce','反馈弹性'),('jelly_angle','五官方向'),('jelly_react','表情幅度')):
                    box.prop(s,'["'+key+'"]',text=name,slider=True)
            else:l.operator('tlt.jelly')
            row=l.row(align=True)
            for i,label in ((2,'超柔'),(0,'柔软'),(1,'厚实')):
                active=all(abs(s.get(k,-1.)-d)<1.e-5 for k,d in zip(dome.PRESET_KEYS,dome.PRESETS[i]))
                row.operator('tlt.profile',text=label,depress=active).style=i
            if 'tissue_push' in s:l.prop(s,'["tissue_push"]',text='横向冲量速度 mm/s',slider=True)
            if 'tissue_stroke' in s:l.prop(s,'["tissue_stroke"]',text='底面振幅 mm',slider=True)
            if 'tissue_resistance' in s:l.prop(s,'["tissue_resistance"]',text='反馈权重',slider=True)
            if 'tissue_transition' in s:l.prop(s,'["tissue_transition"]',text='压痕圆滑',slider=True)
            if 'tissue_spread' in s:l.prop(s,'["tissue_spread"]',text='外扩范围',slider=True)
            if 'tissue_surround' in s:l.prop(s,'["tissue_surround"]',text='局部挤出',slider=True)
            if 'dome_follow' in s:l.prop(s,'["dome_follow"]',text='深层跟随',slider=True)
            if 'dome_foot' in s:l.prop(s,'["dome_foot"]',text='底面半径 mm',slider=True)
            l.prop(s,'["dome_weight"]',text='自重系数',slider=True)
        elif s.get('tissue_study'):
            l.label(text='指腹 · 掌压 · 横向揉动',icon='HAND')
        elif k in (1,2,3):
            l.label(text=('','01    水流冲击与触压','02    掌心拦流','03    碗中掬水')[k],icon='MOD_FLUIDSIM')
            marks=[m for m in s.timeline_markers if m.frame<=s.frame_current]
            if marks:l.label(text=max(marks,key=lambda m:m.frame).name,icon='TIME')
        if not v:return
        soft=v.soft
        if soft:
            if not s.get('tissue_dome'):l.operator('tlt.enable',text='关闭软组织' if s.get('tissue_enabled') else '启用软组织')
            if s.get('tissue_enabled'):
                box=l.box();box.label(text='软组织  +  果冻约束')
                row=box.row(align=True)
                for x,name in ((0.,'软组织'),(.32,'混合'),(1.,'果冻')):
                    row.operator('tlt.material',text=name,depress=abs(s.get('tissue_jelly',.32)-x)<.001).weight=x
                if 'tissue_jelly' in s:box.prop(s,'["tissue_jelly"]',text='果冻比例',slider=True)
                for key,label in [('ball_soft','柔软度'),('ball_damp','阻尼'),('tissue_creep','慢层比例'),('tissue_relax','回弹时间  s'),('tissue_bulge','周边隆起'),('tissue_stiff','压缩增硬'),('tissue_traction','横向牵拉')]:
                    if key not in s:continue
                    box.prop(s,'["'+key+'"]',text=label,slider=True)
                if s.get('tissue_dome'):
                    box.label(text='顶部横移   %.2f mm'%getattr(soft,'dome_motion',0.))
                    box.label(text='静态沉降   %.2f mm'%getattr(soft,'dome_reference',0.))
                    box.label(text='受力下陷   %.2f mm'%getattr(soft,'dome_peak',0.))
                else:box.label(text='最大下陷   %.2f mm'%soft.peak)
                if s.get('tissue_dome'):
                    if hasattr(soft,'load_share') and soft.load_share.max()>0.:
                        idx=int(soft.load_share.argmax())
                        box.label(text='主要承力   %s  %.0f%%'%(('食指','中指','无名指','小指','拇指','掌心')[idx],100.*soft.load_share[idx]))
                    box.label(text='分配体积   %.2f mL'%getattr(soft,'local_volume',0.))
                else:box.label(text='局部隆起   %.2f mm'%getattr(soft,'tissue_crest',0.))
                box.label(text='表层横移   %.2f mm'%getattr(soft,'tissue_drag',0.))
                box.label(text='指腹压缩   %.0f%%'%(100.*max(v.squeeze)))
        w=v.o['wrist'];box=l.box();box.label(text='手部接触   /   Hand',icon='HAND')
        box.prop(w,'["force"]',text='施力',slider=True)
        if s.get('tissue_dome'):
            box.prop(w,'["grip"]',text='抓紧程度',slider=True)
            box.label(text='有效握力   %.0f%%'%(100.*getattr(v,'grip_effort',0.)))
            box.label(text='手掌上移   %.2f mm'%v.o['rig'].pose.bones['Palm.R'].location.length)
        box.prop(w,'["cup"]',text='收掌',slider=True)
        if soft and 'flow_fixed_weight' in s:
            box.prop(s,'["flow_fixed_weight"]',text='Fixed 贴合',slider=True)
        box.label(text='掌中水量   %.2f mL'%(v.basin/1000.))
        box.label(text='指缝回落   %.2f mL'%(v.gap_landed/1000.))
        box=l.box();box.label(text='液体   /   Flow',icon='MOD_FLUIDSIM')
        if soft:box.prop(v.o['tube'],'["pressure"]',text='水流压力',slider=True)
        box.label(text='碗中   %.1f mL'%(v.h.sum()/1000.) if not soft else '累计喷出   %.1f mL'%(v.total/1000.))
        box.label(text='空中   %.2f mL'%(v.jet.volume/1000.))
        box.prop(s,'["flow_gravity"]',text='重力  m/s²',slider=True)
        box.prop(s,'["flow_mu"]',text='黏度',slider=True)
        l.operator('flowball.action',text='从起点重算').code='rebuild'

@bpy.app.handlers.persistent
def _dome_frame(s,dg=None):
    """A newly switched scene can still hold the previous frame's keyed pose."""
    if (not s.get('tissue_dome') or not s.get('trio_id') or not s.get('flow_enabled')
            or flow._lock or flow._undoing or s.as_pointer() in flow._rendering):
        return
    prev=flow._states.get(s.as_pointer())
    frame=s.frame_current
    if prev and prev.frame in (frame,frame-1):
        return
    # Only evaluate channels already keyed in the lab. Paused edits, live
    # scenes and consecutive playback stay under normal Blender control.
    try:
        refs=flow._input_refs(s)
        tracks=tuple(flow._curves(s,refs))
        flow._sample(tracks,frame+s.frame_subframe)
    except (KeyError,ValueError,ReferenceError,RuntimeError,AttributeError) as exc:
        flow._errors[s.as_pointer()]=str(exc)

def dependency(name):
    import importlib
    m=sys.modules.get(name)
    if m is None or not any(fn in getattr(bpy.app.handlers,name) for name,fn in (getattr(m,'_hooks',None) or getattr(m,'hooks',()))):
        m=importlib.import_module('.'+name,__package__)
        m.register()
        _owned.append(m)
    return m

def register():
    global flow,fixed,_orig
    if _orig is not None:return
    fixed=dependency('touchlab_fixed')
    flow=dependency('touchlab_flow_ball')
    handbridge.install(flow,fixed)
    _orig=flow.Elastic.tick,flow.signature,flow._SOFT,flow.Field.hand_floor,flow.Field.compress_pads,flow.Field.palm_soften,flow._restore_state,flow.Field.digit_fit,flow.Field.palm_fit,flow.Elastic.surface
    flow.Elastic.surface=_surface
    flow._restore_state=_restore
    flow.Field.digit_fit=_digit
    flow.Field.palm_fit=_heel
    flow.Field.compress_pads=_compress
    flow.Field.palm_soften=_palm
    flow.Field.hand_floor=_floor
    flow._SOFT=[*flow._SOFT,*tissue_solver.STATE,*jelly_bridge.STATE,*dome.STATE,*jelly_face.STATE]
    flow.Elastic.tick=_tick
    flow.signature=_signature
    clay_cycle.hooks(True)
    palm.hooks(True)
    gravity_lab.hooks(True)
    pickup_lab.hooks(True)
    wave_lab.hooks(True)
    mount_lab.hooks(True)
    mesh_impact.hooks(True)
    bpy.utils.register_class(rupture.TLT_OT_crush620)
    for cls in clay_cycle.classes:bpy.utils.register_class(cls)
    pair.hooks(True)
    bpy.app.handlers.frame_change_pre.append(_dome_frame)
    for cls in (TLT_OT_dome,TLT_OT_enable,TLT_OT_material,TLT_OT_jelly,TLT_OT_profile,TLT_OT_strawberry,TLT_PT_live):bpy.utils.register_class(cls)

def unregister():
    global _orig
    if _orig is None:return
    bpy.utils.unregister_class(rupture.TLT_OT_crush620)
    mesh_impact.hooks(False)
    mount_lab.hooks(False)
    wave_lab.hooks(False)
    pickup_lab.hooks(False)
    gravity_lab.hooks(False)
    palm.hooks(False)
    clay_cycle.hooks(False)
    for cls in reversed(clay_cycle.classes):bpy.utils.unregister_class(cls)
    pair.hooks(False)
    if _dome_frame in bpy.app.handlers.frame_change_pre:bpy.app.handlers.frame_change_pre.remove(_dome_frame)
    for cls in (TLT_PT_live,TLT_OT_strawberry,TLT_OT_profile,TLT_OT_jelly,TLT_OT_material,TLT_OT_enable,TLT_OT_dome):bpy.utils.unregister_class(cls)
    flow.Elastic.tick,flow.signature,flow._SOFT,flow.Field.hand_floor,flow.Field.compress_pads,flow.Field.palm_soften,flow._restore_state,flow.Field.digit_fit,flow.Field.palm_fit,flow.Elastic.surface=_orig
    handbridge.uninstall(flow)
    _orig=None
    while _owned:_owned.pop().unregister()
