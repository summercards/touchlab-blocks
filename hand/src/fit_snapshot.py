"""Compare the active Grip input to the exact copy used to build Fit, read-only in the UI."""
import bpy, sys, json, hashlib
import numpy as np
from pathlib import Path
ctx=bpy.context
s=ctx.scene
bg=bpy.app.background
root=Path(__file__).resolve().parents[1] if bg else Path(base)
source=root/'backup/Before_Seat_02.blend'
baseline=root/'review/fit_source_02.json'
assert (source if bg else root/'TouchLab_Grip.blend').samefile(bpy.data.filepath)
assert s.get('tl_grip_v21') and not s.get('tl_fit_v22') and s['TL_enabled'] and len(s.objects)==40
assert s.frame_current_final==66 and ctx.mode=='OBJECT' and len(bpy.data.actions)==1
w=s.objects['TL.Skin']; r=s.objects['TL.Hand.R']; it=s.objects['TL.04 | Banana']
assert ctx.view_layer.objects.active==it and w.data.shape_keys is None and w['grip']==1 and tuple(it.location)==(920.,0.,0.)
assert w.animation_data.action_slot and w.animation_data.action==bpy.data.actions[0]

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode('utf8')).hexdigest()

def data_hash(collection,attr,n=3,typ='f'):
    a=np.empty(n*len(collection),dtype=typ)
    collection.foreach_get(attr,a)
    return hashlib.sha256(a.tobytes()).hexdigest()

def props(ob):
    return {k:v if isinstance(v,(str,bool,int,float)) else v.to_list() for k,v in ob.items() if isinstance(v,(str,bool,int,float)) or hasattr(v,'to_list')}

def attrs(obj):
    result={}
    for p in obj.bl_rna.properties:
        k=p.identifier
        if p.is_readonly or k.startswith('show_expanded'): continue
        if p.type in ('INT','FLOAT','BOOLEAN','ENUM','STRING'):
            v=getattr(obj,k)
            result[k]=list(v) if getattr(p,'is_array',False) else sorted(v) if isinstance(v,set) else v
        elif p.type=='POINTER': result[k]=getattr(getattr(obj,k,None),'name',None)
    return result

def ob_hash(o):
    d=o.data
    result=[o.type,getattr(d,'name',None),tuple(o.location),tuple(o.rotation_euler),tuple(o.scale),tuple(o.delta_location),tuple(o.delta_rotation_euler),tuple(o.delta_scale),o.hide_viewport,o.hide_render,o.hide_get(),o.select_get(),getattr(o.parent,'name',None),props(o),[attrs(m) for m in o.modifiers],[attrs(c) for c in o.constraints],sorted(c.name for c in o.users_collection)]
    if o.type=='MESH':
        result.extend((data_hash(d.vertices,'co'),data_hash(d.loops,'vertex_index',1,'i'),data_hash(d.polygons,'material_index',1,'i'),[getattr(ma,'name',None) for ma in d.materials],[(uv.name,data_hash(uv.data,'uv',2)) for uv in d.uv_layers]))
        if d.shape_keys:result.append([(k.name,k.value,data_hash(k.data,'co')) for k in d.shape_keys.key_blocks])
        if o==w:
            weights=hashlib.sha256()
            for v in d.vertices:weights.update(str([(g.group,g.weight) for g in v.groups]).encode())
            result.extend((weights.hexdigest(),[g.name for g in o.vertex_groups]))
    return digest(result)

def material_hash(ma):
    vals=[tuple(ma.diffuse_color),ma.roughness,ma.metallic,ma.use_nodes]
    if ma.node_tree:
        for n in ma.node_tree.nodes:
            vals.append([n.name,n.type,tuple(n.location),n.mute,[(v.name,str(v.default_value) if isinstance(v.default_value,(str,int,float)) else list(v.default_value) if hasattr(v.default_value,'__len__') else getattr(v.default_value,'name',None)) for v in (*n.inputs,*n.outputs) if hasattr(v,'default_value')]])
        vals.append([(e.from_node.name,e.from_socket.identifier,e.to_node.name,e.to_socket.identifier) for e in ma.node_tree.links])
    return digest(vals)

act=w.animation_data.action
checks={o.name:ob_hash(o) for o in s.objects}
checks[':scene']=digest([s.name,s.frame_start,s.frame_end,s.frame_current_final,s.render.fps,s.render.fps_base,s.unit_settings.scale_length,[(tm.name,tm.frame) for tm in s.timeline_markers],{k:v for k,v in props(s).items() if k.lower().startswith('tl')},sorted(bpy.data.objects.keys()),sorted(bpy.data.collections.keys())])
checks[':animation']=digest([act.name,w.animation_data.action_slot.identifier,[(fc.data_path,fc.array_index,fc.extrapolation,fc.mute,[(tuple(k.co),tuple(k.handle_left),tuple(k.handle_right),k.handle_left_type,k.handle_right_type,k.interpolation,k.easing) for k in fc.keyframe_points],[attrs(mod) for mod in fc.modifiers]) for fc in act.fcurves]])
checks[':rig']=digest([(b.name,tuple(b.bone.head_local),tuple(b.bone.tail_local),list(np.array(b.bone.matrix_local).ravel()),tuple(b.location),tuple(b.rotation_euler),tuple(b.scale),[attrs(c) for c in b.constraints]) for b in r.pose.bones])
checks[':texts']=digest({t.name:t.as_string() for t in bpy.data.texts})
checks[':materials']=digest({ma.name:material_hash(ma) for ma in bpy.data.materials})
checks[':source']=hashlib.sha256(source.read_bytes()).hexdigest()
if bg:
    baseline.write_text(json.dumps(checks,ensure_ascii=False,indent=2),'utf8')
    print('Backup capture:',digest(checks),len(checks),'checks',len(act.fcurves),'inputs')
else:
    assert not ctx.screen.is_animation_playing and getattr(bpy.types,'blendermcp_server',None)
    plug=sys.modules['_touchlab_grip_session']
    assert not plug._error and bpy.app.timers.is_registered(plug._time_step) and hasattr(bpy.types,'TLL_PT_live')
    area=max((a for a in ctx.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width)
    v=area.spaces.active.region_3d
    print('Current:',digest(checks),s.frame_current,ctx.view_layer.objects.active.name,'dirty',bpy.data.is_dirty,'view',v.view_perspective,tuple(v.view_location),tuple(v.view_rotation),v.view_distance)
    ref=json.loads(baseline.read_text('utf8'))
    diff=sorted(k for k in set(ref)|set(checks) if ref.get(k)!=checks.get(k))
    print('Changed input groups:',diff)
    assert not diff,'User data changed since source capture: keep this session.'
    assert v.view_perspective=='ORTHO' and np.allclose(v.view_location,(872.,0.,124.)) and abs(v.view_distance-567.360046)<.01 and np.allclose(v.view_rotation,(-.955778539,-.293228388,.006588519,.021474648),atol=1.e-6),'View changed since the second capture.'
    print('Grip state matches source; replacement is guarded.')
