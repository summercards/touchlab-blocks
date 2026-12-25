"""Exercise paused interaction once, and restore the exact inputs before returning control."""
from pathlib import Path
import bpy,sys,json,hashlib
import numpy as np
from mathutils.bvhtree import BVHTree
root=Path(base); ctx=bpy.context; s=ctx.scene; m=sys.modules['_touchlab_fit_session']
assert not bpy.app.background and (root/'TouchLab_Fit.blend').samefile(bpy.data.filepath) and s.get(m.MARK)
assert (root/'backup/Before_Seat_03.blend').stat().st_size>5_000_000
w=s.objects[m.SKIN];it=s.objects[m.FRUIT];r=s.objects[m.RIG];keys=w.data.shape_keys
area=max((a for a in ctx.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width)
reg=next(reg for reg in area.regions if reg.type=='UI')
hooks={h:getattr(bpy.app.handlers,h).count(fn) for h,fn in m.hooks}
print('Fit desktop',s.name,s.frame_current_final,'modified',bpy.data.is_dirty,'playing',ctx.screen.is_animation_playing,'error',m._error,'hooks',hooks,'module',m.bl_info['version'],'tab',reg.active_panel_category)
assert not m._error and '_touchlab_grip_session' not in sys.modules and set(hooks.values())=={1}
assert bpy.app.timers.is_registered(m._time_step) and hasattr(bpy.types,'TLL_PT_live')
assert ctx.mode=='OBJECT' and not ctx.screen.is_animation_playing and not bpy.data.is_dirty and s.frame_current_final==66 and s['TL_enabled'] and w['grip']==1 and tuple(it.location)==(920.,0.,0.),'User may be editing; skip the interaction test.'
assert len(bpy.data.actions)==1 and w.animation_data.action_slot and len(w.animation_data.action.fcurves)==7 and not r.animation_data and not keys.animation_data
assert list(keys.key_blocks.keys())==['Basis','Live.Pads'] and keys.key_blocks[m.CONTACT].value==1
assert bpy.data.texts['touchlab_fit.py'].as_string().strip()==(root/'touchlab_fit.py').read_text('utf8').strip()
if getattr(bpy.types,'blendermcp_server',None) and hasattr(s,'blendermcp_server_running'):s.blendermcp_server_running=True
area.spaces.active.show_region_ui=True
with ctx.temp_override(area=area,region=reg):
    if reg.active_panel_category!='TouchLab':reg.active_panel_category='TouchLab'
    area.tag_redraw()
update=ctx.view_layer.update;dg=ctx.evaluated_depsgraph_get()
def coords(d):
    a=np.empty((len(d),3),np.float32);d.foreach_get('co',a.ravel());return a

def sample(label):
    update();update()
    v=m._live;assert not m._error and s.frame_current_final==66 and v.station==3
    rr=r.evaluated_get(dg);pts=np.array([tuple(rr.matrix_world@rr.pose.bones[m.bone(i,2)].tail) for i in range(5)])
    obj=w.evaluated_get(dg);mat=np.array(obj.matrix_world);xyz=coords(obj.data.vertices)@mat[:3,:3].T+mat[:3,3]
    livekey=coords(keys.key_blocks['Live.Pads'].data)
    print(label,'frame',s.frame_current_final,'grip',w['grip'],'fingers',v.hits,'pads',v.bands,'tick',v.ticks,'ms',round(v.ms,2),'compressed vertices',int((np.linalg.norm(livekey-rest,axis=1)>.001).sum()))
    return pts,xyz,livekey
rest=coords(keys.key_blocks['Basis'].data)
loc=it.location.copy();grip=w['grip'];orig_wrist=(tuple(w.location),tuple(w.rotation_euler))
held=sample('hold');assert m._live.bands==14 and m._live.hits==5
try:
    it.location.x+=4.;moved=sample('banana +4 mm')
    it.location=loc;w['grip']=.2;w.update_tag();opened=sample('release')
finally:
    it.location=loc;w['grip']=grip;w.update_tag();back=sample('restored');area.tag_redraw()
change=np.linalg.norm(moved[0]-held[0],axis=1);release=np.linalg.norm(opened[0]-held[0],axis=1);err=[float(np.abs(x-y).max()) for x,y in zip(back,held)]
print('tip responses',change.round(2),release.round(2),'restored tips/skin/pads max error',err,'opening key residual',float(np.max(np.abs(opened[2]-rest))))
assert min(change)>.1 and min(release)>15 and max(err)<.001 and m._live.bands==14 and m._live.hits==5 and not m._error
assert np.max(np.abs(opened[2]-rest))<.001 and np.max(np.abs(held[2]-rest))>.2
assert tuple(it.location)==tuple(loc) and orig_wrist==(tuple(w.location),tuple(w.rotation_euler)) and not r.animation_data and not keys.animation_data
# Independent nearest-triangle test on the actual live viewport mesh. Exclude the webbing.
fruit=BVHTree.FromObject(it,dg);T=np.array(it.matrix_world.inverted());local=back[1]@T[:3,:3].T+T[:3,3]
counts=[]
for i,part in enumerate(m._live.parts):
    rel=(rest[part[9]]-part[0])@part[1];L=part[2];edges=[9.,L[0],sum(L[:2]),sum(L)+.1] if i<4 else [51.,74.,97.1]
    for j,(lo,hi) in enumerate(zip(edges,edges[1:])):
        ix=np.flatnonzero((rel[:,1]>=lo)&(rel[:,1]<hi)&(rel[:,2]<-1.))
        ds=np.array([fruit.find_nearest(p)[3] for p in local[part[9][ix]]]); patch=rel[ix[ds<=.20],1]
        counts.append([m.DIGITS[i],j,round(float(ds.min()),3),len(patch),round(float(np.ptp(patch)),2) if len(patch)>1 else 0.])
print('evaluated live patches:',counts,'tab',reg.active_panel_category,'dirty',bpy.data.is_dirty)
assert len(counts)==14 and all(c[3]>=45 and c[4]>6 for c in counts)
info={'version':list(m.bl_info['version']),'frame':s.frame_current,'hook_counts':hooks,'grip':w['grip'],'fingers':m._live.hits,'bands':m._live.bands,'pad_regions':counts,'tip_delta_banana_x4_mm':change.round(2).tolist(),'tip_delta_grip_02_mm':release.round(2).tolist(),'restore_max_error_mm':err,'action_count':len(bpy.data.actions),'input_curves':len(w.animation_data.action.fcurves),'rig_animated':bool(r.animation_data),'shape_animated':bool(keys.animation_data),'plugin_sha':hashlib.sha256((root/'touchlab_fit.py').read_bytes()).hexdigest()}
report=root/'review/fit_desktop.json'
if not report.exists():
    with report.open('x',encoding='utf8') as fp:json.dump(info,fp,indent=2,ensure_ascii=False)
