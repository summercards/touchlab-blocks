"""Capture selection, data and authoring state for guarded foreground handoff."""
import bpy,sys,json,hashlib
from pathlib import Path
import numpy as np
s=bpy.context.scene;w=s.objects['TL.Skin'];rig=s.objects['TL.Hand.R']
assert len(s.objects)==39 and s.frame_current==1 and len(bpy.data.actions)==0 and s.get('tl_live_v2') and bpy.context.mode=='OBJECT'
assert tuple(w.location)==(-448.8355712890625,-105.38079071044922,50.97666931152344)
assert bpy.context.view_layer.objects.active==w

def fingerprint(scene):
    out=[]
    for ob in sorted(scene.objects,key=lambda a:a.name):
        d=ob.data;info=[ob.name,ob.type,list(ob.location),list(ob.rotation_euler),list(ob.scale),list(ob.keys()),ob.parent.name if ob.parent else None]
        if ob.type=='MESH':
            pts=np.empty(len(d.vertices)*3,np.float32);d.vertices.foreach_get('co',pts);info+=[len(d.polygons),hashlib.sha256(pts.tobytes()).hexdigest(),[ma.name for ma in d.materials if ma]]
        info.extend([(k,ob[k]) for k in sorted(ob.keys()) if isinstance(ob[k],(str,int,float))]);out.append(info)
    out.append(sorted(bpy.data.texts.keys()));out.append([[ma.name,tuple(ma.diffuse_color)] for ma in sorted(bpy.data.materials,key=lambda a:a.name)])
    return hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest()

if bpy.app.background:
    root=Path(__file__).resolve().parents[1];assert (root/'backup/Before_CurlFix_01.blend').samefile(bpy.data.filepath)
    (root/'review/grip_source.sha').write_text(fingerprint(s),'utf8');print('baseline',fingerprint(s))
else:
    root=Path(base);assert (root/'TouchLab_Live.blend').samefile(bpy.data.filepath) and not bpy.context.screen.is_animation_playing
    h=fingerprint(s);expected=(root/'review/grip_source.sha').read_text('utf8');print('current',h,'expected',expected)
    assert h==expected,'New edits detected. Do not switch this session.'
    plug=sys.modules['_touchlab_live_session'];assert hasattr(bpy.types,'TLL_PT_live') and not plug._error
    print('session matches',s.name,'dirty',bpy.data.is_dirty,'current plugin',plug.bl_info['version'])
