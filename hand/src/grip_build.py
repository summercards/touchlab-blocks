"""Run only in a separate Blender with the captured live workspace; no resets."""
from pathlib import Path
import sys,math,importlib.util,json,hashlib
import bpy,numpy as np
from mathutils import Matrix,Vector
root=Path(__file__).resolve().parents[1];src=root/'touchlab_grip.py'
assert bpy.app.background and (root/'backup/Before_CurlFix_01.blend').samefile(bpy.data.filepath)
s=bpy.context.scene;o=s.objects
assert s.get('tl_live_v2') and not s.get('tl_grip_v21') and len(bpy.data.actions)==0
key='touchlab_grip';spec=importlib.util.spec_from_file_location(key,src);m=importlib.util.module_from_spec(spec);sys.modules[key]=m;spec.loader.exec_module(m)
assert m.FRUIT not in o
w=o[m.SKIN];rig=o[m.RIG];first=tuple(w.location);rot=tuple(w.rotation_euler)
coll=bpy.data.collections.new('04    /    Banana  •  竖立抓握');coll.color_tag='COLOR_03';s.collection.children.link(coll)

def rgb(code):
    return tuple(((int(code[i:i+2],16)/255.+.055)/1.055)**2.4 for i in [0,2,4])+(1.,)

def material(label,code,rough=.5):
    mat=bpy.data.materials.new('Banana   /   '+label);mat.diffuse_color=rgb(code);mat.use_nodes=True
    nt=mat.node_tree;n=nt.nodes;link=nt.links.new;bs=n.get('Principled BSDF');bs.inputs['Base Color'].default_value=rgb(code);bs.inputs['Roughness'].default_value=rough
    bs.inputs['Specular IOR Level'].default_value=.3
    bs.inputs['Subsurface Weight'].default_value=.025
    tc=n.new('ShaderNodeTexCoord');tc.location=(-920,50)
    noise=n.new('ShaderNodeTexNoise');noise.location=(-710,70);noise.inputs['Scale'].default_value=1.26;noise.inputs['Detail'].default_value=3.3;noise.inputs['Roughness'].default_value=.62;link(tc.outputs['Object'],noise.inputs['Vector'])
    bump=n.new('ShaderNodeBump');bump.location=(-190,-120);bump.inputs['Strength'].default_value=.16;bump.inputs['Distance'].default_value=.087;link(noise.outputs['Fac'],bump.inputs['Height']);link(bump.outputs[0],bs.inputs['Normal'])
    ramp=n.new('ShaderNodeValToRGB');ramp.location=(-410,210);r=ramp.color_ramp;r.elements[0].position=.16;r.elements[0].color=tuple(x*.78 for x in rgb(code)[:3])+(1.,);r.elements[1].position=.7;r.elements[1].color=rgb(code)
    link(noise.outputs['Fac'],ramp.inputs['Fac']);link(ramp.outputs['Color'],bs.inputs['Base Color'])
    return mat

# Five softly lobed ridges, weighted squash near both ends, a narrow fibrous
# neck and a flattened cut. No mesh modifier alters the collision envelope.
mats=[material(*params) for params in [('ripe peel','FFD334',.42),('rib light','FFDB47',.43),('amber flank','FAC329',.445),('golden shoulder','EBC538'),('lime','B9B537'),('stalk','91922B'),('dry fibres','736120'),('blossom','4F311D',.66),('cut','956031',.63),('honey','D79828'),('freckle','AC681D')]]
N=100;zs=np.unique(np.r_[np.linspace(0.,251.,252),m.SHAPE_Z]);theta=np.arange(N)*2*math.pi/N
V=[];F=[];zones=[];uvs=[];rng=np.random.default_rng(5382)
spots=[]
for _ in range(53):
    z=float(rng.choice([rng.uniform(12.,70.),rng.uniform(175.,220.),rng.uniform(28.,208.)]));t=rng.uniform(0.,2*math.pi)
    for j in range(int(rng.choice([1,1,1,2,3]))):spots.append((z+j*rng.uniform(-4.,4.),t+j*rng.uniform(-.19,.19),rng.uniform(.32,1.22)))
for j,z in enumerate(zs):
    rad=m.fruit_radius(z,theta)
    V.extend(zip(m.fruit_x(z)+rad*np.cos(theta),rad*np.sin(theta),[z]*N))
    if j==0:continue
    mid=.5*(zs[j-1]+z);u=theta+math.pi/N;lobes=np.cos(5*u+.004*mid+.2)
    zone=np.where(lobes>.9,1,np.where(lobes<-.73,2,0))
    # Small asymmetries break up the transitions between stem and peel.
    neck=mid+1.65*np.sin(3*u+.4)+.8*np.sin(7*u+1.)
    for low,idx in [(205.,3),(214.,4),(221.,5),(244.,6),(249.,7)]:zone[neck>low]=idx
    zone[(mid>224.) & (mid<248.) & (lobes>.88)]=6
    zone[(mid<11.) & (neck<9.)]=9;zone[(mid<6.)&(neck<5.4)]=7;zone[mid<2.8]=7
    for cz,ct,r in spots:
        if abs(cz-mid)>r*1.45:continue
        dx=np.arctan2(np.sin(u-ct),np.cos(u-ct))*rad
        zone[dx*dx+((cz-mid)*.75)**2<r*r]=10 if r>.73 else 9
    for i in range(N):
        k=(j-1)*N+i;h=(j-1)*N+(i+1)%N;F.append((k,h,h+N,k+N));zones.append(int(zone[i]));uvs.extend(((i/N,zs[j-1]/251.),((i+1)/N,zs[j-1]/251.),((i+1)/N,z/251.),(i/N,z/251.)))
for j,zone in [(0,7),(len(zs)-1,8)]:
    seq=list(range(N)) if j else list(reversed(range(N)));F.append(tuple(j*N+i for i in seq));zones.append(zone)
    uvs.extend([(.5+.018*math.cos(theta[i]),.5+.018*math.sin(theta[i])) for i in seq])
me=bpy.data.meshes.new('Cavendish  /  peel & stem');me.from_pydata(V,[],F);me.update()
for mat in mats:me.materials.append(mat)
me.polygons.foreach_set('material_index',np.asarray(zones,dtype=np.int32));me.polygons.foreach_set('use_smooth',np.array([True]*(len(F)-2)+[False,False],bool));uv=me.uv_layers.new(name='Peel');uv.data.foreach_set('uv',np.asarray(uvs,dtype='f').ravel())
it=bpy.data.objects.new(m.FRUIT,me);coll.objects.link(it);it.location=(m.GX,0.,0.);it.lock_rotation=(True,True,False);it['Guide']='竖立接触物 • G 移动 / R Z 旋转 / S 正缩放';it.color=rgb('FFCF32')
# Preserve the 2.0 studio but never let two versions run on this scene.
s['tl_live_v2']=False;s[m.MARK]=True;s.name='TouchLab Grip  /  香蕉抓握';s['Guide']='Shift ← 返回开头 · 空格播放 · N > TouchLab > 握紧 · 仅手腕与握紧输入有动画'
m.prop(w,'grip',0.,0.,1.,'0 张开，1 抓握。停在同一帧也能调整，与香蕉表面实时接触。')
s.frame_start=1;s.frame_end=120;s.render.fps=24;s.render.fps_base=1.;s.use_preview_range=False
s.sync_mode='NONE';s.tool_settings.use_keyframe_insert_auto=False
assert len(s.timeline_markers)==0
for label,f in [('靠近',1),('环抱',29),('拇指扣合',50),('握稳',59),('松手',79),('撤回',103)]:s.timeline_markers.new(label,frame=f)
for ob in list(bpy.context.selected_objects):ob.select_set(False)
w.select_set(True);bpy.context.view_layer.objects.active=w
loc,ang=m.grip_home(it)
act=bpy.data.actions.new('IN   /   竖握香蕉   •   Wrist + Grip');slot=act.slots.new(id_type='OBJECT',name='Hand');ad=w.animation_data_create();ad.action=act;ad.action_slot=slot
# Wrist offsets in mm and a small wrist turn in degrees. The grip remains
# a separate scalar channel, so moving one key re-times the entire closure.
keys=[(1,-157.,-66.,12.,-6.,.075),(9,-133.,-58.,17.,-5.,.045),(20,-43.,-31.,9.,-3.,0.),(29,-5.,-9.,2.,-.9,.09),(39,-.6,-1.3,.6,-.16,.45),(49,0.,0.,0.,0.,.804),(57,0.,0.,0.,0.,1.),(78,0.,0.,0.,0.,1.),(86,0.,0.,0.,0.,.76),(96,-1.8,-3.,1.,-.5,.23),(103,-26.,-23.,6.,-1.5,.03),(114,-133.,-58.,15.,-5.,.045),(120,-157.,-66.,12.,-6.,.075)]
for f,x,y,z,turn,t in keys:
    w.location=tuple(loc+np.array([x,y,z]));w.rotation_euler=(Matrix.Rotation(turn*m.RAD,3,'Z')@ang.to_matrix()).to_euler('XYZ',ang);w['grip']=t
    for path in ('location','rotation_euler','["grip"]'):assert w.keyframe_insert(data_path=path,frame=f,group='Grip' if path.startswith('[') else 'Wrist')
for fc in act.fcurves:
    for k in fc.keyframe_points:k.interpolation='BEZIER';k.handle_left_type='AUTO_CLAMPED';k.handle_right_type='AUTO_CLAMPED'
    fc.update()
assert len(act.fcurves)==7 and len(bpy.data.actions)==1 and not rig.animation_data
m.register();s.frame_set(66);bpy.context.view_layer.update();bpy.context.view_layer.update();assert not m._error and m._live.station==3
print('grasp',m._live.hits,'gaps',m._live.finger_gap,'item',tuple(it.dimensions),'angle',tuple(w.rotation_euler),'keys',len(act.fcurves))
for txt in list(bpy.data.texts):
    if txt.name in ('00 • 实时手部使用说明','touchlab_live.py'):bpy.data.texts.remove(txt)
text=bpy.data.texts.load(str(src),internal=True);text.use_module=False;text.cursor_set(0)
guide=bpy.data.texts.new('00 • 竖握香蕉 ｜ 使用说明');path=root/'香蕉抓握说明.md'
if path.exists():guide.write(path.read_text('utf8'));guide.cursor_set(0)
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            sp=area.spaces.active;m.fruit_view(sp,it);sp.show_region_ui=True;sp.overlay.show_floor=False;sp.overlay.show_axis_x=False;sp.overlay.show_axis_y=False;sp.overlay.show_cursor=False;sp.overlay.show_relationship_lines=False;sp.overlay.show_extras=False;sp.overlay.show_outline_selected=False
            sp.shading.type='SOLID';sp.shading.color_type='MATERIAL';sp.shading.light='STUDIO';sp.shading.show_cavity=True;sp.shading.cavity_type='WORLD';sp.shading.curvature_ridge_factor=.42;sp.shading.curvature_valley_factor=.6;sp.shading.cavity_ridge_factor=.32;sp.shading.cavity_valley_factor=.8
        if area.type=='TEXT_EDITOR':area.spaces.active.text=guide;area.spaces.active.show_word_wrap=True
# Retain enough information to reproduce the captured arch pose in a scratch test.
s['TL_arch_input']=list(first)+list(rot)
dest=root/'review'/'grip_stage.blend';publish='--publish' in sys.argv
if publish:
    result=json.loads((root/'review/grip_check.json').read_text('utf8'))
    assert result['passed'] and result['plugin_sha']==hashlib.sha256(src.read_bytes()).hexdigest() and result['builder_sha']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert path.exists() and m._live.hits==5
    dest=root/'TouchLab_Grip.blend';assert not dest.exists()
else:bpy.context.preferences.filepaths.save_version=0
print('output',dest);bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True,relative_remap=False);m.unregister()
