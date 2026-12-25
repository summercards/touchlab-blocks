"""Assemble an independent grayscale, live-input study from the checked Fit scene."""
from pathlib import Path
import bpy,sys,math,json,hashlib,importlib.util
from mathutils import Matrix,Vector,Euler
import numpy as np
from math import sin,cos,pi,radians as rad
root=Path(__file__).resolve().parents[1];rev=root/'review';src=root/'touchlab_gray.py'
assert bpy.app.background and (root/'TouchLab_Fit.blend').samefile(bpy.data.filepath)
s=bpy.context.scene;o=s.objects
assert s.get('tl_fit_v22') and len(bpy.data.actions)==1
code=(root/'touchlab_fit.py').read_text('utf8')
code=code.replace('Fit | 实时指腹贴合','Gray | 灰模动作研究').replace('(2,2,0)','(2,3,0)').replace('tl_fit_v22','tl_gray_v23').replace('TouchLab_Fit.blend','TouchLab_Gray.blend').replace('TL.01 | Arch','TL.01 | Ridge').replace('硬拱','波浪板').replace('TLL_','TLG_').replace('touchlab_live.','touchlab_gray.').replace('TouchLab  /  实时贴合','TouchLab  /  灰模实时接触')
code=code[:code.index('def hard_height(')]+'''def ridge(x):
    return 49.+10.8*np.cos(x*(2.*math.pi/80.)) + 2.*np.sin(x*.044)

def hard_height(x,y):
    return np.where((np.abs(x)<=115.)&(np.abs(y)<=39.),ridge(x),0.)

def soft_relief(x,y):
    r2=(x/SA)**2+(y/SB)**2
    return 7.8*np.cos(x*(2.*math.pi/84.))*np.clip((1.-r2)*1.55,0.,1.)**2

'''+code[code.index('def soft_height('):]
code=code.replace('20.+(SZ-20.)*np.sqrt','20.+soft_relief(x,y)+(SZ-20.)*np.sqrt').replace('(72.,57.,47.)','(72.,64.,47.)')
# A long ridge has no far-edge drape bias. Its slope is sampled independently at each finger.
code=code[:code.index('                if enabled and st==0:')]+code[code.index('            else:\n                free=np.array([5.+4.*curl'):]
code=code.replace("xyz=np.array([(0.,-168.,86.)","xyz=np.array([(-12.,-126.,184.)")
code=code.replace("        dispatch(scene);return {'FINISHED'}", "        if i==0:\n            w.rotation_euler=(-36.*RAD,-26.*RAD,item.rotation_euler.z);w['curl']=.63;w['spread']=.16\n            for key,val in zip(CTRL,(.19,1.34,1.35,1.34,.22)):w[key]=val\n        dispatch(scene);return {'FINISHED'}",1)
compile(code,str(src),'exec')
if src.exists():assert 'Gray | 灰模动作研究' in src.read_text('utf8') and not (root/'TouchLab_Gray.blend').exists()
src.write_text(code,encoding='utf8')
spec=importlib.util.spec_from_file_location('touchlab_gray',src);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
w=o[m.SKIN];rig=o[m.RIG];fruit=o[m.FRUIT];soft=o[m.SOFT];water=o[m.WATER];cam=s.camera
old=w.animation_data.action;w.animation_data_clear();bpy.data.actions.remove(old)
s['tl_fit_v22']=False;s[m.MARK]=True;s.name='TouchLab Gray  /  接触动作研究';s.frame_start=1;s.frame_end=720;s.render.fps=24;s.sync_mode='NONE';s.timeline_markers.clear()
for t in list(bpy.data.texts):
    if t.name=='touchlab_fit.py' or t.name.startswith('00 • 竖握'):bpy.data.texts.remove(t)
txt=bpy.data.texts.load(str(src),internal=True);txt.use_module=False;txt.cursor_set(0)
# Reuse only the original receiver transform in this new file. The strip is a solid, not a height texture.
plate=o['TL.01 | Arch'];plate.name=m.HARD
for c in list(plate.children):bpy.data.objects.remove(c,do_unlink=True)
mesh=bpy.data.meshes.new('01 / 三峰波浪板');oldmesh=plate.data;plate.data=mesh
if oldmesh.users==0:bpy.data.meshes.remove(oldmesh)
verts=[];faces=[];n=231
for x in np.linspace(-115.,115.,n):
    z=float(m.ridge(x));verts.extend([(x,-39.,0.),(x,39.,0.),(x,39.,z),(x,-39.,z)])
for j in range(n-1):
    for i in range(4):
        a=j*4+i;b=j*4+(i+1)%4;faces.append((a,b,b+4,a+4))
faces.extend([(3,2,1,0),tuple(range(4*n-4,4*n))]);mesh.from_pydata(verts,[],faces);mesh.update()
for p in mesh.polygons:p.use_smooth=True
for e in mesh.edges:
    a,b=e.vertices
    if abs(a-b)==4 or max(a,b)<4 or min(a,b)>=4*n-4:e.use_edge_sharp=True
bevel=plate.modifiers.new('Rounded rail edges','BEVEL');bevel.width=.85;bevel.segments=5;bevel.use_clamp_overlap=True;bevel.limit_method='ANGLE';bevel.angle_limit=.55;bevel.harden_normals=True
plate['tl_vertex_count']=len(verts);plate['Guide']='波浪板 / 沿局部 X 滑动'
# Both the soft disk and the pressure solver use the same variable resting height.
pts=m.mesh_points(soft.data);offset=m.soft_relief(pts[:,0],pts[:,1]);pts[:,2]+=offset
for points in (soft.data.vertices,*(k.data for k in soft.data.shape_keys.key_blocks)):points.foreach_set('co',pts.astype('f').ravel())
soft.data.update();soft.data.shape_keys.update_tag()
for key,val in dict(gap=.40,softness=.83,depth=12.,recovery=.137,viscosity=1.32,waves=1.54).items():rig[key]=val
# Extend the knit up the off-camera forearm so no open sleeve end enters any shot.
for v in o['TL.Cuff.Knit'].data.vertices:
    if v.co.y< -118.:v.co.y-=560.
o['TL.Cuff.Knit'].data.update()
for ob in list(o):
    if ob.type=='LIGHT':bpy.data.objects.remove(ob,do_unlink=True);continue
    if ob.type!='MESH':continue
    ob.data.materials.clear()
    gray=.54 if ob==w else .62 if ob.name.startswith('TL.Nail') else .24 if ob.name.startswith('TL.Cuff') else .35
    if ob==fruit:gray=.395
    if ob==soft:gray=.36
    if ob==water:gray=.30
    if ob.name.startswith(('02  ','03  ')):gray=.44 if 'Foot' not in ob.name else .16
    if ob.name.startswith('Studio'):gray=.104
    ob.color=(gray,gray,gray,1.)
# Curve the back of the studio upward so the ground has no clipping horizon.
floor=o['Studio   /   seamless'];d=bpy.data.meshes.new('Studio / cove');floor.data=d;floor.location=(0.,0.,0.)
profile=[(2200.,0.),(-260.,0.)]+[(-260-230*sin(a),230*(1.-cos(a))) for a in np.linspace(0,pi/2,57)[1:]]+[(-490,1700.)]
d.from_pydata([(x,y,z) for y,z in profile for x in (-4500.,4500.)],[],[(j,j+2,j+3,j+1) for j in range(0,2*len(profile)-2,2)]);d.update()
for p in d.polygons:p.use_smooth=True
for mat in list(bpy.data.materials):
    if not mat.users:bpy.data.materials.remove(mat)
for ob,x in [(plate,-760.),(soft,0.),(water,760.),(fruit,1520.)]:ob.location=(x,0.,0.)
# A single camera cuts at the same frames as the hand. All keys control only inputs and composition.
s.render.engine='BLENDER_WORKBENCH';s.render.resolution_x=1920;s.render.resolution_y=1080;s.render.resolution_percentage=100;s.render.film_transparent=False;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.image_settings.compression=12;s.render.filepath='//Gray_';s.render.use_file_extension=True
s.view_settings.view_transform='Standard';s.view_settings.look='None';s.view_settings.exposure=.32;s.view_settings.gamma=1.;s.world.color=(.058,)*3
s.display.render_aa='8';s.display.viewport_aa='FXAA';s.display.matcap_ssao_distance=16.;s.display.matcap_ssao_attenuation=1.;s.display.matcap_ssao_samples=16;s.display.light_direction=(.35,-.42,-.84)
def studio(sh):
    sh.type='SOLID';sh.light='STUDIO';sh.studio_light='paint.sl';sh.color_type='OBJECT';sh.show_object_outline=False;sh.show_shadows=True;sh.shadow_intensity=.31;sh.show_cavity=True;sh.cavity_type='BOTH';sh.curvature_ridge_factor=.55;sh.curvature_valley_factor=.82;sh.cavity_ridge_factor=.30;sh.cavity_valley_factor=1.28;sh.show_specular_highlight=True;sh.background_type='WORLD'
studio(s.display.shading)
cam.data.type='ORTHO';cam.data.clip_start=5.;cam.data.clip_end=4700.;cam.data.sensor_fit='HORIZONTAL';cam.hide_set(False);cam.hide_select=True;cam.name='Camera  /  01—04'
for screen in bpy.data.screens:
    for a in screen.areas:
        if a.type=='VIEW_3D':
            sp=a.spaces.active;studio(sp.shading);sp.overlay.show_overlays=False;sp.show_gizmo=False;sp.show_region_ui=False;sp.clip_end=9000.;sp.region_3d.view_perspective='CAMERA';sp.region_3d.view_camera_zoom=8.;sp.region_3d.view_camera_offset=(0.,0.);sp.camera=cam
for obj,name in [(w,'01   /   手腕与手势'),(fruit,'02   /   香蕉搬运'),(cam,'03   /   镜头'),(cam.data,'04   /   景别')]:
    act=bpy.data.actions.new(name);slot=act.slots.new(id_type=obj.id_type,name='Input');ad=obj.animation_data_create();ad.action=act;ad.action_slot=slot

def key(obj,f,*props):
    for p in props:assert obj.keyframe_insert(data_path=p,frame=f)

def camera(f,target,offset,scale):
    cam.location=Vector(target)+Vector(offset).normalized()*720.;cam.rotation_euler=Vector(tuple(-v for v in offset)).to_track_quat('-Z','Y').to_euler('XYZ');cam.data.ortho_scale=scale
    key(cam,f,'location','rotation_euler');key(cam.data,f,'ortho_scale')

def hand(f,loc,angles,digits,curl=.63,spread=.16,grip=0.):
    w.location=loc;w.rotation_euler=angles
    for k,v in zip(('curl','spread','grip',*m.CTRL),(curl,spread,grip,*digits)):w[k]=float(v)
    key(w,f,'location','rotation_euler',*['["'+k+'"]' for k in ('curl','spread','grip',*m.CTRL)])

# 01. Shared translations only during the hold. Approach and release are independent.
for f,x,h,dx,dy,dz,g in [(1,99,0,-136,-59,16,.05),(13,99,0,-62,-37,10,0.),(24,99,0,-7,-10,3,.09),(34,99,0,-.5,-1,0,.55),(44,99,0,0,0,0,1.),(51,99,0,0,0,0,1.),(67,78,61,0,0,0,1.),(83,32,28,0,0,0,1.),(102,-29,76,0,0,0,1.),(121,-90,30,0,0,0,1.),(134,-112,52,0,0,0,1.),(151,-113,0,0,0,0,1.),(157,-113,0,0,0,0,1.),(169,-113,0,-2,-5,3,.38),(178,-113,0,-34,-21,7,.02),(192,-113,0,-147,-63,16,.05)]:
    fruit.location=(1520.+x,0.,h);key(fruit,f,'location');pos,ang=m.grip_home(fruit)
    hand(f,pos+[dx,dy,dz],ang,[0]*5,curl=.93,spread=0.,grip=g)
for f,x,z,a,e,size in [(1,-23,139,.23,.21,572),(45,-23,141,.23,.21,584),(67,-23,166,.23,.21,653),(102,-23,167,.23,.21,655),(134,-23,165,.23,.21,645),(155,-50,132,.23,.21,565),(192,-172,130,.23,.21,564)]:camera(f,(1520+x,0,z),(a,1.,e),size)
point=[.19,1.34,1.35,1.34,.22];pose=tuple(map(rad,(-36,-26,0)))
# 02. Finger on a three-crested strip, two full traversals and lift.
for f,x,z in [(193,-87,218),(201,-85,198),(210,-83,184),(222,-63,173),(231,-41,162),(242,-12,180),(247,0,184),(260,40,164),(273,77,183),(278,83,183),(289,61,175),(295,40,164),(306,0,184),(317,-41,162),(326,-78,184),(330,-81,192),(336,-83,218)]:
    hand(f,(-760+x-14.,-129.,z),pose,point)
for f,x,y,z,camx,e,size in [(193,-12,-16,79,-.21,.26,343),(229,-8,-14,68,-.18,.21,318),(277,9,-14,67,-.14,.18,324),(314,-6,-14,68,-.20,.22,316),(336,-12,-17,80,-.25,.28,344)]:camera(f,(-760+x,y,z),(camx,1.,e),size)
# 03. Same tracing gesture; relief, variable load, second press, then recovery.
for f,x,z in [(337,-51,211),(348,-51,181),(355,-51,169),(366,-46,167),(375,-24,173),(385,0,183),(398,32,169),(409,51,170),(419,44,167),(430,12,180),(435,0,182),(445,-35,168),(452,-39,167),(459,-35,189),(465,-31,168),(468,-29,168),(480,-24,215)]:
    hand(f,(x-14.,-145.,z),pose,point)
for f,x,y,z,camx,e,size in [(337,-19,-20,69,-.51,.66,310),(368,-12,-18,54,-.41,.66,277),(407,10,-16,52,-.31,.65,273),(444,-10,-19,52,-.39,.66,273),(480,-19,-21,64,-.48,.69,306)]:camera(f,(x,y,z),(camx,1.,e),size)
# 04. Single-finger loop, two parallel wakes, then an open hand sweeping across the water.
for f in range(481,557,3):
    a=min(1.,max(0.,(f-493)/51.))*2*pi
    x=-34*cos(a);y=28*sin(a)
    z=162.+35.*(1.-m.smooth((f-481)/12.))+39.*m.smooth((f-544)/12.)
    hand(f,(760.+x-16.,y-120.,z),pose,point)
for f,x,y,z in [(557,-40,-5,195),(568,-41,-8,163),(575,-42,-5,153),(592,22,10,151),(601,39,11,152),(615,0,1,154),(625,-32,-5,152),(635,-29,-4,190)]:
    hand(f,(760.+x+9.,y-133.,z),tuple(map(rad,(-33,-8,0))),[.04,0.,1.34,1.35,.28],spread=.27)
for f,x,y,z,t in [(636,-26,-5,151,.25),(647,-24,-6,124,.43),(656,-22,-4,107,.57),(670,21,7,103,.65),(680,24,9,105,.51),(694,-14,-6,104,.3),(700,-22,-4,108,.28),(711,-24,-8,145,.48),(720,-25,-16,156,.32)]:
    hand(f,(760.+x,y-147.,z),tuple(map(rad,(-17,-4,0))),[.06,0.,.03,.12,-.16],spread=t)
for f,y,z,cx,e,size in [(481,-6,53,-.52,.81,301),(556,-6,49,-.32,1.18,301),(557,-6,50,-.37,1.28,314),(635,-6,49,-.16,1.04,310),(636,-10,50,-.26,1.32,326),(720,-9,55,-.48,1.12,327)]:camera(f,(760.,y,z),(cx,1.,e),size)
for act in bpy.data.actions:
    for fc in act.fcurves:
        for p in fc.keyframe_points:
            p.handle_left_type='AUTO_CLAMPED';p.handle_right_type='AUTO_CLAMPED'
            if int(p.co.x) in (192,336,480,556,635):p.interpolation='CONSTANT'
        fc.update()
for f,label in [(1,'01   抓握'),(51,'提起 · 横移'),(151,'放下'),(193,'02   波浪硬面'),(278,'折返'),(337,'03   软垫按滑'),(460,'再按压'),(481,'04A   单指绕圈'),(557,'04B   双指划水'),(636,'04C   展指横扫'),(700,'离水')]:s.timeline_markers.new(label,frame=f)
guide='''TouchLab Gray  /  灰模接触演示    ·    Blender 4.5    ·    24 fps    ·    30 秒

在新的 Blender 进程打开本工程。脚本不自动执行：进入 Scripting，文本下拉选择 touchlab_gray.py，按 Alt + P 运行一次。
回到布局，数字键盘 0 切换相机，Shift + 左箭头回到开头，空格播放。按 N → TouchLab 可调手势。无需烘焙。

001–192   抓握香蕉，抬起、横移、上下起伏、放下。搬运段手腕与香蕉位置用匹配的输入曲线，不是自动吸附或刚体抓取。
193–336   食指沿三峰硬面往返，其他手指收拢。
337–480   食指在起伏软垫上按滑、换向、再按压，松开回弹。
481–556   单指在水面绕圈；557–635 双指拨水；636–720 展指横扫、离水。波纹和阻力为实时近似。

手部动作仅记录 TL.Skin 输入，另外有香蕉和镜头曲线。骨骼、指腹、软垫与水面均无输出关键帧。
暂停时可调整手势或移动物体；已有曲线会在换帧后重新读入。要保留调整请在相应输入上插帧。
水波和回弹有历史，连续正向播放观察；跳帧后会重建历史。轮廓专用于这四个物体，避免应用缩放或改变网格。
本工程与彩色 Fit 版本的硬、软表面不同，使用本工程的 Gray 脚本，不要改用旧版求解器。'''
t=bpy.data.texts.new('00   /   灰模演示使用说明');t.write(guide);t.cursor_set(0)
for ob in list(bpy.context.selected_objects):ob.select_set(False)
w.select_set(True);bpy.context.view_layer.objects.active=w
m.register();s.frame_set(64);bpy.context.view_layer.update();bpy.context.view_layer.update();assert not m._error and m._live.bands==14,(m._error,m._live.bands)
print('SCENE',len(s.objects),s.frame_end,m._live.bands,[(a.name,len(a.fcurves)) for a in bpy.data.actions],flush=True)
dest=rev/'reel_stage.blend';bpy.context.preferences.filepaths.save_version=0
assert bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True,relative_remap=False)=={'FINISHED'}
m.unregister()
