from pathlib import Path
import bpy,sys,math,numpy as np,types,hashlib
from mathutils import Vector
from math import pi,cos,sin,radians as rad
root=Path(__file__).resolve().parents[1];rev=root/'review';s=bpy.context.scene;o=s.objects
assert bpy.app.background and (root/'TouchLab_Gray.blend').samefile(bpy.data.filepath) and s.get('tl_gray_v23')
assert not (root/'TouchLab_Fixed.blend').exists()
code=(rev/'still_solver.py').read_text('utf8');src=rev/'touchlab_fixed.py';src.write_text(code,'utf8')
m=types.ModuleType('touchlab_fixed');sys.modules[m.__name__]=m;exec(compile(code,str(src),'exec'),m.__dict__)
w=o[m.SKIN];rig=o[m.RIG];fruit=o[m.FRUIT];plate=o[m.HARD];cam=s.camera
for ob in [fruit,w,cam,cam.data]:
    a=ob.animation_data.action;ob.animation_data_clear();bpy.data.actions.remove(a)
assert len(bpy.data.actions)==0 and not plate.animation_data
s['tl_gray_v23']=False;s[m.MARK]=True;s.name='TouchLab Fixed  /  固体静止 · 指节贴合';s.timeline_markers.clear();s.render.filepath='//Fixed_'
bpy.data.texts.remove(bpy.data.texts['touchlab_gray.py']);txt=bpy.data.texts.load(str(src),internal=True);txt.use_module=False;txt.cursor_set(0)
for obj,name in [(w,'01   /   手腕与手势'),(cam,'02   /   固定机位与切镜'),(cam.data,'03   /   景别')]:
    act=bpy.data.actions.new(name);slot=act.slots.new(id_type=obj.id_type,name='Input');ad=obj.animation_data_create();ad.action=act;ad.action_slot=slot
old=(root/'src/reel_build.py').read_text('utf8');exec(old[old.index('def key('):old.index('# 01. Shared')])
fruit.location=(1520.,0.,0.);pos,ang=m.grip_home(fruit);fruit['Guide']='静止 / 手沿世界 Z 轴滑动';plate['Guide']='静止 / 手沿世界 X 轴移动，高度不变'
# Maintain exactly the same grip and wrist rotation. The vertical input is the only animated value in this shot.
for f,dz in [(1,-12.),(40,23.),(92,-42.),(145,23.),(192,-31.)]:hand(f,pos+[0.,0.,dz],ang,[0.]*5,curl=.93,spread=0.,grip=1.)
for f in [1,192]:camera(f,(1478.,0.,126.),(.46,1.,.105),499.)
for f,x in [(193,-91.),(264,87.),(336,-91.)]:hand(f,(-760.+x,-140.,162.),tuple(map(rad,(-32,-22,0))),[.23,1.34,1.35,1.34,.22])
for f in [193,336]:camera(f,(-760.,-46.,89.),(0.,1.,.11),368.)
point=[.19,1.34,1.35,1.34,.22];pose=tuple(map(rad,(-36,-26,0)))
exec(old[old.index('# 03. Same tracing'):old.index('for f,label in [(1,')])
# Cut every constant channel at the shot change, with no inter-station interpolation, even at subframes.
for act in bpy.data.actions:
    for fc in act.fcurves:
        for p in fc.keyframe_points:
            f=round(p.co.x)
            if f>336:continue
            active=act==w.animation_data.action and fc.data_path=='location' and fc.array_index==(2 if f<193 else 0)
            if not active or f in [192,336]:p.interpolation='CONSTANT'
            else:p.interpolation='BEZIER'
        fc.update()
for f,label in [(1,'01   香蕉固定 · 只移 Z'),(40,'向下滑'),(92,'向上滑'),(145,'向下滑'),(193,'02   波浪板固定 · 只移 X'),(264,'等高折返'),(337,'03   软垫按滑'),(460,'再按压'),(481,'04A   单指绕圈'),(557,'04B   双指划水'),(636,'04C   展指横扫'),(700,'离水')]:s.timeline_markers.new(label,frame=f)
t=next(t for t in bpy.data.texts if t.name.startswith('00   /'));guide=t.as_string().replace('TouchLab Gray','TouchLab Fixed').replace('touchlab_gray.py','touchlab_fixed.py').replace('抓握香蕉，抬起、横移、上下起伏、放下。搬运段手腕与香蕉位置用匹配的输入曲线，不是自动吸附或刚体抓取。','香蕉不动，握力固定。选中 TL.Skin 按 G Z 上下滑动，观察各指节与拇指随果皮调整。').replace('食指沿三峰硬面往返，其他手指收拢。','波浪板不动，手腕高度固定 162 mm。按 G X 水平滑动，只有食指沿三峰起伏。').replace('另外有香蕉和镜头曲线','另外有镜头曲线；两个固体都无动画，前两段机位各自固定').replace('Gray 脚本','Fixed 脚本');t.clear();t.write(guide);t.cursor_set(0)
m.register();s.frame_set(1);bpy.context.view_layer.update();bpy.context.view_layer.update();assert not m._error and m._live.bands==14
print('fixed',len(bpy.data.actions),w.location,fruit.location,m._live.bands);bpy.context.preferences.filepaths.save_version=0
assert bpy.ops.wm.save_as_mainfile(filepath=str(rev/'still_stage.blend'),compress=True,relative_remap=False)=={'FINISHED'};m.unregister()
