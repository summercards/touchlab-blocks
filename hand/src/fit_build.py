import bpy,sys,importlib.util,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1];src=root/'touchlab_fit.py';s=bpy.context.scene
source=root/'backup/Before_Seat_02.blend'
assert bpy.app.background and source.samefile(bpy.data.filepath)
assert hashlib.sha256(source.read_bytes()).hexdigest()==json.loads((root/'review/fit_source_02.json').read_text('utf8'))[':source']
name='touchlab_fit';spec=importlib.util.spec_from_file_location(name,src);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
assert s.get('tl_grip_v21') and not s.get(m.MARK) and s.frame_current==66 and len(bpy.data.actions)==1
m.enable_fit(s);s.name='TouchLab Fit  /  指腹贴合'
for txt in list(bpy.data.texts):
    if txt.name=='touchlab_grip.py':bpy.data.texts.remove(txt)
txt=bpy.data.texts.load(str(src),internal=True);txt.use_module=False;txt.cursor_set(0)
for text in bpy.data.texts:
    if text.name.startswith('00 • 竖握'):
        content=text.as_string().replace('TouchLab Grip 2.1','TouchLab Fit 2.2').replace('TouchLab_Grip.blend','TouchLab_Fit.blend').replace('touchlab_grip.py','touchlab_fit.py').replace('旧版 TouchLab Live 2.0','旧版 TouchLab Live 2.0 或 Grip 2.1')
        content=content.replace('## 直接试','## 指腹贴合\n\n握紧时，四指的近节、中节、末节分别避让果皮，拇指从对侧包住。指腹用一个随接触更新的 Live.Pads 形态键模拟局部压平，松开后复原。该键由插件管理，不需要打帧。\n\n- “指腹贴合”控制指腹压平程度；“果皮间隙 mm”独立于其他工位。\n- “贴合指节”统计靠近果皮的一片皮肤，最多 14 段（四指各三段，拇指两段），不要求关节褶皱也贴死。大幅移开物体时接触数会减少。\n\n## 直接试')
        content=content.replace('接触果皮后各指单独停止，不会按比例一起穿入。','手指遇到果皮后各节分别弯曲，握紧时指腹轻微压平。').replace('“指腹贴合”控制指腹压平程度；“果皮间隙 mm”独立于其他工位。','默认“指腹贴合”为 1，减小会减弱受压效果；“果皮间隙 mm”默认 0.07，独立于其他工位。')
        text.clear();text.write(content);text.cursor_set(0)
        guide=content
m.register();m.dispatch(s);bpy.context.view_layer.update();bpy.context.view_layer.update();assert not m._error
print('loaded',m._live.bands,m._live.hits,m._live.lift,m._live.ms,'selected',bpy.context.view_layer.objects.active.name)
dest=root/'review/fit_stage.blend'
if '--publish' in sys.argv:
    report=json.loads((root/'review/fit_check.json').read_text('utf8'));assert report['passed'] and not report['intersections'] and report['plugin_sha']==hashlib.sha256(src.read_bytes()).hexdigest() and m._live.bands==14
    assert report['builder_sha']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest() and report['frames']==120
    assert json.loads((root/'review/fit_sweep.json').read_text('utf8'))=={'bad':[],'far':[],'tested':531}
    other=json.loads((root/'review/fit_stations.json').read_text('utf8'));assert other['poses']==180 and not other['intersections']
    dest=root/'TouchLab_Fit.blend';guide_file=root/'指腹贴合说明.md'
    assert not dest.exists() and not guide_file.exists() and 'Live.Pads' in guide and 'touchlab_fit.py' in guide
else:bpy.context.preferences.filepaths.save_version=0
assert bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True,relative_remap=False)=={'FINISHED'}
if '--publish' in sys.argv:
    with guide_file.open('x',encoding='utf8') as fp:fp.write(guide.strip()+'\n')
m.unregister()
