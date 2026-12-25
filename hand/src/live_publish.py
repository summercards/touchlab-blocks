import bpy,json,sys,importlib.util
from pathlib import Path
root=Path(__file__).resolve().parents[1];assert bpy.app.background
file=root/'touchlab_live.py';dest=root/'TouchLab_Live.blend'
assert not dest.exists();assert (root/'backup/Before_Live_01.blend').samefile(bpy.data.filepath)
results=json.loads((root/'review/live_check.json').read_text('utf8'));assert not results['intersections'] and results['poses']>=180
spec=importlib.util.spec_from_file_location('touchlab_live',file);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
s=bpy.context.scene;m.convert(s);m.register();bpy.ops.touchlab_live.home(station=0);bpy.context.view_layer.update();bpy.context.view_layer.update()
assert m._live.hits>0 and not m._error and not len(bpy.data.actions)
for txt in list(bpy.data.texts):
    if txt.name in ('00 • TouchLab 使用说明','touchlab_contact.py'):bpy.data.texts.remove(txt)
text=bpy.data.texts.load(str(file),internal=True);text.use_module=False
read=bpy.data.texts.new('00 • 实时手部使用说明');read.write((root/'实时版说明.md').read_text('utf8'));read.cursor_set(0)
for scr in bpy.data.screens:
    for ar in scr.areas:
        if ar.type=='TEXT_EDITOR':ar.spaces.active.text=read;ar.spaces.active.show_word_wrap=True
        if ar.type=='VIEW_3D':m.frame_view(ar.spaces.active,s.objects[m.SKIN].location)
print('LIVE',s.name, m._live.hits, len(bpy.data.actions), bpy.context.view_layer.objects.active.name)
bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True,relative_remap=False);m.unregister()
