from pathlib import Path
import bpy,json
root=Path(__file__).resolve().parents[1];dest=root/'TouchLab.blend';s=bpy.context.scene
assert bpy.app.background and not dest.exists() and (root/'review/draft.blend').samefile(bpy.data.filepath)
r=json.loads((root/'review/pass5.json').read_text());a=json.loads((root/'review/addon_test.json').read_text())
assert r['frames_checked']==312 and r['intersecting_triangle_pairs']==0 and a['source_unchanged'] and a['rebake_error_mm']==0.
text=bpy.data.texts.get('touchlab_contact.py');assert text
assert text.as_string().strip()==(root/'touchlab_contact.py').read_text(encoding='utf8').strip()
text.use_module=False
readme=bpy.data.texts.new('00 • TouchLab 使用说明');readme.write((root/'使用说明.md').read_text(encoding='utf-8'));readme.cursor_set(0)
for scr in bpy.data.screens:
    for ar in scr.areas:
        if ar.type=='TEXT_EDITOR':ar.spaces.active.text=readme; ar.spaces.active.show_word_wrap=True
        if ar.type=='VIEW_3D':
            v=ar.spaces.active;v.overlay.show_overlays=False
            v.overlay.show_relationship_lines=False;v.overlay.show_extras=True
            v.region_3d.view_camera_zoom=6.;v.region_3d.view_perspective='CAMERA'
            v.show_region_ui=False
s.frame_set(52);bpy.context.view_layer.update()
s.render.filepath='//preview/TouchLab_'
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True,relative_remap=False)
print('PUBLISHED',dest,dest.stat().st_size)
