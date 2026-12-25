import bpy,os
from pathlib import Path
assert Path(base,'TouchLab.blend').samefile(bpy.data.filepath)
for a in bpy.context.screen.areas:
    if a.type=='VIEW_3D':
        r=next(r for r in a.regions if r.type=='UI')
        print(a.width,a.height,r.width,[x for x in dir(r) if 'panel' in x or 'categor' in x])
        if hasattr(r,'active_panel_category'):
            with bpy.context.temp_override(area=a,region=r):
                try:r.active_panel_category='TouchLab';print('category',r.active_panel_category)
                except Exception as e:print(str(e))
        a.tag_redraw()
