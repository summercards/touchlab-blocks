from pathlib import Path
import bpy,time
assert Path(base,'TouchLab.blend').samefile(bpy.data.filepath)
a=next(a for a in bpy.context.screen.areas if a.type=='VIEW_3D')
reg=next(x for x in a.regions if x.type=='UI')
print('state',reg.active_panel_category,hasattr(bpy.types,'TL_PT_hand_contact'),bpy.context.scene.frame_current,'changed',bpy.data.is_dirty)
p=Path(base,'review','view-%d.png'%time.time())
with bpy.context.temp_override(area=a): print(bpy.ops.screen.screenshot_area(filepath=str(p)),p.name)
