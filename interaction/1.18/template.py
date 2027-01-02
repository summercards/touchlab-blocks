import bpy,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from touchlab_tissue import touchlab_flow_ball as flow
scene=bpy.context.scene
flow.hand(scene,bpy.context)
roles=flow.roles(scene)
skin=roles['hand']
parts=flow.rig_parts(roles['rig'],skin)[0]
skin.data.calc_loop_triangles()
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4)
mesh=bpy.context.object.data
mesh.calc_loop_triangles()
np.savez_compressed('touchlab_tissue/template.npz',loops=np.array([loop.vertex_index for loop in skin.data.loops]),counts=np.array([poly.loop_total for poly in skin.data.polygons]),bind=flow.getpts(skin.data),faces=np.array([tri.vertices[:] for tri in skin.data.loop_triangles],np.int32),uv=flow.getpts(mesh),tri=np.array([tri.vertices[:] for tri in mesh.loop_triangles],np.int32),edges=np.array([edge.vertices[:] for edge in mesh.edges],np.int32),**{f'part{digit}_{index}':value for digit,part in enumerate(parts) for index,value in enumerate(part)})
