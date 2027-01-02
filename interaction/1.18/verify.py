from pathlib import Path
import bpy,sys,zipfile,numpy as np,json
root=Path.cwd()
release=root.parents[2]/'Releases/TouchLab-Clay-1.18'
release.mkdir(exist_ok=True)
archive=release/'touchlab_tissue.zip'
with zipfile.ZipFile(archive,'w',8) as package:
    for file in Path('touchlab_tissue').glob('*'):
        if file.suffix in ('.py','.npz'): package.write(file)
assert zipfile.ZipFile(archive).testzip() is None
sys.path.insert(0,str(archive))
import touchlab_tissue as addon
addon.register()
clay=addon.clay_cycle
old=bpy.context.scene
bpy.ops.tlt.clay_cycle()
scene=bpy.context.scene
bpy.data.scenes.remove(old)
roles=clay.objects(scene)
assert len(roles['slime'].data.polygons)==20480
bpy.ops.tlt.strawberry()
bpy.ops.tlt.clay_material()
reference=np.load(root.parents[2]/'ClayCycle/surface.npz')['body']
sample={}
for frame in (1,180,340,370,449,621,750,1009,1160):
    scene.frame_set(frame)
    points=addon.flow.getpts(roles['slime'].data)
    if frame>=370:
        from mathutils.bvhtree import BVHTree
        graph=bpy.context.evaluated_depsgraph_get()
        trees=[]
        for role in ('slime','hand'):
            obj=roles[role]
            mesh=obj.data
            world=addon.flow.getpts(mesh)+np.array(obj.location)
            trees.append(BVHTree.FromPolygons(world.tolist(),[poly.vertices[:] for poly in mesh.polygons],all_triangles=True))
        assert not trees[0].overlap(trees[1])
    sample[frame]=float(np.linalg.norm(points-reference[frame-1],axis=1).max())
    print('error',frame,sample[frame],flush=True)
scene.frame_set(1)
bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=str(release/'Live.blend'),compress=True)
bpy.ops.tlt.inverted_dome()
scene=bpy.context.scene
roles=clay.objects(scene)
scene['clay_subdiv']=1
scene.frame_set(3)
assert len(roles['slime'].data.polygons)==5120
scene['clay_manual']=True
roles['wrist'].location.x+=5
scene.update_tag()
bpy.context.view_layer.update()
assert abs(roles['hand'].location.x-187)<.01
bpy.ops.tlt.clay_reset()
scene.frame_end=5
bpy.ops.tlt.clay_bake()
assert len(roles['slime'].data.shape_keys.key_blocks)==5
bpy.ops.tlt.clay_bake()
assert not roles['slime'].data.shape_keys
addon.unregister()
(release/'checks.json').write_text(json.dumps(dict(maxVertexDistanceMM=sample,manual=True,bakeFrames=5),indent=2))
print('PASS')
