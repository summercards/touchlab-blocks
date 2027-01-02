import bpy,sys,zipfile,json,numpy as np
from pathlib import Path
root=Path.cwd()
archive=root/'touchlab_tissue.zip'
with zipfile.ZipFile(archive,'w',8) as package:
    for file in Path('touchlab_tissue').glob('*'):
        if file.suffix in ('.py','.npz'): package.write(file)
assert zipfile.ZipFile(archive).testzip() is None
sys.path.insert(0,str(archive))
import touchlab_tissue as addon
addon.register()
clay=addon.clay_cycle
bpy.ops.tlt.inverted_dome()
scene=bpy.context.scene
roles=clay.objects(scene)
wrist=roles['wrist']
origin=np.array(wrist.location)
scene['clay_manual']=True
records=[]
for level in (2,1,0):
    scene['clay_subdiv']=level
    for offset,grip,limit in [((0,0,15),.92,0),((0,0,0),0,1.2),((0,0,5),.48,1.2),((0,0,15),.92,1.2),((22,0,15),.92,1.2),((-22,0,15),.92,1.2),((0,0,30),.96,1.2),((0,0,-90),0,1.2)]:
        scene['clay_overlap']=float(limit)
        wrist.location=origin+offset
        scene['clay_manual_grip']=float(grip)
        scene.update_tag()
        bpy.context.view_layer.update()
        points=addon.flow.getpts(roles['slime'].data)
        live=clay._caches[scene.as_pointer()]
        hand=roles['hand']
        live.top.coll.rebuild(addon.flow.getpts(hand.data)+np.array(hand.location))
        distances=clay._signed_clearance(points,live.top.coll.tree)
        record=[level,offset,grip,limit,round(float(distances.min()),3),int((distances<0).sum()),int((distances<.4).sum())]
        print(record,flush=True)
        records.append(record)
        assert np.all(points[(live.top.pins0,live.top.pins1,live.top.pins2)[level],2]==380.)
bpy.ops.tlt.clay_reset()
scene.frame_set(105)
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(root/'Knead.blend'),compress=True)
scene.frame_end=4
bpy.ops.tlt.clay_bake()
assert scene['tl_clay_baked']
addon.unregister()
Path('checks.json').write_text(json.dumps(records))
