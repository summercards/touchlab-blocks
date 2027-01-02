from pathlib import Path
import json, numpy as np,bpy,zipfile
from mathutils.bvhtree import BVHTree
from mathutils import Vector
release=Path.cwd().parents[2]/'Releases/TouchLab-Clay-1.18'
checks=json.loads((release/'checks.json').read_text())
assert Path('old.json').read_bytes()==Path('new.json').read_bytes()
checks.update(pinkHashes=json.loads(Path('old.json').read_text()),playback=[1,370,448,750,1009,1160],gapsMM={})
with zipfile.ZipFile(release/'touchlab_tissue.zip') as archive:
    import io
    bind=np.load(io.BytesIO(archive.read('touchlab_tissue/template.npz')))['bind']
bpy.ops.wm.open_mainfile(filepath=str(release/'Clay.blend'))
scene=bpy.context.scene
for frame in [449,750,1009]:
    scene.frame_set(frame)
    graph=bpy.context.evaluated_depsgraph_get()
    gel=scene.objects['Clay | Slime']
    tree=BVHTree.FromObject(gel,graph)
    hand=scene.objects['Clay | Hand.R'].evaluated_get(graph)
    gap=[]
    for low,high in [(30,68),(88,100)]:
        ids=np.flatnonzero((bind[:,1]>=low)&(bind[:,1]<high)&(abs(bind[:,0])<22)&(bind[:,2]<-3))
        gap.append(min(tree.find_nearest(hand.matrix_world@hand.data.vertices[index].co)[3] for index in ids))
    checks['gapsMM'][frame]=gap
print(checks['gapsMM'])
(release/'checks.json').write_text(json.dumps(checks,indent=2))
