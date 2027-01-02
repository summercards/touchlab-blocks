import bpy,sys,hashlib,json,numpy as np
from pathlib import Path
root=Path.cwd()
release=root.parents[2]/'Releases'
version=sys.argv[-1]
sys.path.insert(0,str(release/('TouchLab-Pink-1.17' if version=='old' else 'TouchLab-Clay-1.18')/'touchlab_tissue.zip'))
import touchlab_tissue as addon
addon.register()
bpy.ops.wm.open_mainfile(filepath=str(release/'TouchLab-Pink-1.17/Pink.blend'))
results={}
for scene in bpy.data.scenes:
    bpy.context.window.scene=scene
    digest=hashlib.sha256()
    pair=scene.get('jelly_pair')
    for frame in ([1,38,117,165,244] if pair else [1,scene.frame_end//2,scene.frame_end]):
        scene.frame_set(frame)
        graph=bpy.context.evaluated_depsgraph_get()
        for obj in scene.objects:
            if obj.type=='MESH' and (obj.get('pair_side') or obj.get('flow_role') in ('ball','hand','film') or obj.get('press_hand')):
                evaluated=obj.evaluated_get(graph)
                digest.update(addon.flow.getpts(evaluated.data).tobytes())
                digest.update(np.array(evaluated.matrix_world).tobytes())
    results[scene.name]=digest.hexdigest()
    print(scene.name,flush=True)
Path(version+'.json').write_text(json.dumps(results))
addon.unregister()
