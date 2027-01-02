"""Blender 4.5 --background --factory-startup --disable-autoexec --python-exit-code 9 --python tests/water_physics.py"""
from pathlib import Path
import sys, json, math, hashlib, tempfile

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

if not bpy.app.background or bpy.data.filepath:
    raise RuntimeError('Use an independent background session with no project')
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.dont_write_bytecode = True
import touchlab_flow_ball as w

w.register()
ctx = bpy.context
out = dict(version=w.bl_info['version'], blender=bpy.app.version_string,
           source=hashlib.sha256(Path(w.__file__).read_bytes()).hexdigest())
errors = []


def step(s, f):
    s.frame_set(f)
    ctx.view_layer.update()
    v = w.tick(s)
    assert not w._errors and v.frame == f
    current = (v.h.sum()+v.wrap.sum()+v.out+v.held.sum()+v.basin+
               v.jet.volume+getattr(v, 'pour_total', 0.))
    errors.append(abs(v.total-current)/1000.)
    assert errors[-1] < 1e-6, (f, errors[-1])
    return v


def op(code):
    assert bpy.ops.flowball.action(code=str(code)) == {'FINISHED'}


def manual(bowl=True):
    assert bpy.ops.flowball.create(bowl=bowl) == {'FINISHED'}
    s = ctx.scene
    s['flow_live'] = False
    o = w.roles(s)
    o['wrist'].location = (320., 260., 290.)
    o['wrist'].update_tag()
    op('reset')
    return s, o


def slosh():
    s, o = manual()
    assert s['flow_style'] == w.WATER
    b = o['bowl']
    v = step(s, 1)
    assert abs(v.h.sum()-600000.) < .001
    bsdf = v.mat.node_tree.nodes['Flow liquid']
    assert bsdf.inputs['Transmission Weight'].default_value > .7
    for f in range(2, 26):
        v = step(s, f)
    assert v.pool_spill == 0.
    delta = []
    for i in range(1, 81):
        b.location.x = min(i, 6)*2.
        b.update_tag()
        v = step(s, i+25)
        h = v.h+v.base
        delta.append(float(h[w.CY,w.CX-65]-h[w.CY,w.CX+65]))
    d = np.asarray(delta[12:])
    crossings = np.where(d[:-1]*d[1:]<0.)[0]
    duration = (crossings[2:]-crossings[:-2])/s.render.fps
    period = float(np.median(duration))
    assert len(crossings)>=6 and .55 < period < .71 and np.max(np.abs(d))>1.
    assert np.max(np.abs(d[-16:])) < np.max(np.abs(d[:16]))
    assert v.pool_spill > 0.
    out['slosh'] = dict(period_s=period, peak_mm=max(map(abs,delta)), spill_ml=v.pool_spill/1000., crossings=len(crossings))
    print('PASS water', out['slosh'], flush=True)


def nozzle():
    s, o = manual(False)
    t = o['tube']
    t.location = (0.,0.,250.)
    t.rotation_euler = (0.,0.,0.)
    results = []
    for style, bore, rate in [(0,15.,40.), (w.WATER,10.,16.), (5,9.,16.)]:
        t['pressure'] = 0.
        t['bore'], t['rate'] = bore, rate
        t.update_tag()
        step(s,1)
        op(style)
        op('reset')
        t['pressure'] = 1.
        t.update_tag()
        peak = 0.
        for f in range(2,98):
            if f==26:
                t['pressure'] = 0.
                t.update_tag()
            v = step(s,f)
            peak = max(peak,float(v.h.max()))
        assert abs(v.total/1000.-rate)<1.e-5
        assert not any(p[3]==0 for p in v.jet.items)
        if style!=5:
            assert peak < 18. and v.h.max()<1.
        results.append(dict(style=style,bore_mm=bore,expected_ml=rate,ml=v.total/1000.,peak_mm=peak,end_mm=float(v.h.max())))
    assert results[-1]['end_mm'] > results[1]['end_mm']
    out['jet'] = results
    print('PASS jet',results,flush=True)


def tree(o):
    ob = o.evaluated_get(ctx.evaluated_depsgraph_get())
    mesh = ob.data
    mesh.calc_loop_triangles()
    return BVHTree.FromPolygons([ob.matrix_world @ v.co for v in mesh.vertices],
        [t.vertices[:] for t in mesh.loop_triangles],all_triangles=True)


def scoop():
    s, o = manual()
    wr = o['wrist']
    wr.rotation_euler = (math.pi,0.,0.)
    wr['open'],wr['force'],wr['pad_soft'] = 1.,.12,.45
    basin = []
    bowl = tree(o['bowl'])
    for z in (88.,22.):
        for cup in (.349,.351,.99):
            wr.location = (0.,40.,z)
            wr['cup'] = cup
            wr.update_tag()
            step(s,1)
            op('reset')
            for f in range(2,14):
                v = step(s,f)
                assert not tree(o['hand']).overlap(bowl)
            if z==88.:
                assert v.basin_in==0.
            assert abs(v.bas_pose[0][2]-(o['rig'].matrix_world @ o['rig'].pose.bones['Palm.R'].head)[2]) < .01
            basin.append(v.basin/1000.)
    assert abs(basin[3]-basin[4])<.1 and basin[5]>1.
    out['scoop_ml'] = basin
    print('PASS scoop',basin,flush=True)


def pour():
    path = root/'deliverables_1_9_v19'/'Bowl.blend'
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    s = next(sc for sc in bpy.data.scenes if sc.get('flow_bowl_kind')==2)
    ctx.window.scene = s
    step(s,1)
    w.reset(s)
    track = []
    receiver = 0.
    for f in range(1,145):
        v = step(s,f)
        b = v.o['bowl']
        track.append((tuple(b.location),tuple(b.rotation_euler),v.pour_total/1000.))
        receiver = max(receiver,float(v.h.sum()+v.wrap.sum())/1000.)
    assert receiver>100. and track[-1][2]<.1
    s,o = manual()
    b = o['bowl']
    b.location = track[0][0]
    b.update_tag()
    op(0)
    op('reset')
    diffs = []
    for f,(pos,rot,ml) in enumerate(track,1):
        b.location,b.rotation_euler = pos,rot
        b.update_tag()
        v = step(s,f)
        diffs.append(abs(v.h.sum()/1000.-ml))
    assert max(diffs)<2. and v.h.sum()<100.,max(diffs)
    out['bowl'] = dict(peak_on_ball_ml=receiver,manual_ml=v.h.sum()/1000.,pour_ml=track[-1][-1],max_diff_ml=max(diffs))
    print('PASS tilt', out['bowl'],flush=True)


try:
    slosh()
    scoop()
    nozzle()
    pour()
    out['max_balance_error_ml'] = max(errors)
    if '--report' in sys.argv:
        Path(sys.argv[sys.argv.index('--report')+1]).write_text(json.dumps(out,indent=2),encoding='utf8')
finally:
    w.unregister()