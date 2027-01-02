"""Independent contact check on the displayed meshes in Mounted.blend.

From GripView, Blender 4.5
  blender -b --factory-startup --python-exit-code 1 -P audit_contact129.py -- 1 22
The inclusive scene range is optional. Disjoint ranges can run in parallel, e.g.
1 8, 9 16, 17 22. Merge those full-frame reports using ordinary Python
  python audit_contact129.py --merge 01-08 09-16 17-22

--frames 32,56,77 checks selected frames only. --dry-run writes nothing.
--baseline selects 1.27 for comparison and writes nothing. --strict reports
failures after saving the logs. Frame indices are one-based. This measures
hand vertices inside real tissue triangles, independently of solver proxies.
It does not certify continuous collision detection between rendered samples.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = ('index', 'middle', 'ring', 'little', 'thumb', 'palm')
LEVELS = (.10, 1.50, 2.00)
FPS = 30
COUNT = 180


def check(value, message):
    if not value:
        raise RuntimeError(str(message))


def scene_range(first, last):
    return f'{first:02d}-{last:02d}'


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vertices(obj):
    a = np.empty((len(obj.data.vertices), 3), dtype='f')
    obj.data.vertices.foreach_get('co', a.ravel())
    check(np.isfinite(a).all(), f'Non-finite vertices on {obj.name}')
    return a


def volume(p, f):
    a, b, d = p[f.T]
    return np.einsum('ij,ij->', a, np.cross(b, d)) / 6.


def edges(f):
    return np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)


def check_surface(mesh, run):
    """Check the actual topology. Seal only the equator, excluding the plate."""
    f = np.asarray(run.faces, dtype=np.int32)
    polys = list(mesh.polygons)
    check(np.array_equal([p.vertices[:] for p in polys[:len(f)]], f),
          'Soft mesh topology has changed')
    counts = Counter(tuple(sorted(e)) for p in polys for e in p.edge_keys)
    check(set(counts.values()) == {2}, 'Open or non-manifold gel mesh')
    e, counts = np.unique(edges(f), axis=0, return_counts=True)
    length = np.linalg.norm(run.rest[e[:, 1]] - run.rest[e[:, 0]], axis=1) * 1000
    faces = f.tolist()
    if not run.cfg.fruit:
        ring = run.ring.tolist()
        seam = {tuple(sorted(pair)) for pair in zip(ring, ring[1:]+ring[:1])}
        check(set(map(tuple, e[counts == 1])) == seam and np.all(run.pin[ring]),
              'The plate and the fixed rim have different seams')
        faces.extend([[run.N, ring[(k+1)%len(ring)], ring[k]] for k in range(len(ring))])
    return faces, dict(soft_vertices=run.N, soft_triangles=len(f),
                       median_edge_mm=float(np.median(length)), p95_edge_mm=float(np.percentile(length, 95)))


def depths(x, h, faces, parts, directions):
    """An outward-facing exit is the first hit from inside a closed skin."""
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons(x.tolist(), faces, all_triangles=True)
    candidates = np.flatnonzero(((h >= x.min(0)) & (h <= x.max(0))).all(1))
    dp = np.zeros(len(h))
    d = directions[0]
    ray, nearest = tree.ray_cast, tree.find_nearest
    for ix, p in zip(candidates, h[candidates].tolist()):
        normal = ray(p, d)[1]
        if normal is not None and normal.dot(d) > 0.:
            dp[ix] = nearest(p)[3]

    # Reject ambiguous grazing rays on the maximum of every hand segment.
    seg = np.zeros(16)
    active = np.flatnonzero(dp > 0.)
    for j in np.unique(parts[active]):
        ids = active[parts[active] == j]
        while len(ids) and dp[ids].max() > 1.e-4:
            i = ids[dp[ids].argmax()]
            p = h[i].tolist()
            for d in directions[1:]:
                normal = ray(p, d)[1]
                if normal is None or normal.dot(d) <= 0.:
                    dp[i] = 0.
                    break
            else:
                seg[j] = dp[i]
                break
    return dp, seg


def end_signals(run, x, x0, r):
    """Track two fixed bands in banana material space. Exclude direct loading
    from interpretations of propagation by logging it separately."""
    result = {}
    if run.cfg.fruit:
        for label, sign in [('neg', -1), ('pos', 1)]:
            axial = sign * run.rest[:, 0] * 1000.
            band = (axial >= 118.) & (axial <= 138.) & ~run.pin
            if band.any():
                motion = x[band] - x0[band]
                rms = np.sqrt(np.mean(np.sum(motion**2, axis=1)))
                # Remove mean local translation to separate bending and strain.
                relative = motion - motion.mean(0)
                distortion = np.sqrt(np.mean(np.sum(relative**2, axis=1)))
                result[label+'_band_rms_mm'] = float(rms)
                result[label+'_band_shape_mm'] = float(distortion)
                result[label+'_band_normal_N'] = float(r['normal'][band[r['i']]].sum())
    return result


def collect(s, sim, parts, directions, frames, lab, palm):
    idx = int(s['tm_case'])+1
    run = lab.solve(s, sim)[0]
    cfg = run.cfg
    roles = palm.objects(s)
    gel, hand = roles['gel'], roles['hand']
    check(not gel.modifiers and not hand.modifiers, 'Expected direct mesh updates without modifiers')
    check(s.frame_start == 1 and s.frame_end == COUNT and s.render.fps/s.render.fps_base == FPS,
          (idx, 'unexpected frame range or FPS'))
    check(len(hand.data.vertices) == len(parts), 'Unknown hand topology')
    if cfg.task:
        check(len(roles['rig'].data.bones) == 20, 'Expected 5 metacarpals and 15 phalanges')
    faces, topology = check_surface(gel.data, run)
    ref = run.rest[run.faces]
    ref_norm = np.cross(ref[:, 1]-ref[:, 0], ref[:, 2]-ref[:, 0])
    v0 = volume(run.rest, run.faces)
    check(v0 > 0., 'Invalid reference winding')
    x0 = run.at(1)['points']*1000.
    rows = []
    for frame in frames:
        s.frame_set(frame)
        r = run.at(frame)
        check(all(np.allclose(o.matrix_world, np.eye(4)) for o in (hand, gel)),
              (idx, frame, 'unexpected mesh transform'))
        local = vertices(gel) @ run.axes - r['base']*1000.
        x = local[:run.N]
        mesh_error = np.linalg.norm(x-r['points']*1000., axis=1).max()
        check(mesh_error < .0001, (idx, frame, 'mesh disagrees with simulation', mesh_error))
        pin_error = np.linalg.norm((x-run.rest*1000.)[run.pin], axis=1).max()
        a, b, d = x[run.faces.T]
        # The flared rim normal can turn over 90 degrees with respect to
        # its rest orientation. Test winding against rays in the current
        # star-shaped chart after shear (determinant of shear is 1).
        nrm = np.cross(b-a, d-a)
        signed = (nrm*(ref_norm if cfg.fruit else a)).sum(1)
        flips = int(np.count_nonzero(signed <= 0.))
        normal = r['normal']
        friction = np.linalg.norm(r['ft'], axis=1)
        check(np.isfinite(normal).all() and np.isfinite(friction).all() and (normal >= 0).all(),
              (idx, frame, 'non-finite or negative contact load'))
        violation = (friction - cfg.friction*normal).max(initial=0.)
        loads = np.bincount(run.digits[r['j']], normal, minlength=6)
        plate = 0.
        dp, seg = np.zeros(len(parts)), np.zeros(16)
        if cfg.task:
            h = vertices(hand) @ run.axes-r['base']*1000.
            dp, seg = depths(x if cfg.fruit else np.vstack((x,np.zeros(3))), h, faces, parts, directions)
            if not cfg.fruit:
                board = local[run.N:]
                in_plate = ((h[:, :2] >= board[:, :2].min(0)) &
                            (h[:, :2] <= board[:, :2].max(0))).all(1)
                plate = max(0., -h[in_plate, 2].min(initial=0.))

        pos = int(dp.argmax()) if dp.max() > 1.e-4 else -1
        which = int(parts[pos]) if pos >= 0 else -1
        digit_peaks = np.r_[seg[:15].reshape(5, 3).max(1), seg[15]]
        peak = float(seg.max())
        load = float(loads.sum())
        delta = x-run.rest*1000.
        sag = -delta@run.axes[2]
        row = dict(case=idx, title=lab.m.title(idx-1), frame=frame, time_s=float(r['t']),
                   mass_kg=cfg.mass, gravity=cfg.g, angle_deg=cfg.angle if not cfg.fruit else '',
                   mu=cfg.friction, drive=float(r['drive']), plate_y_mm=float(r['base'][1]*1000.),
                   hand_axis_mm=float(r['p'][0]*1000.), nodes=len(normal),
                   slipping=int(np.count_nonzero(r['slip'])),
                   apex_sag_mm=float(sag[-1]) if not cfg.fruit else '', max_sag_mm=float(sag.max()),
                   max_deformation_mm=float(np.linalg.norm(delta, axis=1).max()),
                   movement_from_equilibrium_mm=float(np.linalg.norm(x-x0, axis=1).max()),
                   relative_peak_m_s=float(np.linalg.norm(r['velocity'], axis=1).max()),
                   max_mm=peak, segment=which, vertex=pos,
                   worst_part=NAMES[which//3] if which >= 0 else '',
                   over_1_vertices=int(np.count_nonzero(dp > 1.)),
                   over_2_vertices=int(np.count_nonzero(dp > LEVELS[2])),
                   over_3_vertices=int(np.count_nonzero(dp > 3.)),
                   plate_mm=float(plate), pin_mm=float(pin_error),
                   volume_error_pct=float(100.*(volume(x*.001, run.faces)/v0-1.)),
                   flipped_triangles=flips, friction_violation_N=float(violation),
                   normal_N=load, friction_N=float(friction.sum()),
                   deep_unloaded_digits=int(np.count_nonzero((digit_peaks > LEVELS[2]) & (loads < .0001))),
                   **{name+'_N': float(v) for name, v in zip(NAMES, loads)},
                   **{name+'_mm': float(v) for name, v in zip(NAMES, digit_peaks)},
                   **{f'seg{j}_mm': float(v) for j, v in enumerate(seg)},
                   **end_signals(run, x, x0, r))
        rows.append(row)
    return rows, topology

def longest(frames):
    best = count = 0
    previous = -2
    for frame in frames:
        count = count+1 if frame == previous+1 else 1
        previous = frame
        best = max(best, count)
    return best


def summary(rows, topology):
    idx = rows[0]['case']
    worst = max(rows, key=lambda x: x['max_mm'])
    def peak(k):
        return max(abs(r[k]) for r in rows)
    active = [r for r in rows if r['normal_N'] > .05]
    mild = [r for r in active if LEVELS[0] <= r['max_mm'] <= LEVELS[1]]
    deep = [r['frame'] for r in rows if r['max_mm'] > LEVELS[2]]
    first = rows[0]
    record = dict(case=idx, title=first['title'], frames=len(rows), **topology,
                  apex_sag_mm=first['apex_sag_mm'], peak_dynamic_mm=peak('movement_from_equilibrium_mm'),
                  peak_displacement_mm=peak('max_deformation_mm'),
                  max_mm=worst['max_mm'], peak_frame=worst['frame'] if worst['max_mm'] else None,
                  peak_part=worst['worst_part'], peak_vertex=worst['vertex'],
                  peak_segment=worst['segment'], loaded_frames=len(active),
                  mild_frames=len(mild), mild_loaded_pct=100.*len(mild)/len(active) if active else None,
                  over_1p5_frames=sum(r['max_mm'] > LEVELS[1] for r in rows),
                  over_2_frames=len(deep), over_3_frames=sum(r['max_mm'] > 3. for r in rows),
                  over_2_longest_frames=longest(deep), over_2_longest_s=longest(deep)/FPS,
                  unloaded_deep_frames=sum(bool(r['deep_unloaded_digits']) for r in rows),
                  held_no_load_frames=sum(idx >= 5 and r['frame'] >= 31 and r['normal_N'] <= .05 for r in rows),
                  plate_mm=peak('plate_mm'), pin_mm=peak('pin_mm'),
                  max_volume_error_pct=peak('volume_error_pct'),
                  flipped_triangles=peak('flipped_triangles'),
                  friction_violation_N=peak('friction_violation_N'),
                  peak_normal_N=peak('normal_N'), peak_friction_N=peak('friction_N'),
                  digit_peak_mm={k:peak(k+'_mm') for k in NAMES},
                  digit_peak_N={k:peak(k+'_N') for k in NAMES})
    holding = [r['normal_N'] for r in rows if 31 <= r['frame'] <= 96]
    if holding:
        record['grip_mean_N'] = float(np.mean(holding))
    if idx <= 4:
        after = [r['movement_from_equilibrium_mm'] for r in rows if r['frame'] >= 82]
        record['after_stop_mm'] = max(after) if after else None
        record['last_mm'] = rows[-1]['movement_from_equilibrium_mm']
    if idx >= 21:
        record['vertical_stroke_mm'] = float(np.ptp([r['hand_axis_mm'] for r in rows]))
    for end in ('neg', 'pos'):
        k = end+'_band_'
        if k+'rms_mm' in first:
            record[end+'_end'] = dict(peak_rms_mm=peak(k+'rms_mm'), peak_shape_mm=peak(k+'shape_mm'),
                                        max_direct_load_N=peak(k+'normal_N'))
    findings = []
    for key, limit in [('over_2_frames', 0), ('held_no_load_frames', 0),
                       ('plate_mm', .0001), ('pin_mm', .0001), ('max_volume_error_pct', 1.),
                       ('flipped_triangles', 0), ('friction_violation_N', 1.e-6)]:
        if record[key] > limit:
            findings.append(key)
    if idx >= 5 and len(rows) == COUNT and not mild:
        findings.append('no_mild_overlap')
    if idx <= 4 and active:
        findings.append('unexpected_load')
    record['findings'] = findings
    return record


def save(stem, metadata, records, rows, args):
    count = sum(r['loaded_frames'] for r in records)
    mild = sum(r['mild_frames'] for r in records)
    findings = {r['case']: r['findings'] for r in records if r['findings']}
    totals = dict(frames=len(rows), loaded_frames=count, mild_frames=mild,
                  mild_loaded_pct=100.*mild/count if count else None,
                  over_2_frames=sum(r['over_2_frames'] for r in records),
                  max_mm=max(r['max_mm'] for r in records),
                  worst_case=max(records, key=lambda r:r['max_mm'])['case'],
                  findings=findings)
    if not (args.dry_run or args.baseline):
        with (ROOT/(stem+'.csv')).open('w', encoding='utf-8-sig', newline='') as stream:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        data = dict(metadata=metadata, totals=totals, cases=records)
        (ROOT/(stem+'.json')).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                                   allow_nan=False, default=float), encoding='utf8')
    print('TOTAL', totals, flush=True)
    if args.strict:
        check(not findings, findings)


def combine(args):
    records, rows, metadata = [], [], None
    for part in args.merge:
        stem = 'contact133-'+part
        src = json.loads((ROOT/(stem+'.json')).read_text(encoding='utf8'))
        if metadata is None:
            metadata = src['metadata']
        check(metadata == src['metadata'], 'Mixed package or scene versions')
        records.extend(src['cases'])
        with (ROOT/(stem+'.csv')).open(encoding='utf-8-sig', newline='') as stream:
            rows.extend(csv.DictReader(stream))
    rows.sort(key=lambda r:(int(r['case']), int(r['frame'])))
    records.sort(key=lambda r:r['case'])
    ids = [r['case'] for r in records]
    check(ids == list(range(1, 23)), 'Merge requires all 22 cases, once each')
    check([(int(r['case']), int(r['frame'])) for r in rows] ==
          [(idx, f) for idx in ids for f in range(1, COUNT+1)], 'Missing or overlapping samples')
    save('contact133-01-22', metadata, records, rows, args)


def audit(args):
    import bpy
    from mathutils import Vector
    start, end = args.first, args.last or (22 if args.first == 1 else args.first)
    check(1 <= start <= end <= 22, 'Use one-based case indices 1..22')
    frames = sorted(set(map(int, args.frames.split(',')))) if args.frames else list(range(1, COUNT+1))
    check(1 <= min(frames) <= max(frames) <= COUNT, 'Invalid frame')
    archive, project = ROOT/'touchlab_tissue.zip', ROOT/'Mounted.blend'
    sys.path.insert(0, str(archive))
    bpy.ops.wm.open_mainfile(filepath=str(project))
    import touchlab_tissue as t
    check(str(archive) in t.__file__, 'Use factory startup for the local archive')
    version = tuple(t.bl_info['version'])
    check(version[:2] == (1, 27 if args.baseline else 33), version)
    metadata = dict(version=list(version), blender=bpy.app.version_string, fps=FPS,
                    package_sha256=fingerprint(archive), project_sha256=fingerprint(project),
                    depth='Maximum hand vertex depth to the closed deformed triangle surface in mm, plate excluded.',
                    segments='Index, middle, ring, little, thumb, each proximal to distal. Segment 15 is the palm.',
                    mild='Frame maximum between 0.10 and 1.50 mm inclusive, among frames with total normal load >0.05 N.',
                    deep='Frame maximum >2.00 mm. Longest run counts consecutive rendered frames only.',
                    banana='RMS displacement from first-frame equilibrium at 118..138 mm from center on each side, shape removes translation. Check direct band loads separately.')
    t.register()
    try:
        from touchlab_tissue import mount_lab as lab, palm, cushion
        sim = cushion.solver(t.flow, t.fixed)
        parts = np.full(len(sim.hand), 15, int)
        for i, layer in enumerate(sim.layers):
            for j, seg in enumerate(layer):
                parts[seg[9]] = i*3+j
        directions = [Vector(v).normalized() for v in ((.08714,.19825,1.),(-1.,.04731,.1835),(.1553,-.9972,-.3096))]
        records, rows = [], []
        for idx in range(start, end+1):
            s = next(s for s in bpy.data.scenes if s.get('tm_case') == idx-1)
            bpy.context.window.scene = s
            frame_rows, topo = collect(s, sim, parts, directions, frames, lab, palm)
            record = summary(frame_rows, topo)
            records.append(record)
            rows.extend(frame_rows)
            print('CASE', idx, record['peak_frame'], record['peak_part'], round(record['max_mm'], 4),
                  'mild', record['mild_frames'], 'deep', record['over_2_frames'], record['findings'], flush=True)
            lab.clear()
        suffix = '-sample' if len(frames) < COUNT else ''
        save('contact133-'+scene_range(start, end)+suffix, metadata, records, rows, args)
    finally:
        t.unregister()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('first', nargs='?', type=int, default=1)
    cli.add_argument('last', nargs='?', type=int)
    cli.add_argument('--frames')
    cli.add_argument('--merge', nargs='+')
    for opt in ('--baseline', '--dry-run', '--strict'):
        cli.add_argument(opt, action='store_true')
    argv = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else ([] if 'bpy' in sys.modules else sys.argv[1:])
    options = cli.parse_args(argv)
    combine(options) if options.merge else audit(options)
