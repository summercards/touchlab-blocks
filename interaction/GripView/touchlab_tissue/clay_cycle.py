"""Live and bakeable clay cycle, ceiling knead and grip lab for TouchLab Tissue 1.20.

Integrates the exact parameters and physics of ClayCycle / KneadFit into Blender:
- Anatomical wrist cup (cancels palm-to-MCP thickness taper without tilting forearm/cuff)
- Palm-up per-phalanx surface-adaptive closure via touchlab_fixed.subset + flow.finger_xyz
- Hydrostatic pocket seating & collar-tapered rounded interdigital cushion extrusion
- 2-level exact Loop subdivision (up to 10,242 verts / 20,480 tris) + Taubin fairing
- Full 5-stage climb-drop-catch-knead-stick-ceiling cycle AND standalone inverted knead mode
- Live manual Wrist dragging / slider tweaking + 1-click native Shape Key baking
"""
import math
from math import sin, cos, pi
from types import SimpleNamespace
import bpy
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from . import jelly_surface_solver as soft, dome, clay_material, grip

_busy = False
_caches = {}
_topo_cache = None

R_CORNER = 120.0
SEG_A = 268.0
SEG_B = SEG_A + pi * R_CORNER / 2.0
SEG_C = SEG_B + 140.0
SEG_D = SEG_C + pi * R_CORNER / 2.0
PATH_LEN = SEG_D + 238.0
M_FLIP = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
SCALE = 1.22

PARAM_SPECS = (
    ('clay_subdiv', 2, 0, 2, '圆滑细分级别：0=1280面粗格，1=5120面一级Loop，2=20480面二级Loop圆滑'),
    ('clay_taubin', 5, 0, 8, '保体积 Taubin 曲率光顺迭代次数'),
    ('clay_lift_gentle', 13.0, 0.0, 32.0, '轻档上下托压行程 (mm)'),
    ('clay_lift_firm', 22.5, 0.0, 38.0, '重档上下托压行程 (mm)'),
    ('clay_side_gentle', 12.0, 0.0, 30.0, '轻档左右揉动半幅行程 (mm)'),
    ('clay_side_firm', 22.0, 0.0, 36.0, '重档左右揉动半幅行程 (mm)'),
    ('clay_grip_gentle', 0.64, 0.10, 0.95, '轻档最大抓握输入'),
    ('clay_grip_firm', 0.92, 0.15, 0.98, '重档最大抓握输入'),
    ('clay_hand_squeeze', 0.84, 0.15, 0.96, '掌中接住后包裹揉压强度'),
    ('clay_wrist_cup', 0.120, 0.0, 0.24, '腕关节微托弧度，抵消手掌向掌指关节收薄锥度'),
    ('clay_pocket_seat', 1.0, 0.0, 1.6, '掌指凹槽与指根回填贴合强度'),
    ('clay_bulge', 1.0, 0.0, 1.6, '指缝与前腹圆润挤出强度'),
    ('clay_clearance', 0.26, 0.08, 0.90, '接触表面安全间隙 (mm)'),
    ('clay_gravity', 12.1, 4.0, 20.0, '倒挂悬垂等效重力 (m/s²)'),
    ('clay_overlap', 1.2, 0., 2., '受压时软体表面可贴入指腹的深度，毫米'),
    ('clay_manual_grip', 0.48, 0.0, 0.96, '手动交互模式下的握紧程度'),
)

MASS = ('clay_mass_kg', .5, .1, 2., '物体质量，千克。影响自重和惯性，不改变自由落体加速度')
FORCE = ('clay_finger_force', 1., 0., 1., '五指握力比例。自动揉压时调节原有施力曲线的幅度')
GRIP_SPECS = (
    ('clay_wrap', 1., 0., 1., '控制从张开到贴住柱面的手势，与加力分开'),
    *(('clay_force_'+digit, 1., 0., 1., label+'在总握力中的相对施力比例')
      for digit,label in zip(grip.DIGITS,grip.LABELS)),
)


def _set_prop(s, key, val, lo, hi, desc):
    if isinstance(val, int):
        s[key] = int(val)
        ui = s.id_properties_ui(key)
        ui.update(min=int(lo), max=int(hi), soft_min=int(lo), soft_max=int(hi), description=desc)
    else:
        s[key] = float(val)
        ui = s.id_properties_ui(key)
        ui.update(min=float(lo), max=float(hi), soft_min=float(lo), soft_max=float(hi), description=desc)


def ensure_props(s):
    if 'clay_manual' not in s:
        s['clay_manual'] = False
    lab = s.get('tl_clay_mode') == 'grip'
    if lab:
        for key in ('clay_rigid', 'clay_grip_demo'):
            if key not in s:
                s[key] = False
    for k, val, lo, hi, desc in (*PARAM_SPECS, MASS, FORCE, *(GRIP_SPECS if lab else ())):
        if k not in s:
            _set_prop(s, k, val, lo, hi, desc)


def get_cfg(s):
    ensure_props(s)
    if s.get('tl_clay_mode') == 'grip':
        return grip.settings(s)
    return SimpleNamespace(
        mode=str(s.get('tl_clay_mode', 'cycle')),
        mass_kg=float(np.clip(s['clay_mass_kg'], .1, 2.)),
        finger_force=float(np.clip(s['clay_finger_force'], 0., 1.)),
        manual=bool(s.get('clay_manual', False)),
        subdiv=int(np.clip(s.get('clay_subdiv', 2), 0, 2)),
        taubin=int(np.clip(s.get('clay_taubin', 5), 0, 8)),
        lift_gentle=float(np.clip(s.get('clay_lift_gentle', 13.0), 0., 32.)),
        lift_firm=float(np.clip(s.get('clay_lift_firm', 22.5), 0., 38.)),
        side_gentle=float(np.clip(s.get('clay_side_gentle', 12.0), 0., 30.)),
        side_firm=float(np.clip(s.get('clay_side_firm', 22.0), 0., 36.)),
        grip_gentle=float(np.clip(s.get('clay_grip_gentle', 0.64), .10, .95)),
        grip_firm=float(np.clip(s.get('clay_grip_firm', 0.92), .15, .98)),
        hand_squeeze=float(np.clip(s.get('clay_hand_squeeze', 0.84), .15, .96)),
        wrist_cup=float(np.clip(s.get('clay_wrist_cup', 0.120), 0., .24)),
        pocket_seat=float(np.clip(s.get('clay_pocket_seat', 1.0), 0., 1.6)),
        bulge=float(np.clip(s.get('clay_bulge', 1.0), 0., 1.6)),
        clearance=float(np.clip(s.get('clay_clearance', 0.26), .08, .90)),
        gravity=float(np.clip(s.get('clay_gravity', 12.1), 4.0, 20.0)),
        overlap=float(np.clip(s.get("clay_overlap",1.2),0.,2.)),
        manual_grip=float(np.clip(s.get('clay_manual_grip', 0.48), 0., .96)),
    )


def _ease(v):
    v = max(0., min(1., float(v)))
    return v * v * (3. - 2. * v)


def _path(u):
    t = np.clip((u - SEG_A) / R_CORNER, 0., pi / 2.) + np.clip((u - SEG_C) / R_CORNER, 0., pi / 2.)
    X = -148. - R_CORNER * np.sin(t) + np.maximum(SEG_A - u, 0.) + np.maximum(u - SEG_D, 0.)
    Z = R_CORNER * (1. - np.cos(t)) + np.clip(u - SEG_B, 0., 140.)
    return X, Z, t


def _path_basis(u):
    X, Z, t = _path(u)
    return np.array([X, 0., Z]), np.array([[cos(t), 0., sin(t)], [0., 1., 0.], [-sin(t), 0., cos(t)]])


def _room_clearance(pts):
    dx = np.maximum(0., -148. - pts[:, 0])
    dz = np.maximum(0., np.abs(pts[:, 2] - 190.) - 70.)
    return R_CORNER - np.hypot(dx, dz)


def _build_loop_subdiv(tri, n_verts, pin_mask):
    directed = tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    opposites = tri[:, [2, 0, 1]].ravel()
    sorted_e = np.sort(directed, axis=1)
    edges, inv = np.unique(sorted_e, axis=0, return_inverse=True)
    n_edges = len(edges)
    opp_lists = [[] for _ in range(n_edges)]
    for k_idx, e_id in enumerate(inv):
        opp_lists[e_id].append(opposites[k_idx])
    opp = np.array([lst if len(lst) == 2 else [lst[0], lst[0]] for lst in opp_lists], dtype=np.int32)
    i, j, k = tri.T
    a, b, c = inv.reshape(-1, 3).T + n_verts
    tri_next = np.array([[i, a, c], [a, j, b], [c, b, k], [a, b, c]]).transpose(0, 2, 1).reshape(-1, 3).astype(np.int32)
    e0, e1 = edges[:, 0], edges[:, 1]
    deg = np.bincount(np.r_[e0, e1], minlength=n_verts)
    beta = np.where(deg == 3, 3. / 16., 3. / (8. * np.maximum(deg, 1)))
    edge_pin = pin_mask[e0] & pin_mask[e1]
    pin_next = np.concatenate([pin_mask, edge_pin])

    def apply_loop(y, preserve_pins=False):
        nbr_sum = np.zeros_like(y)
        for ax in range(3):
            nbr_sum[:, ax] = np.bincount(e0, weights=y[e1, ax], minlength=n_verts) + np.bincount(e1, weights=y[e0, ax], minlength=n_verts)
        even = (1. - deg[:, None] * beta[:, None]) * y + beta[:, None] * nbr_sum
        odd = .375 * (y[e0] + y[e1]) + .125 * (y[opp[:, 0]] + y[opp[:, 1]])
        if preserve_pins:
            even[pin_mask] = y[pin_mask]
            odd[edge_pin] = .5 * (y[e0[edge_pin]] + y[e1[edge_pin]])
        return np.concatenate([even, odd], axis=0)

    return tri_next, edges, pin_next, apply_loop


def _get_topo(flow, fixed):
    global _topo_cache
    if _topo_cache is not None:
        return _topo_cache

    import io, pkgutil
    with np.load(io.BytesIO(pkgutil.get_data(__package__, 'template.npz'))) as data:
        parts = [tuple(data[f'part{digit}_{index}'] for index in range(10)) for digit in range(5)]
        bind = data['bind'].astype(float)
        faces = data['faces']
        polygons = [row.tolist() for row in np.split(data['loops'],np.cumsum(data['counts'])[:-1])]
        uv = data['uv'].astype(float)
        tri0, edges0 = data['tri'], data['edges']
    rest = uv * [91,72,62] + [0,0,44]
    rest[:,2] = np.maximum(0,rest[:,2])
    rest[:,:2] *= 1 - .09 * uv[:,2,None]
    rest /= 40.
    pins0 = rest[:,2] < 1e-5
    deg0 = np.bincount(edges0.ravel())
    V0 = soft.volume_only(rest,tri0)


    wrist_weight = np.array([_ease((y - 12.) / 24.) for y in bind[:, 1]])
    seg_pads = []
    for i, part in enumerate(parts):
        idx = part[9]
        w_bone = part[8]
        local_z = bind[idx, 2]
        dom = np.argmax(w_bone, axis=1)
        pads_i = []
        for j in range(3):
            sel = np.flatnonzero((dom == j) & (local_z < (-2.5 if i == 4 else -4.0)))
            if len(sel) > 48:
                sel = sel[::max(1, len(sel) // 48)]
            pads_i.append(fixed.subset(part, sel))
        seg_pads.append(pads_i)

    distal = [
        np.flatnonzero(np.linalg.norm(bind - tip, axis=1) < 8.5)
        for tip in [(-34, 168, -3), (-9, 178, -3), (15, 170, -3), (36, 146, -4)]
    ]

    tri1, _, pins1, loop1 = _build_loop_subdiv(tri0, len(rest), pins0)
    tri2, edges_l1, pins2, loop2 = _build_loop_subdiv(tri1, len(pins1), pins1)
    edges_l2 = np.unique(np.sort(tri2[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    deg1 = np.bincount(edges_l1.ravel(), minlength=len(pins1)).clip(1)
    deg2 = np.bincount(edges_l2.ravel(), minlength=len(pins2)).clip(1)

    coll = soft.Collider.__new__(soft.Collider)
    coll.faces = faces.tolist()

    top_anchor = np.array([90., 0., 380.])
    ref = rest * np.array([-40., 40., -40.])
    fixed_ceiling_pts0 = top_anchor + ref
    anchor1 = loop1(fixed_ceiling_pts0, preserve_pins=True)
    anchor2 = loop2(anchor1, preserve_pins=True)
    anchor1[pins1, 2] = 380.0
    anchor2[pins2, 2] = 380.0

    _topo_cache = SimpleNamespace(
        flow=flow, fixed=fixed, polygons=polygons, parts=parts, bind=bind, faces=faces,
        wrist_weight=wrist_weight, seg_pads=seg_pads, distal=distal,
        rest=rest, pins0=pins0, tri0=tri0, edges0=edges0, deg0=deg0, V0=V0,
        tri1=tri1, pins1=pins1, edges1=edges_l1, deg1=deg1, loop1=loop1, anchor1=anchor1,
        tri2=tri2, pins2=pins2, edges2=edges_l2, deg2=deg2, loop2=loop2, anchor2=anchor2,
        coll=coll, top_anchor=top_anchor, ref=ref, fixed0=fixed_ceiling_pts0,
    )
    return _topo_cache



def _map_hand_world_rel(T, pts, vert_indices, cup_ang):
    out = pts.copy()
    w = T.wrist_weight[vert_indices] if vert_indices is not None else T.wrist_weight
    mask = w > 1e-6
    if np.any(mask) and abs(cup_ang) > 1e-6:
        ang = cup_ang * w[mask]
        ca = np.cos(ang); sa = np.sin(ang)
        dy = out[mask, 1] - 20.0; dz = out[mask, 2]
        out[mask, 1] = 20.0 + dy * ca + dz * sa
        out[mask, 2] = -dy * sa + dz * ca
    return SCALE * (out @ M_FLIP)


def _signed_clearance(pts_world, bvh):
    vals = np.empty(len(pts_world))
    for k, pt in enumerate(pts_world):
        near, normal, _, _ = bvh.find_nearest(Vector(pt))
        vals[k] = float((Vector(pt) - near).dot(normal)) if near is not None else 1e3
    return vals


def _open_hand_pose(T, open_amt=0.0, cup_ang=0.118):
    twists = [-.115, -.042, .046, .128, .09 + .15 * open_amt]
    angles = np.zeros((5, 3))
    for i in range(4):
        angles[i] = np.array([0.16, 0.16, 0.14]) + open_amt * np.array([0.45, 0.48, 0.42])
    angles[4] = np.array([0.15, 0.15, 0.13]) + open_amt * np.array([0.24, 0.55, 0.56])
    beta = -0.58 * open_amt
    p = T.bind.copy()
    for i, part in enumerate(T.parts):
        p[part[-1]] = T.flow.finger_xyz(part, np.zeros(3), np.eye(3), -angles[i], twists[i])
    T_mat = np.array([[cos(beta), 0, sin(beta)], [0, 1, 0], [-sin(beta), 0, cos(beta)]])
    p[T.parts[4][-1]] = (p[T.parts[4][-1]] - T.parts[4][0]) @ T_mat.T + T.parts[4][0]
    return _map_hand_world_rel(T, p, None, cup_ang), angles, beta


def _fit_hand_pose(T, W, effort, prev_angles, prev_beta, bvh, base_cup=0.120, z_top_limit=332.0):
    cup_ang = base_cup + 0.030 * effort
    solved_angles = np.zeros((5, 3))
    twists = [-.115, -.042, .046, .128, .09 + .17 * effort]
    indent = np.array([1.6 + 10.8 * effort, 1.5 + 15.2 * effort, 1.3 + 17.8 * effort])
    z_caps = (z_top_limit - 21.0, z_top_limit - 10.0, z_top_limit)

    for i in range(4):
        yaw = twists[i]
        a_cur = np.array([0.14, 0.14, 0.12])
        max_hi = (0.62 + 0.28 * effort, 0.70 + 0.30 * effort, 0.62 + 0.28 * effort)
        for j in range(3):
            sub_part = T.seg_pads[i][j]
            sub_idx = sub_part[9]
            lo = (0.24 + 0.12 * effort) if j == 0 else (0.20 + 0.12 * effort)
            hi = max(lo + 0.02, max_hi[j])
            aim = -indent[j] * (1.10 if i in (0, 3) else 1.0)
            def eval_joint(ang_val):
                a_cur[j] = ang_val
                qb = T.flow.finger_xyz(sub_part, np.zeros(3), np.eye(3), -a_cur, yaw)
                qw = _map_hand_world_rel(T, qb, sub_idx, cup_ang) + W
                if qw[:, 2].max() > z_caps[j]:
                    return -1e3
                return float(_signed_clearance(qw, bvh).min()) - aim
            if eval_joint(hi) < -500.:
                lo_z, hi_z = lo, hi
                for _ in range(8):
                    mid_z = 0.5 * (lo_z + hi_z)
                    if eval_joint(mid_z) < -500.:
                        hi_z = mid_z
                    else:
                        lo_z = mid_z
                hi = max(lo, lo_z)
            if eval_joint(hi) >= 0.0:
                a_cur[j] = hi
            elif eval_joint(lo) <= 0.0:
                a_cur[j] = lo
            else:
                for _ in range(9):
                    mid = 0.5 * (lo + hi)
                    if eval_joint(mid) < 0.0:
                        hi = mid
                    else:
                        lo = mid
                a_cur[j] = lo
        solved_angles[i] = a_cur

    t_part = T.parts[4]; t_yaw = twists[4]
    best_u = 0.26 + 0.72 * effort; lo_u, hi_u = 0.14, best_u
    t_aim = -(1.2 + 10.0 * effort)
    def eval_thumb(u_val):
        ang_t = np.array([0.15, 0.15, 0.13]) + u_val * np.array([0.26, 0.62, 0.64])
        beta_t = -0.62 * u_val
        T_mat = np.array([[cos(beta_t), 0, sin(beta_t)], [0, 1, 0], [-sin(beta_t), 0, cos(beta_t)]])
        d_min = 1e3
        for j in (0, 1, 2):
            sp = T.seg_pads[4][j]
            qb = T.flow.finger_xyz(sp, np.zeros(3), np.eye(3), -ang_t, t_yaw)
            qb = (qb - t_part[0]) @ T_mat.T + t_part[0]
            qw = _map_hand_world_rel(T, qb, sp[9], cup_ang) + W
            if qw[:, 2].max() > z_top_limit - 3.0:
                return -1e3
            d_min = min(d_min, float(_signed_clearance(qw, bvh).min()))
        return d_min - t_aim
    if eval_thumb(hi_u) < 0.0 and eval_thumb(lo_u) > 0.0:
        for _ in range(8):
            mid_u = 0.5 * (lo_u + hi_u)
            if eval_thumb(mid_u) < 0.0:
                hi_u = mid_u
            else:
                lo_u = mid_u
        best_u = lo_u
    solved_angles[4] = np.array([0.15, 0.15, 0.13]) + best_u * np.array([0.26, 0.62, 0.64])
    target_beta = -0.62 * best_u

    if prev_angles is not None:
        solved_angles = prev_angles + 0.40 * (solved_angles - prev_angles)
        target_beta = prev_beta + 0.40 * (target_beta - prev_beta)

    p = T.bind.copy()
    for i, part in enumerate(T.parts):
        p[part[-1]] = T.flow.finger_xyz(part, np.zeros(3), np.eye(3), -solved_angles[i], twists[i])
    T_mat = np.array([[cos(target_beta), 0, sin(target_beta)], [0, 1, 0], [-sin(target_beta), 0, cos(target_beta)]])
    p[T.parts[4][-1]] = (p[T.parts[4][-1]] - T.parts[4][0]) @ T_mat.T + T.parts[4][0]
    return _map_hand_world_rel(T, p, None, cup_ang), solved_angles, target_beta


def _taubin(pts, e_a, e_b, deg, pin_m, iters=5, lam=.48, mu=-.502):
    if iters <= 0:
        return pts
    cur = pts.copy()
    free = ~pin_m if pin_m is not None else np.ones(len(pts), dtype=bool)
    for _ in range(iters):
        for coef in (lam, mu):
            avg = np.empty_like(cur)
            for ax in range(3):
                avg[:, ax] = (np.bincount(e_a, cur[e_b, ax], len(cur)) + np.bincount(e_b, cur[e_a, ax], len(cur))) / deg
            cur[free] += coef * (avg[free] - cur[free])
    return cur


def refine_frame(T, p0, hand_world, effort, stage_info, cfg):
    subdiv = cfg.subdiv
    if subdiv == 0:
        pts = p0.copy()
        if stage_info['ceiling_locked']:
            pts[T.pins0] = T.fixed0[T.pins0]
        return pts, T.tri0, 0, soft.volume_only(pts / 40., T.tri0) / T.V0, 0.0

    preserve_p = stage_info['preserve_pins']
    ceil_locked = stage_info['ceiling_locked']
    stick_blend = stage_info['stick_blend']
    walk_stage = stage_info['walk_stage']
    hand_active = stage_info['hand_active']

    e1_a, e1_b = T.edges1.T
    def smooth1(val):
        return .22 * val + .78 * (np.bincount(e1_a, val[e1_b], len(val)) + np.bincount(e1_b, val[e1_a], len(val))) / T.deg1

    y1 = T.loop1(p0, preserve_pins=preserve_p)
    if cfg.taubin > 0:
        y1 = _taubin(y1, e1_a, e1_b, T.deg1, T.pins1 if preserve_p else None, iters=cfg.taubin + 1, lam=.50, mu=-.525)

    weight1_ceil = np.clip((380. - T.anchor1[:, 2]) / 42., 0., 1.)[:, None]
    weight1_ceil = weight1_ceil ** 2 * (3. - 2. * weight1_ceil)
    collar1_ceil = np.clip((348. - T.anchor1[:, 2]) / 40., .04, 1.)

    if hand_active:
        T.coll.rebuild(hand_world)
        C = np.array([y1[:, 0].mean(), y1[:, 1].mean(), min(324., y1[:, 2].mean() + 4.) if ceil_locked else y1[:, 2].mean()])
        rad = np.linalg.norm(y1 - C, axis=1)
        U = (y1 - C) / np.maximum(rad[:, None], 1e-6)
        raw_hits = [T.coll.tree.ray_cast(Vector(C), Vector(t), 168.)[3] for t in U]
        has_hit = np.array([h is not None for h in raw_hits])
        cap = np.array([(h if h is not None else 198.) for h in raw_hits]) - (cfg.clearance + .02)
        lim = np.minimum(rad + 30., cap)
        for _ in range(8):
            tmp = lim.copy()
            np.minimum.at(tmp, e1_a, lim[e1_b] + 3.5)
            np.minimum.at(tmp, e1_b, lim[e1_a] + 3.5)
            lim = np.minimum(lim, .60 * tmp + .40 * smooth1(tmp))
        pressure = np.maximum(0., rad - lim)
        spread = pressure.copy()
        for _ in range(5):
            spread = smooth1(spread)
        base = rad - spread

        w_free = weight1_ceil[:, 0] if ceil_locked else np.ones(len(y1))
        c_belly = collar1_ceil if ceil_locked else np.ones(len(y1))

        if cfg.pocket_seat > 0.:
            gap_to_hand = np.maximum(0., cap - base)
            seat = np.where(
                has_hit & (gap_to_hand < 8.5),
                np.minimum(gap_to_hand * .90, cfg.pocket_seat * (2.2 + 5.0 * effort) * np.exp(-((gap_to_hand / 5.5) ** 2))),
                0.
            ) * w_free
            for _ in range(2):
                seat = smooth1(seat)
            base = np.minimum(lim, base + seat)

        for _ in range(4):
            base = np.minimum(lim, smooth1(base))

        roll = np.maximum(0., rad - base)
        for _ in range(12):
            roll = smooth1(roll)
        mobility = (.55 + 1.35 * cfg.bulge * np.tanh(roll / 4.5) + .32 * np.maximum(0., -U[:, 1])) * np.clip((lim - base) / 7.5, .04, 1.) * c_belly

        if cfg.bulge > 0.:
            tips = np.array([T.coll.vertices[idx].mean(0) for idx in T.distal])
            wave = np.zeros(len(U))
            for left, right in zip(tips, tips[1:]):
                valley = (left + right) * .5 - C
                valley[2] += 1.0
                valley /= np.maximum(np.linalg.norm(valley), 1e-6)
                wave += np.exp((U @ valley - 1.) / .028)
            base += wave * (4.4 * cfg.bulge * np.clip((effort - .24) / .55, 0., 1.)) * np.clip((lim - base) / 9., 0., 1.) * c_belly

        for _ in range(4):
            base = np.minimum(lim, smooth1(base))

        V1_target = soft.volume_only(y1 - C, T.tri1)
        shift = 0.
        w_col = weight1_ceil if ceil_locked else np.ones((len(y1), 1))
        for _ in range(8):
            r = np.minimum(lim, base + shift * mobility)
            for _ in range(2):
                r = np.minimum(lim, smooth1(r))
            pts1 = (1. - w_col) * (y1 - C) + w_col * (U * r[:, None])
            pts1[:, 2] = np.minimum(379.85 - C[2], pts1[:, 2])
            if ceil_locked:
                pts1[T.pins1] = T.anchor1[T.pins1] - C
            shift += 26. * (1. - soft.volume_only(pts1, T.tri1) / V1_target)
        y1 = C + pts1
        if ceil_locked:
            y1[T.pins1] = T.anchor1[T.pins1]

        free_mask1 = ~T.pins1 if ceil_locked else np.ones(len(y1), dtype=bool)
        tri1_list = T.tri1.tolist()
        for step1 in range(26):
            if step1 == 0:
                ids1 = np.flatnonzero(free_mask1)
            else:
                hits1 = BVHTree.FromPolygons(y1.tolist(), tri1_list, all_triangles=True).overlap(T.coll.tree)
                if not hits1:
                    break
                ids1 = np.unique(T.tri1[[q[0] for q in hits1]])
                ids1 = ids1[free_mask1[ids1]]
            if not len(ids1):
                break
            pts_c1 = T.coll.contacts(y1[ids1], cfg.clearance + step1 * .15)
            if pts_c1:
                idx1 = np.array([ids1[t] for t, v in pts_c1])
                y1[idx1] = np.array([v for t, v in pts_c1])
        y1[:, 2] = np.minimum(380., y1[:, 2])
        if ceil_locked:
            y1[T.pins1] = T.anchor1[T.pins1]

    if subdiv == 1:
        if walk_stage:
            nearest = np.column_stack((np.maximum(y1[:, 0], -148.), y1[:, 1], np.clip(y1[:, 2], 120., 260.)))
            delta = y1 - nearest
            y1 = nearest + delta * np.minimum(1., R_CORNER / np.maximum(1e-6, np.linalg.norm(delta, axis=1, keepdims=True)))
        if 0. < stick_blend < 1.:
            y1[T.pins1] = y1[T.pins1] * (1. - stick_blend) + T.anchor1[T.pins1] * stick_blend
        y1[:, 2] = np.minimum(380., y1[:, 2])
        if ceil_locked:
            y1[T.pins1] = T.anchor1[T.pins1]
        slip = float(np.abs(y1[T.pins1] - T.anchor1[T.pins1]).max()) if ceil_locked else 0.0
        V_ref1 = soft.volume_only(T.loop1(T.fixed0, True), T.tri1)
        return y1, T.tri1, 0, soft.volume_only(y1, T.tri1) / V_ref1, slip

    # Level 2 Loop Subdivision + Taubin Fairing -> 10,242 verts / 20,480 tris!
    e2_a, e2_b = T.edges2.T
    y2 = T.loop2(y1, preserve_pins=preserve_p)
    if cfg.taubin > 0:
        y2 = _taubin(y2, e2_a, e2_b, T.deg2, T.pins2 if preserve_p else None, iters=cfg.taubin, lam=.48, mu=-.502)

    if walk_stage:
        nearest = np.column_stack((np.maximum(y2[:, 0], -148.), y2[:, 1], np.clip(y2[:, 2], 120., 260.)))
        delta = y2 - nearest
        y2 = nearest + delta * np.minimum(1., R_CORNER / np.maximum(1e-6, np.linalg.norm(delta, axis=1, keepdims=True)))

    if 0. < stick_blend < 1.:
        y2[:, 2] = np.minimum(380., y2[:, 2])
        y2[T.pins2] = y2[T.pins2] * (1. - stick_blend) + T.anchor2[T.pins2] * stick_blend

    y2[:, 2] = np.minimum(380., y2[:, 2])
    if ceil_locked:
        y2[T.pins2] = T.anchor2[T.pins2]

    err = 0
    if hand_active:
        free_mask2 = ~T.pins2 if ceil_locked else np.ones(len(y2), dtype=bool)
        tri2_list = T.tri2.tolist()
        for step2 in range(32):
            if step2 == 0:
                ids2 = np.flatnonzero(free_mask2)
            else:
                hits2 = BVHTree.FromPolygons(y2.tolist(), tri2_list, all_triangles=True).overlap(T.coll.tree)
                err = len(hits2)
                if not err:
                    break
                ids2 = np.unique(T.tri2[[q[0] for q in hits2]])
                ids2 = ids2[free_mask2[ids2]]
            if not len(ids2):
                break
            pts_c2 = T.coll.contacts(y2[ids2], max(.16, cfg.clearance - .08) + step2 * .10)
            if pts_c2:
                idx2 = np.array([ids2[t] for t, v in pts_c2])
                y2[idx2] = np.array([v for t, v in pts_c2])
        y2[:, 2] = np.minimum(380., y2[:, 2])
        if ceil_locked:
            y2[T.pins2] = T.anchor2[T.pins2]
        err = len(BVHTree.FromPolygons(y2.tolist(), tri2_list, all_triangles=True).overlap(T.coll.tree))

    slip = float(np.abs(y2[T.pins2] - T.anchor2[T.pins2]).max()) if ceil_locked else 0.0
    V_ref2 = soft.volume_only(T.loop2(T.loop1(T.fixed0, True), True), T.tri2)
    return y2, T.tri2, err, soft.volume_only(y2, T.tri2) / V_ref2, slip



def simulate(T, cfg):
    rest, pins, tri, V = T.rest, T.pins0, T.tri0, T.V0
    tri_list = tri.tolist()
    d = dict(edges=T.edges0, degree=T.deg0, tri=tri, pins=pins.copy())
    a,b = T.edges0.T
    path, path_basis, ease = _path, _path_basis, _ease
    room_clearance = _room_clearance
    def lengths(y):
        return np.linalg.norm(y[a] - y[b], axis=1)

    def elastic(x_arr, base, it):
        d['x'] = x_arr
        d['edge_lengths'] = lengths(base)
        for _ in range(it):
            soft.edge_solve(d, base, 1 / 240, 160)
            soft.volume_solve(d, V)
        return x_arr

    def smooth(val):
        return .22 * val + .78 * (np.bincount(a, val[b], len(val)) + np.bincount(b, val[a], len(val))) / d['degree']

    fps = 60
    N = 1160
    F_RELEASE = 338
    F_KNEAD_HAND = 418
    F_LIFT_START = 556
    F_STICK_START = 598
    F_STICK_LOCK = 620
    F_KNEAD_START = 640

    top_anchor = np.array([90., 0., 380.])
    ref = rest * np.array([-40., 40., -40.])
    H_BODY = -ref[:, 2].min()
    wgt = -ref[:, 2] / H_BODY
    shear_wgt = np.where(wgt > 0., np.power(np.maximum(wgt, 0.), .74), 0.)
    collar_neck = wgt * (1. - wgt) * 4.
    free_wgt = np.clip(wgt / .61, 0., 1.)
    free_wgt = free_wgt ** 2 * (3. - 2. * free_wgt)
    fixed_ceiling_pts = top_anchor + ref

    omega, damp = dome.mode_coefficients(1, .28, .8, 1.12)
    reduced_mass = 2.*cfg.mass_kg/(cfg.mass_kg+MASS[1])
    omega /= math.sqrt(reduced_mass)
    gravity_ceil = cfg.gravity * 1000.
    sag_ceil = gravity_ceil / omega[0] ** 2

    coll = soft.Collider.__new__(soft.Collider)
    coll.faces = T.polygons

    def walk_drive(t_sec):
        T_walk = 5.20
        acc = .42
        t = min(T_walk, max(0., t_sec - .12))
        k = (t * t / (2. * acc) if t < acc else T_walk - acc - (T_walk - t) ** 2 / (2. * acc) if t > T_walk - acc else t - acc / 2.) / (T_walk - acc)
        phase = 2. * pi * 14. * k
        u = PATH_LEN * (k - .42 * sin(phase) / (28. * pi))
        return u, phase, sin(pi * k) ** .35

    def ceiling_knead_drive(f):
        idx = f - F_KNEAD_START
        u = idx % 260
        heavy = idx >= 260
        def pulse(t0, t1, t2, t3):
            return ease((u - t0) / (t1 - t0)) * (1. - ease((u - t2) / (t3 - t2)))
        vertical = pulse(6, 20, 23, 37) + pulse(39, 53, 56, 71)
        squeeze = pulse(72, 96, 110, 133)
        knead_hold = pulse(122, 138, 220, 240)
        wrap_env = pulse(70, 90, 223, 244)
        ph = (u - 132) / 92.
        side_raw = sin(4. * pi * ph) * pulse(132, 140, 215, 224)
        side = math.tanh(1.55 * side_raw) / math.tanh(1.55) if heavy else side_raw

        base_z = 380. - H_BODY - sag_ceil - 9.0
        lift_z = (
            vertical * (cfg.lift_firm if heavy else cfg.lift_gentle)
            + squeeze * (18.0 if heavy else 11.5)
            + knead_hold * (14.5 if heavy else 9.8)
        )
        effort = (
            0.18
            + (0.20 if heavy else 0.12) * vertical
            + (0.24 if heavy else 0.17) * wrap_env
            + (0.44 if heavy else 0.29) * squeeze
            + (0.27 if heavy else 0.19) * knead_hold
        )
        effort = min(0.92 if heavy else 0.64, effort) * (cfg.grip_firm / .92 if heavy else cfg.grip_gentle / .64)
        X = 182.0 + side * (cfg.side_firm if heavy else cfg.side_gentle) - 3.0 * squeeze - 1.5 * knead_hold
        Y = -4.5 * squeeze + (4.5 if heavy else 2.5) * sin(2. * pi * ph) * knead_hold
        return np.array([X, Y, base_z + lift_z]), effort, heavy

    def drive(f):
        u = f % 288
        heavy = f >= 288
        def pulse(t0, t1, t2, t3):
            return ease((u - t0) / (t1 - t0)) * (1 - ease((u - t2) / (t3 - t2)))
        vertical = pulse(7, 22, 25, 40) + pulse(42, 57, 60, 77)
        squeeze = pulse(78, 104, 120, 145)
        knead_hold = pulse(132, 150, 243, 264)
        wrap_env = pulse(76, 98, 246, 268)
        ph = (u - 142) / 104.
        side_raw = sin(4 * pi * ph) * pulse(142, 151, 236, 246)
        side = math.tanh(1.55 * side_raw) / math.tanh(1.55) if heavy else side_raw

        base_z = 380 - H_BODY - sag_ceil - 9.0
        lift_z = (
            vertical * (cfg.lift_firm if heavy else cfg.lift_gentle)
            + squeeze * (18.0 if heavy else 11.5)
            + knead_hold * (14.5 if heavy else 9.8)
        )
        effort = (
            0.18
            + (0.20 if heavy else 0.12) * vertical
            + (0.24 if heavy else 0.17) * wrap_env
            + (0.44 if heavy else 0.29) * squeeze
            + (0.27 if heavy else 0.19) * knead_hold
        )
        effort = min(0.92 if heavy else 0.64, effort) * (cfg.grip_firm / .92 if heavy else cfg.grip_gentle / .64)
        X = 182.0 + side * (cfg.side_firm if heavy else cfg.side_gentle) - 3.0 * squeeze - 1.5 * knead_hold
        Y = -4.5 * squeeze + (4.5 if heavy else 2.5) * sin(2 * pi * ph) * knead_hold
        return np.array([X, Y, base_z + lift_z]), effort, heavy

    def ceiling_skinbase(q_vec):
        local = ref.copy()
        local[:, 2] -= q_vec[2] * wgt
        local[:, :2] += shear_wgt[:, None] * q_vec[:2]
        if q_vec[0] > 0.:
            left_trail = np.clip(-ref[:, 0] / 88., 0., 1.)
            local[:, 0] += min(16., .52 * q_vec[0]) * left_trail * collar_neck
        width = 0.
        for _ in range(6):
            temp = local.copy()
            temp[:, :2] += ref[:, :2] * (width * free_wgt[:, None])
            width += .55 * (1. - soft.volume_only(temp / 40., tri) / V)
        return top_anchor + temp

    def support_ceiling(base, W, effort, q_vec):
        center = top_anchor + np.array([.64 * q_vec[0], .64 * q_vec[1], -.46 * (H_BODY + q_vec[2])])
        r = np.linalg.norm(base - center, axis=1)
        U = (base - center) / r[:, None]
        org = soft.Vector(center - W)
        raw_hits = [coll.tree.ray_cast(org, soft.Vector(t), 175.)[3] for t in U]
        has_hit = np.array([h is not None for h in raw_hits])
        cap = np.array([(h if h is not None else 210.) for h in raw_hits]) - cfg.clearance
        lim = np.minimum(r + 40., cap)
        for _ in range(8):
            tmp = lim.copy()
            np.minimum.at(tmp, a, lim[b] + 6.0)
            np.minimum.at(tmp, b, lim[a] + 6.0)
            lim = np.minimum(lim, .62 * tmp + .38 * smooth(tmp))
        dent = np.maximum(0., r - lim)
        for _ in range(4):
            dent = np.maximum(smooth(dent), .80 * dent)
        gap_to_hand = np.maximum(0., cap - r)
        pocket = cfg.pocket_seat * np.where(has_hit & (gap_to_hand < 15.), np.minimum(gap_to_hand, (3.5 + 8.5 * effort) * np.exp(-((gap_to_hand / 9.5) ** 2))), 0.) * free_wgt
        for _ in range(2):
            pocket = smooth(pocket)
        collar_taper = np.clip((350. - base[:, 2]) / 38., .05, 1.)
        mob = np.clip((lim - r + dent) / 10., .04, 1.) * free_wgt * collar_taper * (1. + .30 * np.maximum(0., -U[:, 1]))
        offset = 0.
        for _ in range(10):
            rr = np.minimum(r - dent + pocket + offset * mob, lim)
            pts = base + U * ((rr - r) * free_wgt)[:, None]
            pts[:, 2] = np.minimum(380., pts[:, 2])
            offset += 38. * (1. - soft.volume_only((pts - top_anchor) / 40., tri) / V)
        return pts

    def support_palm(base_pts, W, effort):
        center = base_pts.mean(0)
        r = np.linalg.norm(base_pts - center, axis=1)
        U = (base_pts - center) / np.maximum(r[:, None], 1e-6)
        org = soft.Vector(center - W)
        raw_hits = [coll.tree.ray_cast(org, soft.Vector(t), 165.)[3] for t in U]
        has_hit = np.array([h is not None for h in raw_hits])
        cap = np.array([(h if h is not None else 195.) for h in raw_hits]) - cfg.clearance
        lim = np.minimum(r + 36., cap)
        for _ in range(7):
            tmp = lim.copy()
            np.minimum.at(tmp, a, lim[b] + 6.5)
            np.minimum.at(tmp, b, lim[a] + 6.5)
            lim = np.minimum(lim, .60 * tmp + .40 * smooth(tmp))
        dent = np.maximum(0., r - lim)
        for _ in range(4):
            dent = np.maximum(smooth(dent), .82 * dent)
        gap_to_hand = np.maximum(0., cap - r)
        pocket = cfg.pocket_seat * np.where(has_hit & (gap_to_hand < 14.), np.minimum(gap_to_hand, (3.4 + 8.5 * effort) * np.exp(-((gap_to_hand / 9.0) ** 2))), 0.)
        for _ in range(2):
            pocket = smooth(pocket)
        mob = np.clip((lim - r + dent) / 11., .08, 1.) * (.82 + .34 * np.maximum(0., -U[:, 1]) + .26 * np.maximum(0., U[:, 2]))
        for _ in range(2):
            mob = smooth(mob)
        offset = 0.
        for _ in range(9):
            rr = np.minimum(r - dent + pocket + offset * mob, lim)
            pts = center + U * rr[:, None]
            pts[:, 2] = np.minimum(380., pts[:, 2])
            offset += 34. * (1. - soft.volume_only(pts / 40., tri) / V)
        return pts

    q_walk = 0.; qd_walk = 0.; tilt_walk = 0.; td_walk = 0.; prev_vel_u = 0.; prev_u_walk = 0.
    sink = 0.; sv = 0.; shear_imp = 0.; ds_imp = 0.; breath_imp = 0.; db_imp = 0.
    impact_frame = None

    shape_mm = ref.copy()
    shape_mm_center = shape_mm.mean(0)
    shape_rel_mm = shape_mm - shape_mm_center
    H_BELOW_COM = -float(shape_rel_mm[:, 2].min())
    H_ABOVE_COM = float(shape_rel_mm[:, 2].max())

    com_pos = np.array([90., 0., 310.])
    com_vel = np.zeros(3)
    q_ceil = np.array([0., 0., sag_ceil])
    v_ceil = np.zeros(3)
    touch_ceil = 0

    P_hand, prev_angles, prev_beta = _open_hand_pose(T, 0.0)
    coll.rebuild(P_hand)
    previous = None
    h_sub = 1. / 240.
    base_z_ceil_cradle = 380. - H_BODY - sag_ceil - 9.0

    inverted = cfg.mode == 'inverted'
    if inverted:
        F_RELEASE = F_KNEAD_START = -28
        last_ceil_pts = ceiling_skinbase(q_ceil)
        x_prev = last_ceil_pts / 40.
        prev_angles = None
    for f in (range(-28,576) if inverted else range(N)):
        stage = 1 if f < F_RELEASE else (2 if f < F_KNEAD_HAND else (3 if f < F_LIFT_START else (4 if f < F_KNEAD_START else 5)))
        effort = 0.0; hits = 0

        if f < F_KNEAD_START:
            enter = ease((f - 245.) / 82.)
            W_x = 182.0 + 360.0 * (1. - enter)
            W_y = 0.0
            W_z = 92.0 + 34.0 * enter + sink

            if f >= F_KNEAD_HAND and f < F_LIFT_START:
                def spulse(a0, a1, a2, a3):
                    return ease((f - a0) / (a1 - a0)) * (1. - ease((f - a2) / (a3 - a2)))
                sq1 = spulse(422, 446, 460, 482)
                sq2 = spulse(488, 512, 526, 548)
                hold_in_hand = spulse(418, 434, 534, 554)
                effort = 0.22 + 0.56 * (sq1 + 1.05 * sq2) + 0.10 * hold_in_hand
                effort = min(0.84, effort) * (cfg.hand_squeeze / .84)
                W_x = 182.0 - 3.0 * (sq1 + sq2) + 9.0 * sin(2. * pi * (f - 420.) / 128.) * hold_in_hand
                W_y = -4.0 * (sq1 + sq2)
                W_z = 126.0 + sink + 5.0 * (sq1 + sq2)
            elif f >= F_LIFT_START:
                up_t = ease((f - F_LIFT_START) / float(F_STICK_START + 8 - F_LIFT_START))
                settle_t = ease((f - (F_STICK_LOCK - 2)) / float(F_KNEAD_START - (F_STICK_LOCK - 2)))
                z_press_peak = 259.0
                W_z = (126.0 + sink) * (1. - up_t) + z_press_peak * up_t
                W_z = W_z * (1. - settle_t) + base_z_ceil_cradle * settle_t
                effort = 0.36 * (1. - settle_t) + 0.18 * settle_t
                W_x = 182.0; W_y = 0.0
            elif impact_frame is not None:
                catch_age = (f - impact_frame) / 60.0
                effort = 0.22 * ease((catch_age - 0.05) / 0.30)

            W = np.array([W_x, W_y, W_z])
            drive_effort = effort
            effort *= cfg.finger_force

        if f < F_RELEASE:
            d['pins'][:] = pins
            for sub_j in range(4):
                t_w = (f - .75 + .25 * sub_j) / float(fps)
                u_pos, phase, env = walk_drive(t_w)
                origin, M = path_basis(u_pos)
                if f == 0 and sub_j == 0:
                    prev_u_walk = u_pos; prev_vel_u = 0.
                speed_u = (u_pos - prev_u_walk) / h_sub
                acc_u = np.clip((speed_u - prev_vel_u) / h_sub, -1800., 1800.)
                prev_u_walk = u_pos; prev_vel_u = speed_u
                goal_q = dome.gravity_sag(9.81, 1, 1) * (.34 if M[2, 2] >= 0. else .21) * M[2, 2] + env * 5.0 * cos(phase)
                qd_walk += h_sub * (omega[0] ** 2 * (goal_q - q_walk) - 2. * omega[0] * damp[0] * qd_walk)
                q_walk += h_sub * qd_walk
                td_walk += h_sub * (omega[1] ** 2 * (-5.2 * M[0, 2] - tilt_walk) - 2. * omega[1] * damp[1] * td_walk + .22 * acc_u)
                tilt_walk += h_sub * td_walk

            base = rest.copy()
            scale_z = 1. - q_walk / 68.
            base[:, :2] /= scale_z ** .5
            base[:, 0] += base[:, 2] * np.clip(tilt_walk, -16., 16.) / 68.
            base[:, 2] *= scale_z
            local = base * 40.
            X_p, Z_p, _ = path(u_pos - local[:, 0])
            base = (origin + local @ M.T) / 40.
            bend = np.exp(-((local[:, 2] / 50.) ** 2))
            base[:, 0] += bend * (X_p - origin[0] - local[:, 0] * M[0, 0]) / 40.
            base[:, 2] += bend * (Z_p - origin[2] - local[:, 0] * M[2, 0]) / 40.

            x_cur = elastic(base.copy(), base, 5)
            for _ in range(12):
                soft.volume_solve(d, V)
                gap = room_clearance(x_cur * 40.)
                x_cur += np.maximum(-gap[:, None], 0.) * M[:, 2] / 40.
            x_prev = x_cur.copy()
            pts = x_cur * 40.
            P_hand, prev_angles, prev_beta = _open_hand_pose(T, 0.0, 0.118)
            coll.rebuild(P_hand)
            if f == F_RELEASE - 1:
                d['pins'][:] = False
                com_pos = pts.mean(0).copy()
                com_vel = np.zeros(3)

        elif f < F_KNEAD_START:
            stick_blend = ease((f - F_STICK_START) / float(F_STICK_LOCK - F_STICK_START)) if f >= F_STICK_START else 0.0
            d['pins'][:] = pins if f >= F_STICK_LOCK else False
            dt_scale = 0.55 if f < F_KNEAD_HAND else 0.85
            for sub_i in range(4):
                dt = h_sub * dt_scale
                sv += dt * (-215. * sink - 23. * sv)
                sink += dt * sv
                if f < F_KNEAD_HAND:
                    W[2] = 92.0 + 34.0 * ease((f - 245.) / 82.) + sink
                elif f < F_LIFT_START:
                    W[2] = 126.0 + sink + 5.0 * max(0., (drive_effort - .22) / .56)
                palm_top_z = W[2] + 22.8
                sc_b = max(0.72, 1. - breath_imp / 88.)
                cur_bottom_ext = H_BELOW_COM * sc_b - 3.0 * effort
                if stick_blend <= 0.:
                    com_vel[2] -= 9810. * dt
                    com_pos += com_vel * dt
                    if com_pos[2] - cur_bottom_ext <= palm_top_z:
                        if impact_frame is None:
                            impact_frame = f
                            vz_in = max(0., -com_vel[2])
                            sv = -330. * reduced_mass
                            db_imp = .26 * vz_in; ds_imp = -.14 * vz_in
                        com_pos[2] = palm_top_z + cur_bottom_ext
                        com_vel[2] = min(com_vel[2], sv) if com_vel[2] > sv else sv
                    if impact_frame is not None:
                        com_pos[0] += ((W[0] - 92.0) - com_pos[0]) * (1. - math.exp(-18. * dt))
                        com_pos[1] += (W[1] - com_pos[1]) * (1. - math.exp(-18. * dt))
                        com_pos[2] = min(com_pos[2], 380. - H_ABOVE_COM * sc_b + 4.0)
                else:
                    com_pos[0] += (90. - com_pos[0]) * 0.25
                    com_pos[1] *= 0.80
                    com_pos[2] = min(380. - H_ABOVE_COM + 2.0, palm_top_z + cur_bottom_ext)
                if impact_frame is not None:
                    ds_imp += dt * (-omega[1] ** 2 * shear_imp - 2. * omega[1] * .17 * ds_imp)
                    db_imp += dt * (-omega[0] ** 2 * breath_imp - 2. * omega[0] * .26 * db_imp)
                    shear_imp += dt * ds_imp; breath_imp += dt * db_imp
                sc_b = max(0.72, 1. - breath_imp / 88.)
                local_deform = shape_rel_mm.copy()
                local_deform[:, :2] *= sc_b ** -.5
                local_deform[:, 2] *= sc_b
                local_deform[:, 0] += (shape_rel_mm[:, 2] / 60.) * shear_imp
                base_mm = com_pos + local_deform
                base_mm[:, 2] = np.minimum(380., base_mm[:, 2])
                if stick_blend > 0.:
                    ceil_target_mm = ceiling_skinbase(np.array([0., 0., sag_ceil * (0.55 + 0.45 * stick_blend)]))
                    base_mm = base_mm * (1. - stick_blend) + ceil_target_mm * stick_blend
                if sub_i == 0:
                    if impact_frame is not None:
                        bvh_now = BVHTree.FromPolygons(base_mm.tolist(), tri_list, all_triangles=True)
                        z_lim = min(334.0, float(base_mm[:, 2].max()) - 10.0)
                        P_hand, prev_angles, prev_beta = _fit_hand_pose(T, W, effort, prev_angles, prev_beta, bvh_now, base_cup=cfg.wrist_cup, z_top_limit=z_lim)
                    else:
                        P_hand, prev_angles, prev_beta = _open_hand_pose(T, 0.0, 0.118)
                    coll.rebuild(P_hand)
                    if impact_frame is not None:
                        bed_mm = support_ceiling(base_mm, W, effort, np.array([0., 0., sag_ceil * (0.55 + 0.45 * stick_blend)])) if stick_blend > 0.55 else support_palm(base_mm, W, effort)
                        couple = min(1., 0.48 + 0.52 * ease(effort / .35))
                        target_mm = base_mm * (1. - couple) + bed_mm * couple
                    else:
                        target_mm = base_mm
                base = target_mm / 40.
                x_cur = x_prev + 0.42 * (base - x_prev)
                if stick_blend > 0.:
                    x_cur[pins] = x_cur[pins] * (1. - stick_blend) + (fixed_ceiling_pts[pins] / 40.) * stick_blend
                for _ in range(3):
                    elastic(x_cur, base, 1)
                    x_cur[:, 2] = np.minimum(x_cur[:, 2], 380. / 40.)
                    if f >= F_STICK_LOCK:
                        x_cur[pins] = fixed_ceiling_pts[pins] / 40.
                    contacts = coll.contacts(x_cur * 40. - W, .28)
                    if contacts:
                        hits += len(contacts)
                        c_ids = np.array([i for i, p_c in contacts if not (f >= F_STICK_LOCK and pins[i])], int)
                        if len(c_ids):
                            x_cur[c_ids] = (np.array([p_c for i, p_c in contacts if not (f >= F_STICK_LOCK and pins[i])]) + W) / 40.
                x_prev = x_cur.copy()
            if f >= F_STICK_LOCK:
                x_cur[pins] = fixed_ceiling_pts[pins] / 40.
                x_prev = x_cur.copy()
            pts = x_cur * 40.
            if f == F_KNEAD_START - 1:
                last_ceil_pts = previous.copy()
                q_ceil = np.array([0., 0., sag_ceil])
                v_ceil = np.zeros(3)
                touch_ceil = len(coll.contacts(pts - W, 1.8))

        else:
            d['pins'][:] = pins
            W, effort, heavy = drive(max(0,f)) if inverted else ceiling_knead_drive(f)
            effort *= cfg.finger_force
            load = min(1., touch_ceil / 16.)
            for _ in range(4):
                force = np.array([0., 0., gravity_ceil])
                force[:2] += load * omega[1] ** 2 * (1.24 * (W[:2] - [182., 0.]) - q_ceil[:2]) * (2.25 if heavy else 1.65)
                force[2] -= load * omega[0] ** 2 * max(0., W[2] + 24. - (380. - H_BODY - q_ceil[2])) * 1.18
                om = omega[[1, 2, 0]]
                zeta = (.125 if heavy else .24) + (.105 if heavy else .15) * load
                v_ceil += h_sub * (force - om ** 2 * q_ceil - 2. * zeta * om * v_ceil)
                q_ceil += v_ceil * h_sub
            base_unloaded = ceiling_skinbase(q_ceil)
            base_bvh = BVHTree.FromPolygons(base_unloaded.tolist(), tri_list, all_triangles=True)
            P_hand, prev_angles, prev_beta = _fit_hand_pose(T, W, effort, prev_angles, prev_beta, base_bvh, base_cup=cfg.wrist_cup, z_top_limit=332.0)
            coll.rebuild(P_hand)
            target = support_ceiling(base_unloaded, W, effort, q_ceil)
            cur_pts = x_prev * 40.
            old_pts = cur_pts.copy()
            cur_pts = cur_pts + .24 * (cur_pts - last_ceil_pts) + .64 * (target - cur_pts)
            base_c = (target - top_anchor) / 40.
            y = (cur_pts - top_anchor) / 40.
            y[pins] = ref[pins] / 40.
            for _ in range(4):
                elastic(y, base_c, 1)
                y[:, 2] = np.minimum(y[:, 2], 0.)
                contacts = coll.contacts(y * 40. + top_anchor - W, .30)
                if contacts:
                    hits += len(contacts)
                    ids = np.array([i for i, p_c in contacts if not pins[i]], int)
                    if len(ids):
                        y[ids] = (np.array([p_c for i, p_c in contacts if not pins[i]]) + W - top_anchor) / 40.
            pts = y * 40. + top_anchor
            pts[pins] = fixed_ceiling_pts[pins]
            last_ceil_pts = old_pts
            x_prev = pts / 40.
            touch_ceil = len(coll.contacts(pts - W, 1.8))

        previous = pts
        if f < 0:
            continue
        if f == F_STICK_LOCK and not inverted:
            T.anchor1 = T.loop1(pts.astype('f'), True)
            T.anchor2 = T.loop2(T.anchor1, True)
        locked = inverted or f >= F_STICK_LOCK
        walking = not inverted and f < F_RELEASE
        stage_info = dict(ceiling_locked=locked, preserve_pins=walking or locked or f >= F_STICK_START,
                          stick_blend=1. if locked else _ease((f-F_STICK_START)/22.),
                          walk_stage=walking, hand_active=inverted or f >= 350)
        yield pts.astype('f'), (P_hand + W).astype('f'), W.copy(), effort, stage_info

def grid(n, m):
    a = np.arange(n * m).reshape(n, m)[:-1, :-1].ravel()
    return np.concatenate((np.stack([a, a + m, a + 1], 1), np.stack([a + 1, a + m, a + m + 1], 1)))

def camera_frame(i):
    to_catch = _ease((i - 275.) / 85.)
    to_knead_hand = _ease((i - 362.) / 52.)
    to_ceiling = _ease((i - 542.) / 62.)

    wide_focus = np.array([-32., 0., 190.])
    drop_focus = np.array([85., 0., 254.])
    hand_focus = np.array([85., 0., 184.])
    ceil_focus = np.array([85., 0., 284.])

    focus = wide_focus * (1. - to_catch) + drop_focus * to_catch
    focus = focus * (1. - to_knead_hand) + hand_focus * to_knead_hand
    focus = focus * (1. - to_ceiling) + ceil_focus * to_ceiling

    span = 425. * (1. - to_catch) + 294. * to_catch
    span = span * (1. - to_knead_hand) + 207. * to_knead_hand
    span = span * (1. - to_ceiling) + 207. * to_ceiling
    return focus, span


def duration(mode):
    return {'grip':grip.FRAME_COUNT, 'inverted':576, 'cycle':1160}[mode]


def build(context, mode):
    from . import flow, fixed
    _get_topo(flow,fixed)
    inverted = mode == 'inverted'
    lab = mode == 'grip'
    s = bpy.data.scenes.new('Clay / 软硬握柱' if lab else 'Clay / 倒挂揉压' if inverted else 'Clay / 爬墙接住')
    context.window.scene = s
    s['tl_clay_mode'] = mode
    ensure_props(s)
    s.frame_start = 1
    s.frame_end = duration(mode)
    s.render.fps = 60
    s.render.resolution_x = 1440
    s.render.resolution_y = 1080
    s.unit_settings.system = 'METRIC'
    s.unit_settings.scale_length = .001
    s.world = bpy.data.worlds.new('ClayStudio')
    s.world.color = (.16, .165, .18)
    s.render.engine = 'CYCLES'
    s.cycles.samples = 16


    def link(name,data,role):
        obj=bpy.data.objects.new('Clay | '+name,data)
        s.collection.objects.link(obj)
        obj['tl_clay_role']=role
        return obj
    def mesh(name,points,faces,role):
        obj=link(name,bpy.data.meshes.new(name),role)
        upload(obj,points,faces)
        return obj
    hand=link('Hand.R',bpy.data.meshes.new('Hand'),'hand')
    body_name = 'Cylinder' if lab else 'Slime'
    body = link(body_name,bpy.data.meshes.new(body_name),'slime')
    wrist=link('Wrist.R',None,'wrist')
    wrist.empty_display_type='SPHERE'
    wrist.empty_display_size=15
    wrist.show_in_front=True
    cuff = np.array([[xv, ry * math.cos(t), rz * math.sin(t)] for xv, ry, rz in [(-6, 26, 14), (-2, 30, 18), (5, 34, 22), (8, 35, 23), (31, 35, 23), (34, 34, 22), (35, 30, 21), (150, 33, 24)] for t in np.linspace(0, 2 * math.pi, 73)])

    mesh('Cuff',cuff,grid(8,73)[:,::-1],'cuff').parent=hand
    P_room = []
    pts_arc = [(0., 0., 520.)] + [(t, 0., 0.) for t in np.linspace(0., math.pi / 2., 90)] + [(t, 140., 0.) for t in np.linspace(math.pi / 2., math.pi, 90)] + [(math.pi, 140., 520.)]
    for t, z_off, dx in pts_arc:
        for y_dep in [-71., 121.]:
            P_room.append([-148. - 120. * math.sin(t) + dx, y_dep, z_off + 120. - 120. * math.cos(t)])

    if lab:
        wrist.hide_viewport = True
        wrist.hide_render = True
        for obj in (hand,body):
            obj.lock_location = obj.lock_rotation = obj.lock_scale = (True,True,True)
    else:
        track=mesh('Track',np.array(P_room),grid(len(P_room)//2,2)[:,::-1],'track')
        track.modifiers.new('Shell','SOLIDIFY').thickness=15
    extent = 2500. if lab else 650.
    background_y = 340. if lab else 120.
    mesh('Backdrop',np.array([[xx,background_y,zz] for xx in [-extent,extent] for zz in [190.-extent,190.+extent]]),grid(2,2),'backdrop')
    cam=link('Camera',bpy.data.cameras.new('Clay'),'camera')
    s.camera=cam
    cam.data.type='ORTHO'
    cam.data.clip_end=2500
    cam.rotation_euler.x=pi/2
    if lab:
        focus = Vector((99.,0.,227.))
        cam.location = focus + Vector((-610.,-380.,560.))
        cam.rotation_euler = (focus-cam.location).to_track_quat('-Z','Y').to_euler()
        cam.data.ortho_scale = 322.
    for index in ([] if lab else [0] if inverted else [0,*range(275,416),*range(542,606)]):
        focus,span=camera_frame(605 if inverted else index)
        cam.location=focus-[0,820,0]
        cam.data.ortho_scale=span*4/3
        cam.data.keyframe_insert('ortho_scale',frame=index+1)
        cam.keyframe_insert('location',frame=index+1)
    for loc,power in [((-190,-300,420),2800000),((270,-210,130),950000)]:
        light=link('Light',bpy.data.lights.new('Clay','AREA'),'light')
        light.location=loc
        light.data.energy=power
        light.data.size=240
        light.rotation_euler=(Vector((40,0,200))-light.location).to_track_quat('-Z','Y').to_euler()
    marks=[(1,'轻压'),(79,'握紧'),(143,'左右'),(289,'重压'),(367,'握紧'),(431,'左右')] if inverted else [(1,'爬墙'),(339,'落下接住'),(419,'掌中揉压'),(557,'托起贴顶'),(641,'轻揉'),(901,'重揉')]
    for frame,label in (grip.MARKERS if lab else marks):
        s.timeline_markers.new(label,frame=frame)
    s['tl_clay_scene']=True
    changed(s)
    clay_material.apply(flow,s)
    s.frame_set(1)
    for area in context.screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active
            space.clip_end=3000
            space.camera=cam
            space.region_3d.view_perspective='CAMERA'
            space.shading.color_type='MATERIAL'
    if lab:
        context.view_layer.objects.active=body
    else:
        context.view_layer.objects.active=wrist
        wrist.select_set(True)

def upload(obj,points,faces):
    mesh=obj.data
    if len(mesh.vertices)!=len(points):
        mesh.clear_geometry()
        mesh.from_pydata(points.tolist(),[],faces.tolist())
        mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
    else:
        mesh.vertices.foreach_set('co',np.ascontiguousarray(points,'f').ravel())
    mesh.update()


def objects(scene):
    return {obj.get('tl_clay_role'):obj for obj in scene.objects}


def seat_contact(collider,points,free,effort,cfg):
    margin=cfg.clearance
    pressure=_ease(effort/.95)
    depth=cfg.overlap*pressure
    reach=margin+2.8
    result=points.astype(float)
    indices=np.flatnonzero(free & np.all((result>=collider.low-reach)&(result<=collider.high+reach),axis=1))
    def sample(indices):
        for index in indices:
            point=Vector(result[index])
            near,normal,face,distance=collider.tree.find_nearest(point)
            if near is not None:
                signed=(point-near).dot(normal)
                if signed<0 or distance<reach:
                    yield index,normal,signed,distance
    for index,normal,signed,distance in sample(indices):
        fade=_ease((reach-distance)/(reach-margin))
        shift=(margin+depth)*min(1.,depth/.25)*fade
        target=margin-shift
        if signed>margin:
            target=signed-shift
        if signed<0:
            target=-depth if depth else margin
        result[index]+=np.asarray(normal)*(target-signed)
    for iteration in range(5):
        excess=[(index,normal,signed) for index,normal,signed,distance in sample(indices) if signed < -depth-.025]
        if not excess:
            break
        for index,normal,signed in excess:
            result[index]+=np.asarray(normal)*(-depth-signed+.02)
    result[:,2]=np.minimum(result[:,2],380.)
    errors=sum(signed < -depth-.05 for index,normal,signed,distance in sample(indices))
    return result,errors


class Live:
    def __init__(self,cfg):
        from . import flow,fixed
        import copy
        self.top=copy.copy(_get_topo(flow,fixed))
        self.frames=simulate(self.top,cfg)
        self.frame=0
        self.signature=None
        self.config=physics(cfg)

    def evaluate(self,frame,cfg,wrist):
        while self.frame<frame:
            self.sample=next(self.frames)
            self.frame+=1
        body,hand,pos,effort,info=self.sample
        info=info.copy()
        if cfg.manual and info['hand_active']:
            pos=np.array(wrist.location)
            effort=cfg.manual_grip
            tree=BVHTree.FromPolygons(body.tolist(),self.top.tri0.tolist(),all_triangles=True)
            hand=_fit_hand_pose(self.top,pos,effort,None,0.,tree,cfg.wrist_cup,min(332.,body[:,2].max()-10.))[0]+pos
        else:
            wrist.location=pos
        info['hand_active'] &= bool(hand[:,2].max()+3>body[:,2].min())
        result,faces,errors,volume,slip=refine_frame(self.top,body,hand,effort,info,cfg)
        if info['hand_active'] and (cfg.overlap or cfg.subdiv==0):
            mask=(self.top.pins0,self.top.pins1,self.top.pins2)[cfg.subdiv]
            free=~mask if info['ceiling_locked'] else np.ones(len(result),bool)
            self.top.coll.rebuild(hand)
            result,errors=seat_contact(self.top.coll,result,free,effort,cfg)
        return result,faces,hand,pos,errors


def physics(cfg):
    return tuple(value for key,value in vars(cfg).items() if key not in ('manual','manual_grip','taubin','subdiv','bulge','overlap'))


def solver(cfg):
    return grip.Grip(cfg) if cfg.mode == 'grip' else Live(cfg)


@bpy.app.handlers.persistent
def changed(scene,dg=None):
    global _busy
    if _busy or not scene or not scene.get('tl_clay_scene') or scene.get('tl_clay_baked'):
        return
    roles=objects(scene)
    if not all(key in roles for key in ('wrist','hand','slime')):
        return
    wrist,hand,slime=roles['wrist'],roles['hand'],roles['slime']
    if any(obj.mode!='OBJECT' or obj.data.shape_keys or obj.data.users>1 for obj in (hand,slime)):
        return
    _busy=True
    try:
        cfg=get_cfg(scene)
        frame=max(1,min(scene.frame_current,duration(cfg.mode)))
        key=scene.as_pointer()
        live=_caches.get(key)
        lab = cfg.mode == 'grip'
        if live is None or isinstance(live,grip.Grip)!=lab or (not lab and (frame<live.frame or live.config!=physics(cfg))):
            live=_caches[key]=solver(cfg)
        def signature():
            return frame,tuple(vars(cfg).values()),tuple(wrist.location) if not lab and cfg.manual else ()
        if live.signature==signature():
            return
        body,faces,points,pos,errors=live.evaluate(frame,cfg,wrist)
        upload(slime,body,faces)
        upload(hand,points-pos,live.top.faces)
        hand.location=pos
        live.signature=signature()
    finally:
        _busy=False


@bpy.app.handlers.persistent
def clear(*args):
    _caches.clear()


def hooks(install):
    clear()
    grip.contact_model.cache_clear()
    handlers=bpy.app.handlers
    for events,callback in ((handlers.frame_change_post,changed),(handlers.depsgraph_update_post,changed),(handlers.undo_pre,clear),(handlers.redo_pre,clear),(handlers.load_pre,clear)):
        if install and callback not in events:
            events.append(callback)
        elif not install and callback in events:
            events.remove(callback)


def bake(scene):
    global _busy
    roles=objects(scene)
    hand,slime=roles['hand'],roles['slime']
    if any(obj.data.users>1 for obj in (hand,slime)):
        raise ValueError('请使用独立网格')
    if scene.get('tl_clay_baked'):
        for obj in (hand,slime):
            obj.shape_key_clear()
        hand.animation_data_clear()
        scene['tl_clay_baked']=False
        clear()
        changed(scene)
        return
    if hand.animation_data or hand.data.shape_keys or slime.data.shape_keys or scene['clay_manual']:
        raise ValueError('烘焙需要自动模式且输出网格无其他动画')
    cfg=get_cfg(scene)
    live=solver(cfg)
    manager=bpy.context.window_manager
    _busy=True
    manager.progress_begin(0,scene.frame_end)
    try:
        for frame in range(1,min(scene.frame_end,duration(cfg.mode))+1):
            if cfg.mode == 'grip' and scene.animation_data:
                scene.frame_set(frame)
                cfg = grip.settings(scene)
            body,faces,points,pos,errors=live.evaluate(frame,cfg,roles['wrist'])
            if errors:
                raise ValueError(f'第 {frame} 帧仍有相交，请降低力度')
            for obj,coords,triangles in ((slime,body,faces),(hand,points-pos,live.top.faces)):
                if frame==1:
                    upload(obj,coords,triangles)
                block=obj.shape_key_add(name='Basis' if frame==1 else f'F{frame:04d}',from_mix=False)
                block.data.foreach_set('co',np.ascontiguousarray(coords,'f').ravel())
                block.interpolation='KEY_LINEAR'
                keys=obj.data.shape_keys
                keys.use_relative=False
                keys.eval_time=block.frame
                keys.keyframe_insert('eval_time',frame=frame)
            hand.location=pos
            hand.keyframe_insert('location',frame=frame)
            manager.progress_update(frame)
        scene['tl_clay_baked']=True
        scene.frame_set(1)
    except Exception:
        hand.animation_data_clear()
        for obj in (hand,slime):
            if obj.data.shape_keys:
                obj.shape_key_clear()
        clear()
        raise
    finally:
        _busy=False
        manager.progress_end()


class GripLab(bpy.types.Operator):
    bl_idname='tlt.grip_lab'
    bl_label='新建软硬握柱实验台'
    bl_options={'UNDO'}
    def execute(self,context):
        build(context,'grip')
        return {'FINISHED'}


class GripMaterial(bpy.types.Operator):
    bl_idname='tlt.grip_material'
    bl_label='切换柱体的受力方式'
    bl_options={'UNDO'}
    rigid: bpy.props.BoolProperty()

    def execute(self,context):
        scene=context.scene
        if scene.get('tl_clay_mode')!='grip' or scene.get('tl_clay_baked'):
            return {'CANCELLED'}
        scene['clay_rigid']=self.rigid
        scene.update_tag()
        changed(scene)
        return {'FINISHED'}


class ClayCycle(bpy.types.Operator):
    bl_idname='tlt.clay_cycle'
    bl_label='新建灰模爬墙、接住与贴顶'
    bl_options={'UNDO'}
    def execute(self,context):
        build(context,'cycle')
        return {'FINISHED'}


class Inverted(bpy.types.Operator):
    bl_idname='tlt.inverted_dome'
    bl_label='新建倒挂双力度近景'
    bl_options={'UNDO'}
    def execute(self,context):
        build(context,'inverted')
        return {'FINISHED'}


class ClayLook(bpy.types.Operator):
    bl_idname='tlt.clay_material'
    bl_label='应用雕塑灰模'
    bl_options={'UNDO'}
    def execute(self,context):
        from . import flow
        return {'FINISHED'} if clay_material.apply(flow,context.scene) else {'CANCELLED'}


class ClayBake(bpy.types.Operator):
    bl_idname='tlt.clay_bake'
    bl_label='切换形态键烘焙'
    bl_options={'UNDO'}
    def execute(self,context):
        if not context.scene.get('tl_clay_scene') or context.mode!='OBJECT':
            return {'CANCELLED'}
        try:
            bake(context.scene)
        except ValueError as error:
            self.report({'ERROR'},str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class ClayReset(bpy.types.Operator):
    bl_idname='tlt.clay_reset'
    bl_label='恢复灰模默认参数'
    bl_options={'UNDO'}
    def execute(self,context):
        scene=context.scene
        if not scene.get('tl_clay_scene') or scene.get('tl_clay_baked'):
            return {'CANCELLED'}
        scene['clay_manual']=False
        for spec in (*PARAM_SPECS, MASS, FORCE):
            _set_prop(scene,*spec)
        if scene.get('tl_clay_mode')=='grip':
            scene['clay_grip_demo']=False
            for spec in GRIP_SPECS:
                _set_prop(scene,*spec)
        changed(scene)
        return {'FINISHED'}


classes=(GripLab,GripMaterial,ClayCycle,Inverted,ClayLook,ClayBake,ClayReset)


def slider(layout,scene,key,label):
    if key in scene:
        layout.prop(scene,'["'+key+'"]',text=label,slider=True)


def grip_panel(layout,scene):
    rigid=scene['clay_rigid']
    row=layout.row(align=True)
    row.operator('tlt.grip_material',text='软柱',depress=not rigid).rigid=False
    row.operator('tlt.grip_material',text='硬柱',depress=rigid).rigid=True
    layout.prop(scene,'["clay_grip_demo"]',text='时间轴演示 · 180 帧')
    if not scene['clay_grip_demo']:
        slider(layout,scene,'clay_wrap','合手程度')
    slider(layout,scene,'clay_finger_force','峰值握力' if scene['clay_grip_demo'] else '手指握力')
    slider(layout,scene,'clay_mass_kg','物体质量 kg')
    if not rigid:
        slider(layout,scene,'clay_overlap','受压贴合 mm')
        digits=layout.box()
        digits.label(text='各指施力比例')
        for digit,label in zip(grip.DIGITS,grip.LABELS):
            slider(digits,scene,'clay_force_'+digit,label)
    live=_caches.get(scene.as_pointer())
    if getattr(live,'stats',None):
        stats=live.stats
        box=layout.box()
        box.label(text='握力 %.0f%%   ·   自重 %.2f N'%(100.*stats['force'],stats['weight']))
        if rigid:
            box.label(text='硬柱固定 · 加力不改变手势')
        else:
            box.label(text='压陷 %.2f mm   下垂 %.2f mm'%(stats['dent'],stats['sag']))
    layout.operator('tlt.clay_reset',text='恢复握柱参数')
    if scene['clay_grip_demo'] or scene.animation_data:
        layout.operator('tlt.clay_bake',text='烘焙握柱动画')


def panel(layout,scene):
    if scene.get('tl_clay_baked'):
        layout.operator('tlt.clay_bake',text='清除烘焙并恢复实时解算')
        return
    if scene.get('tl_clay_mode')=='grip':
        return grip_panel(layout,scene)
    layout.prop(scene,'["clay_manual"]',text='手动拖腕 · 接住后使用')
    if scene['clay_manual']:
        layout.label(text='选择 Wrist.R，按 G 移动')
        slider(layout,scene,'clay_manual_grip','手指握力')
    else:
        slider(layout,scene,'clay_finger_force','手指握力倍率')
    slider(layout,scene,'clay_mass_kg','物体质量 kg')
    for key,label in [('subdiv','细分级别'),('taubin','光顺次数'),('lift_gentle','轻托 mm'),
                      ('lift_firm','重托 mm'),('side_gentle','轻揉半幅 mm'),('side_firm','重揉半幅 mm'),
                      ('grip_gentle','轻握'),('grip_firm','重握'),('hand_squeeze','掌中揉压'),
                      ('wrist_cup','托腕弧度'),('pocket_seat','指根贴合'),('bulge','指缝挤出'),
                      ('clearance','安全间隙 mm'),('gravity','倒挂重力 m/s²'),('overlap','受压贴合 mm')]:
        slider(layout,scene,'clay_'+key,label)
    layout.operator('tlt.clay_reset')
    if not scene['clay_manual']:
        layout.operator('tlt.clay_bake',text='烘焙形态键（耗时较长）')
