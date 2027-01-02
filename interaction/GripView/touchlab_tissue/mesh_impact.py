"""A two-layer patch on an attached mesh. World positions in metres.

This optional local impact test drives the surface with an initial velocity,
then integrates both layers without any replay curves. The inner layer is
elastically attached to the rest mesh. It is not a free-flight body solver.
"""
import heapq
import math

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty


def patch(points, edges, origin, sigma):
    """A Gaussian on edge-path distances cannot jump across a narrow gap."""
    adj = [[] for _ in points]
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    for (i, j), w in zip(edges, lengths):
        adj[i].append((j, w))
        adj[j].append((i, w))
    distances = np.full(len(points), np.inf)
    distances[origin] = 0.
    queue = [(0., origin)]
    while queue:
        d, i = heapq.heappop(queue)
        if d > distances[i]:
            continue
        for j, w in adj[i]:
            if d+w < distances[j] and d+w < 3.5*sigma:
                distances[j] = d+w
                heapq.heappush(queue, (d+w, j))
    return np.exp(-.5*(distances/sigma)**2)


def simulate(points, edges, pinned, hard, impulse, fps, count, damping, stiffness, gravity, floor):
    """Yield surface displacement and inner displacement at the output rate."""
    src, dst = np.concatenate((edges, edges[:, ::-1])).T
    degree = np.bincount(src, minlength=len(points))[:, None]
    inv_degree = 1./np.maximum(1., degree)

    def laplace(x):
        adjacent = np.column_stack([
            np.bincount(src, weights=v[dst], minlength=len(points)) for v in x.T])
        return (adjacent-degree*x)*inv_degree

    skin = np.zeros_like(points)
    core = np.zeros_like(points)
    vs = impulse.copy()
    vc = np.zeros_like(points)
    # The normalised adjacency has eigenvalues within [-1, 1]. Use a
    # conservative fixed stability margin at the allowed maximum hardness.
    steps = max(1, math.ceil(360.*math.sqrt(stiffness)/fps))
    h = 1./(fps*steps)
    k = stiffness*(1.+3.*hard[:, None])
    gravity_vector = np.array([0., 0., -gravity])
    vs[pinned] = 0.
    yield skin.copy(), core.copy()
    for frame in range(1, count):
        for _ in range(steps):
            # Core has three times the skin's lumped mass at each vertex.
            coupling = 2700.*k*(skin-core) + damping*.35*(vs-vc)
            vs += h*(8000.*stiffness*laplace(skin)-coupling-damping*vs+gravity_vector)
            vc += h*(3600.*stiffness*laplace(core)+coupling/3.-1450.*k*core
                     -.8*damping*vc+gravity_vector)
            for disp, vel in ((skin, vs), (core, vc)):
                vel[pinned] = 0.
                disp += h*vel
                if floor:
                    contact = points[:, 2]+disp[:, 2] < 0.
                    disp[contact, 2] = -points[contact, 2]
                    vel[contact, 2] = np.maximum(0., vel[contact, 2])
        yield skin.copy(), core.copy()


def group_values(source, mesh, name):
    if not name:
        return np.zeros(len(mesh.vertices))
    group = source.vertex_groups.get(name)
    if group is None:
        raise ValueError('找不到顶点组 '+name)
    values = np.zeros(len(mesh.vertices))
    for v in mesh.vertices:
        for member in v.groups:
            if member.group == group.index:
                values[v.index] = member.weight
                break
    if not values.any():
        raise ValueError('求值后的网格不含有效权重，请检查顶点组 '+name)
    return values


def bake(context, params):
    source = context.active_object
    scene = context.scene
    unit = scene.unit_settings.scale_length
    deps = context.evaluated_depsgraph_get()
    evaluated = source.evaluated_get(deps)
    matrix = np.array(evaluated.matrix_world)
    try:
        inverse = np.linalg.inv(matrix[:3, :3])
    except np.linalg.LinAlgError:
        raise ValueError('请先检查模型缩放') from None
    mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=deps)
    result = None
    try:
        if not mesh.edges:
            raise ValueError('请选择至少有一条边的网格')
        if len(mesh.vertices)*params.frames > 12_000_000:
            raise ValueError('形态键缓存过大，请减少帧数或网格密度')
        coords = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get('co', coords.ravel())
        edges = np.empty((len(mesh.edges), 2), np.int32)
        mesh.edges.foreach_get('vertices', edges.ravel())
        points = unit*(coords@matrix[:3, :3].T+matrix[:3, 3])
        span = np.ptp(points, axis=0)
        size = span.max()
        if size < 1.e-8:
            raise ValueError('模型尺寸过小')
        if params.floor and points[:, 2].min() < -1.e-7:
            raise ValueError('启用地面前，请将网格移到世界 Z=0 以上')
        if params.floor:
            points[:, 2] = np.maximum(0., points[:, 2])
        pinned = group_values(source, mesh, params.pin_group) >= .5
        hard = group_values(source, mesh, params.hard_group)
        if pinned.all():
            raise ValueError('所有顶点已固定')
        direction = np.array(params.direction)
        length = np.linalg.norm(direction)
        if length < 1.e-8:
            raise ValueError('冲击方向不能为零')
        direction /= length
        center = (np.array(scene.cursor.location)*unit if params.cursor else
                  points.min(0)+.5*span-direction*size)
        distance = np.linalg.norm(points-center, axis=1)
        distance[pinned] = np.inf
        hit = int(np.argmin(distance))
        strength = patch(points, edges, hit, params.radius*size)
        impulse = params.speed*strength[:, None]*direction
        result = bpy.data.objects.new('Tissue | '+source.name+' | 局部冲击', mesh)
        result.matrix_world = evaluated.matrix_world.copy()
        result.location.x += (span[0]+.22*size)/unit
        result['tl_impact_source'] = source.name
        result['tl_impact_vertex'] = hit
        result['tl_impact_start'] = scene.frame_current
        result['tl_impact_speed_m_s'] = params.speed
        result['tl_impact_pinned'] = int(pinned.sum())
        fps = scene.render.fps/scene.render.fps_base
        samples = simulate(points, edges, pinned, hard, impulse, fps, params.frames,
                           params.damping, params.stiffness, params.gravity, params.floor)
        peak = 0.
        for frame, (skin, core) in enumerate(samples):
            if not np.isfinite(skin).all():
                raise ValueError('数值发散，请降低冲击速度')
            peak = max(peak, float(np.linalg.norm(skin, axis=1).max()))
            key = result.shape_key_add(name='Basis' if not frame else 'Impact %03d'%frame,
                                       from_mix=False)
            keys = mesh.shape_keys
            keys.use_relative = False
            key.interpolation = 'KEY_LINEAR'
            local = coords + (skin/unit)@inverse.T
            key.data.foreach_set('co', np.ascontiguousarray(local, 'f').ravel())
            keys.eval_time = key.frame
            keys.keyframe_insert('eval_time', frame=scene.frame_current+frame)
        for curve in keys.animation_data.action.fcurves:
            for keypoint in curve.keyframe_points:
                keypoint.interpolation = 'LINEAR'
        result['tl_impact_peak_mm'] = peak*1000.
        context.collection.objects.link(result)
        return result
    except Exception:
        if result is not None:
            bpy.data.objects.remove(result, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        raise


class TLT_OT_mesh_impact(bpy.types.Operator):
    bl_idname = 'tlt.mesh_impact'
    bl_label = '选中网格 · 局部冲击'
    bl_description = '从当前帧起，给原网格右侧的独立试验模型烘焙形态键'
    bl_options = {'REGISTER', 'UNDO'}

    pin_group: StringProperty(name='固定组', description='权重至少 0.5 时完全固定，留空不固定')
    hard_group: StringProperty(name='硬度组', description='权重从 0 到 1，对应局部刚度的一至四倍')
    cursor: BoolProperty(name='从 3D 游标附近冲击', default=False)
    direction: FloatVectorProperty(name='世界方向', size=3, default=(0., 0., -1.))
    radius: FloatProperty(name='范围 / 最长边', min=.01, max=.6, default=.08)
    speed: FloatProperty(name='冲击初速 m/s', default=.45, min=0., max=10.)
    stiffness: FloatProperty(name='组织刚度倍数', min=.25, max=4., default=1.)
    damping: FloatProperty(name='阻尼 1/s', min=0., max=50., default=13.)
    gravity: FloatProperty(name='向下重力 m/s²', min=0., max=20., default=0.)
    floor: BoolProperty(name='刚性地面 Z=0', default=False)
    frames: IntProperty(name='烘焙帧数', default=60, min=2, max=360)

    @classmethod
    def poll(cls, context):
        source = context.active_object
        return source is not None and source.type == 'MESH' and source.mode == 'OBJECT'

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        layout = self.layout
        layout.label(text='附着式双层组织 · 结果放在原模型右侧')
        layout.label(text='在当前姿势施加一次冲击，之后自由衰减')
        for name in ('pin_group', 'hard_group'):
            layout.prop_search(self, name, context.active_object, 'vertex_groups')
        for name in ('cursor', 'direction', 'radius', 'speed', 'stiffness', 'damping', 'gravity',
                     'floor', 'frames'):
            layout.prop(self, name)

    def execute(self, context):
        try:
            result = bake(context, self)
        except ValueError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, '右侧模型峰值位移 %.2f mm'%result['tl_impact_peak_mm'])
        return {'FINISHED'}


def panel(layout, scene):
    layout.operator('tlt.mesh_impact', icon='MOD_SOFT')


def hooks(install):
    if install:
        bpy.utils.register_class(TLT_OT_mesh_impact)
    else:
        bpy.utils.unregister_class(TLT_OT_mesh_impact)

