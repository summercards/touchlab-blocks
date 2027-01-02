"""Native stick armature mirroring the solver's 5 x 5 world-space landmarks."""
import bpy
from mathutils import Matrix, Vector


_DIGITS = ('Index', 'Middle', 'Ring', 'Little', 'Thumb')
_PARTS = ('Metacarpal', 'Proximal', 'Middle', 'Distal')
_CHAINS = tuple(tuple(f'{digit}.{part}.R' for part in _PARTS) for digit in _DIGITS)


def build(ctx, s, points):
    """Create the display rig in the active lab scene, without changing its skin."""
    arm = bpy.data.armatures.new('Gravity | Hand.R')
    arm.display_type = 'STICK'
    o = bpy.data.objects.new('Gravity | Finger axes.R', arm)
    s.collection.objects.link(o)
    o.show_in_front = True
    o.hide_render = True
    layer = ctx.view_layer
    previous = layer.objects.active
    layer.objects.active = o
    o.select_set(True)
    try:
        bpy.ops.object.mode_set(mode='EDIT')
        for names, chain in zip(_CHAINS, points):
            parent = None
            for name, a, b in zip(names, chain, chain[1:]):
                bone = arm.edit_bones.new(name)
                bone.head = Vector(a)
                bone.tail = Vector(b)
                bone.use_deform = False
                if parent is not None:
                    bone.parent = parent
                    bone.use_connect = True
                parent = bone
    finally:
        if o.mode == 'EDIT':
            bpy.ops.object.mode_set(mode='OBJECT')
        o.select_set(False)
        layer.objects.active = previous
    # The GPU overlay shows the same joints with live force colours.
    o.hide_set(True, view_layer=layer)
    o['palm620'] = 'rig'
    return o


def pose(o, points):
    """Compute local bases directly, without forcing evaluation between bones."""
    if o is None or o.mode == 'EDIT':
        return
    inv = o.matrix_world.inverted_safe()
    for names, chain in zip(_CHAINS, points):
        parent_delta = Matrix.Identity(4)
        pts = [inv @ Vector(p) for p in chain]
        for i, name in enumerate(names):
            pb = o.pose.bones.get(name)
            if pb is None:
                break
            rest = pb.bone.matrix_local
            inherited = parent_delta @ rest
            # A Blender bone points down its local +Y. Keep unchanged lengths
            # and transport the parent roll using the shortest rotation.
            direction = inherited.to_3x3().transposed() @ (pts[i+1] - pts[i])
            if direction.length_squared < 1.e-12:
                break
            basis = Vector((0., 1., 0.)).rotation_difference(direction).to_matrix().to_4x4()
            if i == 0:
                basis.translation = inherited.inverted() @ pts[i]
            old = pb.matrix_basis
            if any(abs(old[r][c]-basis[r][c]) > 1.e-6 for r in range(3) for c in range(4)):
                pb.matrix_basis = basis
            parent_delta = inherited @ basis @ rest.inverted()
