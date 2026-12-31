"""Procedural strawberry translucent gel from Q弹果冻 v010."""
import bpy
from . import clay_material

GEL = 'TouchLab Strawberry Gel'
FACE = ('TouchLab Berry Eye', 'TouchLab Berry Highlight', 'TouchLab Berry Blush')
RECIPES = {
    GEL: ((.88, .115, .265), .18, 1.36, .38, .07, .58, .075),
    FACE[0]: ((.10, .022, .055), .24, 1.48, .18, .12, 0., 0.),
    FACE[1]: ((.98, .94, .90), .16, 1.5, 0., .03, 0., 0.),
    FACE[2]: ((.99, .13, .21), .43, 1.5, 0., .03, 0., .12),
}


def material(label):
    """Reuse only this add-on's local datablocks, never overwrite an artist's material."""
    for m in bpy.data.materials:
        if not m.library and m.get('tl_strawberry_117') == label:
            return m
    m = bpy.data.materials.new(label)
    m['tl_strawberry_117'] = label
    if label == GEL:
        m['fruit_glaze'] = True
    rgb, roughness, ior, coat, coat_roughness, transmission, sss = RECIPES[label]
    m.diffuse_color = (*rgb, 1.)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    for name, value in (
        ('Base Color', (*rgb, 1.)), ('Roughness', roughness), ('IOR', ior),
        ('Coat Weight', coat), ('Coat Roughness', coat_roughness),
        ('Transmission Weight', transmission), ('Subsurface Weight', sss),
        ('Subsurface Scale', .05), ('Subsurface Radius', (1., .33, .25) if label == GEL else (1., .20, .10)),
        ('Specular IOR Level', .5), ('Metallic', 0.), ('Emission Strength', 0.),
    ):
        bsdf.inputs[name].default_value = value
    return m


def assign(ob, index, name):
    slot = ob.material_slots[index]
    m = material(name)
    if slot.link != 'OBJECT':
        slot.link = 'OBJECT'
    if slot.material != m:
        slot.material = m
    return m


def gel(ball):
    """Use object slots to leave shared mesh materials, rigs and shape data intact."""
    if not ball.material_slots:
        ball.data.materials.append(material(GEL))
    result = assign(ball, 0, GEL)
    for child in ball.children:
        if child.type == 'MESH' and child.get('jelly_ink'):
            child.hide_viewport = False
            child.hide_render = False
            if len(child.material_slots) >= 3:
                for index, name in enumerate(FACE):
                    assign(child, index, name)
    return result


def balls(flow, scene):
    if scene.get('tl_clay_scene'):
        return [ob for ob in scene.objects if ob.get('tl_clay_role') == 'slime' and ob.type == 'MESH']
    if scene.get('jelly_pair'):
        return [ob for ob in scene.objects if ob.get('pair_side') in (-1, 1) and ob.type == 'MESH']
    if scene.get('tissue_dome') and scene.get('ballflow_ready'):
        ball = flow.roles(scene).get('ball')
        return [ball] if ball is not None else []
    return []


def apply(flow, scene):
    targets = balls(flow, scene)
    for ball in targets:
        gel(ball)
    if targets and not scene.get('tl_clay_scene'):
        for ob in scene.objects:
            if ob not in targets and ob.type == 'MESH':
                clay_material.restore_original(ob)
    if targets:
        scene['tl_clay_look'] = False
    return len(targets)
