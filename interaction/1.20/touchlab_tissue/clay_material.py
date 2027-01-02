"""Sculptural grey-model (Clay) studio materials for TouchLab Tissue 1.18.

Uses object-level material slots so original scene/mesh datablocks stay intact,
and cleanly toggles back and forth with strawberry.py.
"""
import bpy

RECIPES = {
    'TouchLab Clay Slime':    ((.78, .79, .81), .40, 1.45, .08, .28),
    'TouchLab Clay Hand':     ((.58, .59, .62), .47, 1.45, .04, .34),
    'TouchLab Clay Cuff':     ((.38, .40, .43), .52, 1.45, .02, .40),
    'TouchLab Clay Track':    ((.25, .26, .28), .56, 1.45, .00, .45),
    'TouchLab Clay Backdrop': ((.11, .115, .125), .72, 1.45, .00, .50),
}


def material(label):
    for m in bpy.data.materials:
        if not m.library and m.get('tl_clay_118') == label:
            return m
    rgb, rough, ior, coat, coat_rough = RECIPES[label]
    m = bpy.data.materials.new(label)
    m['tl_clay_118'] = label
    m.diffuse_color = (*rgb, 1.)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    for name, val in (
        ('Base Color', (*rgb, 1.)),
        ('Roughness', rough),
        ('IOR', ior),
        ('Coat Weight', coat),
        ('Coat Roughness', coat_rough),
        ('Transmission Weight', 0.),
        ('Subsurface Weight', .03 if 'Slime' in label else 0.),
        ('Subsurface Scale', .03),
        ('Specular IOR Level', .45),
        ('Metallic', 0.),
        ('Emission Strength', 0.),
    ):
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = val
    return m


def _remember_original(ob):
    if 'tl_orig_mat' in ob or not ob.material_slots:
        return
    slot = ob.material_slots[0]
    cur = slot.material
    if cur is not None and not cur.get('tl_clay_118') and not cur.get('tl_strawberry_117'):
        ob['tl_orig_mat'] = cur.name
        ob['tl_orig_link'] = slot.link


def restore_original(ob):
    if ob is None or ob.type != 'MESH' or 'tl_orig_mat' not in ob:
        return False
    mat = bpy.data.materials.get(ob['tl_orig_mat'])
    if mat is None or not ob.material_slots:
        return False
    link = ob.get('tl_orig_link', 'DATA')
    slot = ob.material_slots[0]
    if link == 'DATA':
        slot.link = 'DATA'
        if ob.data.materials:
            ob.data.materials[0] = mat
    else:
        slot.link = 'OBJECT'
        slot.material = mat
    return True


def assign_object(ob, label):
    if ob is None or ob.type != 'MESH':
        return None
    _remember_original(ob)
    m = material(label)
    if not ob.material_slots:
        ob.data.materials.append(m)
    for slot in ob.material_slots:
        if slot.link != 'OBJECT':
            slot.link = 'OBJECT'
        slot.material = m
    return m


def apply(flow, scene):
    count = 0
    if scene.get('tl_clay_scene'):
        mapping = {
            'slime': 'TouchLab Clay Slime',
            'hand': 'TouchLab Clay Hand',
            'cuff': 'TouchLab Clay Cuff',
            'track': 'TouchLab Clay Track',
            'backdrop': 'TouchLab Clay Backdrop',
        }
        for ob in scene.objects:
            role = ob.get('tl_clay_role')
            if role in mapping:
                assign_object(ob, mapping[role])
                count += 1
        scene['tl_clay_look'] = True
        return count

    if scene.get('jelly_pair'):
        for ob in scene.objects:
            if ob.type != 'MESH':
                continue
            if ob.get('pair_side') in (-1, 1):
                assign_object(ob, 'TouchLab Clay Slime')
                count += 1
                for child in ob.children:
                    if child.get('jelly_ink'):
                        child.hide_viewport = True
                        child.hide_render = True
            elif 'Hand' in ob.name or ob.get('press_hand') in (-1, 1) or ob.get('flow_role') == 'hand':
                assign_object(ob, 'TouchLab Clay Hand')
        if count:
            scene['tl_clay_look'] = True
        return count

    if scene.get('ballflow_ready') and flow is not None:
        roles = flow.roles(scene)
        ball = roles.get('ball')
        hand = roles.get('hand')
        sleeve = roles.get('sleeve')
        if ball is not None:
            assign_object(ball, 'TouchLab Clay Slime')
            count += 1
            for child in ball.children:
                if child.get('jelly_ink'):
                    child.hide_viewport = True
                    child.hide_render = True
        if hand is not None:
            assign_object(hand, 'TouchLab Clay Hand')
        if sleeve is not None:
            assign_object(sleeve, 'TouchLab Clay Cuff')
        if count:
            scene['tl_clay_look'] = True
    return count
