"""A diffuse coral gel. Keep wet highlights exclusive to the fluid."""
import bpy

def finish(ball):
    slot=ball.material_slots[0] if ball.material_slots else None
    if slot and slot.material and (slot.material.get('tl_dome_matte') or slot.material.get('tl_strawberry_117')):
        return slot.material
    m=bpy.data.materials.new('TouchLab / 雾面珊瑚')
    m['tl_dome_matte']=True
    m.diffuse_color=(.78,.205,.12,1.)
    m.roughness=1.
    m.specular_intensity=0.
    m.use_nodes=True
    tree=m.node_tree
    shader=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
    for name,value in [('Base Color',m.diffuse_color),('Roughness',1.),
                       ('Coat Weight',0.),('Specular IOR Level',0.),('Sheen Weight',0.),
                       ('Transmission Weight',0.),('Subsurface Weight',.085),
                       ('Subsurface Scale',1.6)]:
        shader.inputs[name].default_value=value
    if slot is None:ball.data.materials.append(m)
    else:
        slot.link='OBJECT'
        slot.material=m
    return m
