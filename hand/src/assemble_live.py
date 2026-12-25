"""Build the standalone Blender 4.5 live add-on using only the shared geometric math."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
old=(root/'touchlab_contact.py').read_text(encoding='utf8')
maths=old[old.index('import bpy'):old.index('def action_for(')]
maths=maths.replace("INPUT = 'TL.Wrist'\n",'').replace("KEY = 'TL.out.'\n",'')
maths=maths.replace('return parts,p[owner==-1]','return parts,p[owner==-1]')
maths=maths.replace('    return np.where((dx<=BEVEL)&(np.abs(y)<=r), AXIS_Z+np.sqrt(np.maximum(0.,r*r-y*y)), 0.)', '''    base=np.where((np.abs(x)<99.)&(np.abs(y)<61.),12.4,0.)
    return np.where((dx<=BEVEL)&(np.abs(y)<=r), AXIS_Z+np.sqrt(np.maximum(0.,r*r-y*y)),base)''')
maths=maths.replace('r2*r2)),0.)','r2*r2)),np.where(r2<1.1,12.7,0.))')
maths=maths.replace('self.ripples.append((t,x,y,min(1.1,speed)*.68))','self.ripples.append((t,x,y,min(1.1,speed)*.68))')
maths=maths.replace('for birth,x,y,gain in self.ripples:', 'for birth,x,y,gain in self.ripples[-32:]:')
maths=maths.replace('age*2.95','age*3.15')
header='''bl_info = {
    'name':'TouchLab Live | 实时手部接触', 'author':'TouchLab', 'version':(2,0,0),
    'blender':(4,5,0), 'category':'Animation', 'location':'3D View > N > TouchLab',
    'description':'拖动手或物体，五指、软垫与水面即时响应。支持关键帧，不使用接触烘焙。',
}

'''
body=Path(__file__).with_name('live_runtime.py').read_text(encoding='utf8')
full=header+maths+body;compile(full,'touchlab_live.py','exec')
(root/'touchlab_live.py').write_text(full,encoding='utf8');print('standalone plugin bytes',len(full.encode('utf-8')))
