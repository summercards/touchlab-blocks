"""Assemble a single portable Blender add-on; do not touch the 2.0 product."""
from pathlib import Path
here=Path(__file__).resolve().parent;root=here.parent
original=(root/'touchlab_live.py').read_text('utf8')
maths=original[:original.index('# ---- Live runtime')]
maths=maths.replace('Live | 实时手部接触','Grip | 实时抓握').replace('(2,0,0)','(2,1,0)').replace('五指、软垫与水面','香蕉抓握、硬拱、软垫与水面')
# Keep all three x-axis weights for the opposable thumb, not just the sum.
maths=maths.replace('a,b,u,fixed))','a,b,u,fixed,w*q[:,0:1]))').replace('a,b,u,fixed=part','a,b,u,fixed=part[:7]')
source=maths+(here/'grip_geometry.py').read_text('utf8')+'\n'+(here/'grip_runtime.py').read_text('utf8')
compile(source,'touchlab_grip.py','exec')
out=root/'touchlab_grip.py'
if out.exists():assert 'Grip | 实时抓握' in out.read_text('utf8')
out.write_text(source,'utf8')
print('Built',out.name,len(source.encode('utf8')))
