"""Build a fresh TouchLab demo with Blender 4.5 --background --factory-startup."""
import bpy, bmesh, sys, os, json, math, importlib.util
from pathlib import Path
from math import sin,cos,pi,sqrt,exp,tau,atan2
from mathutils import Vector,Matrix,Euler
import numpy as np
BASE=Path(__file__).resolve().parents[1]
file=BASE/'touchlab_contact.py'
spec=importlib.util.spec_from_file_location('touchlab_contact',file)
tl=importlib.util.module_from_spec(spec);spec.loader.exec_module(tl)
assert bpy.app.background, 'Use a fresh background Blender; never reset a live workspace.'
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene; s.name='TouchLab  /  Right hand'
s.unit_settings.system='METRIC'; s.unit_settings.scale_length=.001; s.unit_settings.length_unit='MILLIMETERS'
s.frame_start=1;s.frame_end=312;s.render.fps=24;s.sync_mode='FRAME_DROP'
bpy.context.preferences.edit.use_global_undo=False

def coll(name,tag):
    x=bpy.data.collections.new(name);s.collection.children.link(x);x.color_tag=tag;return x
HC=coll('00    /    Hand  •  右手','COLOR_04'); RC=coll('01    /    Arch  •  贴合','COLOR_05'); SC=coll('02    /    Cushion  •  按压','COLOR_01'); WC=coll('03    /    Water  •  阻力','COLOR_06'); DC=coll('04    /    Studio','COLOR_08')

def color(h):
    def f(n):
        t=int(n,16)/255;return t/12.92 if t<=.04045 else ((t+.055)/1.055)**2.4
    return tuple(f(h[i:i+2]) for i in [0,2,4])+(1.,)

def material(name,h,rough=.4,metal=0.,coat=0.,sub=0.,trans=0.,ior=1.46):
    m=bpy.data.materials.new(name);m.use_nodes=True;m.diffuse_color=color(h);m.roughness=rough;m.metallic=metal
    bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=color(h)
    for k,v in [('Roughness',rough),('Metallic',metal),('Coat Weight',coat),('Coat Roughness',.23),('Subsurface Weight',sub),('Transmission Weight',trans),('IOR',ior)]:bs.inputs[k].default_value=v
    if sub: bs.inputs['Subsurface Scale'].default_value=2.2
    return m

def grain(m,scale,strength,distance):
    nd=m.node_tree.nodes; link=m.node_tree.links.new
    tex=nd.new('ShaderNodeTexCoord');tex.location=(-820,-240)
    n=nd.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=2.5;n.location=(-600,-240)
    b=nd.new('ShaderNodeBump');b.inputs['Strength'].default_value=strength;b.inputs['Distance'].default_value=distance;b.location=(-290,-260)
    link(tex.outputs['Object'],n.inputs['Vector']);link(n.outputs['Fac'],b.inputs['Height']);link(b.outputs['Normal'],nd['Principled BSDF'].inputs['Normal'])

skin=material('Skin  /  peach porcelain','E9AB88',.48,sub=.13)
grain(skin,2.95,.095,.094)
nd=skin.node_tree.nodes;vc=nd.new('ShaderNodeVertexColor');vc.layer_name='Blush';vc.location=(-340,200);skin.node_tree.links.new(vc.outputs[0],nd['Principled BSDF'].inputs['Base Color'])
nail=material('Nails  /  sheer rose','F1B7AC',.292,coat=.13,sub=.10)
tip=material('Nails  /  free edge','F8DBC6',.33,sub=.09)
moon=material('Nails  /  lunula','EFC7B7',.36,sub=.09)
knit=material('Knit  /  blue spruce','1B454A',.78);grain(knit,2.2,.45,.28)
knit2=material('Knit  /  ribbing','356166',.76);grain(knit2,1.8,.41,.29)
flax=material('Knit  /  oat','F3D8A8',.72);grain(flax,2.,.3,.25)
bronze=material('Trim  /  champagne','D49A52',.265,.74,.1)
ivory=material('Ceramic  /  oat','E5DFD1',.285,coat=.2)
foot=material('Foot  /  ink','1A3034',.39,.27)
jade=material('Arch  /  deep jade glaze','318D89',.235,.09,.35);grain(jade,.6,.065,.09)
coral=material('Cushion  /  persimmon','E56B58',.49,sub=.105);grain(coral,1.14,.17,.08)
watermat=material('Water  /  tidal blue','49D7EC',.065,coat=.48,trans=.80,ior=1.333)
# A tilted patch of sky gives the small wave normals something to reflect.
nt=watermat.node_tree; nd=nt.nodes; ln=nt.links.new
tex=nd.new('ShaderNodeTexCoord'); tex.location=(-860,230)
sep=nd.new('ShaderNodeSeparateXYZ');sep.location=(-625,230);ln(tex.outputs['Reflection'],sep.inputs['Vector'])
stripe=nd.new('ShaderNodeValToRGB');stripe.location=(-460,310);ramp=stripe.color_ramp
ramp.elements[0].position=.03;ramp.elements[0].color=(.0,.0,.0,1.)
ramp.elements[1].position=.77;ramp.elements[1].color=(0.,0.,0.,1.)
for level,c in [(.21,0.),(.29,.48),(.38,.08),(.45,.0),(.73,.0),(.82,.8),(.98,.0)]:
    e=ramp.elements.new(level);e.color=(.62*c,.9*c,c,1.)
ln(sep.outputs['Z'],stripe.inputs[0]);ln(stripe.outputs[0],nd['Principled BSDF'].inputs['Emission Color']);nd['Principled BSDF'].inputs['Emission Strength'].default_value=.6
blue=material('Ceramic  /  lagoon','077F9C',.26,.06,.28)
ice=material('Ceramic  /  celeste','58CAD0',.3,.12)
floor=material('Studio  /  warm graphite','35464F',.67);grain(floor,.24,.09,.22)

def link_obj(name,data,c):
    o=bpy.data.objects.new(name,data);c.objects.link(o);return o

def mesh(name,V,F,m,c,fix=True):
    me=bpy.data.meshes.new(name);me.from_pydata(V,[],F);me.update()
    if fix:
        bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(me);bm.free()
    if m:me.materials.append(m)
    me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),dtype=bool))
    return link_obj(name,me,c)

def select(o):
    bpy.ops.object.select_all(action='DESELECT');o.select_set(True);bpy.context.view_layer.objects.active=o

def loft(rings,caps=True):
    n=len(rings[0]);V=[tuple(v) for r in rings for v in r];F=[]
    for k in range(len(rings)-1):
        for j in range(n):
            a=k*n+j;b=k*n+((j+1)%n);F.append((a,b,b+n,a+n))
    if caps: F.extend([tuple(reversed(range(n))),tuple(range(len(V)-n,len(V)))])
    return V,F

def lathe(name,prof,m,c,ox=0,rx=1.,ry=1.,n=128,closed=False):
    rings=[[(rx*r*cos(j*tau/n),ry*r*sin(j*tau/n),z) for j in range(n)] for r,z in prof]
    if closed:rings.append(rings[0])
    V,F=loft(rings,not closed)
    if closed:V=V[:-n]; F=[tuple(idx%len(V) for idx in f) for f in F]
    o=mesh(name,V,F,m,c);o.location.x=ox;return o

def box(name,pos,size,m,c,bevel=2):
    x,y,z=(v*.5 for v in size);rings=[[(x,y,u),(-x,y,u),(-x,-y,u),(x,-y,u)] for u in [-z,z]]
    V,F=loft(rings);o=mesh(name,V,F,m,c);o.location=pos
    if bevel:
        mod=o.modifiers.new('Fillet','BEVEL');mod.width=bevel;mod.segments=5;mod.harden_normals=True
        mo=o.modifiers.new('Plane normals','WEIGHTED_NORMAL');mo.keep_sharp=True
    return o

def tag(o,key,val,lo,hi,desc):
    o[key]=float(val);o.id_properties_ui(key).update(min=lo,max=hi,soft_min=lo,soft_max=hi,default=float(val),description=desc,precision=2)

# Right palm down, dorsal side +Z, fingertips +Y. Thumb metacarpal is opposable.
profiles=[((-29.2,98.2,-.4),-.082,(40.,24.,17.),9.58,8.68,4.),
          ((-8.3,102.,1.),-.014,(45.,26.,18.),9.94,9.1,0.),
          ((12.1,98.1,.25),.065,(42.,25.,17.),9.25,8.45,-3.),
          ((30.2,89.8,-1.85),.168,(33.,19.,15.),8.18,7.68,-7.),
          ((-23.,30.,-3.8),-.605,(43.,31.,23.),11.46,10.46,-41.)]
info=[]
for i,(root,dx,L,w,h,roll) in enumerate(profiles):
    v=Vector((dx,sqrt(1-dx*dx),-.057 if i==4 else 0.)).normalized()
    ex=v.cross(Vector((0,0,1))).normalized();ez=ex.cross(v)
    R=Matrix((ex,v,ez)).transposed()@Matrix.Rotation(math.radians(roll),3,'Y')
    info.append((Vector(root),R,L,w,h))
rig=link_obj(tl.RIG,bpy.data.armatures.new('TouchLab | 16 deform bones'),HC)
rig.show_in_front=True;rig.data.display_type='STICK';rig['touchlab']='1.0'
for vals in [('gap',.34,.22,2.,'指腹与固体之间预留的距离，毫米'),('softness',.68,0.,1.,'分配给垫子的按压比例'),('depth',12.,0.,16.,'最大下陷深度，毫米'),('recovery',.105,.02,.35,'卸力后的回弹时间，秒'),('viscosity',1.05,0.,2.5,'按浸深与移动速度计算的阻力'),('waves',1.,0.,1.65,'水面波幅')]:tag(rig,*vals)
select(rig);bpy.ops.object.mode_set(mode='EDIT');eb=rig.data.edit_bones
p=eb.new(tl.ROOT);p.head=(0,0,0);p.tail=(0,85,0);p.align_roll(Vector((0,0,1)))
for i,(root,R,L,w,h) in enumerate(info):
    pp=p
    for j,l in enumerate(L):
        b=eb.new(tl.bone(i,j));b.head=root+R.col[1]*sum(L[:j]);b.tail=b.head+R.col[1]*l;b.align_roll(R.col[2]);b.parent=pp;b.use_connect=j>0;pp=b
bpy.ops.object.mode_set(mode='OBJECT')
for b in rig.data.bones:
    b.color.palette='THEME04' if b.name==tl.ROOT else 'THEME03' if 'Thumb' in b.name else 'THEME09'
for i,(root,R,L,w,h) in enumerate(info):
    assert np.max(np.abs(np.array(rig.data.bones[tl.bone(i,0)].matrix_local.to_3x3())-np.array(R)))<1e-5

# A loft with a slightly hollow palm, dorsal extensor ridges and a thenar pad.
rawV=[];rawF=[]
def add_part(rings):
    V,F=loft(rings);n=len(rawV);rawV.extend(V);rawF.extend([tuple(n+i for i in face) for face in F])

def spow(a,p):return math.copysign(abs(a)**p,a)

def gauss(x,c,w):return exp(-((x-c)/w)**2)

sections=[(-126,1.,36.,23.,-.2),(-60,0.,30.,20.,0.),(-25,-1.,28.,18.,0.),(-8,-1.,27.2,16.9,0.),(1,-.8,27.6,16.,.1),(12,-.6,30.8,15.7,.2),(28,-.75,35.4,15.6,.2),(42,-1.4,38.8,15.4,.2),(59,-.2,40.,14.,.1),(75,.3,40.2,13.35,.5),(88,.25,40.1,12.45,.6),(96,0.,39.3,11.,.35),(102,-.3,36.,8.25,.12),(106,-.3,31.,4.75,.15),(108,-.45,24.,1.,.3)]
rings=[]
for y0 in np.linspace(-126,108,129):
    cx,rx,rz,cz=[float(np.interp(y0,[a[0] for a in sections],[a[k] for a in sections])) for k in range(1,5)]
    ring=[]
    for a in np.arange(88)*tau/88:
        xx=spow(cos(a),.78);zz=spow(sin(a),.76);x=xx*rx+cx
        y=y0-(4.2*xx+6.6*xx*xx)*tl.smooth((y0-61)/43)
        z=cz+rz*zz-(2.8*xx*xx+1.*xx)*tl.smooth((y+9)/74)
        if zz<0:
            z-=(5.7*gauss(x,-20,14)*gauss(y,40,26)+3.7*gauss(x,24,12)*gauss(y,47,34)-3.6*gauss(x,1,14)*gauss(y,62,28))*(-zz)
        else:
            z+=sum((.93*gauss(x,root.x*(.33+.67*y/98.),2.6)*gauss(y,60,38)+1.32*gauss(x,root.x,7.)*gauss(y,root.y-6.,9.2))*zz for root,R,L,w,h in info[:4])
            z+=1.5*gauss(x,21,7)*gauss(y,1,11)
        ring.append((x,y,z))
    rings.append(ring)
add_part(rings)

def ellipse_pad(center,sc,R):
    rings=[]
    for u in np.linspace(-1.55,1.55,32):
        rings.append([Vector(center)+R@Vector((sc[0]*cos(a)*cos(u),sc[1]*sin(u),sc[2]*sin(a)*cos(u))) for a in np.arange(44)*tau/44])
    add_part(rings)
ellipse_pad((-31,38,-5.5),(18.,37.,14.),Matrix.Rotation(.51,3,'Z'))

def shape(i,t):
    root,R,L,w,h=info[i];end=sum(L);p1=L[0];p2=sum(L[:2]);thumb=i==4
    knots=[-19,0,10,p1-7,p1,p1+8,p2-5,p2,p2+4,end-7,end-3,end-1,end-.12]
    fw=[1.02,1.09,1.01,.907,.954,.862,.824,.846,.812,.798,.656,.42,.15]
    fh=[1.04,1.1,.992,.895,.925,.835,.803,.815,.779,.739,.584,.351,.117]
    if thumb: fw[:4]=[1.2,1.42,1.52,1.09];fh[:4]=[1.06,1.35,1.38,1.06]
    return w*np.interp(t,knots,fw),h*np.interp(t,knots,fh),-.56*tl.smooth((t-p2)/10.)+.59*gauss(t,p1,4.5)+.26*gauss(t,p2,4.)

for i,(root,R,L,w,h) in enumerate(info):
    rings=[];end=sum(L)
    for t in sorted(list(np.arange(-16.,end-4.,1.15))+[end-4,end-3,end-2,end-1,end-.45,end-.12]):
        rx,rz,zc=shape(i,t);ring=[]
        for a in np.arange(44)*tau/44:
            xx=spow(cos(a),.92);zz=spow(sin(a),.91)
            z=zc+zz*rz
            if zz>0:
                z-=zz*sum((.39*gauss(t,p-.8,.84)+.29*gauss(t,p+1.4,.61)) for p in (L[0],sum(L[:2])))
            else:z+=(-zz)*sum(.58*gauss(t,p+1,1.1) for p in (L[0],sum(L[:2])))
            ring.append(root+R@Vector((xx*rx,t,z)))
        rings.append(ring)
    add_part(rings)
body=mesh(tl.SKIN,rawV,rawF,skin,HC);select(body)
body.data.remesh_voxel_size=1.02;body.data.remesh_voxel_adaptivity=0.
bpy.ops.object.voxel_remesh()
mo=body.modifiers.new('Organic blend','SMOOTH');mo.factor=.66;mo.iterations=5
bpy.ops.object.modifier_apply(modifier=mo.name)
body.data.polygons.foreach_set('use_smooth',np.ones(len(body.data.polygons),bool))
pts=tl.mesh_points(body.data);print('skin',len(pts),len(body.data.polygons),flush=True)

def smootharr(a):
    a=np.clip(a,0.,1.);return a*a*(3.-2.*a)

def bind(o):
    md=o.modifiers.new('TouchLab  /  skin','ARMATURE');md.object=rig;md.use_deform_preserve_volume=False
    o.parent=rig

def rigid(o,name):
    g=o.vertex_groups.new(name=name);g.add(list(range(len(o.data.vertices))),1.,'REPLACE');bind(o)

# Match each sample to its closest anatomical axis. Feather across each hinge.
local=[(pts-np.array(r))@np.array(R) for r,R,L,w,h in info]
sc=[]
for i,q in enumerate(local):
    t=q[:,1];w=info[i][3];d=np.sqrt(q[:,0]**2+q[:,2]**2)/w
    score=d+np.maximum(-t,0.)*.115
    if i==4:score+=np.maximum(30.-t,0.)*.018+np.maximum(0.,q[:,0]-9.)*.06
    sc.append(score)
owner=np.argmin(np.array(sc),axis=0);weights=np.zeros((len(pts),16));blush=np.zeros(len(pts))
for i,q in enumerate(local):
    mask=owner==i; t=q[:,1]; L=info[i][2];w=info[i][3]
    fade=smootharr((t+8.)/20.) if i!=4 else smootharr((t-4.)/33.)*smootharr((-pts[:,0]-21.)/17.)
    if i!=4:fade*=smootharr((pts[:,1]-75.)/12.)
    # Cross-fade at the webbing, not across the outer side of each digit.
    margin=np.min([x for j,x in enumerate(sc) if j!=i],axis=0)-sc[i]
    if i==4:
        fade*=smootharr((margin+.01)/1.15)*smootharr((-pts[:,0]-22.)/24.)
    else:
        f=smootharr((t-5.)/13.)
        fade*=f+(1.-f)*smootharr(margin/.45)
    fade=fade*mask
    p=smootharr((t-L[0]+6.4)/12.8);d=smootharr((t-sum(L[:2])+5.2)/10.4)
    weights[:,1+3*i:4+3*i]=np.column_stack((1-p,p-d,d))*fade[:,None]
    blush=np.maximum(blush,(.66*np.exp(-((t-L[0])/7.9)**2)+.52*np.exp(-((t-sum(L[:2]))/5.)**2)+.88*smootharr((t-sum(L)+18)/12)) * fade)
    blush+=.28*np.exp(-((pts[:,0]-info[i][0].x)/8)**2-((pts[:,1]-info[i][0].y)/10)**2)
weights[:,0]=1.-np.sum(weights,axis=1)
for j,name in enumerate([tl.ROOT]+[tl.bone(i,j) for i in range(5) for j in range(3)]):
    g=body.vertex_groups.new(name=name);ids=np.flatnonzero(weights[:,j]>.999999).tolist()
    if ids:g.add(ids,1,'REPLACE')
    for idx in np.flatnonzero((weights[:,j]>1e-6)&(weights[:,j]<=.999999)):g.add([int(idx)],float(weights[idx,j]),'REPLACE')
attr=body.data.color_attributes.new(name='Blush',type='FLOAT_COLOR',domain='POINT')
cl=np.array(color('ECB492'))+(np.array(color('D67E69'))-np.array(color('ECB492')))*np.clip(blush,0.,1.)[:,None]*.68
attr.data.foreach_set('color',cl.astype('f').ravel());bind(body)

# Thin, fitted convex nail shells. The distal margin and lunula are separate zones.
for i,(root,R,L,w,h) in enumerate(info):
    V=[];F=[];zones=[];n=16;m=22;end=sum(L);ln=[12.7,13.7,12.6,10.6,15.2][i]
    for a in range(m+1):
        v=a/m
        for b in range(n+1):
            u=2*b/n-1; t=end-1.95-ln*(1-v)+(1.5-3.2*v)*u*u
            rx,rz,zc=shape(i,t)
            x=u*w*.585*(1.-.162*abs(2*v-1)**4)
            z=zc+rz*max(.015,1.-abs(x/rx)**2.17)**.46+.35+.08*cos(u*pi)-.12*abs(2*v-1)**2
            V.append(root+R@Vector((x,t,z)))
            if a and b:
                k=len(V)-1;F.append((k-n-2,k-n-1,k,k-1));zones.append(1 if v>.94 else 2 if v<.14*(1.-u*u) else 0)
    o=mesh('TL.Nail.'+tl.DIGITS[i],V,F,nail,HC,False);o.data.materials.append(tip);o.data.materials.append(moon)
    o.data.polygons.foreach_set('material_index',np.array(zones,dtype=np.int32))
    mo=o.modifiers.new('Nail bed','SOLIDIFY');mo.thickness=.79;mo.offset=-1.
    mo=o.modifiers.new('Polished edges','BEVEL');mo.width=.19;mo.segments=3
    rigid(o,tl.bone(i,2))

# Rolled sweater cuff; raised ribs cast actual shadows even in solid viewport.
def sleeve(name,steps,ribs,amp,m):
    rings=[];n=ribs*6
    for y,w,h,fall in steps:
        ring=[]
        for a in np.arange(n)*tau/n:
            q=amp*(.48+.52*cos(ribs*a+.035*y))*fall
            ring.append((spow(cos(a),.84)*(w+q)-.8, y+.48*sin(a*3),spow(sin(a),.85)*(h+q)))
        rings.append(ring)
    V,F=loft(rings,False);o=mesh(name,V,F,m,HC);rigid(o,tl.ROOT);return o
sleeve('TL.Cuff.Knit',[(-145,45,32,1),(-92,43,30,1),(-80,43.8,30.7,1),(-73,40.1,29.9,1),(-68,40.7,29.8,1),(-63,37,26.6,1),(-58,36.,25.,1),(-10,33,23,1),(-6,32,22,0),(-5,29,19,0),(-7,24,14,0)],62,.92,knit)
sleeve('TL.Cuff.Rib',[(-62,36.2,26.2,0),(-60,38.1,27.5,1),(-55,38.3,27.6,1),(-22,35.5,25.5,1),(-11,34.7,24.4,1),(-8,34.2,24.,1),(-5,33.,22.5,.7),(-4.,30.7,20.4,.45),(-4.6,27.8,17.,.2),(-8.,25.,14.,0.)],48,1.17,knit2)
for j,(y,r,h) in enumerate([(-22,35.67,25.67),(-27,36.12,25.99)]):
    sleeve(f'TL.Cuff.Inlay.{j}',[(y-1.1,r+.09,h+.08,1),(y+.85,r-.07,h-.06,1)],48,1.17,flax)

# The three receiver shapes have independent, editable contact meshes.
OX=[-445.,0.,445.]
# cylindrical arch with a real end bevel; longitudinal stripes are in-mesh inlays
rings=[];steps=[]
for t in np.linspace(pi/2,0,10):steps.append((-(tl.HALF-tl.BEVEL)-tl.BEVEL*sin(t),tl.RADIUS-tl.BEVEL+tl.BEVEL*cos(t)))
steps+= [(x,tl.RADIUS) for x in [-85,-83.2,-81,-80.45,80.45,81,83.2,85]]
steps+=[(-x,r) for x,r in reversed(steps[:10])]
for x,r in steps:
    rings.append([(x,r*cos(t),tl.AXIS_Z+r*sin(t)) for t in np.linspace(0,pi,149)]+[(x,-r,7.),(x,r,7.)])
V,F=loft(rings);arch=mesh(tl.HARD,V,F,jade,RC);arch.location.x=OX[0];arch.data.materials.append(bronze)
for p in arch.data.polygons:
    if len(p.vertices)>4:p.use_smooth=False
    if 83.2<abs(p.center.x)<85. or 80.45<abs(p.center.x)<81.:p.material_index=1
box('01   Shadow foot',(OX[0],0.,3.),(198,122,6.),foot,RC,2.9)
box('01   Brass reveal',(OX[0],0.,6.),(196.,120.,2.4),bronze,RC,1.1)
box('01   Porcelain plinth',(OX[0],0.,9.2),(197.,121.,6.4),ivory,RC,3.1)

def disk(name,rx,ry,fun,skirt,mat,c,ox,n=164,k=78):
    rings=[]
    for t in np.linspace(1./k,1.,k):
        rr=[(rx*t*cos(a),ry*t*sin(a)) for a in np.arange(n)*tau/n]
        rings.append([(x,y,float(fun(x,y))) for x,y in rr])
    for ratio,z in skirt:rings.append([(rx*ratio*cos(a),ry*ratio*sin(a),z) for a in np.arange(n)*tau/n])
    V,F=loft(rings,False);center=len(V);V.append((0.,0.,float(fun(0.,0.))))
    F+=[(center,j,(j+1)%n) for j in range(n)]
    bottom=len(V)-n-1;F.append(tuple(reversed(range(bottom,bottom+n))))
    o=mesh(name,V,F,mat,c);o.location.x=ox;return o
soft=disk(tl.SOFT,tl.SA,tl.SB,lambda x,y: 20.+34.*sqrt(max(0.,1.-((x/tl.SA)**2+(y/tl.SB)**2)**2)),[(.994,15.),(.96,11.),(.90,8.)],coral,SC,OX[1],196,83)
lathe('02   Foot',[(92,0),(95,2),(95,6)],foot,SC,0.,1.,.78)
lathe('02   Porcelain cradle',[(95,4),(99,5),(101,8),(101,10),(100,12),(98,12.6),(93,11)],ivory,SC,0.,1.,.78)
lathe('02   Reveal',[(100.8,7.65),(101.3,8.15),(101.3,9.1),(100.9,9.3)],bronze,SC,0.,1.,.78,closed=True)
water=disk(tl.WATER,tl.WR,tl.WR,lambda x,y:tl.WZ,[(1.,7.05)],watermat,WC,OX[2],182,75)
lathe('03   Basin',[(95,1.),(101,1.),(104.,5.),(105.5,11.),(105.5,40.),(105.,43.),(104.,44.3),(101.,44.3),(100.,43.),(100.,10.),(98.,7.)],ivory,WC,OX[2],n=192)
lathe('03   Gold lip',[(105.,42.75),(105.25,43.36),(104.,44.55),(101.,44.55),(100.,43.6),(100.1,42.78)],bronze,WC,OX[2],n=192,closed=True)
lathe('03   Foot',[(94.,0.),(99.,.2),(101.,2.)],foot,WC,OX[2])
lathe('03   Lagoon',[(97.,6.7),(99.86,7.01),(99.88,8.12)],blue,WC,OX[2],n=192)
for i in (32.,52.,72.,91.):lathe('03   Glazed ring '+str(i),[(i-.36,8.1),(i+.36,8.1),(i+.36,8.2),(i-.36,8.2)],ice,WC,OX[2],closed=True)
# Parent accessories to the receiver: station translations stay coherent.
for col,obj in ((RC,arch),(SC,soft),(WC,water)):
    for child in col.objects:
        if child!=obj:
            child.location-=obj.location;child.parent=obj

src=link_obj(tl.INPUT,None,HC);src.empty_display_type='CIRCLE';src.empty_display_size=29.;src.show_in_front=True;src.show_name=True
src.rotation_euler=(0.,0.,0.);tag(src,'curl',1.,0.,1.8,'五指自然弯曲量，支持关键帧')
# (frame, station, dx, dy, wrist height, pitch, bank, heading, curl)
track=[(1,0,-26,-205,124,-3,-5,-4,.35),(14,0,-22,-203,95,-4,-4,-3,.65),(25,0,-18,-199,81,-3,-3,-1,1.02),
       (48,0,0,-168,85,-2,2,1,1.17),(66,0,15,-143,86,-3,3,4,1.24),(82,0,20,-131,82,-4,5,5,1.18),
       (93,0,24,-132,119,-2,3,3,.55),(97,0,27,-131,133,-1,3,1,.45),
       (112,1,-19,-175,114,-3,-4,-1,.48),(121,1,-21,-176,94,-3,-5,-2,.65),
       (134,1,-17,-172,81,-3,-3,-1,.885),(145,1,-15,-170,77,-3.2,-2,-1,.96),
       (160,1,4,-160,76,-3,1,1,.94),(173,1,22,-156,80,-2,3,3,.85),(179,1,23,-156,94,-3,4,3,.70),
       (185,1,22,-154,78,-3,3,3,.96),(193,1,23,-151,104,-2,2,2,.44),(201,1,24,-151,124,-1,1,1,.41),
       (216,2,-23,-164,113,-2,1,-4,.5),(226,2,-29,-167,89,-2,1,-4,.74),
       (238,2,-31,-164,75,-4,2,-3,1.02),(245,2,-25,-160,73,-4,3,-2,1.05),
       (262,2,32,-151,75,-5,-3,2,1.12),(268,2,36,-149,78,-4,-3,3,.94),
       (283,2,-18,-154,74,-5,3,-2,1.15),(289,2,-23,-154,79,-4,3,-1,1.02),
       (301,2,-9,-161,105,-2,0,0,.52),(312,2,-4,-167,117,-2,-1,0,.35)]
for f,k,x,y,z,p,r,a,u in track:
    src.location=(OX[k]+x,y,z);src.rotation_euler=tuple(math.radians(t) for t in (p,r,a));src['curl']=u
    for path in ('location','rotation_euler','["curl"]'):src.keyframe_insert(data_path=path,frame=f)
src.animation_data.action.name='IN  /  Wrist motion + Curl'
for fc in src.animation_data.action.fcurves:
    for kp in fc.keyframe_points: kp.handle_left_type='AUTO_CLAMPED';kp.handle_right_type='AUTO_CLAMPED'
for f,title in [(1,'01    ARCH    /    硬面'),(52,'Glide'),(105,'02    CUSHION    /    软垫'),(156,'Press'),(191,'Release'),(209,'03    WATER    /    液体'),(260,'Sweep'),(296,'Lift')]:s.timeline_markers.new(title,frame=f)

# Softbox studio. Orthographic tracking camera keeps the fingertips readable.
box('Studio   /   seamless',(0,0,-6),(6000,6000,12),floor,DC,0.)
world=bpy.data.worlds.new('Studio   /   dusk');s.world=world;world.use_nodes=True
world.node_tree.nodes['Background'].inputs[0].default_value=(.29,.36,.43,1.);world.node_tree.nodes['Background'].inputs[1].default_value=.46

def aim(o,at): o.rotation_euler=(Vector(at)-o.location).to_track_quat('-Z','Y').to_euler()

def area(name,loc,at,power,size,sy,col):
    d=bpy.data.lights.new(name,'AREA');o=link_obj(name,d,DC);o.location=loc;aim(o,at);d.energy=power;d.shape='RECTANGLE';d.size=size;d.size_y=sy;d.color=col;return o
for i,x in enumerate(OX):
    area('Key '+str(i),(x-160,-118,350),(x,0,18),1180000,248,222,(1.,.83,.68))
    area('Strip '+str(i),(x+125,180,238),(x,0,48),930000,210,66,(.74,.91,1.))
    area('Bounce '+str(i),(x-110,200,106),(x,0,42),270000,138,88,(.88,.96,1.))
cam=link_obj('Camera  /  Follow',bpy.data.cameras.new('TouchLab  •  Hero'),DC);s.camera=cam;cam.data.type='ORTHO';cam.data.clip_end=10000.;cam.data.lens=53.
for f,k,y,z,scale,az,el in [(1,0,-58,65,345.,-53.,30.),(27,0,-57,53,295.,-60.,25.),(52,0,-50,50,280.,-65.,23.),(79,0,-32,51,292.,-61.,28.),(97,0,-42,66,350.,-53.,30.),(112,1,-50,61,346.,-52.,33.),(133,1,-43,49,294.,-49.,32.),(156,1,-37,46,277.,-54.,24.),(180,1,-33,49,299.,-58.,29.),(201,1,-38,60,344.,-54.,31.),(216,2,-47,59,353.,-51.,36.),(240,2,-36,44,305.,-45.,36.),(260,2,-31,44,291.,-40.,38.),(283,2,-32,44,306.,-36.,40.),(312,2,-45,57,358.,-32.,41.)]:
    target=Vector((OX[k],y,z));a=math.radians(az);e=math.radians(el)
    cam.location=target+Vector((sin(a)*cos(e),cos(a)*cos(e),sin(e)))*830.;aim(cam,target);cam.data.ortho_scale=scale
    for prop in ('location','rotation_euler'):cam.keyframe_insert(data_path=prop,frame=f)
    cam.data.keyframe_insert(data_path='ortho_scale',frame=f)
for own in (cam,cam.data):
    for fc in own.animation_data.action.fcurves:
        for kp in fc.keyframe_points:kp.handle_left_type='AUTO_CLAMPED';kp.handle_right_type='AUTO_CLAMPED'
for o in DC.objects:
    if o.type in {'LIGHT','CAMERA'}:o.hide_set(True)

s.render.engine='CYCLES';s.cycles.samples=40;s.cycles.use_denoising=True;s.cycles.max_bounces=6;s.cycles.transparent_max_bounces=4
s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast'
s.view_settings.exposure=-.25
s.render.resolution_x=1440;s.render.resolution_y=960;s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG';s.render.filepath='//preview/TouchLab_'
sh=s.display.shading;sh.light='STUDIO';sh.studio_light='paint.sl';sh.color_type='MATERIAL';sh.show_shadows=True;sh.show_cavity=True;sh.cavity_type='BOTH';sh.show_specular_highlight=True
bpy.context.view_layer.update()
for obj in (arch,soft,water,body): obj['tl_vertex_count']=len(obj.data.vertices)
print('solving',flush=True);out=tl.bake(s);print('BAKE',out,flush=True)
s.frame_set(52);bpy.context.view_layer.update();select(rig)
for screen in bpy.data.screens:
    for a in screen.areas:
        if a.type!='VIEW_3D':continue
        v=a.spaces.active;v.clip_start=.25;v.clip_end=8500.;v.overlay.show_overlays=False;v.overlay.show_floor=False;v.overlay.show_axis_x=False;v.overlay.show_axis_y=False
        v.shading.type='SOLID';v.shading.light='STUDIO';v.shading.studio_light='paint.sl';v.shading.color_type='MATERIAL';v.shading.show_cavity=True;v.shading.cavity_type='BOTH';v.shading.curvature_ridge_factor=.63;v.shading.curvature_valley_factor=.65
        v.region_3d.view_location=(OX[0],-55,54);v.region_3d.view_distance=320;v.region_3d.view_rotation=cam.rotation_euler.to_quaternion();v.region_3d.view_perspective='CAMERA';v.region_3d.view_camera_zoom=12.
for path in [file,BASE/'使用说明.md']:
    if path.is_file():bpy.data.texts.load(str(path),internal=True)
for d in list(bpy.data.meshes):
    if not d.users:bpy.data.meshes.remove(d)
s['Guide']='Space ▶  |  N → TouchLab   /   01: 52   ·   02: 156   ·   03: 260'
bpy.context.preferences.filepaths.save_version=0
path=BASE/'review'/'draft.blend';bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True)
print('done',path,flush=True)
