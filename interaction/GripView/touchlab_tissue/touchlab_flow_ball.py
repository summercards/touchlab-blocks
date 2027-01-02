bl_info = {'name':'TouchLab Flow | 弹性软球','author':'TouchLab','version':(1,12,0),'blender':(4,5,0),'category':'Physics','location':'3D View > N > Flow Ball','description':'清水与六种彩色液体斜向喷溅、戳压、拍压握揉、掌心接水；弹性软球与实时拖腕。'}

import math, time, traceback
from math import sin, cos, pi
import bpy
from bpy.app.handlers import persistent
from mathutils import Vector, Matrix, Euler
from mathutils.bvhtree import BVHTree
import numpy as np

# All solver coordinates are millimetres. The contact chart covers the crown; a meridian chart wraps underneath.
NX, NY = 193, 193  # ±96 mm, including the entire 95 mm cavity and one dry guard cell
CX, CY = NX//2, NY//2
X,Y = np.meshgrid(np.arange(NX,dtype=float)-CX, np.arange(NY,dtype=float)-CY)
GRID=np.column_stack([X.ravel(),Y.ravel(),np.zeros(X.size)]).astype('f')
A= np.arange(NX*NY).reshape(NY,NX)[:-1,:-1].ravel()
QUADS=np.column_stack((A,A+1,A+NX+1,A+NX))
NAMES=('Index','Middle','Ring','Little','Thumb')
LENGTHS=((40,24,17),(45,26,18),(42,25,17),(33,19,15),(43,31,23))
# Name, relative viscosity, adhesion, yield, density in g/mL, extensional cohesion.
# Presets describe animation behaviour rather than laboratory fits. One fluid per field.
# Six liquids on a WIDE, evenly stepped rheology ladder (v5b: wide contrast):
# viscosity 0.02 -> 1.45, density 1.00 -> 2.20 g/mL in 0.16/0.24 steps,
# adhesion 0.06 -> 0.99, cohesion 0.01 -> 1.00 in ~0.20 steps.
# Yield stress keeps each fluid's character: red berry ~0, blue gel highest,
# lemon gel high, grape medium, milk and honey low (they flow slowly under weight).
# Milk stays the second-highest viscosity tier; honey is the highest and most dense.
STYLES=(('红莓露', .02,.06,.002,1.00,.01),
        ('柠檬胶', .20,.26,.130,1.16,.20),
        ('蓝湖胶', .40,.460,.300,1.32,.40),
        ('紫葡萄', .62,.66,.180,1.48,.60),
        ('牛奶',   .88,.84,.035,1.66,.80),
        ('蜂蜜',  1.45,.99,.070,2.20,1.00),
        ('清水', .003,.025,0.,1.,0.))
WATER=6
MU_MAX=1.6
RHEOLOGY=('flow_mu','flow_stick','flow_yield','flow_density','flow_string')
LIQUID_INPUTS=(*RHEOLOGY,'flow_style')
FILL=(.035,.51,.43,1.);IVORY=(.77,.8,.84,1.);NAVY=(.035,.102,.15,1.);ALLOY=(.29,.4,.45,1.)
STEPS=144
PREWET_STEPS=58

def bone(i,j):return f'{NAMES[i]}.{j+1:02}.R'
def vec(x):return np.asarray(x,dtype=float)
def slider_value(value):
    # Blender stores animation curves as floats, but static ID properties as doubles.
    # Quantize solver inputs only to make animated and replayed contact identical.
    return sat(float(np.float32(value)))

def sat(x):return min(1.,max(0.,float(x)))
def lerp(a,b,u):return a+(b-a)*u
def ease(u):
    u=sat(u);return u*u*(3.-2.*u)
def prop(obj,name,value,lo,hi,description):
    obj[name]=float(value);obj.id_properties_ui(name).update(min=float(lo),max=float(hi),description=description,precision=2)
def getpts(d):
    a=np.empty(len(d.vertices)*3,np.float32);d.vertices.foreach_get('co',a);return a.reshape(-1,3)
def put(d,a,*,moving=False):
    # Bit-identical fast path: the evaluated 'position' attribute stores the
    # same float32 coordinates Mesh.update() creates from vertices.foreach_set
    # ('co'); writing it directly skips RNA mesh vertex tagging per vertex.
    at=d.attributes.get('position')
    a=np.ascontiguousarray(a,dtype='f').ravel()
    # Airborne meshes can leave their original bounds entirely. Blender
    # needs the coordinate setter to invalidate the viewport's culling box.
    if not moving and at is not None and len(at.data)*3==a.size:
        at.data.foreach_set('vector',a);d.update();return
    d.vertices.foreach_set('co',a);d.update()
def object_for(s,role,name,data=None):
    ob=bpy.data.objects.new(name,data);s.collection.objects.link(ob);ob['flow_role']=role;return ob
def roles(s):return {ob.get('flow_role'):ob for ob in s.objects if ob.get('flow_role')}
def mesh(s,role,name,verts,faces,color=IVORY,parent=None,smooth=True):
    d=bpy.data.meshes.new('Flow / '+role);d.from_pydata(verts,[],faces);d.update()
    if smooth:d.polygons.foreach_set('use_smooth',np.ones(len(d.polygons),bool))
    ob=object_for(s,role,name,d);ob.parent=parent;ob.color=color;ob.hide_select=True
    # Colors are also available outside the solid viewport.
    mat=bpy.data.materials.new('Flow · '+role);mat.diffuse_color=color;mat.roughness=.2 if color==FILL else .39;d.materials.append(mat)
    return ob

def rings(s,role,profile,c,parent=None,n=56):
    verts=[];faces=[]
    for j,row in enumerate(profile):
        z,rx,ry=row[:3];x,y=row[3:] if len(row)>3 else (0,0)
        for k in range(n):
            a=k*math.tau/n;u=j*n+k;v=j*n+(k+1)%n;verts.append((x+rx*cos(a),y+ry*sin(a),z))
            if j:faces.append((u-n,v-n,v,u))
    faces.extend([tuple(reversed(range(n))),tuple(range(len(verts)-n,len(verts)))])
    return mesh(s,role,'Flow / '+role,verts,faces,c,parent)

def tube(s):
    t=object_for(s,'tube','Flow / Tube · 管口');t.empty_display_size=8.;t.empty_display_type='CIRCLE';t.rotation_euler=(math.radians(-14),math.radians(-29),math.radians(-5))
    prop(t,'pressure',0.,0.,1.,'挤压量。大于零时从管口连续挤出');prop(t,'rate',16.,.1,40.,'满压流量，毫升/秒');prop(t,'bore',10.,3.,15.,'出口直径，毫米')
    rings(s,'mouth',[(0,5.9,5.9),(.7,6.4,6.4),(12,6.5,6.5),(13,8,8)],IVORY,t)
    rings(s,'hole',[(-.2,4.6,4.6),(.1,4.6,4.6)],NAVY,t)
    for j in range(3):rings(s,'thread'+str(j),[(4+j*2,6.35,6.35),(4.65+j*2,7.1,7.1),(5.2+j*2,6.4,6.4)],ALLOY,t)
    rings(s,'collar',[(11,7,7),(12,9.6,9.6),(15,9.6,9.6),(20,18.1,18.1),(22,18.5,18.5)],NAVY,t)
    rings(s,'ring',[(21,18.6,18.6),(22.8,18.8,18.8),(24.5,18.7,18.7)],FILL,t)
    rows=[]
    for z in np.linspace(24,140,42):
        a=(z-24)/116.;rows.append((z,18.45+8.6*a**1.6,18.45-16.9*a*a))
    body=rings(s,'body',rows,IVORY,t,72);body.shape_key_add(name='Basis');k=body.shape_key_add(name='Squeeze')
    for v in k.data:
        # Two opposing indentations and shallow foil creases. The shoulder and sealed
        # tail stay rigid while pressure pinches the middle of the toothpaste tube.
        z=v.co.z;w=math.sin((z-24)*pi/116)**2;crease=math.exp(-((z-86)/23.)**2)
        v.co.x*=1.-.52*w-.105*crease+.035*crease*math.cos(z*.72)
        v.co.y*=1.-.28*w+.055*crease*math.sin(z*.62)
        v.co.y+=1.4*w*math.cos(.285*z+v.co.x*.12)
    for j in (0,1):
        band=bpy.data.materials.new('Flow / 条带');band.diffuse_color=[NAVY,FILL][j];body.data.materials.append(band)
    for p in body.data.polygons:
        z=p.center.z
        if 32<z<36 or 42<z<61 or 122<z<129:p.material_index=1
        if 36<=z<42 or 115<z<121:p.material_index=2
    rings(s,'seam',[(139,27,1.8),(140,28,2.2),(144,28,2.2),(145,27,1.7)],ALLOY,t)
    rings(s,'strand',[(i*.01,.01,.01) for i in range(22)],FILL,None,24)
    return t

def hand(s,context):
    rig=object_for(s,'rig','Flow / Hand.R',bpy.data.armatures.new('Flow.R'));rig.show_in_front=True;rig.data.display_type='OCTAHEDRAL';rig.hide_select=True
    w=object_for(s,'wrist','Flow / Wrist · 手腕');w.empty_display_size=22.;w.empty_display_type='CUBE';prop(w,'force',.82,0.,1.,'指腹下压力');prop(w,'open',0.,0.,1.,'0 单指，1 四指，逐步放松其余手指')
    prop(w,'pad_soft',.88,0.,1.,'指腹和掌心接触后逐点贴合压扁，松手恢复；关节始终有防穿透约束');prop(w,'grip',0.,0.,1.,'握揉收紧：提高手指包拢、指腹压陷和握球力度')
    prop(w,'cup',0.,0.,1.,'掌心朝上时手指收拢成杯状，用于捞水')
    rig.hide_select=False;context.view_layer.objects.active=rig;rig.select_set(True);bpy.ops.object.mode_set(mode='EDIT')
    d=rig.data.edit_bones;root=d.new('Palm.R');root.head=(0,0,0);root.tail=(0,85,0)
    for i,(start,dx) in enumerate(zip([(-29.2,98.2,-.4),(-8.3,102,1),(12.1,98.1,.25),(30.2,89.8,-1.85),(-23,30,-3.8)],[-.082,-.014,.065,.168,-.604])):
        parent=root;pos=Vector(start);direction=Vector((dx,math.sqrt(1.-dx*dx),-.057 if i==4 else 0.)).normalized()
        for j,L in enumerate(LENGTHS[i]):
            b=d.new(bone(i,j));b.head=pos;pos=pos+direction*L;b.tail=pos;b.parent=parent;b.use_connect=j>0;b.align_roll(Vector((0,0,1)));parent=b
    bpy.ops.object.mode_set(mode='OBJECT');rig.select_set(False);rig.hide_select=True
    for b in rig.data.bones:b.hide=True
    verts=[];faces=[];groups=[]
    def sweep(name,rows,n,exp):
     b=rig.data.bones[name];R=np.array(b.matrix_local.to_3x3());origin=np.array(b.head_local);first=len(verts);prev=None
     a=np.arange(n)*math.tau/n;cs=np.cos(a);sn=np.sin(a);fac=(abs(cs)**exp+abs(sn)**exp)**(-1/exp)
     for y,rx,rz,x,z,skew in rows:
      start=len(verts);u=cs*fac;v=sn*fac
      pts=np.stack([x+rx*u,y+skew*u,z+rz*v],1)@R.T+origin;verts.extend(pts.tolist())
      if prev is not None:
       for j in range(n):
        k=(j+1)%n;faces.append((prev+j,start+j,start+k,prev+k))
      else:faces.append(tuple(range(start,start+n)))
      prev=start
     faces.append(tuple(reversed(range(prev,prev+n))));groups.append((name,first,len(verts)))
    # A single tapered palm block. Cross sections cut back towards the little finger.
    profile=[(-8,18,9,0,0,0),(-6,24,13,0,0,0),(-2,27,15,0,0,0),(4,28,15.5,0,0,0),(26,31.5,16.5,.5,-.9,0),(47,34,16.3,1,-1,0),(72,38,14.2,1,-.4,-1),(83,38.5,13,0,0,-3),(88,38,12.3,0,0,-4),(91,36,10.8,0,0,-4),(93,33,8,0,0,-4),(94,29,4,0,0,-4),(94.5,16,2,0,0,-4)]
    rows=[]
    for a,b in zip(profile,profile[1:]):rows.extend(np.linspace(a,b,math.ceil((b[0]-a[0])/1.35),endpoint=False))
    sweep('Palm.R',rows+[profile[-1]],80,3.0)
    # Each ball belongs to the same single bone as its adjacent shell. No shared vertices at hinges.
    def joint(name,r):
     sweep(name,[(r*math.sin(a),r*math.cos(a),r*math.cos(a),0,0,0) for a in np.linspace(-1.545,1.545,23)],32,2.)
    for i,radii in enumerate([[(9.05,8.25),(8.1,7.35),(7.55,7.05)],[(9.4,8.65),(8.45,7.7),(7.9,7.35)],[(8.75,8.1),(7.85,7.25),(7.5,6.85)],[(7.65,7.15),(6.9,6.4),(6.55,6.1)],[(12.4,11.7),(9.75,9.05),(9.2,8.65)]]):
     for j,(rx,rz) in enumerate(radii):
      name=bone(i,j);length=rig.data.bones[name].length;rad=min(rx,rz);joint(name,rad*(1.11 if not j else .94))
      start=rad*.38;stop=length-(rad*.36 if j<2 else -1.0);b1=rad*.47;b2=rad*(.46 if j<2 else .78)
      def section(y,t):
       taper=1.+(.18 if not j and i==4 else .075)*(.5-(y-start)/(stop-start));return (y,rx*t*taper,rz*t*taper,0,0,0)
      rows=[section(start+b1*(1.-math.cos(a)),1.-b1/rad*(1.-math.sin(a))) for a in np.linspace(0,math.pi/2,7,endpoint=False)]
      rows.extend(section(y,1.) for y in np.linspace(start+b1,stop-b2,max(2,int((stop-b2-start-b1)/.95)),endpoint=False))
      rows.extend(section(stop-b2*(1.-math.sin(a)),1.-b2/rad*(1.-math.cos(a))) for a in np.linspace(0,math.pi/2,10))
      sweep(name,rows,32,2.55)
    skin=mesh(s,'hand','Flow / 分段手',verts,faces,(.575,.61,.65,1.))
    for name,start,end in groups:
        g=skin.vertex_groups.get(name) or skin.vertex_groups.new(name=name);g.add(list(range(start,end)),1.,'REPLACE')
    # Local pad cushions, ahead of the armature. The base mesh and the other
    # side of each hinge stay rigid. The tendon solver samples these same offsets.
    skin.shape_key_add(name='Basis')
    points=getpts(skin.data)
    for i in range(5):
        # The joint sphere and distal shell share a bone. The cushion belongs
        # on the distal shell, not the first matching group (the little joint).
        name=bone(i,2);b=rig.data.bones[name];_,lo,hi=next(g for g in reversed(groups) if g[0]==name)
        R=vec(b.matrix_local.to_3x3());origin=vec(b.head_local)
        q=(points[lo:hi]-origin)@R
        region=np.clip((q[:,1]-.24*b.length)/(b.length*.56),0.,1.)
        region*=region*(3.-2.*region)
        lower=np.clip((1.-q[:,2])/7.,0.,1.);lower*=lower*(3.-2.*lower)
        offset=np.zeros_like(q);offset[:,2]=1.85*region*lower
        offset[:,0]=q[:,0]*.085*lower*region
        k=skin.shape_key_add(name='Pad.'+NAMES[i],from_mix=False)
        pressed=points.copy();pressed[lo:hi]+=offset@R.T
        k.data.foreach_set('co',pressed.ravel())
    _,lo,hi=groups[0]
    q=points[lo:hi];lower=np.clip((-q[:,2]-2.)/12.,0.,1.)
    region=np.maximum(0.,np.sin(np.clip((q[:,1]+8.)/103.,0.,1.)*pi))**.7
    offset=np.zeros_like(q);offset[:,2]=2.6*lower*region;offset[:,0]=.032*q[:,0]*lower*region
    k=skin.shape_key_add(name='Pad.Palm',from_mix=False)
    pressed=points.copy();pressed[lo:hi]+=offset;k.data.foreach_set('co',pressed.ravel())
    # Live contact is an additive correction in bind space, after the large
    # cushions but before rigid skinning. No keys or drivers on these outputs.
    skin.shape_key_add(name='Live.Contact',from_mix=False).value=1.
    skin.parent=rig;skin.modifiers.new('Flow / rigid links','ARMATURE').object=rig
    sleeve=rings(s,'sleeve',[(-112,32,24),(-14,28,20),(-6,28,20),(-4,26,18)],ALLOY,w)
    sleeve.rotation_euler.x=-pi/2
    return w

def rot_z(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])

def rig_parts(rig,skin):
    p = getpts(skin.data)
    ids = {skin.vertex_groups[bone(i,j)].index: (i,j) for i in range(5) for j in range(3)}
    weights = np.zeros((len(p),3)); owner=np.full(len(p),-1)
    for v in skin.data.vertices:
        for g in v.groups:
            if g.group in ids and g.weight>0:
                i,j=ids[g.group]
                if owner[v.index] not in (-1,i): raise ValueError('蒙皮权重跨越不同手指，请使用原始分区')
                weights[v.index,j]=g.weight; owner[v.index]=i
    parts=[];offsets=[]
    for i in range(5):
        bones=[rig.data.bones[bone(i,j)] for j in range(3)]
        root = np.array(bones[0].head_local)
        rest = np.array(bones[0].matrix_local.to_3x3())
        lengths=np.array([b.length for b in bones]); start=np.r_[0.,np.cumsum(lengths)[:-1]]
        mask=(owner==i)
        w = weights[mask]; q = (p[mask]-root) @ rest
        # Exact linear blend skinning in each finger's flexion plane. Each
        # proximal segment also transports every more distal joint head.
        a = w*(q[:,1:2]-start) + lengths*(w.sum(1,keepdims=True)-np.cumsum(w,axis=1))
        b = w*q[:,2:3]
        u = w.sum(1)*q[:,0]; fixed = q*(1.-w.sum(1,keepdims=True))
        parts.append((root, rest, lengths, a,b,u,fixed,w*q[:,0:1],w,np.flatnonzero(mask)))
        key=skin.data.shape_keys.key_blocks['Pad.'+NAMES[i]]
        coords=np.empty_like(p);key.data.foreach_get('co',coords.ravel())
        diff=(coords[mask]-p[mask])@rest
        offsets.append((key,diff[:,1:2]*w,diff[:,2:3]*w,diff[:,0]))
    return parts,p[owner==-1],offsets

def finger_xyz(part,origin,basis,angles,twist):
    root,rest,lengths,a,b,u,fixed=part[:7]
    ca=np.cumsum(angles); c=np.cos(ca); s=np.sin(ca)
    flex=np.column_stack((u,a@c-b@s,a@s+b@c))
    mat=basis@rest
    if twist: flex=flex@rot_z(twist).T
    return (fixed+flex)@mat.T + (origin+basis@root)

# Fluid display: the pressure/transport field stays mass-conserving on a 1 mm grid.
# Reconstruct only the occupied surface, with one interpolated vertex shared by the
# two cells on either side of each crossing. A dry cell never contributes a quad.
RADIUS=75.
BALL_OK=X*X+Y*Y<=73.**2
SPHERE=RADIUS+np.sqrt(np.maximum(0.,RADIUS**2-X*X-Y*Y))

def ball_points():
    # Same 194 latitude rings, 256 meridians and pole caps as 04 | Soft Ball.
    arc=np.linspace(0.,pi,194)[:,None];angle=(np.arange(256)*math.tau/256)[None,:]
    r=np.maximum(.01,RADIUS*np.sin(arc));z=RADIUS*(1.-np.cos(arc))
    return np.stack(np.broadcast_arrays(r*np.cos(angle),r*np.sin(angle),z),axis=2).reshape(-1,3).astype('f')

BALL_REST=ball_points()

def receiver(s):
    sections=194;nr=256;index=np.arange(len(BALL_REST)).reshape(sections,nr)
    lo=index[:-1].ravel();hi=np.roll(index[:-1],-1,axis=1).ravel()
    faces=np.column_stack([lo,hi,hi+nr,lo+nr]).tolist()
    faces.extend([index[0,::-1].tolist(),index[-1].tolist()])
    ball=mesh(s,'ball','04 | Soft Ball',BALL_REST,faces,(.212,.267,.336,1.))
    ball.hide_select=False;ball['slices']=nr;ball.data.materials[0].roughness=.46
    # Plain elastomer surface: no painted latitude bands or separate stripe slots.
    # Avoid accidental transforms of the world-space spring lattice.
    ball.lock_location=ball.lock_rotation=ball.lock_scale=(True,True,True)
    support=GRID.copy();support[:,2]=np.where(BALL_OK,SPHERE,-10000.).ravel()
    data=mesh(s,'support','Flow / 静态参考面',support,[],NAVY);data.hide_viewport=data.hide_render=True
    film=mesh(s,'film','Flow / 封闭液体 · Live',[],[],FILL)
    film['flow_closed']=True
    spray_object(s)
    mesh(s,'palmwater','Flow / 掌心水 · Live',[],[],FILL)
    return ball

# Ceramic bowl for the vessel scenes (stir, scoop, pour). A lathe profile in
# millimetres around the solver axis. The cavity is a wide shallow spherical
# cup: a hand can lie across it and its interior is single-valued in the same
# XY heightfield as the soft ball.
BOWL_R=95.;BOWL_DEPTH=42.;BOWL_FOOT=6.;BOWL_WALL=5.
def bowl_profile():
    R,H,zb,wall=BOWL_R,BOWL_DEPTH,BOWL_FOOT,BOWL_WALL
    rs=(R*R+H*H)/(2*H);cen=zb+rs;rso=rs+wall
    zin=lambda r:zb+rs-math.sqrt(max(0.,rs*rs-r*r))
    zout=lambda r:cen-math.sqrt(max(0.,rso*rso-r*r))
    rtop=min(R+4.6,rso-.02);zrim=zout(rtop)+4.8;foot=round(R*.42,1)
    pts=[]
    for r in np.linspace(0.,foot-6.,8):pts.append((r,zout(r)))
    pts+=[(foot-6.,2.9),(foot-5.3,1.1),(foot-4.4,.28),(foot-3.2,0.),(foot-1.6,0.),(foot-.7,.4),(foot,1.9),(foot+.4,zout(foot+.4))]
    for r in np.linspace(foot+2.4,rtop-1.4,20):pts.append((r,zout(r)))
    pts+=[(rtop-.7,zout(rtop)+1.7),(rtop-.15,zout(rtop)+3.3),(rtop,zrim),
          (rtop-.5,zrim+1.4),(rtop-1.5,zrim+2.0),(R+2.0,zrim+2.1),(R+.7,zrim+1.4),(R,zin(R))]
    for r in np.linspace(R-1.,0.,30):pts.append((r,zin(r)))
    return pts,zrim,rtop
def bowl_outer_z(r):
    # World height of the glazed outside of the vessel at radius r.
    rs=(BOWL_R*BOWL_R+BOWL_DEPTH*BOWL_DEPTH)/(2.*BOWL_DEPTH);ro=rs+BOWL_WALL
    return BOWL_FOOT+rs-np.sqrt(np.maximum(0.,ro*ro-r*r))
def bowl_brim_z():
    # Height of the inner lip plus a small meniscus allowance: a brimful pool
    # pushed by the hand spills over the rim above this level instead of
    # climbing the wall.
    rs=(BOWL_R*BOWL_R+BOWL_DEPTH*BOWL_DEPTH)/(2.*BOWL_DEPTH)
    return BOWL_FOOT+rs-math.sqrt(rs*rs-BOWL_R*BOWL_R)+.35
def bowl(s):
    pts,zrim,rtop=bowl_profile()
    ob=rings(s,'bowl',[(float(z),float(r),float(r)) for r,z in pts],(.82,.84,.88,1.),None,160);ob.name='Flow / Bowl'
    me=ob.data;me.materials[0].roughness=.26;me.materials[0].metallic=0
    glaze=bpy.data.materials.new('Flow / 釉面');glaze.diffuse_color=(.07,.19,.26,1.);glaze.roughness=.22
    me.materials.append(glaze);n=160
    # Band j (between profile points j and j+1): glazed exterior below the lip.
    rim_index=next(j for j,(r,z) in enumerate(pts) if r==rtop and z==zrim)
    for poly in me.polygons:
        if poly.index<len(pts)*n:
            poly.material_index=1 if poly.index//n<rim_index else 0
        else:poly.material_index=0
    return ob

# The sampled support is hidden. Old 1.9 files have 163² samples at 1 mm.
# Preserve their custom heights and regenerate analytic receivers at full size.
def write_support(o,z):
    data=o['support'].data
    if len(data.vertices)!=X.size:
        data.clear_geometry()
        data.vertices.add(X.size)
    pts=GRID.copy();pts[:,2]=np.asarray(z).ravel()
    put(data,pts)

def cavity_base():
    rs=(BOWL_R**2+BOWL_DEPTH**2)/(2.*BOWL_DEPTH)
    rr=X*X+Y*Y
    return np.where(rr<=BOWL_R**2,BOWL_FOOT+rs-np.sqrt(np.maximum(0.,rs**2-rr)),-10000.)

def read_support(s,o,vessel):
    data=o['support'].data
    if vessel:
        if o.get('bowl') is None:raise ValueError('缺少碗，请撤销删除或恢复软球')
        z=cavity_base()
    elif not s.get('flow_external'):
        z=np.where(BALL_OK,SPHERE,-10000.)
    else:
        n=math.isqrt(len(data.vertices))
        if n*n!=len(data.vertices) or n not in (163,NX):
            raise ValueError('静态参考面的网格已改变，请重新采样')
        z=getpts(data)[:,2].reshape(n,n)
        if n<NX:z=np.pad(z,(NX-n)//2,constant_values=-10000.)
    if len(data.vertices)!=X.size:write_support(o,z)
    return z.astype(float)

def switch_receiver(s,o,external):
    s['flow_external']=external;s['flow_vessel']=0;s['flow_pour']=False;s['flow_prefill']=0.
    for k in ('flow_bowl_kind','flow_pour_volume'):
        if k in s:del s[k]
    for role in ('bowl','bowlwater'):
        if role in o:o[role].hide_viewport=o[role].hide_render=True
    for name in LIQUID_ROLES:
        ob=o[name];ob.location=(0.,0.,0.);ob.rotation_euler=(0.,0.,0.)

def setup_bowl(s,o):
    s['flow_external']=True
    o['ball'].hide_viewport=o['ball'].hide_render=True
    write_support(o,cavity_base())
    o['bowl'].lock_scale=(True,)*3

class BowlDomain:
    """Local 1 mm columns. World up is projected into bowl coordinates."""
    def domain_setup(self):
        if not self.vessel:return
        self.immersed=np.zeros_like(X);self.entry_tilt=np.zeros_like(X)
        self.entry_low=np.full_like(X,1.e4);self.entry_high=-self.entry_low
        self.free_z=None;self.entry_active=False;self.entry_level=bowl_brim_z()
        self.vessel_cell=self.ok
        self.vessel_lip=np.where(self.ok,np.maximum(0.,bowl_brim_z()-self.base),0.)
        self.pool_spill=0.
        self.pool_pairs=[]
        for l,r in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])):
            self.pool_pairs.append((l,r,self.ok[l]&self.ok[r]))
        self.sync_domain()

    def local_point(self,p):
        return self.axes.T@(vec(p)-self.center)

    def local_pose(self,ob):
        return self.local_point(ob.location),self.axes.T@vec(ob.rotation_euler.to_matrix())

    def project_surface(self,total,offset):
        """Integrate only water, omitting occupied intervals even below the surface."""
        lo=self.entry_low;hi=self.entry_high
        # Start at the last solution. Bracket Newton steps for dry areas and
        # partially covered cells. Offset includes gravity tilt and travelling waves.
        left=-abs(offset).max()-1.;right=max(64.,self.entry_level+20.)+abs(offset).max()
        z0=self.entry_level
        for _ in range(44):
            z=z0+offset
            water=np.where(self.ok,np.maximum(0.,z-self.base)-np.clip(z-lo,0.,hi-lo),0.)
            err=total-float(water.sum())
            if abs(err)<1.e-7:break
            if err>0.:left=z0
            else:right=z0
            slope=np.count_nonzero(self.ok&(z>self.base)&((z<lo)|(z>hi)))
            trial=z0+err/max(1,slope)
            z0=trial if left<trial<right else .5*(left+right)
        self.h[:]=np.maximum(0.,water)
        self.entry_level=z0;self.free_z=z

    def entry_waves(self,delta,dt):
        if dt<=0. or not self.gravity:return
        # Gravity waves at finger scale. A 3 mm grid resolves the wavefront,
        # while substeps enforce the 2D Courant bound even on slow UI ticks.
        dx=3;grid=np.s_[::dx,::dx]
        w=self.wave[grid].copy();v=self.wave_v[grid].copy()
        wet=self.ok[grid]&(self.h[grid]>.05)
        c2=self.gravity*1000.*min(14.,max(1.,self.entry_level*.32))
        n=max(1,math.ceil(dt*math.sqrt(c2)/(.58*dx)));ds=dt/n
        damp=math.exp(-ds*(5.8+24.*self.mu/self.density+18.*self.solid))
        src=np.clip(soften(soften(delta))[grid]*.83,-6.,6.)*wet
        src-=src.sum()/max(1,wet.sum())*wet
        horizontal=wet[:,:-1]&wet[:,1:];vertical=wet[:-1]&wet[1:]
        for _ in range(n):
            x=np.diff(w,axis=1)*horizontal;y=np.diff(w,axis=0)*vertical
            acc=np.zeros_like(w)
            acc[:,:-1]+=x;acc[:,1:]-=x;acc[:-1]+=y;acc[1:]-=y
            v=(v+ds*c2/(dx*dx)*acc)*damp*wet
            w=(w+ds*v+src/n)*wet
        w-=wet*(w.sum()/max(1,wet.sum()));v-=wet*(v.sum()/max(1,wet.sum()))
        np.clip(w,-5.,5.,out=w)
        i=np.arange(NX)//dx;j=np.minimum(i+1,len(w)-1);f=(np.arange(NX)%dx)/dx
        for target,value in ((self.wave,w),(self.wave_v,v)):
            wide=value[:,i]*(1.-f)+value[:,j]*f
            target[:]=((1.-f[:,None])*wide[i]+f[:,None]*wide[j])*self.ok

    def entry_overflow(self,spill,weights,dt):
        # Displacement has no single low outlet on a level bowl. Share the
        # overflow around the lip, biased by the local wave and the impact.
        if math.hypot(*self.up[:2])>.035:
            self.spill_packets(spill,-self.up[:2]/np.linalg.norm(self.up[:2]),dt)
            return
        count=12
        angle=np.arange(count)*(2.*pi/count)
        radial=np.column_stack((np.cos(angle),np.sin(angle),np.zeros(count)))
        pos=radial*(BOWL_R+BOWL_WALL+.45);pos[:,2]=bowl_brim_z()
        speed=min(330.,66.+8.*math.sqrt(spill/(dt*1000.)))/(1.+.55*self.mu)
        bias=np.array([(X*weights).sum(),(Y*weights).sum(),0.])/max(1.,weights.sum())
        head=sample(self.wave,radial[:,0]*(BOWL_R-5.),radial[:,1]*(BOWL_R-5.))
        share=np.clip(1.+radial@bias/48.+head*.35,.035,3.)
        for k,volume in enumerate(spill*share/share.sum()):
            v=radial[k]*speed+self.axes.T@(self.pool_velocity-np.array([0.,0.,54.]))
            self.release.append((pos[k],v,volume,'rim'+str(k)))
        self.jet.shed+=spill

    def immersion(self,dt):
        if self.block_floor is not None:
            touching=self.block_floor<=bowl_brim_z()+6.
            np.minimum(self.entry_low,self.block_floor,out=self.entry_low,where=touching)
            np.maximum(self.entry_high,self.block_top,out=self.entry_high,where=touching)
        lo=self.entry_low;hi=self.entry_high
        np.maximum(lo,self.base,out=lo);np.maximum(hi,lo,out=hi)
        self.bulk=self.h
        active=self.ok&(hi>lo)&(lo<bowl_brim_z()+5.)
        if not self.entry_active and not active.any():return
        self.entry_active=True
        u=self.up+self.slosh@self.axes[:2]
        self.entry_tilt=-(u[0]*X+u[1]*Y)/max(.12,u[2])
        total=float(self.h.sum())
        # Full immersion can leave a layer of water ABOVE the hand. Only
        # the finite solid below the equilibrium surface displaces water.
        self.project_surface(total,self.entry_tilt)
        submerged=np.clip(self.free_z-lo,0.,hi-lo)*self.ok
        delta=submerged-self.immersed
        self.push_volume=float(np.maximum(delta,0.).sum())
        if dt>0. and self.gravity:
            brim=bowl_brim_z()
            if self.entry_level>brim:
                z=brim+self.entry_tilt
                space=np.where(self.ok,np.maximum(0.,z-self.base)-np.clip(z-lo,0.,hi-lo),0.)
                spill=max(0.,total-float(space.sum()))
                if spill>1.e-7:
                    total-=spill;self.pool_spill+=spill
                    weights=np.maximum(delta,0.)
                    self.entry_overflow(spill,weights,dt)
                    self.project_surface(total,self.entry_tilt)
                    submerged=np.clip(self.free_z-lo,0.,hi-lo)*self.ok
                    delta=submerged-self.immersed
            self.entry_waves(delta,dt)
        self.immersed[:]=submerged
        if not active.any() and np.max(abs(self.wave))<.008 and np.max(abs(self.wave_v))<.25:
            self.wave.fill(0.);self.wave_v.fill(0.);self.entry_active=False
        self.project_surface(total,self.entry_tilt+self.wave)

    def sync_domain(self):
        if not self.vessel:return
        b=self.o['bowl']
        if b.parent or max(abs(c-1.) for c in b.scale)>1.e-5:
            raise ValueError('请使用独立碗并保持缩放为 1，支持平移和旋转')
        M=np.asarray(b.matrix_basis,dtype=float)
        old=self.axes;c=self.center
        self.axes=M[:3,:3].copy();self.center=M[:3,3].copy()
        self.inverse[:3,:3]=self.axes.T;self.inverse[:3,3]=-self.axes.T@self.center
        self.up=self.axes[2]
        # The liquid film moves with the vessel. Free parcels keep their world
        # position and velocity when the user moves the vessel under them.
        if not np.array_equal(c,self.center) or not np.array_equal(old,self.axes):
            rot=self.axes.T@old;offset=self.axes.T@(c-self.center)
            for p in self.jet.items:
                p[0]=rot@p[0]+offset;p[1]=rot@p[1]
            if self.pads is not None:self.pads=self.pads@rot.T+offset
            if self.palm_origin is not None:self.palm_origin=rot@self.palm_origin+offset
        if self.drawing:
            for key in LIQUID_ROLES:
                ob=self.o[key]
                if not np.allclose(np.asarray(ob.matrix_basis),M,rtol=0.,atol=2.e-6):
                    ob.matrix_basis=b.matrix_basis

    def bank_pool(self,h,source,amount,move,mixed):
        # Displaced volume first raises a local bank. Any remaining water
        # must fill *all* usable room before pressure can force a spill.
        if amount<=0.:return 0.
        room=np.maximum(0.,np.minimum(self.capacity,self.vessel_lip)-h)
        direct=source>1.e-9
        if not mixed:
            w=np.minimum(1.,room/2.)*reach(direct.astype(float),6)
            n=float(w.sum())
            if n>1.e-9:
                give=np.minimum(room,w*(amount/n))
                h+=give;room-=give;amount-=float(give.sum())
        if amount>1.e-9:
            # For a joined pad this is a display-only distribution. Use the
            # local pad footprint and return unplaced volume to the caller.
            if mixed:room*=reach(direct.astype(float),4)>0.
            n=float(room.sum())
            if n>1.e-9:
                f=min(1.,amount/n);h+=room*f;amount-=n*f
        if not mixed and amount>1.e-8:
            self.pool_spill+=amount;self.out+=amount
        return max(0.,amount)

    def trim_pool(self):
        if self.entry_active:
            self.project_surface(float(self.h.sum()),self.entry_tilt+self.wave)
            return
        # Contact and injection can temporarily overfill individual columns.
        # Redistribute before spilling. Only the outer *physical* rim is open.
        over=np.maximum(self.h-self.vessel_lip,0.)
        amount=float(over.sum())
        if amount>1.e-8:
            self.h-=over;self.bank_pool(self.h,over,amount,self.block_move,False)

    def slosh_normal(self, matrix, dt, mu, solid):
        """Gravity in the moving vessel. First lateral mode in world XY.
        190 mm FLIP reference (48/80 cells): period ~0.625 s, first
        crest ratio 0.74 / 0.83. Keep both displacement and momentum.
        """
        R = matrix[:3,:3]
        g = self.gravity * 1000.
        if dt <= 0.:
            return R[2]
        pos = matrix[:3,3]
        velocity = (pos-self.pool_center)/dt
        # Bound an abrupt viewport teleport, without changing the bowl pose.
        velocity *= min(1., 900./max(1., np.linalg.norm(velocity)))
        impulse = velocity[:2]-self.pool_velocity[:2]
        self.pool_center = pos.copy()
        self.pool_velocity = velocity
        if g < 1.e-6:
            self.slosh.fill(0.)
            self.slosh_speed.fill(0.)
            return R[2]
        w = math.tau / .625 * math.sqrt(g / 9810.)
        drag = .36 + (5.*mu + 9.*solid) / self.density
        # A step in vessel velocity imparts the opposite fluid velocity.
        # Exact evolution of a damped sinusoid between successive impulses.
        speed = self.slosh_speed + impulse * (w*w/g)
        phase = w*dt
        decay = math.exp(-drag*dt)
        q = decay * (self.slosh*cos(phase) + speed*sin(phase)/w)
        u = decay * (speed*cos(phase) - self.slosh*w*sin(phase))
        energy = math.sqrt(q@q + (u@u)/(w*w))
        cap = min(1., .30/max(1.e-8, energy))
        self.slosh = q*cap
        self.slosh_speed = u*cap
        normal = R[2] + self.slosh@R[:2]
        return normal / np.linalg.norm(normal)

    def relax_bowl(self, h, bed, x, y, top, M, dt, mu, solid, area):
        """Shared conservative free surface, in mm. Return released mm³.
        The same lip and head govern both a handheld bowl and a receiver scene.
        """
        u = self.slosh_normal(M, dt, mu, solid)
        tilt = math.hypot(u[0], u[1])
        down = -u[:2]/tilt if tilt>1.e-8 else np.array((1.,0.))
        volume = float(h.sum())
        if dt<=0. or not self.gravity or volume<=1.e-9:
            return 0., down
        g = math.sqrt(self.gravity/9.81)
        if u[2]<=1.e-5:
            target = np.zeros_like(h)
            excess = volume
        else:
            # Clip a world-horizontal plane through the lowest lip to the
            # inner wall, actual hand clearance and solid obstacle ceilings.
            elevation = bed + (u[0]*x+u[1]*y)/u[2] if tilt>1.e-8 else bed
            level = bowl_brim_z() - BOWL_R*tilt/u[2]
            target = np.clip(level-elevation, 0., top)
            excess = volume-float(target.sum())
            if excess<=1.e-7:
                # Active-set projection onto the wet cells preserves volume
                # when the bowl is partly filled or is put upright again.
                wet = (h>1.e-7)&(top>0.)
                if not wet.any():return 0., down
                level = float((elevation[wet]+h[wet]).mean())
                target = np.clip(level-elevation, 0., top)
                for _ in range(12):
                    diff = volume-float(target.sum())
                    if abs(diff)<1.e-8:break
                    n = np.count_nonzero((target>0.)&(target<top))
                    if not n:break
                    level += diff/n
                    target = np.clip(level-elevation, 0., top)
                if abs(float(target.sum())-volume)>1.e-7:return 0., down
                k = g*(7.5+14./(1.+mu*5.))/(1.+mu*2./self.density+solid*2.)
                h += (target-h)*(-math.expm1(-dt*k))
                return 0., down

        # A tiny ripple at the rim must not empty the whole high side of a
        # full bowl. The discharge time scale shrinks as the head increases.
        head = max(tilt,1.-u[2])
        k = (1.25+7.8*math.sqrt(head))*g/(1.+1.35*mu**1.25/self.density+solid)
        frac = -math.expm1(-dt*k)
        if excess*area < .01:frac=1.
        h += (target-h)*frac
        return excess*area*frac, down

    def spill_packets(self, amount, down, dt, M=None):
        # A parcel inherits the motion of the lip. Free particles retain
        # world inertia when transformed back to the manual bowl's chart.
        if amount<=0.:return
        manual = M is None
        axes = self.axes if manual else M[:3,:3]
        count = min(3, max(1, math.ceil(amount/2400.)))
        width = min(.66, .052*math.sqrt(amount/(1000.*dt)))
        speed = min(310., 62.+9.*math.sqrt(amount/(dt*1000.)))/(1.+.47*self.mu)
        # Spread the sheet along the actual low arc. Distinct sources avoid
        # joining unrelated streams when the vessel changes direction.
        for j in range(count):
            a = ((j+.5)/count-.5)*width
            radial = np.array((down[0]*cos(a)-down[1]*sin(a),down[1]*cos(a)+down[0]*sin(a),0.))
            q = (BOWL_R+BOWL_WALL+.5)*radial
            q[2] = bowl_brim_z()
            v = axes@radial*speed + self.pool_velocity
            v[2] -= 54.
            if manual:
                v = axes.T@v
            else:
                q = axes@q + M[:3,3]
            self.release.append((q, v, amount/count, ('lip' if manual else 'pour')+str(j)))
        self.jet.shed += amount

    def spread_pool(self,dt,mu,stick,solid):
        h=self.h
        self.trim_pool()
        top=np.minimum(self.capacity,self.vessel_lip)
        M=np.asarray(self.o['bowl'].matrix_basis,dtype=float)
        amount,down=self.relax_bowl(h,self.base,X,Y,top,M,dt,mu,solid,1.)
        self.pool_spill+=amount
        self.spill_packets(amount,down,dt)
        active=np.max(np.abs(self.impact))>.002
        if active:
            # Each cell may offer at most one quarter of its volume and
            # receive at most one quarter of its free room per face.
            mom=self.impact
            for k,(l,r,pair) in enumerate(self.pool_pairs):
                vel=mom[...,k]
                flux=dt*(np.maximum(vel[l],0.)+np.minimum(vel[r],0.))
                flux*=pair
                np.clip(flux,-.24*np.minimum(h[r],np.maximum(0.,top[l]-h[l])),
                        .24*np.minimum(h[l],np.maximum(0.,top[r]-h[r])),out=flux)
                h[l]-=flux;h[r]+=flux
            mom*=math.exp(-dt*(5.+28.*mu/self.density+24.*solid))
            mom[(h<.01)|self.blocked]=0.
        else:self.impact.fill(0.)
def vessel_mask(v):
    return v.ok&(np.hypot(X,Y)<=BOWL_R)

def vessel_level(v,volume):
    # Height of a horizontal free surface that holds `volume` in the cavity.
    cav=vessel_mask(v);base=v.base[cav];lo=float(base.min());hi=bowl_brim_z()
    if volume<=0.:return lo
    for _ in range(40):
        mid=(lo+hi)*.5
        if float(np.maximum(0.,mid-base).sum())<volume:lo=mid
        else:hi=mid
    return hi

def vessel_fill(v,volume):
    # Initial condition: a settled pool of `volume` mm3 already resting in the bowl.
    cav=vessel_mask(v);L=vessel_level(v,volume)
    v.h[:]=np.where(cav,np.maximum(0.,L-v.base),0.)
    v.total=v.surface_volume+v.out+v.held.sum()+v.jet.volume

# Corners 0..3, edges 4..7, all in counter-clockwise order. Diagonal islands
# remain separate, so a brush channel can split a pool without a crossing face.
CLIPS={1:((0,4,7),),2:((1,5,4),),3:((0,1,5,7),),4:((2,6,5),),
       5:((0,4,7),(2,6,5)),6:((1,2,6,4),),7:((0,1,2,6,7),),8:((3,7,6),),
       9:((3,0,4,6),),10:((1,5,4),(3,7,6)),11:((3,0,1,5,6),),
       12:((2,3,7,5),),13:((2,3,0,4,5),),14:((1,2,3,7,4),)}

def soften(h):
    # Positive kernel, no overshoot at a raised paste edge or a small drop.
    a=np.pad(h,((0,0),(2,2)))
    t=(a[:,:-4]+4.*a[:,1:-3]+6.*a[:,2:-2]+4.*a[:,3:-1]+a[:,4:])*.0625
    a=np.pad(t,((2,2),(0,0)))
    return (a[:-4]+4.*a[1:-3]+6.*a[2:-2]+4.*a[3:-1]+a[4:])*.0625

# A downstream finite-volume chart. Cells own mm³, NOT height in a projected XY cell.
# Longitude is periodic. Row 0 receives only flux crossing the cap perimeter.
NW,NA=64,288
SEAM=73.
RING=np.arange(NW)[:,None]+.5
AZIMUTH=np.arange(NA)*math.tau/NA

def meridian(soft):
    a=RADIUS*soft.radial;b=soft.az;start=math.asin(SEAM/a)
    step=(pi-start)/NW;theta=start+RING*step
    sn=np.sin(theta);cs=np.cos(theta);ds=step*np.hypot(a*cs,b*sn)
    return a,b,start,step,sn,cs,ds,ds*a*sn*(math.tau/NA)

class Runoff:
    def wrap_setup(self):
        self.wrap=np.zeros((NW,NA));self.wrap_in=self.wrap_shed=0.;self.wrap_drops=0
        self.shell_hit=0.;self.shell_last=None
    def shell_contact(self,old,item,rad,mu):
        # Sweep each packet against the moving ellipsoid, including its lower
        # hemisphere. Only hits outside the crown use the meridian chart.
        p,vel,vol,kind,_,_=item
        a,b,start,step,sn,cs,ds,area=meridian(self.soft)
        scale=np.array([a,a,b]);centre=np.array([0.,0.,b])+self.soft.offset
        x=(old-centre)/(scale+rad);v=(p-old)/(scale+rad)
        vv=float(v@v);xv=float(x@v)
        if vv<1.e-16 or xv>=0.:return False
        disc=xv*xv-vv*(float(x@x)-1.)
        if disc<0.:return False
        f=(-xv-math.sqrt(disc))/vv
        if f>1.:return False
        d=x+max(f,0.)*v;d/=max(1.e-9,np.linalg.norm(d))
        theta=math.acos(float(np.clip(d[2],-1.,1.)))
        if theta<start:return False
        # Refine the sweep against the dent from the preceding step.
        if self.soft.shell_loaded:
            for _ in range(3):
                depth=float(self.soft.shell_profile(d))
                shell=scale+rad-depth
                x=(old-centre)/shell;v=(p-old)/shell
                vv=float(v@v);xv=float(x@v);disc=xv*xv-vv*(float(x@x)-1.)
                if disc<0. or vv<1.e-16 or xv>=0.:return False
                f=(-xv-math.sqrt(disc))/vv
                if f>1.:return False
                d=x+max(0.,f)*v;d/=max(1.e-9,np.linalg.norm(d))
            theta=math.acos(float(np.clip(d[2],-1.,1.)))
        hit=centre+(scale-self.soft.shell_profile(d))*d
        # Integrate a pressure footprint over surface area, so that cells
        # near the bottom pole do not receive an entire column per longitude.
        longitude=math.atan2(d[1],d[0])
        dot=cs*d[2]+sn*math.sin(theta)*np.cos(AZIMUTH-longitude)
        dist2=2.*a*b*np.maximum(0.,1.-dot)
        radius=(26.-7.*min(mu,1.45)) if kind==0 else max(6.,rad*3.)
        weights=area*np.maximum(0.,1.-dist2/radius**2)**2
        norm=float(weights.sum())
        if norm<1.e-9:return False
        self.wrap+=weights*(vol/norm);self.wrap_in+=vol
        self.soft.shell_push(d,vel,vol)
        self.shell_hit+=vol;self.shell_last=hit
        if item.source is not None:
            self.jet.ends[item.source]=(item.tick,hit,'shell',d.copy())
        return True
    @property
    def surface_volume(self):return float(self.h.sum()+self.wrap.sum()+getattr(self,'basin',0.))
    def leave_cap(self,x,y,mass):
        if not self.soft:self.out+=float(mass.sum());return
        wet=mass>0.
        if not wet.any():return
        u=np.arctan2(y[wet],x[wet])*NA/math.tau;i=np.floor(u).astype('i');f=u-i
        v=mass[wet];self.wrap_in+=float(v.sum())
        np.add.at(self.wrap[0],i%NA,v*(1.-f));np.add.at(self.wrap[0],(i+1)%NA,v*f)
    def drain_wrap(self,dt):
        if not self.soft or dt<=0. or not self.wrap.any() or not self.gravity:return
        a,b,start,step,sn,cs,ds,area=meridian(self.soft);m=self.wrap
        # Gravity projected into the tangent plane. Static yield and an adsorbed
        # film resist drainage. On the underside, outward load competes with wetting.
        g=self.gweight;sticky=self.adhesion;mu=self.mu
        tangent=b*sn*step/ds;outward=np.maximum(0.,-a*cs*step/ds)
        speed=128.*g/(1.+5.4*mu+22.*mu**2+6.*self.solid)
        drive=np.maximum(0.,tangent-1.35*self.solid**1.6/max(.001,g))
        # A free front: no row is a drain or a prescribed detachment latitude.
        # Thick rivulets overtake a thin wetting film. A heavier underside bulge
        # pulls away sooner, while a thin layer can continue to the bottom.
        if getattr(self.soft,'dome_enabled',False):
            H=RADIUS-self.soft.dome_sag
            A=self.soft.foot_radius
            t0=np.sqrt(max(.03,1.-(SEAM/A)**2))
            ds=np.hypot(H*t0,A-SEAM)/NW
            drive=max(0.,H*t0/(NW*ds)-1.35*self.solid**1.6/max(.001,g))
            adv=np.full_like(sn,speed*drive/ds)
            area=np.full_like(sn,ds*(A+SEAM)*pi/NA)
        else:adv=speed*drive/ds
        adv[-1]=0.
        n=max(1,math.ceil(dt*float(adv.max())/.84));sub=dt/n
        if self.catchfloor:
            # Feed the rim continuously across substeps, not one wave per frame.
            n=max(n,math.ceil(dt*336.));sub=dt/n
            feed=np.maximum(0.,m[0]-self.wrap_before)
            m[0]-=feed
            feed/=n
        remnant=area*(.0015+.030*sticky**2+.012*self.solid)
        for _ in range(n):
            if self.catchfloor:m[0]+=feed
            mobile=np.maximum(0.,m-remnant);thick=mobile/area
            move=mobile*adv*sub*(.20+.80*thick/(thick+.085))
            m-=move;m[1:]+=move[:-1]
            # Adjacent meridians exchange volume periodically. Weak capillary
            # collection into already wetted paths competes with levelling.
            mass=np.maximum(0.,m-remnant);right=np.roll(mass,-1,1)
            film=mass/area;smoothed=(np.roll(film,1,1)+2.*film+np.roll(film,-1,1))*.25
            slope=np.roll(smoothed,-1,1)-smoothed
            flux=(mass-right)*1.65+np.clip(slope/(smoothed+np.roll(smoothed,-1,1)+.035),-.45,.45)*np.minimum(mass,right)*13.
            flux=np.clip(flux*sub/(1.+6.*mu),-.22*right,.22*mass)
            m+=np.roll(flux,1,1)-flux
        if getattr(self.soft,'dome_enabled',False):
            from . import dome_water
            return dome_water.drain(self,dt,remnant)
        # Integrated normal load over local menisci, not a latitude cut. Release
        # only from the most heavily loaded patch and leave liquid to flow on.
        # Packet capacity delays shedding rather than deleting the excess.
        strength=.12+.37*sticky+.25*mu+.55*self.solid
        available=np.maximum(0.,m-remnant)
        load=available*outward*g*(1.+np.minimum(3.,available/area)*.60)
        if load.sum()<strength*24.:return
        # Collect a wet neighbourhood in surface distance, independent of
        # atlas resolution. Higher adhesion and yield delay neck formation.
        capacity=MAX_DROPS-20-len(self.jet.items)
        if capacity<3:return
        row,col=np.unravel_index(load.argmax(),load.shape)
        dirs=np.stack(np.broadcast_arrays(sn*np.cos(AZIMUTH),sn*np.sin(AZIMUTH),cs),axis=-1)
        scale=np.array([a,a,b])
        dist2=np.sum(((dirs-dirs[row,col])*scale)**2,axis=-1)
        reach=(17.+12.*self.string+8.*sticky)/math.sqrt(max(.5,self.density))
        kernel=np.maximum(0.,1.-dist2/reach**2)*outward
        pool=available*kernel
        qty=float(pool.sum())
        if qty<strength*90./max(.12,g):return
        axis=(pool[:,:,None]*dirs).sum((0,1))
        axis/=max(1.e-9,np.linalg.norm(axis))
        root=axis*scale+np.array([0.,0.,b])+self.soft.offset
        if self.soft.shell_loaded:root-=axis*self.soft.shell_profile(axis)
        # Integrate discharge over the frame. Track neighbouring births only
        # while the wet neck persists. No connection across a dry interval.
        volume=qty*(-math.expm1(-dt*32.*g/(1.+3.*mu+6.*self.solid+sticky)))
        if volume<1.:return
        prev=self.jet.runoff_root
        if prev is None or np.linalg.norm(prev-root)>reach*.5:
            self.jet.runoff_id+=1
            prev=root
        self.jet.runoff_root=root
        m-=pool*(volume/qty)
        n=min(capacity,max(3,math.ceil(dt*240.)))
        h=dt/n
        acc=np.array([0.,0.,-1000.*self.gravity])
        vel=self.soft.drift+axis*speed*.45+acc*(.015/(1.+mu))
        for k in range(n):
            age=(n-k-.5)*h
            pos=root+(prev-root)*(age/dt)+age*(vel+.5*age*acc)
            self.jet.add(pos,vel+age*acc,volume/n,5,source=('film',self.jet.runoff_id))
            d=self.jet.items[-1];d.dt=h;d[5]=age
            self.jet.runoff_tick+=1;d.tick=self.jet.runoff_tick
        self.wrap_shed+=volume;self.wrap_drops+=1

# A single continuous disk atlas for the closed display. Outside r=73, radial
# indices represent arc length, not world XY. The poles never overlap in XY tests.
WR=74+NW
WY,WX=np.mgrid[-WR:WR+1,-WR:WR+1].astype(float)
WRAD=np.hypot(WX,WY);WOK=WRAD<SEAM+NW
WIDX=np.flatnonzero((WRAD>SEAM)&WOK)
WU=np.arctan2(WY.ravel()[WIDX],WX.ravel()[WIDX])*NA/math.tau
WI=np.floor(WU).astype('i');WF=WU-WI
WV=np.clip(WRAD.ravel()[WIDX]-SEAM-.5,0.,NW-1.00001);WJ=WV.astype('i');WT=WV-WJ
WG=np.column_stack((WX.ravel(),WY.ravel(),np.zeros(WX.size)))
WA=np.arange(WX.size).reshape(WX.shape)[:-1,:-1].ravel();WN=WX.shape[1]
WQUADS=np.column_stack((WA,WA+1,WA+WN+1,WA+WN))
WCROP=np.s_[WR-CY:WR+CY+1,WR-CX:WR+CX+1]

def wrap_chart(field,height,ceiling,edge):
    a,b,start,step,sn,cs,ds,area=meridian(field.soft)
    if getattr(field.soft,'dome_enabled',False):
        A=field.soft.foot_radius
        ds=np.hypot((RADIUS-field.soft.dome_sag)*np.sqrt(max(.03,1.-(SEAM/A)**2)),A-SEAM)/NW
        area=ds*(A+SEAM)*pi/NA
    depth=field.wrap/area
    def longitude(j):return lerp(depth[j,WI%NA],depth[j,(WI+1)%NA],WF)
    outside=lerp(longitude(WJ),longitude(WJ+1),WT)
    sheet=np.zeros_like(WX);sheet[WCROP]=height
    # Match vertical cap columns to a normal thickness across the shoulder.
    r=WRAD[WCROP];blend=np.clip((r-68.)/5.,0.,1.)
    if not getattr(field.soft,"dome_enabled",False):sheet[WCROP]*=1.-blend*(1.-np.sqrt(np.maximum(0.,1.-(r/a)**2)))
    sheet.ravel()[WIDX]=outside
    # Filtering across the common boundary works on both sides of the seam.
    sel=WRAD>68.;blur=soften(sheet);sheet[sel]=.48*sheet[sel]+.52*blur[sel];sheet[~WOK]=0.
    # Thin descending rivulets stay visible, without elevating the dry crown.
    threshold=lerp(edge,min(.007,edge),np.clip((WRAD-57.)/12.,0.,1.))
    if getattr(field.soft,"dome_enabled",False):
        from . import ground
        ground.shoulder(field,sheet,threshold)
    cap=np.full_like(sheet,1.e4);cap[WCROP][field.ok]=ceiling[field.ok];np.minimum(sheet,cap,out=sheet)
    if field.bounded or field.block_active:
        # Under a tilted hand the shoulder is no longer vertical. Test the
        # reconstructed world-space points and their neighbours, not atlas XY.
        wide=(WRAD>64.)&(WRAD<SEAM+25.)&(sheet>0.)
        if wide.any():
            points,normals,_=wrap_coords(field,WG[wide.ravel(),:2])
            x,y,z=points.T;clear=field.skin_ceiling(x,y)-z
            clearance=np.full_like(sheet,1.e4);clearance[wide]=clear
            lower_envelope(clearance,1)
            cap[wide]=np.minimum(cap[wide],np.maximum(0.,clearance[wide]-.40))
            sheet[wide]=np.minimum(sheet[wide],cap[wide])
    return sheet,cap,threshold

def wrap_coords(field,xy):
    if getattr(field.soft,'dome_enabled',False) and hasattr(field.soft,'film_indent'):
        from . import dome_water
        return dome_water.coords(field,xy)
    x,y=xy.T;r=np.hypot(x,y);a,b,start,step,*_=meridian(field.soft)
    phi=np.where(r<=SEAM,np.arcsin(np.minimum(r/a,1.)),start+(r-SEAM)*step)
    sn=np.sin(phi);cs=np.cos(phi);u=x/np.maximum(r,.001);v=y/np.maximum(r,.001)
    xx=a*sn*u;yy=a*sn*v;zz=b*(1.+cs)-np.where(cs>0.,sample(field.soft.dent,xx,yy,0.),0.)
    normal=np.column_stack((u*sn/a,v*sn/a,cs/b));normal/=np.linalg.norm(normal,axis=1)[:,None]
    blend=np.clip((r-68.)/5.,0.,1.)[:,None];direc=lerp(np.array([0.,0.,1.]),normal,blend)
    direc/=np.linalg.norm(direc,axis=1)[:,None]
    pad=.031+.027*min(1.,field.soft.peak/3.)+.014/np.maximum(.15,1.-(r/a)**2)**1.5
    pad=lerp(pad,.104,blend[:,0]);xyz=np.column_stack((xx,yy,zz))+pad[:,None]*direc
    if field.soft.shell_loaded:
        d=np.column_stack((u*sn,v*sn,cs))
        xyz-=d*field.soft.shell_profile(d)[:,None]
    return xyz,direc,r

# Closed liquid domains: matched triangulation on the contact and free surfaces.
# A vertical prism with linearly changing height has volume A*(h0+h1+h2)/3.
# Integrate this actual tessellation, not a bbox or an arbitrary solidify offset.
_POOL_GRID=GRID.reshape(NY,NX,3)[::2,::2].reshape(-1,3)
_POOL_WIDTH=(NX+1)//2
_q=np.arange(_POOL_WIDTH**2).reshape(_POOL_WIDTH,_POOL_WIDTH)[:-1,:-1].ravel()
_POOL_QUADS=np.column_stack((_q,_q+1,_q+_POOL_WIDTH+1,_q+_POOL_WIDTH))
def publish_triangles(me,vertices,faces):
    """Upload compact buffers. Rebuild even for equal counts if connectivity changed."""
    me.clear_geometry()
    if not len(faces):return
    triangles=np.ascontiguousarray(faces,dtype='i').reshape(-1,3)
    me.vertices.add(len(vertices));me.loops.add(triangles.size);me.polygons.add(len(triangles))
    me.vertices.foreach_set('co',np.ascontiguousarray(vertices,'f').ravel())
    me.attributes['.corner_vert'].data.foreach_set('value',triangles.ravel())
    me.polygons.foreach_set('loop_start',np.arange(0,triangles.size,3,dtype='i'))
    me.polygons.foreach_set('use_smooth',np.ones(len(triangles),bool))
    me.update(calc_edges=True)

def clip_grid(mask):
    """Indexed wet cells and shared edge cuts, with independent diagonal islands."""
    width=mask.shape[1];flat=mask.ravel()
    inside=np.flatnonzero(flat);first=len(inside)
    x=np.flatnonzero(mask[:,:-1]!=mask[:,1:]);x+=x//(width-1)
    y=np.flatnonzero(mask[:-1]!=mask[1:])
    a=np.r_[x,y];b=np.r_[x+1,y+width]
    ids=np.full(mask.size,-1,'i');ids[inside]=np.arange(first)
    u=np.full_like(ids,-1);v=u.copy()
    u[x]=first+np.arange(len(x));v[y]=first+len(x)+np.arange(len(y))
    w=mask.astype('u1');case=(w[:-1,:-1]+2*w[:-1,1:]+4*w[1:,1:]+8*w[1:,:-1]).ravel()
    idx=np.flatnonzero(case==15);idx+=idx//(width-1)
    q=ids[idx];r=ids[idx+width]
    parts=[np.column_stack((q,q+1,r+1)),np.column_stack((q,r+1,r))]
    edge=np.flatnonzero((case>0)&(case<15));codes=case[edge]
    i=edge+edge//(width-1);j=i+width
    links=np.column_stack((ids[i],ids[i+1],ids[j+1],ids[j],u[i],v[i+1],u[j],v[i]))
    for code,polys in CLIPS.items():
        rows=links[codes==code]
        if not len(rows):continue
        for poly in polys:
            for k in range(1,len(poly)-1):parts.append(rows[:,[poly[0],poly[k],poly[k+1]]])
    return inside,a,b,np.vstack(parts)
def build_film(field):
    from . import ground
    ob=field.o['film'];me=ob.data
    if len(me.vertices):me.clear_geometry()
    # Older work files used post smoothing that changes the occupied volume.
    for mod in tuple(ob.modifiers):
        if mod.name in ('Flow / 圆润边界','Flow / 球面重投影'):ob.modifiers.remove(mod)
    field.rim=np.empty((0,3));field.wet_nodes=0;field.shell_volume=0.
    h=getattr(field,'bulk',field.h);field.display_film=h
    field.film_base=field.drawn_links=0;field.roots=[]
    if field.vessel and field.entry_active:
        # Cut the actual waterline, leaving submerged faces covered by water.
        z=field.free_z
        # Small waterline meniscus along the solid and ceramic wall.
        edge=(field.entry_low<=z)&(field.entry_high>=z)
        band=soften(soften((edge|~field.ok).astype(float)))
        z=z+.72*band*(~edge&field.ok)
        distance=np.maximum(field.entry_low-z,z-field.entry_high)
        signed=np.minimum(z-field.base-.015,distance)
        signed=np.where(field.ok,np.clip(signed,-1.,1.),-.5)
        wet=signed>0.
        inside,a,b,tri=clip_grid(wet)
        s=signed.ravel();f=s[a]/(s[a]-s[b])
        p=np.column_stack((GRID[:,:2],z.ravel()))
        cuts=p[a]+(p[b]-p[a])*f[:,None]
        rim=(~field.ok.ravel()[a])|(~field.ok.ravel()[b])
        r=np.hypot(*cuts[rim,:2].T)
        cuts[rim,:2]*=(BOWL_R/np.maximum(r,1.))[:,None]
        publish_triangles(me,np.vstack((p[inside],cuts)),tri)
        field.curved=False;field.cap_ids=None;field.shell_volume=float(h.sum())
        return
    curved=bool(field.soft and field.wrap.sum()>1.e-6)
    field.curved=curved;field.cap_ids=None
    if not curved and not np.any(h>.002):
        if field.held.sum()>.002:
            pts,faces=wet_surface(field,np.empty((0,3),'f'),np.empty((0,3),'i'),0)
            if len(pts):me.from_pydata(pts.tolist(),[],faces.tolist());me.update()
        return
    # A less mobile material holds a narrower rounded shoulder. Only the display
    # kernel is filtered. The pressure solve always sees the unfiltered quantities.
    smooth=soften(h);height=lerp(h,smooth,.60+.36*field.rounding)
    height=lerp(height,soften(smooth),field.rounding*(.23+.15*field.mu))
    height+=field.wave*np.minimum(1.,.4*height)
    height[~field.ok]=0.
    # The last pass happens after ALL rigid surfaces and skin have been resolved.
    # The film may never be filtered back into the gap the solids just vacated.
    ceiling=np.full_like(X,1.e4)
    if field.bounded:
        ceiling=np.minimum(ceiling,field.skin_z-field.base-.135)
        ceiling=np.minimum(ceiling,field.roof+.015)
    if field.block_floor is not None:
        ceiling=np.minimum(ceiling,field.block_floor-field.base-.14)
        ceiling[field.blocked]=0.
    ceiling=np.maximum(0.,ceiling)
    np.minimum(height,ceiling,out=height)
    edge=.068+.048*(1.-field.adhesion)+.028*(1.-field.adhesion)**3.5*max(0.,1.-field.mu)
    edge=min(edge,.35*max(.001,height.max(),float(field.wrap.max())*.15))
    coarse=field.vessel and not field.links.any() and not field.jet.strips and h.max()>2.
    if curved:
        height,ceiling,threshold=wrap_chart(field,height,ceiling,edge)
        mask=WOK;grid=WG;quads=WQUADS;width=WN
    elif coarse:
        height=height[::2,::2];ceiling=ceiling[::2,::2]
        threshold=edge;mask=field.ok[::2,::2];grid=_POOL_GRID;quads=_POOL_QUADS;width=_POOL_WIDTH
    else:threshold=edge;mask=field.ok;grid=GRID;quads=QUADS;width=NX
    signed=height-threshold
    # Preserve thin, newly landed water under an actual incoming stream.
    # The rest of the wet edge uses its usual threshold. Keep dry contacts
    # dry and let the existing volume projection account for the new rim.
    for _,dest,xyz,_ in field.jet.strips:
        if dest!='film':continue
        centre=xyz[-WATER_N:].mean(axis=0)
        radius=np.clip(1.4*np.linalg.norm(xyz[-1]-centre),2.8,4.)
        local=((grid[:,0]-centre[0])**2+(grid[:,1]-centre[1])**2<radius**2).reshape(height.shape)
        signed[local]=np.maximum(signed[local],height[local]-.003)
    wet=(signed>0.)&mask
    wet[[0,-1],:]=False;wet[:,[0,-1]]=False
    if not wet.any():return
    values=signed.ravel();inside=np.flatnonzero(wet);count=len(inside);field.wet_nodes=count
    ids=np.full(wet.size,-1,'i');ids[inside]=np.arange(count)
    xcuts=np.flatnonzero((wet[:,:-1]!=wet[:,1:]).ravel());xcuts+=xcuts//(width-1)
    ycuts=np.flatnonzero(wet[:-1]!=wet[1:]);left=np.concatenate([xcuts,ycuts]);right=left+np.repeat([1,width],[len(xcuts),len(ycuts)])
    cross=np.arange(count,count+len(left),dtype='i')
    xid=np.full(wet.size,-1,'i');yid=xid.copy();xid[xcuts]=cross[:len(xcuts)];yid[ycuts]=cross[len(xcuts):]
    fraction=np.clip((-values[left])/(values[right]-values[left]),.015,.985)
    ok=mask.ravel();fraction=np.where(~ok[left],.996,np.where(~ok[right],.004,fraction))
    xy=np.concatenate((grid[inside,:2],lerp(grid[left,:2],grid[right,:2],fraction[:,None])))
    v=wet.astype('u1');cases=(v[:-1,:-1]+2*v[:-1,1:]+4*v[1:,1:]+8*v[1:,:-1]).ravel()
    full=ids[quads[cases==15]];e=np.flatnonzero((cases>0)&(cases<15));corners=quads[e];a,b,c,d=corners.T
    links=np.column_stack([ids[corners],xid[a],yid[b],xid[d],yid[a]])
    # Each partial cell contributes exactly one oriented rim segment per island.
    # This also closes interior holes and separates both ambiguous diagonal cases.
    parts=[full[:,[0,1,2]],full[:,[0,2,3]]];sides=[];codes=cases[e]
    for code,polys in CLIPS.items():
        rows=links[codes==code]
        if not rows.size:continue
        for poly in polys:
            p=rows[:,poly];m=len(poly)
            for col in range(1,m-1):parts.append(p[:,[0,col,col+1]])
            for col in range(m):
                if min(poly[col-1],poly[col])>=4:sides.append(p[:,[col-1,col]])
    tri=np.concatenate(parts);wall=np.concatenate(sides);n=len(xy);x,y=xy.T
    if curved:
        floor3,direction,ar=wrap_coords(field,xy);bottom=floor3[:,2]
        field.cap_ids=np.flatnonzero(ar<67.)
    elif field.soft is not None:
        # Clearance covers chord error between samples on the shoulder and the
        # residual curvature of the deforming pressure lattice at the crown.
        r2=(x*x+y*y)/(RADIUS*field.soft.radial)**2
        pad=.031+.027*min(1.,field.soft.peak/3.)+.014/np.maximum(.087,1.-r2)**1.5
        bottom=field.soft.surface(x,y)+pad
    else:
        floor=(field.base[::2,::2] if coarse else field.base).ravel();idx=np.where(ok[left],left,right);idr=np.where(ok[right],right,left)
        bottom=np.r_[floor[inside],lerp(floor[idx],floor[idr],fraction)]+.045
    cap=np.maximum(.006,field.skin_ceiling(x,y)-bottom-.085)
    cap[:count]=np.minimum(cap[:count],ceiling.ravel()[inside])
    if curved:
        # The chart has already been clipped against the actual side contacts.
        side=ar>SEAM;lid=field.skin_ceiling(*floor3[:,:2].T)
        cap[side]=np.maximum(.006,lid[side]-bottom[side]-.18)
        cap[:count]=np.minimum(cap[:count],ceiling.ravel()[inside])
    if field.join_volume>0.:
        # The conservation correction should thicken the whole wet rim
        # instead of multiplying the tallest protrusion between fingers.
        np.minimum(cap,max(9.,float(h.max())+1.),out=cap)
    depth=values[inside]
    # Rolled meniscus: a real side wall, not a zero-thickness line. The mass
    # constraint below also accounts for sub-grid material in damp margins.
    lip=min(.055+.085*field.mu,.65*edge)
    raw=np.r_[lip+depth*(1.+.68*edge/(depth+.10)),np.full(len(wall),lip)]
    if curved:
        local=np.r_[threshold.ravel()[inside],threshold.ravel()[left]]
        raw=np.r_[np.minimum(lip,.65*local[:count])+depth*(1.+.68*local[:count]/(depth+.10)),np.minimum(lip,.65*local[count:])]
    a,b,c=tri.T;area=((x[b]-x[a])*(y[c]-y[a])-(y[b]-y[a])*(x[c]-x[a]))/6.
    weights=np.bincount(tri.ravel(),np.repeat(area,3),minlength=n)
    if curved:
        # Local swept prism volume to first order. Finish with the exact signed
        # integral below, including side triangulation and any wetted fingers.
        cross=np.cross(floor3[b]-floor3[a],floor3[c]-floor3[a])/6.
        weights=np.bincount(tri.ravel(),np.einsum('ij,ikj->ik',cross,direction[tri]).ravel(),minlength=n)
    target=float(h.sum()+field.wrap.sum());thick=np.minimum(raw,cap)
    for _ in range(6):
        residual=target-float(thick@weights)
        if abs(residual)<.00001:break
        if residual<0.:thick*=target/(target-residual);break
        active=thick<cap-1.e-7
        gain=(np.minimum(raw,2.) if field.join_volume>0. else raw)*active;norm=float(gain@weights)
        if norm<1.e-10:break
        np.minimum(cap,thick+gain*(residual/norm),out=thick)
    field.shell_volume=float(thick@weights);field.display_film=np.zeros_like(X)
    if curved:
        view=np.zeros_like(height);view.ravel()[inside]=thick[:count];field.display_film=view[WCROP].copy()*field.ok
    elif coarse:
        field.display_film=h.copy()
        dense=(inside//width)*2*NX+(inside%width)*2
        field.display_film.ravel()[dense]=thick[:count]
    else:field.display_film.ravel()[inside]=thick[:count]
    pts=np.empty((2*n,3),'f');pts[:n,:2]=pts[n:,:2]=xy
    pts[:n,2]=bottom+thick;pts[n:,2]=bottom;field.rim=pts[count:n].copy()
    if curved:
        pts[n:]=floor3;pts[:n]=floor3+direction*thick[:,None];field.rim=pts[count:n].copy()
    i,j=wall.T;skirt=np.column_stack((j,i,i+n,j+n))
    pts,upper=wet_surface(field,pts,tri,n)
    if curved:
        # Use one consistent diagonal per wall to remove ambiguity in the
        # volume of non-planar skirts on the far side of the sphere.
        upper=np.concatenate((upper,skirt[:,[0,1,2]],skirt[:,[0,2,3]]));skirt=skirt[:0]
        alltri=np.concatenate((upper,tri[:,::-1]+n))
        # Palm runoff is rendered in its own mesh, not in this wet shell.
        target=float(field.h.sum()+field.wrap.sum()+field.held.sum());fixed=np.zeros(n,bool)
        for k,ids in field.roots:fixed[ids]=True
        for it in range(9):
            g=pts[alltri].astype(float);t0=g[:,0];t1=g[:,1];t2=g[:,2]
            # Inlined np.cross (same operation order), avoids its internals per step.
            cx=t1[:,1]*t2[:,2]-t1[:,2]*t2[:,1]
            cy=t1[:,2]*t2[:,0]-t1[:,0]*t2[:,2]
            cz=t1[:,0]*t2[:,1]-t1[:,1]*t2[:,0]
            field.shell_volume=float(np.einsum('ij,ij->',t0,np.column_stack((cx,cy,cz)))/6.)
            residual=target-field.shell_volume
            if abs(residual)<max(.00001,target*2.e-7) or it==8:break
            move=np.where(fixed | ((thick>=cap-1.e-7)&(residual>0.)),0.,thick**(1 if it<2 else 2))
            norm=move@weights
            if norm<1.e-9:break
            thick=np.clip(thick+move*(residual/norm),0.,cap);pts[:n]=floor3+direction*thick[:,None]
        view.ravel()[inside]=thick[:count];field.display_film=view[WCROP].copy()*field.ok;field.rim=pts[count:n].copy()
    elif len(pts)>2*n:
        # Integrate only the changed faces relative to the closed prism.
        # Debit any difference from the free surface, keeping welds fixed.
        removed=np.asarray(getattr(field,'removed_tris',np.empty((0,3),'i')),dtype='i').reshape(-1,3)
        def tetra(faces):
            a,b,c=pts[np.asarray(faces,dtype='i').reshape(-1,3)].astype(float).transpose(1,0,2)
            return float(np.einsum('ij,ij->',a,np.cross(b,c))/6.)
        added=tetra(field.added_faces)-(tetra(removed) if len(removed) else 0.)
        field.shell_volume+=added
        residual=float(field.h.sum()+field.held.sum())-field.shell_volume
        spare=(cap-thick) if residual>0. else np.maximum(0.,thick-.006)
        if len(removed):spare[np.unique(removed)]=0.
        for _ in range(4):
            gain=np.where(spare>1.e-7,thick,0.);norm=float(gain@weights)
            if norm<1.e-10 or abs(residual)<1.e-6:break
            correction=np.minimum(spare,gain*(abs(residual)/norm));spare-=correction
            correction*=np.sign(residual);thick+=correction
            delta=float(correction@weights);field.shell_volume+=delta;residual-=delta
        pts[:n,2]=bottom+thick;field.display_film.ravel()[dense if coarse else inside]=thick[:count]
    if any(part[1]=='film' for part in field.jet.strips):
        alltri=np.concatenate((upper,tri[:,::-1]+n,skirt[:,[0,1,2]],skirt[:,[0,2,3]]))
        if fused_surface(field,'film',me,pts,alltri,len(tri)-len(field.removed_tris)):
            if field.catchfloor and field.style in (WATER,4):ground.opacity(me,thick,field)
            return
    loops=np.concatenate((upper.ravel(),(tri[:,::-1]+n).ravel(),skirt.ravel())).astype('i')
    starts=np.r_[np.arange(len(upper)+len(tri))*3,3*(len(upper)+len(tri))+4*np.arange(len(skirt))].astype('i')
    me.vertices.add(len(pts));me.loops.add(len(loops));me.polygons.add(len(starts))
    # After add(), these three attributes exist and map 1:1 onto the same RNA
    # storage that foreach_set('co'/'vertex_index'/'loop_start') writes.
    me.attributes['position'].data.foreach_set('vector',np.ascontiguousarray(pts,dtype='f').ravel())
    me.attributes['.corner_vert'].data.foreach_set('value',loops)
    me.polygons.foreach_set('loop_start',starts)
    # Freshly added polygons default to smooth shading in Blender 4.5 (verified
    # by reading use_smooth after add()); no explicit flag write is needed.
    me.update(calc_edges=True)
    if field.catchfloor and field.style in (WATER,4):ground.opacity(me,thick,field)

# Free flight. Each packet owns its volume until impact or departure from the workspace.
# Position in mm, velocity in mm/s. Use a deterministic emitter for repeatable input animation.
MAX_DROPS=240

def drop_template():
    # A subdivided icosahedron, repeated in one display mesh. No object churn during playback.
    import bmesh
    bm=bmesh.new();bmesh.ops.create_icosphere(bm,subdivisions=3,radius=1.)
    bm.verts.index_update();p=np.array([tuple(v.co) for v in bm.verts]);f=np.array([[v.index for v in poly.verts] for poly in bm.faces]);bm.free()
    return p,f

DROP_P,DROP_F=drop_template()

def spray_object(s):
    faces=(DROP_F[None,:,:]+len(DROP_P)*np.arange(MAX_DROPS)[:,None,None]).reshape(-1,3)
    mesh(s,'spray','Flow / 飞溅 · Live',np.zeros((MAX_DROPS*len(DROP_P),3)),faces.tolist(),FILL)

class WaterPacket(list):
    # The existing six physical quantities stay iterable for collision code.
    __slots__=('source','tick','dt')

# Cross sections face downstream. A shared ring has exactly one vertex per
# angular sample. No overlapping balls or hidden second source of liquid.
WATER_N=24
WATER_PHI=math.tau*np.arange(WATER_N)/WATER_N
WATER_COS=np.cos(WATER_PHI)[None,:,None]
WATER_SIN=np.sin(WATER_PHI)[None,:,None]

def water_strip(group,origin,hit):
    # Each packet is a material interval. As gravity increases velocity,
    # continuity makes the stream thinner: area = discharge / local speed.
    co=np.array([d[0] for d in group]);vel=np.array([d[1] for d in group])
    mass=np.array([d[2] for d in group]);dt=np.array([d.dt for d in group])
    speed=np.maximum(55.,np.linalg.norm(vel,axis=1))
    if group[0][3]==6:
        # Narrow channel: spread the acceleration over the wet throat to
        # avoid a bulb while keeping the same integrated swept volume.
        speed=np.maximum(speed,235.)
    area=mass/(dt*speed)
    attached=origin is not None
    landed=hit is not None
    # Weighted local reconstruction suppresses substep jitter without
    # shifting the emission or impact endpoints, even during fast motion.
    for _ in range(2):
        co[1:-1]=.25*(co[:-2]+co[2:])+.5*co[1:-1]
        area[1:-1]=.25*(area[:-2]+area[2:])+.5*area[1:-1]
    radius=np.sqrt(area/pi)
    if attached:
        start=origin
    else:
        start=co[0]-.47*dt[0]*vel[0]
    if landed:
        end=hit
    else:
        end=co[-1]+.48*dt[-1]*vel[-1]
    c=np.vstack((start,co,end))
    r=np.r_[radius[0]*(1.12 if attached else .15),radius,radius[-1]*(1.58 if landed else .26)]
    # Do not create coincident rings when a parcel is on its impact plane.
    keep=np.r_[True,np.linalg.norm(np.diff(c,axis=0),axis=1)>.055]
    c=c[keep];r=r[keep]
    if len(c)<2:return None
    # Chaikin corner cutting keeps the strip inside the local control hull.
    def refine(x):
        mid=(x[:-1]+x[1:])*.5
        y=np.empty((len(x)*2-1,)+x.shape[1:])
        y[::2]=x;y[1::2]=mid
        y[2:-1:2]=.5*x[1:-1]+.25*(mid[:-1]+mid[1:])
        return y
    c=refine(c);r=refine(r)
    # Normalize the swept frusta to the sum of in-flight packet volumes.
    ds=np.linalg.norm(np.diff(c,axis=0),axis=1)
    measure=float(np.sum(ds*(r[:-1]**2+r[:-1]*r[1:]+r[1:]**2)))*(WATER_N*math.sin(math.tau/WATER_N)/6.)
    if measure<1.e-8:return None
    r*=math.sqrt(mass.sum()/measure)
    tangent=np.vstack((c[1]-c[0],c[2:]-c[:-2],c[-1]-c[-2]))
    tangent/=np.maximum(1.e-8,np.linalg.norm(tangent,axis=1,keepdims=True))
    # Downward jets normally use a single world reference. Switch it for
    # a near-horizontal nozzle, retaining oriented sections through bends.
    axis=np.eye(3)[np.argmin(np.max(abs(tangent),axis=0))]
    U=np.cross(tangent,axis)
    U/=np.maximum(1.e-8,np.linalg.norm(U,axis=1,keepdims=True))
    V=np.cross(tangent,U)
    # A slit releases a flat tongue, which surface tension rounds in
    # flight. The two minor axes change inversely to conserve area.
    aspect=1.
    if group[0][3]==6:
        aspect=(1.+.65*np.exp(-np.r_[0.,np.cumsum(ds)]/16.))[:,None,None]
    if str(group[0].source).startswith('rim'):
        # Broad overflow sheet tangent to the lip. Conserve cross section
        # along its arc, letting the sheet round off in free fall.
        radial=c.copy();radial[:,2]=0.
        radial/=np.maximum(1.e-8,np.linalg.norm(radial,axis=1,keepdims=True))
        U=np.column_stack((-radial[:,1],radial[:,0],np.zeros(len(c))))
        V=np.cross(tangent,U)
        arc=np.r_[0.,np.cumsum(ds)]
        aspect=np.minimum(27./np.maximum(.1,r),1.+5.8*np.exp(-arc/63.))[:,None,None]
    pts=c[:,None,:]+r[:,None,None]*(WATER_COS*U[:,None,:]*aspect+WATER_SIN*V[:,None,:]/aspect)
    return pts.reshape(-1,3)

def smooth_inlet(pts,top,live,rings):
    """Cut one disk in the receiving sheet. Return a rounded inlet sharing its boundary."""
    centre=rings[-1].mean(axis=0)
    rad=np.linalg.norm(rings[-2]-rings[-2].mean(axis=0),axis=1).mean()
    if len(top)==0 or rad<.06:return
    # Restrict the search to the exposed top, not the return layer below it.
    d=pts-centre
    sq=d[:,0]**2+d[:,1]**2
    # Pressure can move the elastic receiver several millimetres in
    # the same tick. Follow the actual top sheet along the impact axis.
    near=abs(d[:,2])<24.
    size=max(.88,rad*1.34)
    candidate=(sq<(size+2.5)**2)&near
    candidates=np.flatnonzero(live & (candidate[top[:,0]]|candidate[top[:,1]]|candidate[top[:,2]]))
    if not len(candidates):return
    t=top[candidates]
    av=pts[t].mean(axis=1)
    horizontal=((av[:,:2]-centre[:2])**2).sum(axis=1)
    closest=np.argmin(horizontal+.001*(av[:,2]-centre[2])**2)
    if horizontal[closest]>max(2.5,rad*1.6)**2:return
    near&=abs(pts[:,2]-av[closest,2])<max(6.,2.8*rad)
    # Use entire stars of interior vertices to avoid diagonal staircase holes.
    # On a thin advancing edge, reduce to a single triangle if necessary.
    for scale in (1.,.64,0.):
        pick=candidates[((sq<(size*scale)**2)&near)[t].any(1)] if scale else candidates[[closest]]
        if len(pick)==0:continue
        cut=top[pick]
        rim={}
        for i,j,k in cut.tolist():
            for a,b in ((i,j),(j,k),(k,i)):
                if (b,a) in rim:del rim[b,a]
                else:rim[a,b]=1
        # Walk the hole clockwise, matching the downstream strip winding.
        chain={b:a for a,b in rim}
        if len(chain)!=len(rim) or len(chain)<3:continue
        loop=[next(iter(chain))]
        while loop[-1] in chain:
            loop.append(chain.pop(loop[-1]))
        if chain or loop.pop()!=loop[0]:continue
        ids=np.asarray(loop)
        border=pts[ids].astype(float)
        origin=border.mean(0)
        if scale and np.linalg.norm(origin[:2]-centre[:2])>size+1.:continue
        break
    else:return
    # Preserve the live jet until the last radius of travel, then turn it
    # tangentially onto the actual (possibly sloped) receiving surface.
    c=rings.mean(1);height=max(.62,.83*rad)
    # A finger may rise inside the cut. Retain that height until the
    # approach has turned outwards, or skin would show through the throat.
    crest=min(origin[2]+2.8*rad,float(pts[cut,2].max()))
    height+=max(0.,crest-origin[2])
    above=np.flatnonzero(c[:,2]>origin[2]+height)
    if not len(above):
        if c[0,2]<=origin[2]+.1:return
        j=0
    else:j=min(len(rings)-2,int(above[-1]))
    if c[j,2]<origin[2]+.1:return
    core=rings[:j+1].copy()
    # Match the perimeter by arc length. Both loops share their original
    # vertices, leaving neither a hidden cap nor a duplicate contact plane.
    v=core[-1,0,:2]-c[j,:2]
    q=border[:,:2]-origin[:2]
    start=int(np.argmax((q@v)/np.maximum(.001,np.linalg.norm(q,axis=1))))
    ids=np.roll(ids,-start);border=pts[ids].astype(float)
    closed=np.vstack((border,border[0]))
    u=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(closed,axis=0),axis=1))]
    if u[-1]<1.e-5:return
    u/=u[-1]
    t=np.arange(WATER_N)/WATER_N
    outer=np.column_stack([np.interp(t,u,z) for z in closed.T])
    # Quadratic fillet. The middle control follows the centreline down
    # to the local surface and blends the stream into a spreading foot.
    mid=core[-1].copy()
    mid[:,2]=np.maximum(outer[:,2],crest+.25)
    mid[:,:2]+=(origin[:2]-c[j,:2])*.74
    blend=np.array([.24,.48,.71,.88])[:,None,None]
    collar=core[-1]*(1.-blend)**2+2.*mid*blend*(1.-blend)+outer*blend**2
    # Above a steep bed, conform each interpolated ring to the old
    # surface before removing its triangles. No back-facing cap remains.
    if crest-origin[2]>.6:
        cloud=pts[np.unique(cut)]
        ds=((collar[:,:,None,:2]-cloud[None,None,:,:2])**2).sum(axis=3)
        bed=(cloud[:,2]-1.05*np.sqrt(ds)).max(2)
        collar[:,:,2]=np.maximum(collar[:,:,2],bed+.12)
    return pick,ids,u,np.concatenate((core,collar))

def fused_surface(field,role,me,pts,tri,nt):
    """Weld arriving jets before handing Blender a single smooth surface."""
    jet=field.jet
    pending=[p for p in jet.strips if p[1]==role]
    if not pending:return False
    top=tri[:nt];live=np.ones(nt,bool)
    chunks=[pts];faces=[];count=len(pts);joins=[]
    for item in sorted(pending,key=lambda x:-x[3]):
        key,_,xyz,amount=item
        patch=smooth_inlet(pts,top,live,xyz.reshape(-1,WATER_N,3))
        if patch is None:continue
        pick,ids,u,strip=patch
        live[pick]=False
        rings=np.arange(strip.size//3).reshape(-1,WATER_N)+count
        chunks.append(strip.reshape(-1,3));count+=strip.size//3
        a=rings[:-1];b=np.roll(a,-1,axis=1)
        faces.extend((np.stack((a,b,b+WATER_N),axis=-1).reshape(-1,3),
                      np.stack((a,b+WATER_N,a+WATER_N),axis=-1).reshape(-1,3)))
        # Close the upstream end only. The downstream cap is replaced by
        # a triangulated annulus whose outside edges belong to the pool.
        row=rings[0];fan=[(row[0],row[k+1],row[k]) for k in range(1,WATER_N-1)]
        row=rings[-1];i=j=0;n=len(ids)
        while i<WATER_N or j<n:
            x=row[i%WATER_N];y=ids[j%n]
            if i<WATER_N and (j==n or (i+1)/WATER_N<=u[j+1]):
                i+=1;fan.append((x,row[i%WATER_N],y))
            else:
                j+=1;fan.append((x,ids[j%n],y))
        faces.append(np.asarray(fan))
        joins.append((key,ids,row));item[1]='welded'
    if not joins:return False
    alltri=np.concatenate([top[live],tri[nt:]]+faces).astype('i')
    # Compact the removed disk's interior while retaining the pre-weld
    # index space for the independent hand-adhesion diagnostics.
    keep=np.zeros(count,bool);keep[alltri]=True
    idx=np.cumsum(keep,dtype=np.int32)-1
    verts=np.concatenate(chunks)[keep]
    ft=idx[alltri]
    for key,rim,row in joins:
        jet.welds.append((role,key,idx[rim],idx[row]))
    if role=='film':
        field.before_weld=pts
    me.clear_geometry()
    me.vertices.add(len(verts));me.loops.add(ft.size);me.polygons.add(len(ft))
    me.vertices.foreach_set('co',np.ascontiguousarray(verts,'f').ravel())
    me.attributes['.corner_vert'].data.foreach_set('value',ft.ravel())
    me.polygons.foreach_set('loop_start',np.arange(0,ft.size,3,dtype='i'))
    me.polygons.foreach_set('use_smooth',np.ones(len(ft),bool))
    me.update(calc_edges=True)
    return True

class Jet:
    def __init__(self):
        self.items=[];self.last=None;self.pressure=0.;self.shock=0.;self.rng=np.random.default_rng(820)
        self.emitted=self.bounced=self.landed=self.recovered=self.shed=0;self.peak=0.;self.impact=None;self.neck=0.;self.caught=0.
        self.solid_hits=0;self.skin_hits=0
        self.drop_merges=0;self.stream_merges=0;self.stream_gain=0.
        self.runoff_root=None;self.runoff_tick=0;self.runoff_id=0
        self.tick=0;self.delta=1./144.;self.ends={};self.flow_info=[];self.strips=[];self.welds=[]
    @property
    def volume(self):return sum(d[2] for d in self.items)
    @property
    def nfree(self):return sum(d[3]!=0 for d in self.items)
    def add(self,p,v,vol,kind,radius=None,source=None):
        if vol<=0:return
        r=(vol*(.75/pi))**(1./3) if radius is None else radius
        d=WaterPacket([p.copy(),v.copy(),float(vol),kind,float(r),0.])
        d.source=source;d.tick=self.tick;d.dt=self.delta
        if len(self.items)>=MAX_DROPS:
            # A full parcel pool cannot hold this volume: retire it as spilled
            # mass in field.out so the ledger remains conservative.
            self._field.out+=float(vol);return
        self.items.append(d)
    def emit(self,field,p,direction,force,bore,rate,mu,h):
        volume=rate*h*1000.;field.total+=volume
        # A fast change in pressure sheds off-axis droplets. Viscosity damps break-up.
        shock=self.shock;strength=field.splash;run=force**1.3
        # The slider meters discharge (mL/s). Bore sets free-jet speed via
        # Q = A v, never the emitted mass. A quick squeeze contracts the
        # vena contracta briefly, keeping the same swept parcel volume.
        speed=max(1.,rate*1000./(pi*(.5*bore)**2))*(1.+.16*shock/(1.+mu))
        if field.pulse_jet:
            # The pressure pulse supplies momentum even when aimed uphill.
            # Keep flow and area consistent by reconstructing the capillary
            # stream from its discharged volume and ballistic velocity.
            speed=max(speed,(1350.+420.*force+100.*shock)/(1.+.115*mu))
        u=direction*speed;r=math.sqrt(rate*1000./(pi*speed))
        fraction=min(.14,(shock*.075+max(0.,run-.8)*.026)*strength*(1.-.52*mu))
        if fraction>.018 and len(self.items)<MAX_DROPS-12:
            # Intermittent breakaway: fewer but larger clumps in the paste preset.
            spacing=1.+2.8*mu
            if self.rng.random()<1./spacing:
                drop=volume*min(.72,fraction*spacing);volume-=drop
                phi=self.rng.uniform(0.,math.tau);rad=np.array([cos(phi),sin(phi),0.])
                vr=(.40+.8*self.rng.random())*(112.+225.*shock)*(1.-.52*mu)
                self.add(p+rad*r*.74,u*self.rng.uniform(.64,1.07)+rad*vr,drop,1);self.emitted+=1
        self.add(p,u,volume,0,math.sqrt(volume/(pi*speed*h)),source=0)
    def collide(self,field,parcel,z,mu):
        p,u,vol,kind,r,age=parcel
        speed=max(0.,-u[2]);rebound=0.
        if kind==0:
            self.impact=np.array([p[0],p[1],z]);self.neck=r
        else:
            self.landed+=1;self.recovered+=vol
        # Normal impact and viscosity set secondary splash volume. Never emit from nothing.
        strength=sat((speed-370.-115.*mu)/450.)*field.splash
        if kind==0 and strength>.08 and vol>.55 and len(self.items)<MAX_DROPS-9:
            f=min(.16,strength*max(0.,.14-.09*mu)*(1.-.36*mu))
            if self.rng.random()<min(1.,.10+1.25*f):
                rebound=vol*min(.52,f*1.30);n=min(4,max(1,int(rebound/(2.25+mu*4.0))))
                phi=self.rng.uniform(0.,math.tau)
                for k in range(n):
                    a=phi+math.tau*(k+self.rng.random()*.24)/n;rad=np.array([cos(a),sin(a),0.])
                    v=rad*self.rng.uniform(.19,.42)*speed;v[:2]+=u[:2]*.27
                    v[2]=speed*self.rng.uniform(.34,.73);v*=1.-.59*mu
                    q=p+rad*r*.85;q[2]=z+(rebound/n*.75/pi)**(1./3)+.15
                    self.add(q,v,rebound/n,2);self.bounced+=1
        if field.soft is not None:
            depth=float(sample(field.h,*p[:2],0.))
            # A packet loads a finite patch of elastic skin. Treating it
            # as a point impulse drove the membrane into its 24 mm travel
            # stop, trapping liquid and catapulting it back up on release.
            field.soft.landing(p,u,vol,rebound,depth)
        # 1.9: the falling stream lands as a wider footprint so the same arriving
        # volume cannot stack into a single tall cell. Volume is conserved.
        # A fast jet flattens into a radial sheet. Broaden the footprint as
        # the pool rises, keeping the full arriving volume in the solver.
        if kind==0:
            sheet=sat(speed/1250.)*(20.-6.8*mu)
            impact_radius=math.hypot(2.35*r,sheet)
            if field.soft is not None:
                # The impact fans into a thin sheet within a fraction of a
                # frame. Use momentum and viscosity to set its reach. Depth
                # increases the wetted footprint instead of creating a spike.
                reach=sat(speed/1250.)*15./(1.+2.6*mu)
                impact_radius+=reach+min(11.,.55*depth)
        elif kind in (3,6) or (field.hand_up and kind==2):
            # Concentrated rivulets carry normal momentum just like the core.
            # The equivalent impact footprint grows with speed and local depth.
            depth=float(sample(field.h,*p[:2],0.))
            impact_radius=math.hypot(2.1*r,(17.-3.5*mu)*sat(speed/940.)*min(1.,r/1.8))+min(9.,.6*depth)
        else:impact_radius=max(1.6,r*(1.92-.46*mu))
        deposited=field.mark(*p[:2],impact_radius,vol-rebound,mu)
        if deposited is not None:
            ys,xs,amount=deposited
            dx=X[ys,xs]-p[0];dy=Y[ys,xs]-p[1]
            radial=np.stack((dx,dy),axis=-1)/np.maximum(1.,np.hypot(dx,dy))[...,None]
            # Only the deposited share transfers momentum. A vertical stream
            # creates a diverging flow even if its incoming XY velocity is zero.
            if kind in (0,3,6) and speed>200.:
                # Impact pressure depresses the centre relative to its rim.
                scale=max(2.,.32*impact_radius)
                core=np.exp(-.5*(dx*dx+dy*dy)/scale**2)
                impulse=amount*(core-float((core*amount).sum())/max(1e-9,float(amount.sum())))
                field.wave_v[ys,xs]-=impulse*min(90.,.095*speed)/(1.+2.7*mu)
            sheet=.068 if kind in (0,6) else .023
            if kind==0 and field.soft is not None:sheet+=.030/(1.+3.*mu)
            field.inject_impact((ys,xs),amount,.11*u[:2]+radial*min(900.,speed)*sheet,mu)
    def coalesce(self,mu):
        # Droplet / droplet or droplet / stream only. Never bridge adjacent
        # finger channels or transfer new mass into tagged gap accounting.
        items=self.items
        free=[i for i,d in enumerate(items) if d.source is None and d[3] in (1,2,3,4)]
        if not free:return
        core=[i for i,d in enumerate(items) if d.source is not None and d[3] in (0,3)]
        order=free+core
        if len(order)<2:return
        nf=len(free)
        pos=np.array([items[i][0] for i in order])
        extent=np.array([items[i][4] for i in order],float)
        # A stream packet represents an interval, not a spherical bead.
        # Use a bounding box first, then contact with the finite centreline.
        if core:
            half=np.array([.5*items[i].dt*items[i][1] for i in core])
            length=np.linalg.norm(half,axis=1)
            rad=np.sqrt(np.array([items[i][2] for i in core])/(pi*np.maximum(.01,2.*length)))
            rad=np.minimum(rad,extent[nf:])
            extent[nf:]=length+rad
        reach=extent[:nf,None]+extent[None,:]
        near=np.abs(pos[:nf,None,2]-pos[None,:,2])<=reach
        near&=np.abs(pos[:nf,None,0]-pos[None,:,0])<=reach
        near&=np.abs(pos[:nf,None,1]-pos[None,:,1])<=reach
        rows,cols=np.nonzero(np.triu(near,1))
        if not len(rows):return
        dead=set()
        for row,col in zip(rows,cols):
            i,j=order[row],order[col]
            if i in dead or j in dead:continue
            a,b=items[i],items[j]
            delta=a[0]-b[0]
            stream=col>=nf
            if stream:
                k=col-nf
                t=max(-1.,min(1.,float(delta@half[k])/max(1.e-10,length[k]**2)))
                delta=delta-half[k]*t
                limit=a[4]+rad[k]
            else:limit=a[4]+b[4]
            dist2=float(delta@delta)
            if dist2>limit*limit:continue
            # Do not undo the generation of a separating splash at birth.
            # Contacts moving together can wet as soon as they touch.
            if float(delta@(a[1]-b[1]))>0. and (a[5]<=a.dt or b[5]<=b.dt or dist2>(.55+.15*min(1.,mu))**2*limit**2):
                continue
            total=a[2]+b[2]
            ratio=a[2]/total
            b[0]=b[0]+ratio*(a[0]-b[0])
            b[1]=b[1]+ratio*(a[1]-b[1])
            if stream:
                self.stream_merges+=1;self.stream_gain+=a[2]
                if b[3]==0:b[4]*=math.sqrt(total/b[2])
            else:
                self.drop_merges+=1
                b[5]+=ratio*(a[5]-b[5])
            b[2]=total
            if b[3]!=0:b[4]=(total*.75/pi)**(1./3)
            dead.add(i)
        if dead:self.items=[d for i,d in enumerate(items) if i not in dead]
    def advance(self,field,h,mu):
        if not self.items:return
        carry=self.items;self.items=[];g=field.gravity*1000.
        pts=np.array([v[0] for v in carry]);vel=np.array([v[1] for v in carry]);r=np.array([v[4] if v[3] else .24 for v in carry]);old=pts.copy()
        pts+=vel*h;pts-=field.up*(.5*g*h*h);vel-=field.up*(g*h)
        x,y=pts[:,:2].T;z=sample(field.base,x,y)+sample(field.h,x,y,0.)
        if field.vessel and field.entry_active:z=np.where(sample(field.h,x,y,0.)>.001,sample(field.free_z,x,y,0.),z)
        # Intersect the same stretched ellipsoids shown in the viewport.
        # A free falling tip can touch a pool well before its centre does.
        incoming=(vel[:,2]<0.)&np.array([d.source is None and d[3] in (1,2,3,4) for d in carry])
        if incoming.any():
            speed=np.linalg.norm(vel[incoming],axis=1)
            w=vel[incoming,2]/np.maximum(1.e-6,speed)
            e=1.+np.minimum(1.1,speed/880.)*(.62+.38*mu)
            wet=sample(field.h,x[incoming],y[incoming],0.)>.035
            r[incoming]*=np.where(wet,np.sqrt((1.-w*w)/e+(w*e)**2),1.)
        # Test each segment at the ballistic substep, including radius. The last
        # completed pose provides a triangle shell; pads also guard sudden edits.
        nearby=field.pads is not None and np.min(field.pads[:,1])<y.max()+12 and np.max(field.pads[:,1])>y.min()-12
        if nearby:
            dist2=((pts[:,None,:]-field.pads[None,:,:])**2).sum(axis=2);nearest=np.argmin(dist2,axis=1)
        for j,item in enumerate(carry):
            p=pts[j];item[0]=p;item[1]=vel[j];item[5]+=h
            if field.hand_up and item[3] in (0,1,2) and field.basin_take(old[j],p,item):
                if item[3]==0:self.ends[0]=(item.tick,self.impact.copy(),'palmwater')
                continue
            if field.block_tree is not None or field.hand_tree is not None:
                seg=p-old[j];travel=float(np.linalg.norm(seg));hit=None
                if travel>1.e-6:
                    axis=seg/travel
                    for tree in (field.block_tree,field.hand_tree):
                        if tree is None or (tree is field.hand_tree and item[3]==3 and item[5]<.04):continue
                        a,n,index,dist=tree.ray_cast(old[j],axis,travel+r[j])
                        if a is not None and (hit is None or dist<hit[0]):
                            # A drop clearing the underside of a digit is
                            # separating, even when the extended ray still
                            # reaches its back face. Don't reflect it inward.
                            if tree is field.hand_tree and field.hand_up and item[3] in (2,3) and vec(n)@axis>0.:continue
                            hit=(dist,tree,vec(a),vec(n),index)
                    if hit:
                        _,tree,a,normal,index=hit
                        if normal@axis>0.:normal=-normal
                        if tree is field.hand_tree:
                            k=field.hand_hit_id[index];self.skin_hits+=1
                            # Wetting collision at a digit edge. Resolve a
                            # stalled bounce back into the supported sheet.
                            if field.hand_up and item[3]==2 and item[5]>.035 and field.basin_rewet(a,item):
                                continue
                            deposit=min(item[2],max(0.,field.coat_cap[k]-field.held[k]))
                            field.held[k]+=deposit;field.pick+=deposit;self.caught+=deposit;item[2]-=deposit
                            if item[2]<1.e-12:continue
                        else:self.solid_hits+=1
                        # Keep residual material outside the collider. It slides or
                        # rebounds as a free parcel rather than continuing the core.
                        item.source=None;item[3]=2;item[4]=(item[2]*.75/pi)**(1./3)
                        p[:]=a+normal*(item[4]+.08);un=float(vel[j]@normal)
                        vel[j]=(vel[j]-normal*un)*(.89-.44*mu)-normal*un*max(0.,.36-.29*mu)
                        item[1]=vel[j];r[j]=item[4];z[j]=float(sample(field.base,*p[:2])+sample(field.h,*p[:2],0.))
                        if field.vessel and field.entry_active:z[j]=float(sample(field.free_z,*p[:2],0.))
            if nearby and item[3] in (1,2) and dist2[j,nearest[j]]<(6.+r[j])**2:
                k=nearest[j];deposit=min(item[2],max(0.,field.coat_cap[k]-field.held[k]))
                field.held[k]+=deposit;field.pick+=deposit;self.caught+=deposit;item[2]-=deposit
                if item[2]<1.e-12:continue
            if field.pulse_jet and item[3]!=5 and field.shell_contact(old[j],item,r[j],mu):
                continue
            if z[j]>-100 and p[2]-r[j]<=z[j] and vel[j,2]<=0. and old[j,2]>=z[j]-max(6.,r[j]) and item[3]!=5:
                # Intersect a shallow surface during this substep rather than tunneling past it.
                dz=old[j,2]-p[2]
                if dz>.0001:
                    u=sat((old[j,2]-r[j]-z[j])/dz);p[:2]=lerp(old[j,:2],p[:2],u)
                if item[3]==6:field.gap_landed+=item[2]
                if item.source is not None:
                    self.ends[item.source]=(item.tick,np.array([*p[:2],z[j]-.28]),'film')
                self.collide(field,item,z[j],mu)
            elif field.catchfloor and p[2]-r[j]<=75. and vel[j,2]<=0.:
                from . import ground
                ground.add(field,p[:2],item[2])
            elif (p[2]<(-220. if field.pulse_jet else (-100. if item[3]==5 else -8.))
                  or max(abs(p[0]),abs(p[1]))>(350. if field.pulse_jet else 155.)
                  or (not field.pulse_jet and abs(p[1])>135.) or item[5]>=1.25):
                field.out+=item[2]
            else:
                if item[3]==2:self.peak=max(self.peak,p[2]-z[j] if z[j]>-100 else 0.)
                self.items.append(item)
    def update(self,field,p,axis,force,bore,rate,mu,dt):
        self._field=field
        start=p if self.last is None or np.linalg.norm(self.last-p)>55 else self.last
        if force>self.pressure:self.shock=min(1.,self.shock+(force-self.pressure)*1.75)
        self.pressure=force;self.last=p.copy();self.impact=None
        if dt>0 and (force>.001 or self.items or field.release or (field.hand_up and field.basin)):
            # Resolve narrow, high-speed streams before the first packet
            # travels beyond the attachment and receiver tests.
            nozzle_speed=rate*1000./(pi*(.5*bore)**2)
            n=max(1,math.ceil(dt*max(336 if field.pulse_jet else 144,nozzle_speed/11.)));h=dt/n
            for k in range(n):
                self.tick+=1;self.delta=h
                for origin,velocity,volume,key in field.release:
                    self.add(origin,velocity,volume/n,3,source=key)
                if force>.001 and field.aim:self.emit(field,lerp(start,p,(k+.5)/n),-axis,force,bore,rate,mu,h)
                self.advance(field,h,mu)
                if field.hand_up and field.basin:field.basin_step(h,mu,field.adhesion,field.solid)
                self.coalesce(mu)
                self.shock*=math.exp(-h*9.5)
        else:self.shock*=math.exp(-dt*9.5)
        field.release.clear()
        # Rendering is deferred until Field.update finishes contact exchange;
        # parcel ownership and the surface film then appear as one state.
    def prepare_streams(self,field,p,force,mu):
        flows={};spray=[]
        for d in self.items:
            if d.source is not None and d[3] in (0,3,5,6):
                flows.setdefault(d.source,[]).append(d)
            else:spray.append(d)
        self.strips=[];self.welds=[]
        self.flow_info=[];self.flow_amount=0.;self.free_amount=0.
        for key,packets in flows.items():
            # One strip per physically connected run, never join two slots,
            # interrupted pumps, intercepted parcels or teleported emitters.
            runs=[]
            for d in reversed(packets):
                if runs:
                    prev=runs[-1][-1]
                    step=prev.tick-d.tick
                    dv=d[0]-prev[0]
                    expected=(d[5]-prev[5])*.5*(d[1]+prev[1])
                    lateral=dv-expected
                    lim=3.5+min(4.,.55*(d[4]+prev[4]))
                    if step==1 and lateral@lateral<lim*lim and dv@expected>=-.1:
                        runs[-1].append(d);continue
                runs.append([d])
            for group in runs:
                a=group[0];b=group[-1];kind=a[3]
                root=None;tip=None
                if kind==5 and a.tick==self.runoff_tick:
                    root=self.runoff_root
                elif a.tick==self.tick:
                    if kind==0 and field.aim and force>.001 and np.linalg.norm(p-a[0])<16.:
                        root=p
                    elif str(key).startswith('rim'):
                        root=a[0].copy();root[:2]*=(BOWL_R-.12)/np.linalg.norm(root[:2])
                        root[2]=bowl_brim_z()+.1
                    elif kind in (3,6) and field.hand_up:
                        root=a[0]+field.bas_pose[1]@np.array([0.,0.,-.75])
                contact=self.ends.get(key)
                if contact is not None and contact[0]==b.tick-1:
                    hit=contact[1]
                    if contact[2]=='shell':
                        normal=contact[3];ball=field.soft
                        hit=ball.offset+np.array([0.,0.,ball.az])+normal*(RADIUS-ball.shell_profile(normal)-.3)
                    dist=hit-b[0]
                    if dist@dist<(4.+np.linalg.norm(b[1])*b.dt*1.7)**2 and (contact[2]=='shell' or hit[2]<=b[0][2]+.3):
                        tip=hit
                strip=None
                if len(group)>=3 or (kind==0 and (root is not None or len(group)>1)):
                    strip=water_strip(group,root,tip)
                if strip is None:
                    spray.extend(group);continue
                xyz=strip
                amount=sum(d[2] for d in group)
                self.strips.append([key,contact[2] if tip is not None else None,xyz,amount])
                self.flow_amount+=amount
                self.flow_info.append((key,len(group),root is not None,tip is not None,amount))
        self.free_amount=sum(d[2] for d in spray)
        self.spray=spray
    def draw(self,field,mu):
        thread=field.o['strand'];drops=field.o['spray']
        spray=self.spray;vertices=[];faces=[];offset=0
        for key,dest,xyz,amount in self.strips:
            if dest=='welded':continue
            a=np.arange(len(xyz)).reshape(-1,WATER_N)+offset
            b=np.roll(a,-1,axis=1)
            x=a[:-1];y=b[:-1]
            faces.extend((np.stack((x,y,b[1:]),axis=-1).reshape(-1,3),
                          np.stack((x,b[1:],a[1:]),axis=-1).reshape(-1,3)))
            for row in (a[0,::-1],a[-1]):
                faces.append(np.column_stack((np.full(len(row)-2,row[0]),row[1:-1],row[2:])))
            vertices.append(xyz);offset+=len(xyz)
        me=thread.data
        if vertices:
            publish_triangles(me,np.vstack(vertices),np.vstack(faces))
        elif len(me.vertices):me.clear_geometry()
        if thread.hide_viewport==bool(vertices):thread.hide_viewport=thread.hide_render=not bool(vertices)
        if drops.hide_viewport==bool(spray):drops.hide_viewport=drops.hide_render=not bool(spray)
        if spray:
            capacity=len(drops.data.vertices)//len(DROP_P)
            active=spray[:capacity];n=len(active);q=np.array([d[0] for d in active]);v=np.array([d[1] for d in active]);rr=np.array([d[4] for d in active])[:,None,None]
            speed=np.linalg.norm(v,axis=1)[:,None];u=v/np.maximum(1e-5,speed);e=(1+np.minimum(1.1,speed/880.)*(.62+.38*mu))[:,None,:]
            # Volume-preserving stretch of consecutive runoff parcels as
            # gravity accelerates the jet. Detached droplets retain round tips.
            drain=np.array([d[3]==6 for d in active])[:,None,None]
            e=np.where(drain,np.clip(speed[:,:,None]/(235.*rr),1.,5.),e)
            along=(u@DROP_P.T)[:,:,None]*u[:,None,:];pts=np.empty((capacity,len(DROP_P),3),'f');pts[:]=q[0]
            pts[:n]=q[:,None,:]+rr*((DROP_P-along)/np.sqrt(e)+along*e);put(drops.data,pts,moving=True)

# Elastic response lives on a coarse membrane (3 mm spacing) over the upper cap.
# Fine surface, pressure grid, free drops and tendon solver share ONE displacement.
# Positive displacements move into the ball. The exterior rim is anchored.
SX,SY=X[::3,::3],Y[::3,::3]

def spline_matrix(n):
    r=np.abs(np.arange(n)[:,None]/3.-np.arange((n+2)//3)[None,:])
    return np.where(r<1.,(4.-6.*r*r+3.*r**3)/6.,np.maximum(2.-r,0.)**3/6.)

SPLINE=spline_matrix(NX)
PAD_KERNEL=np.exp(-(SX[0,:,None]-SX[0,None,:])**2/92.)
SHOULDER_KERNEL=np.exp(-(SX[0,:,None]-SX[0,None,:])**2/360.)
# Smooth vertical load over an area, so a single cell cannot pit the sphere.
LOAD=np.exp(-.5*((SX[0,:,None]-X[0,None,:])/7.4)**2)
LOAD/=LOAD.sum(axis=1,keepdims=True)
CLAMP=np.clip((74.-np.hypot(SX,SY))/14.,0.,1.)
CLAMP*=CLAMP*(3.-2.*CLAMP)
CAP=np.flatnonzero(BALL_REST[:,2]>RADIUS)

def interpolation(points):
    x=points[:,0]+CX;y=points[:,1]+CY;i=x.astype('i');j=y.astype('i');u=x-i;v=y-j
    ids=j*NX+i
    return (ids,(1.-v)*(1.-u),(1.-v)*u,v*(1.-u),v*u)

CAP_LOOKUP=interpolation(BALL_REST[CAP])
# The lower pole is stationary. A loaded hand flattens the ball and pushes
# the shoulders out. For a given height choose the radius of an equal-volume
# ellipsoid. Local dents are then sampled at the new world-space positions.
RHO2=X*X+Y*Y

class Elastic:
    def __init__(self,ob):
        self.ball=ob;self.xyz=BALL_REST.copy();self.depth=np.zeros_like(SX);self.vel=np.zeros_like(SX)
        self.dent=np.zeros_like(X);self.pad=np.zeros_like(SX);self.impulse=np.zeros_like(SX)
        self.relax_pad=False
        self.active=False;self.peak=self.hit=self.load=self.pad_depth=0.
        self.contacts=0;self.speed=0.;self.ready=False;self.palm_force=0.
        self.squash=0.;self.rate=0.;self.radial=1.;self.az=RADIUS
        self.offset=np.zeros(3);self.drift=np.zeros(3)
        self.shell_momentum=np.zeros(3);self.shell_axis=np.array([0.,0.,-1.])
        self.side_depth=0.;self.side_rate=0.;self.shell_loaded=False
    def shell_profile(self,d):
        # A small outward shoulder around the indentation limits local volume loss.
        q=np.maximum(0.,1.-np.sum(d*self.shell_axis,axis=-1))
        return self.side_depth*(1.26*np.exp(-13.*q)-.26*np.exp(-3.2*q))
    def shell_push(self,n,velocity,volume):
        # Integrated normal momentum in g mm/s, measured relative to the ball.
        vn=max(0.,-float((velocity-self.drift)@n))
        self.shell_momentum-=n*(self.density*.001*volume*vn)
    def shell_step(self,field,dt):
        # Restoring support for the whole soft ball and a faster local
        # elastic mode. Nothing is driven by the shot, pressure or frame.
        momentum=float(np.linalg.norm(self.shell_momentum))
        if not (momentum or self.shell_loaded):return
        self.shell_loaded=True
        if momentum>1.e-8:
            axis=-self.shell_momentum/momentum
            w=momentum/(momentum+abs(self.side_depth)*180.)
            blended=self.shell_axis*(1.-w)+axis*w
            nrm=np.linalg.norm(blended)
            self.shell_axis=blended/nrm if nrm>1.e-6 else axis
        if not self.gain:
            self.offset.fill(0.);self.drift.fill(0.);self.side_depth=self.side_rate=0.
        elif dt>0.:
            count=max(1,math.ceil(dt*240.));h=dt/count
            scale=self.gain*self.kick/count
            for _ in range(count):
                self.drift+=scale*self.shell_momentum/24.-h*(15.**2*self.offset+30.*max(.43,self.damping)*self.drift)
                self.offset+=h*self.drift
                self.side_rate+=scale*momentum/9.-h*(25.**2*self.side_depth+50.*max(.46,self.damping)*self.side_rate)
                self.side_depth+=h*self.side_rate
                if self.side_depth>17. or self.side_depth< -3.:
                    self.side_depth=min(17.,max(-3.,self.side_depth));self.side_rate=0.
                size=np.linalg.norm(self.offset)
                if size>32.:
                    self.offset*=32./size;self.drift.fill(0.)
        if not momentum and max(np.linalg.norm(self.offset),np.linalg.norm(self.drift),abs(self.side_rate),abs(self.side_depth))<.002:
            self.shell_loaded=False;self.offset.fill(0.);self.drift.fill(0.);self.side_depth=self.side_rate=0.
        self.ball.location=self.offset;field.o['film'].location=self.offset
        self.active=True
    def surface(self,x,y):
        rr=(x*x+y*y)/(self.radial*self.radial)
        roof=self.az*(1.+np.sqrt(np.maximum(0.,1.-rr/(RADIUS**2))))
        # Same bilinear stencil as sample(self.dent,x,y,0.) with zero outside,
        # evaluated inline to avoid the generic helper's dispatch overhead.
        xx=np.asarray(x)+CX;yy=np.asarray(y)+CY
        i=np.clip(xx.astype('i'),0,NX-2);j=np.clip(yy.astype('i'),0,NY-2);u=xx-i;v=yy-j
        f=self.dent.ravel();k=j*NX+i
        h=(1-v)*((1-u)*f[k]+u*f[k+1])+v*((1-u)*f[k+NX]+u*f[k+NX+1])
        h=np.where((xx>=0)&(xx<NX-1)&(yy>=0)&(yy<NY-1),h,0.)
        return np.where(rr<RADIUS**2,roof-h,-10000.)
    def controls(self,s):
        self.gain=sat(s['ball_soft']);self.damping=max(.14,sat(s['ball_damp']))
        self.kick=max(0.,min(2.,s['ball_kick']))
        self.mass=max(0.,min(2.,s['ball_load']))
        self.density=max(.5,min(2.2,float(s['flow_density'])))
        self.impulse.fill(0.);self.shell_momentum.fill(0.)
    def landing(self,p,u,volume,rebound,thickness):
        # Momentum arriving along the *current* moving normal, not nozzle pressure.
        x,y=p[:2];i=int(round(x))+CX;j=int(round(y))+CY
        if not (1<=i<NX-1 and 1<=j<NY-1):return
        z=math.sqrt(max(1.,RADIUS*RADIUS-x*x-y*y));a=self.dent
        dx=x/z+.5*(a[j,i+1]-a[j,i-1]);dy=y/z+.5*(a[j+1,i]-a[j-1,i])
        approach=max(0.,-float(u[2]+dx*u[0]+dy*u[1]))/(1.+dx*dx+dy*dy)
        # A deep coating cushions the next drop. A bouncing parcel also imparts recoil.
        # v_impulse [mm/s] = arriving momentum [g mm/s] divided by
        # effective patch mass [g]. The accelerated patch of membrane and
        # supported liquid grow with coating depth.
        patch_mass=7.5*(1.+.11*max(0.,thickness))
        kick=self.density*(volume+.35*rebound)*approach*.001/patch_mass
        if kick<=0:return
        ix=i//3;iy=j//3;idx=(slice(max(0,iy-12),iy+14),slice(max(0,ix-12),ix+14))
        r2=(SX[idx]-x)**2+(SY[idx]-y)**2
        width=225.+min(65.,volume*2.)
        self.impulse[idx]+=kick*(np.exp(-r2/width)-.163*np.exp(-r2/(3.15*width)))
    def tick(self,field,dt):
        self.pad.fill(0.);self.contacts=0;self.palm_force=0.
        # Estimate load along each tendon at contact. The free curl supplies
        # effort only: a fully curled tip can be many cm past the actual skin.
        w=field.o['wrist'];origin=vec(w.location);force=slider_value(w['force']);grip=sat(w.get('grip',0.));gripgain=1.+.62*grip;B=vec(w.rotation_euler.to_matrix())
        shoulder=np.zeros_like(self.pad)
        if abs(origin[1])<300 and origin[2]<230. and force>.0001:
            start=np.array([-.53,.025,.013])
            a=RADIUS*self.radial
            for i,part in enumerate(field.small):
                yaw=field.finger_yaw(i);free=field.relaxed(i,slider_value(w['open']))
                def probe(t):
                    q=finger_xyz(part,origin,B,-lerp(start,free,t),yaw)
                    x,y,z=q.T;rho=x*x+y*y
                    dz=np.where(rho<a*a,self.az*(1.+np.sqrt(np.maximum(0.,1.-rho/(a*a))))-z,-1.e4)
                    return q,dz
                q,dz=probe(1.)
                travel=float(dz.max())
                if travel<.03:continue
                self.contacts+=1
                amp=force*(18.+6.*grip)*(1.-math.exp(-travel/10.))
                lo=0.;hi=1.
                for _ in range(7):
                    mid=(lo+hi)*.5
                    if probe(mid)[1].max()>amp*self.gain*.80:hi=mid
                    else:lo=mid
                q,dz=probe(hi)
                # A digit can bear on several links. Use the whole compressed
                # underside, including the joints, not just one lowest vertex.
                # Include a narrow band of proximal skin that would otherwise
                # end up supported on a neighbouring bulge.
                limit=max(1.,float(dz.max()))
                def stamp(xy,load):
                    ix=np.rint((xy[:,0]+CX)/3.).astype(int)
                    iy=np.rint((xy[:,1]+CY)/3.).astype(int)
                    cells=np.zeros_like(self.pad)
                    np.maximum.at(cells,(iy,ix),load)
                    return cells
                near=dz>-4.
                load=stamp(q[near,:2],np.clip((dz[near]+4.)/(limit+4.),0.,1.))
                prev=field.prev_skin[i]
                if prev is not None and field.palm_origin is not None:
                    gap=prev[:,2]-self.surface(*prev[:,:2].T)
                    # Re-project last frame's contact in this wrist frame.
                    M=getattr(self,'last_basis',B)
                    moved=(prev-field.palm_origin)@M@B.T+origin
                    ids=(gap<3.5)&(np.hypot(*moved[:,:2].T)<a)
                    if ids.any() and np.linalg.norm(origin-field.palm_origin)<24.:
                        prev_map=stamp(moved[ids,:2],np.clip((3.5-gap[ids])/3.,0.,1.))
                        np.maximum(load,prev_map*.76,out=load)
                # Separable, smooth approximation to contact pressure. The
                # saturation limits the contribution of densely sampled rings.
                core=PAD_KERNEL@load@PAD_KERNEL.T
                wide=SHOULDER_KERNEL@load@SHOULDER_KERNEL.T
                patch=amp*(1.-np.exp(-core*.47))
                self.pad+=patch*np.maximum(0.,1.-self.pad/26.)
                shoulder+=amp*(1.-np.exp(-wide*.13))
            # The heel of the palm is broader and supports the wrist on very low passes.
            palm=field.palm_rest[::3]@B.T+origin
            x,y,z=palm.T;rho=x*x+y*y
            dz=np.where(rho<73.**2,RADIUS+np.sqrt(np.maximum(0.,RADIUS**2-rho))-z,-1.)
            j=int(np.argmax(dz))
            if dz[j]>.03:
                amp=force*10.*gripgain*(1.-math.exp(-dz[j]/11.))
                # A per-contact impulse from the actual downstroke, not a gesture switch.
                if field.palm_origin is not None and dt>1.e-5:
                    speed=(field.palm_origin[2]-origin[2])/dt
                    impact=force*min(125.,max(0.,speed-150.)*.22)*min(1.,dt*32.)
                    self.impulse+=impact*np.exp(-((SX-x[j])**2+(SY-y[j])**2)/805.)
                self.palm_force=self.gain*amp
                self.pad+=amp*np.exp(-((SX-x[j])**2+(SY-y[j])**2)/635.)*np.clip(1.-self.pad/13.,0.,1.)
        self.last_basis=B.copy()
        field.palm_origin=origin.copy()
        self.pad_depth=float(self.pad.max())*self.gain
        # A palm recruits more of the shell than a single fingertip. Bulk
        # compression and local pressure share the same finite wrist travel.
        bulk=min(18.,(.88*self.palm_force+.16*self.pad_depth)*gripgain)
        if self.palm_force:bulk=min(bulk,.66*float(dz[j]))
        if not self.gain:self.squash=self.rate=0.
        elif dt>0.:
            steps=max(1,math.ceil(dt*144.));h=dt/steps
            for _ in range(steps):
                self.rate+=h*(24.**2*(bulk-self.squash)-48.*max(.39,self.damping)*self.rate)
                self.squash+=h*self.rate
                if self.squash>21. or self.squash< -2.8:
                    self.squash=float(np.clip(self.squash,-2.8,21.));self.rate=0.
            if not bulk and abs(self.squash)<.0001 and abs(self.rate)<.002:self.squash=self.rate=0.
        else:self.squash=bulk;self.rate=0.
        self.az=RADIUS-.5*self.squash;self.radial=math.sqrt(RADIUS/self.az)
        weight=LOAD@field.h@LOAD.T if self.mass and field.gravity>0. and field.h.any() else np.zeros_like(self.pad)
        weight=6.8*np.tanh(weight*(.72*self.mass*self.density*field.gravity/9.81/6.8))
        self.load=float(weight.max())*self.gain
        # The previous completed wet solve supplies a bounded traction field.
        # Do not feed the resulting deformation back into the same spring step.
        wet=LOAD@field.stress@LOAD.T if field.stress.any() and dt>0. else np.zeros_like(self.pad)
        wet=4.8*np.tanh(wet/4.8);self.wet_pressure=float(wet.max())*self.gain
        # A local pressure footprint displaces material into the unoccupied
        # shoulders. Taper only at the current equator, not at the rest rim.
        edge=np.clip((RADIUS*self.radial-np.hypot(SX,SY))/8.,0.,1.)
        edge*=edge*(3.-2.*edge)
        if self.contacts or self.palm_force:self.relax_pad=True
        if shoulder.any():
            open_skin=shoulder*np.exp(-self.pad*.29)*edge
            displaced=float((self.pad*edge).sum())
            self.pad-=np.minimum(6.,open_skin*(.70*displaced/max(.01,float(open_skin.sum()))))
        target=self.gain*((weight+wet)*CLAMP+self.pad*edge)
        # Cohesive traction on the last wet patch acts opposite to pad pressure.
        for k,vol in enumerate(field.links):
            if vol>0. and field.anchor[k] is not None:
                x,y=field.anchor[k];pull=field.pulls[k] if dt>0. else 0.
                target-=self.gain*pull*CLAMP*np.exp(-((SX-x)**2+(SY-y)**2)/106.)
        self.shell_step(field,dt)
        self.hit=float(self.impulse.max())*self.gain*self.kick
        on=self.gain>0. and (target.max()>1.e-5 or self.hit>1.e-6 or self.active)
        if not on:
            self.depth.fill(0.);self.vel.fill(0.)
        elif dt>0:
            n=max(1,int(math.ceil(dt*144.)));h=dt/n
            w0=23.;k=w0*w0;drag=2.*w0*self.damping;coupling=820.
            impulse=self.gain*self.kick*self.impulse*CLAMP/n
            # A retreating rim must release stored dents. Reapplying the rest
            # clamp to velocity alone would freeze them on the outer rings.
            mobile=edge if self.relax_pad else CLAMP
            release=np.exp(-h*180.*(1.-edge)**2) if self.relax_pad else None
            for _ in range(n):
                a=self.depth;lap=np.zeros_like(a)
                lap[1:-1,1:-1]=a[1:-1,:-2]+a[1:-1,2:]+a[:-2,1:-1]+a[2:,1:-1]-4.*a[1:-1,1:-1]
                self.vel+=(k*(target-a)-drag*self.vel+coupling*lap)*h+impulse
                self.vel*=mobile
                if release is not None:a*=release
                a+=self.vel*h
                stop=(a>24.)|(a<-7.);self.vel[stop]=0.;np.clip(a,-7.,24.,out=a)
        else:
            # A direct drag with a stopped timeline must release as well as press.
            np.clip(target,-7.,24.,out=self.depth);self.vel.fill(0.)
        if self.relax_pad and not (self.contacts or self.palm_force) and np.max(abs(self.depth[CLAMP<.95]))<.001:self.relax_pad=False
        self.speed=max(abs(self.rate),float(np.max(abs(self.vel))))
        self.active=bool(self.shell_loaded or self.squash or np.max(abs(self.depth))>.0001 or self.speed>.002)
        if not self.active:self.depth.fill(0.);self.vel.fill(0.)
        if self.active or self.shell_loaded or not self.ready or self.dent.any() or self.peak:
            self.dent=SPLINE@self.depth@SPLINE.T
            roof=self.az*(1.+np.sqrt(np.maximum(0.,1.-RHO2/(RADIUS*self.radial)**2)))
            field.base[:]=np.where(field.ok,roof-self.dent,field.rest)
            field.bed[:]=np.where(field.ok,field.base,-40.)
            field.slopes=(np.diff(field.bed,axis=0),np.diff(field.bed,axis=1))
            self.xyz[:,:2]=BALL_REST[:,:2]*self.radial
            self.xyz[:,2]=BALL_REST[:,2]*(self.az/RADIUS)
            a=self.dent.ravel();i,b,c,d,e=CAP_LOOKUP if self.radial==1. else interpolation(self.xyz[CAP])
            self.xyz[CAP,2]-=(a[i]*b+a[i+1]*c+a[i+NX]*d+a[i+NX+1]*e)
            self.peak=float(np.max(BALL_REST[:,2]-self.xyz[:,2]))
            if self.shell_loaded:
                d=(BALL_REST-np.array([0.,0.,RADIUS]))/RADIUS
                self.xyz-=d*self.shell_profile(d)[:,None]
            put(self.ball.data,self.xyz);self.ready=True

# A single physical liquid in each scene. Its surface, jet, flying drops,
# fingertip residues and changing necks must all change appearance together.
# Legacy pigments keep their comparison finish. Clear water has a separate dielectric finish.
FLOW_COLORS=((.80,.032,.048),(1.,.69,.004),(.024,.36,.82),(.35,.054,.56),
             (.975,.965,.925),(.94,.40,.020),(.36,.78,.91))

LIQUID_ROLES=('film','strand','spray','palmwater')

def setup_fluid(s):
    objects=roles(s);mat=objects['film'].data.materials[0]
    mat.name='Flow / 流体 · 湿接触';mat.use_nodes=True
    shader=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED');shader.name='Flow liquid'
    for role in LIQUID_ROLES[1:]:
        old=objects[role].data.materials[0];objects[role].data.materials[0]=mat
        if old.users==0:bpy.data.materials.remove(old)
    shade_fluid(mat,int(s['flow_style']))


def _clear_pool_shader(m):
    # The optical effect is a function of actual surface normals, independent
    # of frame number. Keep Blender's standard shader for every other preset.
    m.use_nodes = True
    shader = m.node_tree.nodes.get('Flow liquid')
    if shader is None:
        return
    nodes = m.node_tree.nodes
    links = m.node_tree.links
    for n in list(nodes):
        if n.name.startswith('TL.Water.'):
            nodes.remove(n)
    def new(kind, name, x, y):
        n = nodes.new('ShaderNode'+kind)
        n.name = 'TL.Water.'+name
        n.label = name
        n.location = shader.location.x+x, shader.location.y+y
        return n
    def ramp(name, value, positions, x, y):
        n = new('ValToRGB', name, x, y)
        links.new(value,n.inputs[0])
        r = n.color_ramp
        r.interpolation='EASE'
        for i,(stop,col) in enumerate(positions):
            e=r.elements[i] if i<2 else r.elements.new(stop)
            e.position=stop
            e.color=(*col,1.) if isinstance(col,tuple) else (col,col,col,1.)
        return n.outputs['Color']
    m.surface_render_method='BLENDED'
    m.use_raytrace_refraction=False
    m.use_transparency_overlap=False
    m.use_backface_culling=True
    # Preserve the transmissive material for path-traced renders.
    # Use a separate real-time output for the EEVEE material preview.
    shader=new('BsdfPrincipled','Preview',0,-780)
    output=new('OutputMaterial','Realtime',340,-780)
    output.target='EEVEE'
    links.new(shader.outputs[0],output.inputs['Surface'])
    shader.inputs['IOR'].default_value=1.333
    shader.inputs['Transmission Weight'].default_value=0.
    shader.inputs['Base Color'].default_value=(.005,.22,.46,1.)
    shader.inputs['Roughness'].default_value=.095
    shader.inputs['Coat Weight'].default_value=.45
    shader.inputs['Coat Roughness'].default_value=.06
    shader.inputs['Emission Strength'].default_value=1.15
    geometry=new('NewGeometry','Surface',-1250,340)
    dot=new('VectorMath','Incidence',-1040,340)
    dot.operation='DOT_PRODUCT'
    links.new(geometry.outputs['Normal'],dot.inputs[0])
    links.new(geometry.outputs['Incoming'],dot.inputs[1])
    grazing=new('Math','Facing',-830,340)
    grazing.operation='ABSOLUTE'
    links.new(dot.outputs['Value'],grazing.inputs[0])
    value=grazing.outputs[0]
    # In MATERIAL view alpha blending is more stable than refraction on
    # a rebuilt liquid mesh. Grazing angles still catch the reflections.
    alpha=ramp('Opacity',value,[(0.,.94),(.20,.73),(.46,.63),(.94,.44)],-410,130)
    links.new(alpha,shader.inputs['Alpha'])
    # Finite angular highlights from an overhead softbox. The same surface
    # normals that Blender computes from the live mesh drive both highlights.
    light=ramp('Softbox',value,[(0.,(.22,.54,.77)),(.14,(.005,.06,.09)),(.33,(.003,.032,.090)),(.356,(.18,.44,.67)),(.39,(.004,.041,.071)),(.464,(.003,.035,.07)),(.506,(.64,.88,1.)),(.537,(.004,.052,.085)),(1.,(0.,0.,0.))],-420,-140)
    links.new(light,shader.inputs['Emission Color'])


def _shade_field(v):
    """Own water materials per independent bowl, including full scene copies."""
    if not v.vessel:
        shade_fluid(v.mat,v.style)
        return
    meshes=[v.o[k].data for k in LIQUID_ROLES
            if k in v.o and v.o[k].data.materials]
    # Only change a full copy. A linked scene with shared geometry cannot have
    # an independent water surface in Flow.
    def local(mat):
        owners=[me for me in meshes if me.materials[0]==mat]
        if mat.users>len(owners)+int(mat.use_fake_user):
            mat=mat.copy()
            for me in owners:
                me.materials[0]=mat
        return mat
    water=v.style==WATER
    v.mat=m=local(v.mat)
    drops=next((me.materials[0] for me in meshes
                if me.materials[0] and me.materials[0]!=m and
                me.materials[0].get('flow_entry_drops')),None)
    if drops:
        drops=local(drops)
    shade_fluid(m,v.style)
    if not water:
        if drops:
            shade_fluid(drops,v.style)
            drops.use_transparency_overlap=True
            drops.node_tree.nodes['Flow liquid'].inputs['Coat Roughness'].default_value=.03
        if m.get('flow_entry_optics'):
            m.use_transparency_overlap=True
            m.node_tree.nodes['Flow liquid'].inputs['Coat Roughness'].default_value=.03
            for node in list(m.node_tree.nodes):
                if node.name.startswith('TL.Water.'):
                    m.node_tree.nodes.remove(node)
            del m['flow_entry_optics']
        return
    if not m.node_tree or not m.node_tree.nodes.get('Flow liquid'):
        return
    # Snapshot at most one separate material for all thin sheets and droplets.
    # Keep its users during preset changes to avoid accumulating orphan IDs.
    if not drops and len(meshes)>1:
        drops=m.copy()
        drops.name='Flow / 清水 · 掌缘与飞滴'
        drops['flow_entry_drops']=True
        for node in list(drops.node_tree.nodes):
            if node.name.startswith('TL.Water.'):
                drops.node_tree.nodes.remove(node)
        if 'flow_entry_optics' in drops:
            del drops['flow_entry_optics']
    if drops:
        for me in meshes[1:]:
            if me.materials[0]!=drops:
                me.materials[0]=drops
        shade_fluid(drops,WATER)
        drops.surface_render_method='BLENDED'
        drops.use_raytrace_refraction=False
        drops.use_transparency_overlap=False
        drops.use_backface_culling=True
        shader=drops.node_tree.nodes['Flow liquid']
        for key,value in (('Base Color',(.045,.37,.55,1.)),('Alpha',.66),
                          ('Transmission Weight',0.),('Roughness',.095),
                          ('Coat Weight',.45),('Coat Roughness',.06)):
            shader.inputs[key].default_value=value
    _clear_pool_shader(m)
    m['flow_entry_optics']=True

def shade_fluid(mat,style):
    rgba=(*FLOW_COLORS[style],1.)
    water=style==WATER
    rough=.075 if water else .43
    mat.diffuse_color=rgba;mat.roughness=rough
    mat.surface_render_method='DITHERED';mat.use_raytrace_refraction=water
    mat.use_backface_culling=False
    tree=mat.node_tree
    bsdf=tree.nodes.get('Flow liquid')
    if bsdf is None:return
    # A saved v8/v9 scene can still drive Alpha, emission or the normal
    # from linked shader nodes. Disconnect those inputs before setting values.
    for name,value in (('Base Color',rgba),('Roughness',rough),('Alpha',1.),('IOR',1.333 if water else 1.5),
                       ('Transmission Weight',.84 if water else 0.),('Subsurface Weight',0.),
                       ('Coat Weight',0.),('Specular IOR Level',.5 if water else .28),
                       ('Emission Color',(0.,0.,0.,1.)),('Emission Strength',0.),
                       ('Normal',None)):
        socket=bsdf.inputs[name]
        for link in list(socket.links):tree.links.remove(link)
        if value is not None:socket.default_value=value

class PalmContact:
    def hand_floor(self,x,y):
        # The collision shell extends past the outlet of the liquid film.
        if self.vessel:
            rr=x*x+y*y
            rs=(BOWL_R**2+BOWL_DEPTH**2)/(2.*BOWL_DEPTH)
            return np.where(rr<=BOWL_R**2,BOWL_FOOT+rs-np.sqrt(np.maximum(0.,rs**2-rr)),-10000.)
        if self.soft is None:return sample(self.base,x,y)
        return self.soft.surface(x,y)
    def palm_soften(self,pos,B,force,dt):
        target=0.
        if pos[2]<242. and -225.<pos[1]<126.:
            px,py,pz=(self.palm_rest[self.bottom[::3]]@B.T+pos).T
            # Compression is driven by wrist travel against the unloaded skin.
            # Using the transient dent as a second input would double-count rebound.
            roof=self.hand_floor(px,py) if not self.soft else np.where(px*px+py*py<5625.,75.+np.sqrt(np.maximum(0.,5625.-px*px-py*py)),-10000.)
            dz=max(0.,float((roof-pz).max()))
            target=force*slider_value(self.o['wrist']['pad_soft'])*(1.-math.exp(-dz/5.5))
        u=lerp(self.palm_press,target,1.-math.exp(-dt*30.) if dt else 1.)
        if u<.0001:u=0.
        if abs(u-target)>.0001:self.pad_settled=False
        self.palm_press=u
        if abs(self.palm_key.value-u)>.00001:self.palm_key.value=u
        self.palm=self.palm_rest+self.palm_delta*u if u else self.palm_rest

    def palm_contact(self,pos,B,force,dt):
        self.palm_wet=0.;self.cooldown=max(0.,self.cooldown-dt)
        palm=self.palm[self.bottom]@B.T+pos
        clearance=palm[:,2]-self.hand_floor(*palm[:,:2].T)
        self.palm_gap=float(clearance.min())
        self.palm_wet,_=self.exchange(5,palm,clearance,B,dt,force)
        site=self.bind_at[5]
        self.carry(5,palm[site if site is not None else np.argmin(clearance)],self.palm_wet,dt,B)

    def slap(self,region,deposited,direction,down,force):
        # Run after the full skin envelope is available. A parcel draws from a
        # small contiguous part of the new bank, never the surrounding old pool.
        mu=self.mu;h=self.h[region];mom=self.impact[region];base=self.base[region]
        x=X[region];y=Y[region];lid=self.skin_ceiling(x,y)
        outward=(mom*direction).sum(2)/np.maximum(.01,h)
        available=np.minimum(deposited,np.maximum(h-.12,0.))
        available[(outward<=.1)|(lid<base+h+1.5)|self.blocked[region]]=0.
        strength=sat((down-80.)/310.)*force*sat(self.splash*.8)*(1.-.9*self.solid**1.3)
        n=min(MAX_DROPS-16-len(self.jet.items),int(31*strength*max(0.,1.-.89*mu)+.5))
        if n<=0:return
        score=available*np.minimum(outward,90.)
        if score.sum()<.01:return
        before=float(h.sum());start=len(self.jet.items)
        # Weighted sampling of actual outgoing flux. The same debit removes its
        # share of momentum, and the converted normal energy lofts the drop.
        indices=np.flatnonzero(score>.0001);weights=score.ravel()[indices]
        if not len(indices):return
        for index in self.jet.rng.choice(indices,min(n,len(indices)),replace=False,p=weights/weights.sum()):
            j,i=divmod(int(index),h.shape[1]);patch=np.s_[max(j-2,0):j+3,max(i-2,0):i+3]
            if available[j,i]<=0.:continue
            src=available[patch];vol=min(10.,float(src.sum())*.54*strength*(1.-.66*mu))
            if vol<.055:continue
            radius=(vol*.75/pi)**(1./3);z=base[j,i]+h[j,i]+radius+.12
            if lid[patch].min()<z+radius+.3:continue
            if (base[patch]+h[patch]).max()>z+radius:continue
            take=src*(vol/src.sum());velocity=mom[j,i]/h[j,i]
            mom[patch]*=(1.-take/np.maximum(h[patch],1.e-10))[...,None]
            h[patch]-=take;src.fill(0.)
            speed=min(810.,down)*(.68-.42*mu)*self.jet.rng.uniform(.72,1.13)
            u=velocity+direction[j,i]*speed*.64
            self.jet.add(np.array([x[j,i],y[j,i],z]),np.array([*u,speed]),vol,4)
        count=len(self.jet.items)-start
        if count:
            self.slap_source_volume+=before-float(h.sum());self.cooldown=.15
            self.slap_volume+=sum(item[2] for item in self.jet.items[start:]);self.slap_drops+=count

# TouchLab's Live.Contact patch fit, adapted to the shared moving receiver.
# Rigid, single-owner segments allow an exact inverse bind correction using a
# transpose instead of inverting a blended skin matrix for each vertex.
class LiveContact:
    def contact_setup(self):
        skin=self.o['hand'];keys=skin.data.shape_keys
        self.contact_key=keys.key_blocks.get('Live.Contact')
        if self.contact_key is None:self.contact_key=skin.shape_key_add(name='Live.Contact',from_mix=False)
        self.contact_key.value=1.;self.bind=getpts(skin.data);self.output=self.bind.copy()
        self.patch_size=self.touch_count=0;self.fit_mm=0.;self.had_patch=True
        self.phalanx=[np.argmax(p[8],axis=1) for p in self.parts]
        self.clearances=np.full(5,10000.);self.palmar_grip=0.;self.palm_nodes=0
    def approach(self):
        # Probe unloaded hand-to-receiver clearance, including the heel and
        # finger bases. A raised palm stays open even with a high force setting.
        w=self.o['wrist'];self.palmar_grip=0.
        if w['open']<=0.:return
        pos,B=self.local_pose(w)
        q=np.array([[0.,53.,-16.],[0.,82.,-13.],[-22.,121.,-11.],[0.,156.,-17.],[22.,131.,-13.]])@B.T+pos
        x,y,z=q.T
        if self.soft:
            r=x*x+y*y;roof=np.where(r<5625.,75.+np.sqrt(np.maximum(0.,5625.-r)),-10000.)
        else:roof=self.hand_floor(x,y)
        self.palmar_grip=ease((42.-float((z-roof).min()))/47.)*(.55+.45*slider_value(w['force']))*(1.+.22*sat(w.get('grip',0.)))
    def patch(self,q,gap,amount,seat=0.):
        # Seat a band of flesh on the deformed surface. Deep contacts compress;
        # a smooth shoulder seats neighbours without pulling a distant digit in.
        d=q[:,2]-self.hand_floor(*q[:,:2].T);err=d-gap
        width=.001+amount*5.1
        near=np.flatnonzero(err<max(seat+width,3. if self.has_pool else 0.))
        if not len(near):return near,np.empty(0),d
        a=np.clip((err[near]-seat)/width,0.,1.);step=-err[near]*(1.-a*a*(3.-2.*a))
        if self.has_pool:
            # The compliant underside seats on the film, not on the dry ball.
            # Limit extra deformation even in a deep mound under a locked wrist.
            film=sample(self.depth_map,*q[near,:2].T,0.)
            dry=d[near]+step
            lift=self.cushion(dry-.13,film)
            step+=np.minimum(lift,np.maximum(0.,3.85-step))*np.clip((gap+3.-dry)/2.,0.,1.)
        d[near]+=step;q[near,2]+=step
        self.fit_mm=max(self.fit_mm,float(np.max(abs(step))))
        self.patch_size+=int(np.count_nonzero(d<.8))
        return near,step,d
    def palm_fit(self,pos,B):
        ids=self.bottom;q=self.palm[ids]@B.T+pos
        # Knuckle clearance can raise the wrist after palm support. Recompute
        # from the *final* pose, allowing at most a few mm of local conformity.
        seat=min(2.85,4.25*self.palm_press)
        near,dz,d=self.patch(q,.32,self.palm_press,seat)
        self.palm_nodes=int(np.count_nonzero(d<.8))
        if len(near):
            shift=dz[:,None]*B[2];indices=ids[near]
            self.palm=self.palm.copy();self.palm[indices]+=shift;self.output[indices]+=shift
    def digit_fit(self,i,pos,B,p,a,d,yaw):
        self.digit_skin=None
        if d>max(7.,self.headroom if self.has_pool else 0.) and not self.squeeze[i] and self.held[i]<.01:return p,d
        part=self.parts[i];q=finger_xyz(part,pos,B,-a,yaw)
        near,dz,g=self.patch(q,.235,self.squeeze[i]);self.digit_skin=(q,g)
        if len(near):
            rest=part[1];mat=B@rest@rot_z(yaw);angle=-np.cumsum(a)
            c=np.cos(angle);s=np.sin(angle);z=mat[2]
            lift=np.column_stack([np.full(3,z[0]),z[1]*c+z[2]*s,-z[1]*s+z[2]*c])@rest.T
            self.output[part[9][near]]+=dz[:,None]*lift[self.phalanx[i][near]]
        self.clearances[i]=g.min();self.touch_count+=int(g.min()<.8)
        # Preserve the actual point used by the tendon search when several
        # vertices have been seated equally, so the wet contact cannot jump.
        raw=q[:,2].copy();raw[near]-=dz
        j=int(np.argmin((raw-p[2])**2+np.sum((q[:,:2]-p[:2])**2,axis=1)))
        return q[j].copy(),float(g[j])
    def finish_contact(self):
        active=self.fit_mm>0. or (self.vessel and self.soft is None and self.hand_up and self.cup_amount()>0.)
        if active or self.had_patch:
            buf=self.output.ravel()
            prev=getattr(self,'_contact_written',None)
            if prev is None or not np.array_equal(buf,prev):
                self.contact_key.data.foreach_set('co',buf)
                self.o['hand'].data.shape_keys.update_tag()
                self._contact_written=buf.copy()
        self.had_patch=active

# Wet contact. Height in mm on 1 mm² columns, time in seconds. The contact solve
# is common to the five fingers and the palm; no preset IDs or motion IDs here.
def reach(a,r):
    # Separable tent kernel: spread pressure from the actual patch to nearby exits.
    for axis in (0,1):
        for _ in range(2):
            b=np.pad(a,((r+1,r),(0,0)) if not axis else ((0,0),(r+1,r))).cumsum(axis=axis)
            k=2*r+1;a=(b[k:]-b[:-k] if not axis else b[:,k:]-b[:,:-k])/k
    return np.maximum(a,0.)

# A cohesive bridge is lifted out of the actual pool. Excise a contiguous wet
# patch and stitch its real boundary to a fillet whose tangent is horizontal at
# the pool and vertical at the neck. The old three-vertex trumpet sat on top of
# the pool and left a visible step. This surface shares the pool's boundary
# edges and the palm contact, and its volume is solved from the carried liquid.
def flared_bridge(field,pts,tri,idx,base_ids,root,p,amount,strong,stretch,remove,used,offset,owner):
    rcut=min(8.2,max(3.6,2.0+6.0*(amount/900.)**.40))
    ctri=pts[tri].mean(1);d2=np.sum((ctri[:,:2]-root[:2])**2,axis=1)
    cand=np.flatnonzero((d2<(rcut+1.5)**2)&~remove&(tri.max(1)<field.wet_nodes))
    if len(cand)<12 or idx not in set(cand.tolist()):return None
    adj={}
    for t in cand:
        a,b,c=map(int,tri[t])
        for u,v in ((a,b),(b,c),(c,a)):
            adj.setdefault((u,v) if u<v else (v,u),[]).append(int(t))
    patch={int(idx)};stack=[int(idx)]
    while stack:
        a,b,c=map(int,tri[stack.pop()])
        for u,v in ((a,b),(b,c),(c,a)):
            for nb in adj.get((u,v) if u<v else (v,u),()):
                if nb not in patch and float(d2[nb])<=rcut*rcut:
                    patch.add(nb);stack.append(nb)
    if len(patch)<8:return None
    if any(int(v) in used for t in patch for v in tri[t]):return None
    pids=sorted(patch);directed=set()
    for t in pids:
        a,b,c=map(int,tri[t]);directed.update(((a,b),(b,c),(c,a)))
    bd=[e for e in directed if (e[1],e[0]) not in directed]
    if len(bd)<6:return None
    nxt={}
    for u,v in bd:
        if u in nxt:return None
        nxt[u]=v
    start=bd[0][0];loop=[start];cur=nxt.get(start)
    while cur is not None and cur!=start and len(loop)<=len(bd):
        loop.append(cur);cur=nxt.get(cur)
    if cur!=start or len(loop)!=len(bd):return None
    xy0=pts[loop,:2];area=.5*np.sum(xy0[:,0]*np.roll(xy0[:,1],-1)-xy0[:,1]*np.roll(xy0[:,0],-1))
    if area<0.:loop=loop[::-1]
    loop=np.asarray(loop,'i');B=len(loop);xy=pts[loop,:2].astype(float);zb=pts[loop,2].astype(float)
    c=xy.mean(0);delta=xy-c;Rj=np.linalg.norm(delta,axis=1)
    if Rj.min()<2.0 or not np.isfinite(Rj).all():return None
    dirj=delta/Rj[:,None];Hf=float(np.clip(.60*Rj.mean(),2.2,5.2))
    z0=float(zb.mean());zn=z0+Hf;Mf=12;Kb=34
    phi=np.linspace(0.,math.pi/2,Mf+1)[1:];cp=np.cos(phi);sp=np.sin(phi)
    s=.5-.5*np.cos(np.linspace(0.,math.pi,Kb+1)[1:])
    draw=ease((p[2]-zn-4.)/29.)*min(1.,strong)
    cst=.11+.50*min(1.,max(0.,float(stretch)))**2;T=.93
    # Replace the irregular cut perimeter progressively by an evenly
    # sampled section. Pin the contact loop, not the corners of the grid.
    theta=np.arange(B)*math.tau/B
    phase=np.angle(np.mean((dirj[:,0]+1j*dirj[:,1])*np.exp(-1j*theta)))
    unit=np.column_stack((np.cos(theta+phase),np.sin(theta+phase)))
    # A finger pad pulls out a ribbon. Match the pad-width axis and keep
    # the section area invariant by narrowing it in the other direction.
    wide=field.coating[owner][4][:2,0]
    wide=wide/max(.001,np.linalg.norm(wide))
    along=(unit@wide)[:,None]*wide
    cross=unit-along
    ratio=1.+1.13*draw*np.sin(np.pi*(.08+.84*s))**.55
    direction=along[None]*ratio[:,None,None]+cross[None]/ratio[:,None,None]
    # Lag through the middle of a moving filament while both ends stay fixed.
    u=s-draw*.72*s*(1.-s)
    cb=c[None,:]+(p[:2]-c)[None,:]*u[:,None]
    arc=(1.-sp[:,None,None])*dirj[None]+sp[:,None,None]*direction[0]
    zline=zn+(p[2]-zn)*s-.14*u
    g=1.-cst*np.sin(np.pi*s)**2+T*s**6+.44*(1.-s)**5
    # Bound the contact lip to the parent pad. Otherwise a short, thick
    # neck can fan out to the next digit during initial release.
    lip=field.contact_width(owner)
    def make(rn):
        # Quarter-ellipse fillet: horizontal tangent at the actual pool rim,
        # vertical tangent at the neck. It grows out of the pool, not atop it.
        neck=min(lip,rn*1.44);rf=neck+(Rj[None,:]-neck)*(1.-sp[:,None])
        xyf=c[None,None,:]+rf[:,:,None]*arc
        zf=zb[None,:]+(zn-zb[None,:])*(1.-cp[:,None])
        gf=field.hand_floor(xyf[...,0],xyf[...,1]);lf=field.skin_ceiling(xyf[...,0],xyf[...,1])
        zf=np.maximum(np.minimum(np.maximum(zf,gf+.095),lf-.17),gf+.095)
        rb=np.minimum(lip/ratio[:,None],rn*g[:,None])
        xyb=cb[:,None,:]+rb[:,:,None]*direction
        zbod=zline
        gb=field.hand_floor(xyb[...,0],xyb[...,1]);lb=field.skin_ceiling(xyb[...,0],xyb[...,1])
        zbod=zbod[:,None]+(s**8)[:,None]*(np.minimum(lb,p[2]+2.8)-p[2])
        zbod=np.maximum(np.minimum(np.maximum(zbod,gb+.095),lb-.17),gb+.095)
        return np.stack((np.concatenate((xyf,xyb),axis=0)[...,0],np.concatenate((xyf,xyb),axis=0)[...,1],np.concatenate((zf,zbod),axis=0)),axis=2)
    def volume(rn):
        # Removed pool top faces and the replacement tube share their boundary.
        r=make(rn);jj=np.arange(B);kk=(jj+1)%B
        L=np.concatenate((pts[loop][None],r[:-1]),axis=0);U=r
        def strip(a,b,c):return np.stack((a,b,c),axis=-2).reshape(-1,3,3)
        new=np.concatenate((strip(L[:,jj],L[:,kk],U[:,jj]),strip(L[:,kk],U[:,kk],U[:,jj])),axis=0)
        top=r[-1];new=np.concatenate((new,np.stack((np.repeat(top[0:1],B-2,axis=0),top[1:-1],top[2:]),axis=1)),axis=0)
        def tet(fs):
            a,b,c3=fs.transpose(1,0,2);return float(np.einsum('ij,ij->',a,np.cross(b,c3))/6.)
        return tet(new)-tet(pts[tri[np.asarray(pids)]])
    lo=.04;hi=float(max(.05,Rj.min()-.15))
    if volume(hi)<=amount:rn=hi
    else:
        for _ in range(10):
            mid=.5*(lo+hi)
            if volume(mid)<amount:lo=mid
            else:hi=mid
        rn=.5*(lo+hi)
    r=make(rn)
    # The conservative 1 mm hull keeps the solver clear of skin. Fit the
    # contact lip to this pad's actual underside, including its curved sides.
    if draw>.02 and field.prev_skin[owner] is not None:
        skin=field.prev_skin[owner]
        near=np.sum((skin-p)**2,axis=1)<18.**2
        faces=field.contact_faces[owner]
        faces=faces[near[faces].any(1)]
        if len(faces):
            tree=BVHTree.FromPolygons(skin.tolist(),faces.tolist(),all_triangles=True)
            tip=r[-1].copy()
            for j,v in enumerate(tip):
                hit,normal,_,_=tree.find_nearest(v,6.)
                if hit is not None:
                    tip[j]=vec(hit)-vec(normal)*.08
            w=np.clip((s-.77)/.23,0.,1.)
            r[Mf:]+=(w*w*(3.-2.*w))[:,None,None]*(tip-r[-1])[None]*draw
    # Earlier fingers may already have appended coating or bridge vertices.
    # Only the original rim belongs to the pool; all new rings start at offset.
    newids=np.arange(len(r)*B,dtype='i').reshape(len(r),B)+offset
    j=np.arange(B);j1=(j+1)%B;pat=[]
    pat.append(np.column_stack((loop[j],loop[j1],newids[0,j])))
    pat.append(np.column_stack((loop[j1],newids[0,j1],newids[0,j])))
    for q in range(len(r)-1):
        pat.append(np.column_stack((newids[q,j],newids[q,j1],newids[q+1,j])))
        pat.append(np.column_stack((newids[q,j1],newids[q+1,j1],newids[q+1,j])))
    pat.append(np.column_stack((np.repeat(newids[-1,0],B-2),newids[-1,1:-1],newids[-1,2:])))
    return r.reshape(-1,3),pat,loop,pids,rn

# Extrude a wet face of the actual free surface. The mouth shares its three
# boundary edges with the pool. No second cap, skin bead or free-standing tube.
def wet_surface(field,pts,tri,n):
    pieces=[pts];faces=[];remove=np.zeros(len(tri),bool);used=set();offset=len(pts)
    roots=[];loops=[];field.drawn_links=0
    angle=np.arange(12)*math.tau/12;circle=np.column_stack((np.cos(angle),np.sin(angle)))
    for k,entry in enumerate(field.coating):
        if entry is None:continue
        p,_,gap,dt,B=entry;amount=field.held[k]-field.joined[k]
        if amount<.002:continue
        # Material away from the receiver wets a broad patch of the actual
        # underside. Its footprint and thickness integrate to the carried volume.
        attached=field.links[k]>0.;base_ids=None
        if attached and len(tri):
            q=field.anchor[k];xy=pts[tri[:,0],:2]-q;dist=np.einsum('ij,ij->i',xy,xy)
            candidates=np.flatnonzero((dist<36.)&~remove)
            c=tri[candidates]
            valid=candidates[(c.max(1)<field.wet_nodes)&(pts[c[:,0],2]>field.hand_floor(*q)-8.)]
            if len(valid):
                idx=valid[np.argmin(dist[valid])];base_ids=tri[idx];root=pts[base_ids].mean(0).astype(float)
                if root[2]+.38>=p[2] or any(int(i) in used for i in base_ids):base_ids=None
        if base_ids is None and attached:
            # No underlying wet face -> no tensile connection, not even a
            # one-frame filament floating over a dry or screened-out cell.
            field.links[k]=field.pulls[k]=0.;field.bridges-=1
            if not (field.cohesion>.5 and field.age[k]<.15):field.anchor[k]=None
            attached=False
        if attached:
            strong=field.cohesion*ease((amount-180.)/420.);stretch=field.strain[k]
            if strong>=.01:
                built=flared_bridge(field,pts,tri,int(idx),base_ids,root,p,amount,strong,stretch,remove,used,offset,k)
                if built is not None:
                    newv,pat,loop,pids,rn=built
                    for t in pids:
                        remove[t]=True
                        for vv in tri[t]:used.add(int(vv))
                    field.drawn_links+=1;roots.append((k,loop));loops.append((k,loop))
                    vertices=newv.astype('f')
                    pieces.append(vertices);faces.extend(pat);offset+=len(vertices)
                    continue
            used.update(map(int,base_ids));remove[idx]=True;field.drawn_links+=1
            strong=field.cohesion*ease((amount-180.)/420.)
            u=np.linspace(.035,1.,16) if strong<.01 else .008+.992*(.5-.5*np.cos(np.linspace(0.,pi,32)))
            stretch=field.strain[k]
            c=root+(p-root)*u[:,None];c[:,2]-=.14*u
            profile=1.-.82*stretch**2*np.sin(pi*u)**2
            profile+=.75*np.exp(-u*10)+min(2.5,(amount/field.links[k])**.5)*u**6
            d=max(.15,float(p[2]-root[2]))
            if strong>0.:
                profile=lerp(profile,1.-.68*stretch**2*np.sin(pi*u)**2+2.25*np.exp(-u*15.)+1.12*u**8,strong)
            profile[-1]=.15+.85*strong
            # Area varies inversely with length. The remaining skin film flares
            # at the moving end. Pressed columns never rise above the skin.
            radius=np.sqrt(amount/(3.*d*(np.sum(np.diff(u)*(profile[:-1]**2+profile[:-1]*profile[1:]+profile[1:]**2)/3.)+u[0]*profile[0]**2)))*profile if strong else np.sqrt(amount/(3.*d*np.mean(profile**2)))*profile
            radius=np.minimum(radius,1.+3.5*u+strong*4.)
            if not strong:radius[:2]=np.minimum(radius[:2],[.57,.96])
            xy=c[:,None,:2]+radius[:,None,None]*circle
            z=np.broadcast_to(c[:,2,None],xy.shape[:2]).copy()
            ground=field.hand_floor(*xy.transpose(2,0,1));lid=field.skin_ceiling(*xy.transpose(2,0,1))
            pool=sample(field.display_film,*xy.transpose(2,0,1),0.)
            if strong:
                # Keep the contact lip conformal rather than cutting it down to a point.
                z+=strong*u[:,None]**8*(np.minimum(lid,p[2]+1.)-p[2])
            z=np.minimum(np.maximum(z,ground+pool+.11),lid-.17)
            z=np.maximum(z,ground+.095)
            roots.append((k,base_ids.tolist()))
        else:
            # A conformal residue sheet, no stretching geometry after release.
            size=min(field.contact_width(k),max(.4,(amount/(.35+field.mu))**.42))
            u=np.linspace(.055,1.,6);r=np.r_[u,u[-2::-1]]
            xy=p[:2]+circle[None,:,:]*size*r[:,None,None]
            floor=field.hand_floor(*xy.transpose(2,0,1))+.12
            lid=field.skin_ceiling(*xy.transpose(2,0,1))-.17
            # The vertical silhouette can jump to another finger, or the
            # opposite end of a rotated hand. Only accept local samples.
            lid=np.clip(lid,p[2]-size,p[2]-.16)
            lid=np.maximum(lid,floor+.02)
            z=lid.copy();z[:6]-=2.*amount/(3.*size**2)*(1.-u[:,None]**2)
            np.maximum(z,floor,out=z)
        count=len(z);ids=np.arange(offset,offset+12*count,dtype='i').reshape(-1,12)
        a=ids[:-1].ravel();b=np.roll(ids[:-1],-1,axis=1).ravel()
        patch=[np.column_stack((a,b,b+12)),np.column_stack((a,b+12,a+12))]
        if attached:
            start=int(np.argmin(np.linalg.norm(xy[0]-pts[base_ids[0],:2],axis=1)))
            for j in range(3):
                a0,b0=base_ids[j],base_ids[(j+1)%3];ring=ids[0,(start+4*j+np.arange(5))%12]
                patch.append(np.array([[a0,b0,ring[2]],[a0,ring[1],ring[0]],[a0,ring[2],ring[1]],[b0,ring[3],ring[2]],[b0,ring[4],ring[3]]]))
        else:patch.append(ids[0,np.array([[0,j+1,j] for j in range(1,11)])])
        patch.append(ids[-1,np.array([[0,j,j+1] for j in range(1,11)])])
        vertices=np.dstack((xy,z)).reshape(-1,3)
        if not attached and gap>size+8.:
            # Outside the squeeze zone, use the actual wet point and normal
            # on this digit. The sheet follows wrist roll through vertical.
            outward=-B[:,2].copy()
            skin=field.prev_skin[k]
            if skin is not None:
                delta=skin-p;d2=np.einsum('ij,ij->i',delta,delta)
                local=delta[d2<16.]
                if len(local)>5:
                    normal=np.linalg.eigh(local.T@local)[1][:,0]
                    outward=normal if normal@local.mean(0)<0. else -normal
            t=B[:,0] if abs(outward@B[:,0])<.85 else B[:,1]
            a=t-outward*(t@outward);a/=np.linalg.norm(a)
            b=np.cross(a,outward)
            sag=min(2.1,.045*size**2)*r[:,None]**2
            depth=np.broadcast_to(.08-sag,(len(r),12)).copy()
            depth[:6]+=2.*amount/(3.*size**2)*(1.-u[:,None]**2)
            vertices=p+(vertices[:,:2]-p[:2])@np.stack((a,b))+depth.reshape(-1,1)*outward
        pieces.append(vertices)
        faces.extend(patch);offset+=len(vertices)
    field.roots=roots;field.film_base=len(pts);field.bridge_loops=loops
    tri_faces=[np.asarray(x,dtype='i').reshape(-1,3) for x in faces]
    field.removed_tris=tri[remove];field.added_faces=np.concatenate(tri_faces,axis=0) if tri_faces else np.empty((0,3),'i')
    field.flared_ids=np.unique(np.concatenate([x for k,x in loops])) if loops else np.empty(0,'i')
    if not tri_faces:return pts,tri
    return np.concatenate(pieces).astype('f'),np.concatenate([tri[~remove],*tri_faces]).astype('i')

class WetContact:
    def wet_setup(self):
        self.roof=np.full_like(X,1.e4);self.stress=np.zeros_like(X)
        self.bounded=False;self.traction=self.wet_load=self.shear_volume=0.
        self.grip=np.zeros((6,2));self.bind_at=[None]*6;self.prev_skin=[None]*6
        self.drained=np.zeros(6);self.pulls=np.zeros(6);self.prev_pin=[None]*6
        self.strain=np.zeros(6);self.recoil=np.zeros(6);self.flow_axis=np.zeros((6,2))
        self.rim_flux=0.;self.wet_area=0;self.wet_mm=0.;self.coat_cap=np.zeros(6)
        # Wet grid coverage in mm². All samples use the same adhesion law.
        self.patch_area=np.zeros(6);self.drawn_volume=np.zeros(6)
    def prepare_wet(self,dt,mu,solid):
        self.mu=mu;self.solid=solid;self.wet_dt=dt
        # Dimensionless apparent viscosity. A yield material softens under shear
        # but arrests drainage again at low stress. No change to free-fall g.
        self.visc=.008*math.exp(7.5*mu)
        self.gweight=self.gravity*self.density/9.81
        self.coat_base=(14.+(40.+282.*mu**1.45)*self.adhesion**.72)*(1.-.33*solid**2)
        # A broad wet footprint feeds a longer ligament than a fingertip.
        self.cohesion=ease((self.string-.69)/.31)*self.adhesion*mu*(1.-solid**2)
        self.coat_cap[:]=self.coat_base*np.sqrt(1.+self.patch_area/95.)
    def wet_begin(self):
        self.breakup=None;self.stress.fill(0.);self.roof.fill(1.e4);self.bounded=False
        self.rim_flux=0.;self.wet_area=0;self.wet_mm=self.wet_load=self.traction=self.shear_volume=0.
        self.palm_transport=np.zeros(2)  # volume-weighted tangential travel, mm³·mm per step
        self.has_pool=bool(self.h.max()>.025)
        if self.has_pool:
            self.depth_map=.5*self.h+.5*soften(self.h)
            self.headroom=min(35.,float(self.h.max())+1.)
            self.load_control=slider_value(self.o['wrist']['force'])
    def cushion(self,raw,film):
        # Approximate parallel-plate squeeze: dH/dt ~ -P H³ / eta. Integrate
        # analytically, stopping at a pressure-dependent yield thickness.
        available=np.maximum(film-raw,0.)
        floor=np.minimum(available,1.9*self.solid**1.55/(.52+self.load_control))
        free=available-floor
        drain=(.62+3.6*self.load_control)/self.visc
        return np.minimum(2.65,floor+free/np.sqrt(1.+drain*self.wet_dt*free*free))
    def advect_pad(self,ii,jj,amount,shift):
        # Conservative subcell scatter rather than resampling the whole film.
        dx,dy=shift;u=math.floor(dx);v=math.floor(dy);dx-=u;dy-=v
        self.h[jj,ii]-=amount
        for x,wx in ((u,1.-dx),(u+1,dx)):
            for y,wy in ((v,1.-dy),(v+1,dy)):
                if wx*wy<1.e-14:continue
                i=ii+x;j=jj+y;vol=amount*(wx*wy)
                valid=(i>0)&(i<NX-1)&(j>0)&(j<NY-1)
                valid[valid]&=self.ok[j[valid],i[valid]]
                if not valid.all():self.leave_cap(i[~valid]-CX,j[~valid]-CY,vol[~valid])
                self.h[j[valid],i[valid]]+=vol[valid]
    def discharge(self,region,excess,rest,move,speed,broad):
        # Local pressure opens at unoccluded parts of the contact perimeter.
        # A mobile liquid runs further; traction biases the bank toward the stroke.
        if rest<=0.:return
        h=self.h[region];x=X[region];y=Y[region];free=np.maximum(0.,self.roof[region]-h)
        if self.block_active:np.minimum(free,np.maximum(0.,self.block_floor[region]-self.base[region]-.14-h),out=free)
        free*=self.ok[region]&~self.blocked[region];mobile=max(0.,1.-self.mu)**1.55*(1.-self.solid)
        r=round((6. if broad else 3.3)+(6. if broad else 4.8)*mobile*self.density**.4)
        bank=np.zeros_like(h);pressure=excess/excess.sum()
        # Lift the nearest free meniscus first. Saturating local capacity
        # prevents narrow channels turning into columns. The broad pressure
        # pass below handles all liquid that cannot clear a tight contact.
        near=reach(excess,round(2.+1.5*mobile+float(broad)))
        lip=np.minimum(free,np.maximum(0.,6.+3.*min(1.,self.mu)-h))
        rim=near*np.minimum(1.,lip/2.)*np.minimum(1.,free/3.)
        if rim.sum()>1.e-10:
            give=np.minimum(lip,rim*((.88-.20*mobile)*rest/rim.sum()))
            raised=float(give.sum());self.rim_flux+=raised
            h+=give;bank+=give;free-=give;rest-=raised
        weight=reach(excess,r)
        if speed>.001:
            dx=x-(x*pressure).sum();dy=y-(y*pressure).sum()
            along=(dx*move[0]+dy*move[1])/(np.hypot(dx,dy)+1.)/max(.001,np.linalg.norm(move[:2]))
            weight*=np.exp(along*min(2.6,speed*.023)*(.2+.92*self.mu))
        weight*=np.minimum(1.,free/(.75+mobile*3.5))/(1.+h*(.17+.55*mobile))
        # First fill open channels next to each patch. Re-distribute any excess
        # farther out if that local region is already full (e.g. broad heel).
        for _ in range(3):
            norm=weight.sum()
            if norm<1.e-10:break
            give=np.minimum(free,weight*(rest/norm));h+=give;bank+=give;rest-=float(give.sum())
            if rest<1.e-9:return bank
            free-=give;weight*=free>1.e-9
        if rest>0.:
            room=np.maximum(0.,self.roof-self.h)*(self.ok&~self.blocked)
            px=(x*pressure).sum();py=(y*pressure).sum()
            weight=np.minimum(1.,room)/(16.+(X-px)**2+(Y-py)**2)**2
            for _ in range(4):
                norm=weight.sum()
                if norm<=0.:break
                give=np.minimum(room,weight*(rest/norm));self.h+=give;rest-=float(give.sum())
                if rest<1.e-9:return bank
                room-=give;weight*=room>1.e-9
            self.out+=max(0.,rest)
        return bank
    def exchange(self,k,q,dist,B,dt,force):
        # q = final world-space skin, dist = actual vertical distance to the ball.
        # Compare the *same* skin vertices over time, not successive argmin points.
        previous=self.prev_skin[k];self.prev_skin[k]=q
        broad=k==5;depth=0.;pivot=None;move=np.zeros(3)
        if not self.has_pool and self.held[k]<.01:return depth,move
        threshold=self.headroom if self.has_pool else 2.5
        ids=np.flatnonzero((dist<max(2.5,threshold))&(np.abs(q[:,0])<74.)&(np.abs(q[:,1])<74.))
        if not len(ids):
            self.grip[k]*=math.exp(-dt*22.)
            return depth,move
        a=q[ids];x,y,z=a.T;ix=np.rint(x).astype('i')+CX;iy=np.rint(y).astype('i')+CY
        # Build the gap, not world Z: the lower envelope follows the steep dome.
        pad=27 if broad else 17;i0=max(0,ix.min()-pad);j0=max(0,iy.min()-pad)
        region=np.s_[j0:min(NY,iy.max()+pad+1),i0:min(NX,ix.max()+pad+1)]
        h=self.h[region];ok=self.ok[region];gap=np.full(h.shape,1.e4)
        np.minimum.at(gap,(iy-j0,ix-i0),dist[ids])
        for axis in (0,1):
            lo,hi=(np.s_[:-1,:],np.s_[1:,:]) if not axis else (np.s_[:,:-1],np.s_[:,1:])
            for _ in range(2 if broad else 1):
                buf=gap.copy();np.minimum(gap[lo],buf[hi]+.28,out=gap[lo]);np.minimum(gap[hi],buf[lo]+.28,out=gap[hi])
        self.bounded=True;room=np.maximum(.09,gap-.13)
        # Squeeze drainage in a loaded wet gap. On lifting, pressure falls
        # smoothly to zero. Leave a thicker boundary layer for yield fluids.
        if dt>0. and force>0.:
            load=np.clip((3.8-gap)/3.,0.,1.)*force*(1.-math.exp(-dt*72.))
            layer=.10+.22*min(1.,self.mu)+.48*self.solid
            closing=np.clip((h+.35-gap)/.35,0.,1.)
            room-=np.maximum(0.,room-layer)*load*closing
        np.minimum(self.roof[region],room,out=self.roof[region]);room=self.roof[region]
        wet_depth=h
        if self.vessel:
            # Do not eject water twice. Immersion accounts for the whole hand
            # after the contact pose is solved. Wetting still uses water depth.
            room=np.full_like(gap,1.e4)
            if self.entry_active:wet_depth=self.free_z[region]-self.base[region]
        wet=np.clip((wet_depth-gap+.31)/.27,0.,1.)*np.minimum(1.,h/.19)*ok
        near=float(wet.sum());lo=int(np.argmin(dist[ids]))
        if near>.03:
            px=float((X[region]*wet).sum()/near);py=float((Y[region]*wet).sum()/near)
            lo=int(np.argmin((x-px)**2+(y-py)**2+.35*dist[ids]**2))
        if previous is not None:
            move=a[lo]-previous[ids[lo]]
            # A direct downstroke can exceed one pad width between two UI ticks.
            # Discard discontinuous tangential warps, not the normal impact.
            if np.linalg.norm(move[:2])>40. or abs(move[2])>95.:
                move=np.zeros(3);self.anchor[k]=None;self.grip[k]=0.
        if dt<=1.e-7:return 0.,move
        travel=float(np.linalg.norm(move[:2]));speed=min(800.,travel/dt);down=max(0.,-float(move[2]))/dt
        mu=self.mu;stick=self.adhesion;solid=self.solid
        # Time for the pad to entrain the layer grows with mass/viscosity ratio.
        coupling=1.-math.exp(-dt/(.009+.012*self.density/(.08+mu*mu)))
        target=move[:2]/dt if near>.03 else np.zeros(2)
        self.grip[k]+=coupling*(target-self.grip[k]);shift=self.grip[k]*dt
        if np.linalg.norm(shift)>15.:shift*=15./np.linalg.norm(shift)
        share=(.055+.78*mu**1.65+.14*stick)*(.85+.15*force)/(1.+solid*.65/(.3+speed*.024))
        if near>.03:
            # Remember the recently wetted footprint as the last cells peel off.
            self.patch_area[k]=max(near,self.patch_area[k]*math.exp(-dt/(.08+.44*stick*mu)))
            self.coat_cap[k]=self.coat_base*math.sqrt(1.+self.patch_area[k]/95.)
            self.wet_area+=int(np.count_nonzero(wet>.38));self.wet_mm=max(self.wet_mm,float((np.minimum(gap,h)*wet).sum()/near))
            depth=float(np.max(np.maximum(h-room,0.)*wet));depth=max(depth,float(wet.max())*.05)
            self.bind_at[k]=int(ids[lo]);pivot=a[lo,:2].copy()
            # If the centroid falls in a dry channel, pin to the closest wet column.
            rr,cc=np.nonzero(wet>.01)
            if len(rr):
                j=np.argmin((cc+i0-CX-pivot[0])**2+(rr+j0-CY-pivot[1])**2)
                pivot=np.array([cc[j]+i0-CX,rr[j]+j0-CY],float)
            if self.anchor[k] is not None and np.linalg.norm(self.anchor[k]-pivot)<15.:
                pivot=lerp(self.anchor[k],pivot,1.-math.exp(-dt/(.008+.115*mu*stick)))
            self.anchor[k]=pivot;self.age[k]=0.
            shear=share*min(1.,speed/95.)*min(1.,near/(105. if broad else 21.))
            self.traction=max(self.traction,shear)
            if speed>.01:self.inject_impact(region,wet*h,move[:2]/dt,mu,scale=.026*force)
            # Normal squeeze pressure and momentum on the membrane; gravity
            # load is already integrated separately by Elastic.tick.
            normal=force*((.15+3.55*mu**1.45+1.65*solid)*np.minimum(1.,h/1.35)+min(4.,(down/240.)**2)*self.density*.85)
            self.stress[region]+=wet*(normal+shear*1.75)
            if not self.vessel and np.linalg.norm(shift)>.0001:
                r,c=np.nonzero(wet>.001);adv=h[r,c]*wet[r,c]*min(.96,share)
                self.advect_pad(c+i0,r+j0,adv,shift);moved=float(adv.sum());self.shear_volume+=moved
                if broad:
                    self.palm_transport=shift*moved
        # Leave a streak when a previously wet pad crosses *dry* skin too.
        site=self.bind_at[k]
        if self.held[k]>.001 and site is not None and dist[site]<1.9 and travel>.001:
            returned=self.held[k]*(1.-math.exp(-min(14.,travel)*(.018+.08*(1.-stick)+.033*solid)))
            back=q[site,:2]-move[:2]*.58;self.mark(*back,(8. if broad else 4.3)*(1.28-.47*mu),returned,mu)
            self.held[k]-=returned;self.give+=returned
        excess=np.maximum(h-room,0.)*ok;mass=float(excess.sum())
        self.impact[region]*=(1.-excess/np.maximum(h,1.e-10))[...,None];h-=excess
        # Split displaced liquid and allow contact-time wetting, even on a
        # stationary wet surface. No repeated fractional stamp at zero speed.
        capacity=max(0.,self.coat_cap[k]-self.held[k]);affinity=(.03+.97*stick)*(.035+.57*mu**1.32)*(1.-.43*solid)
        pickup=min(mass,capacity,mass*affinity) if near>.03 else 0.
        self.held[k]+=pickup;self.pick+=pickup;rest=mass-pickup
        if near>.03 and capacity>pickup:
            soak=wet*np.maximum(h-.09,0.)*(1.-math.exp(-dt*affinity*3.5))
            volume=float(soak.sum());qty=min(volume,capacity-pickup)
            if qty>0.:
                h-=soak*(qty/volume);self.held[k]+=qty;self.pick+=qty;pickup+=qty
        if broad:
            self.palm_pick+=pickup;self.palm_work+=mass
        if rest>1.e-10:
            bank=self.discharge(region,excess,rest,move,speed,broad)
            if down>1. and near>.03 and force>0.:
                dx=X[region]-float((X[region]*excess).sum()/mass)
                dy=Y[region]-float((Y[region]*excess).sum()/mass)
                direction=np.stack((dx,dy),axis=-1)/np.maximum(1.,np.hypot(dx,dy))[...,None]
                self.inject_impact(region,bank,direction*min(780.,down),mu,scale=.19*force)
                if broad and down>90. and not self.cooldown and self.splash>.01 and rest>2.:
                    self.breakup=(region,bank,direction,down,force)
        return depth,move
    def contact_width(self,k):
        return min(14.,4.5+math.sqrt(self.patch_area[k]/pi))
    def slide_root(self,k,p,dt):
        # Follow tangential shear down a continuous wet track. Do not let a
        # moving contact jump across a dry band or an obstacle to another pool.
        a=self.anchor[k];delta=p[:2]-a
        length=float(np.linalg.norm(delta))
        if length<1. or dt<=0. or self.cohesion<.01:return a
        z=float(sample(self.base,*a))
        shear=length/(length+max(0.,p[2]-z)*3.)
        travel=min(length*.64,dt*95.)*shear*min(1.,self.cohesion)
        if travel<.1:return a
        line=a+np.linspace(0.,travel,max(2,math.ceil(travel*2)+1))[:,None]*(delta/length)
        i,j=np.rint(line).astype('i').T
        i+=CX;j+=CY
        outside=np.flatnonzero((i<0)|(i>=NX)|(j<0)|(j>=NY))
        if len(outside):i=i[:outside[0]];j=j[:outside[0]]
        good=self.ok[j,i]&~self.blocked[j,i]&(self.h[j,i]>.09)
        stop=int(np.logical_and.accumulate(good).sum())
        if stop>1:self.anchor[k]=line[stop-1].copy()
        return self.anchor[k]
    def draw_supply(self,k,anchor,dt,length):
        # A wet contact can entrain only connected liquid. Limit the flux
        # by wetted width, available local mass and the remaining demand.
        gain=ease((self.cohesion-.48)/.76)
        if gain<=0. or dt<=0. or self.held[k]<1. or self.patch_area[k]<=0.:return
        width=self.contact_width(k);scale=width/7.
        demand=gain*scale*min(2550.,130.+length*41.)-self.held[k]
        if demand<=0.:return
        i,j=np.rint(anchor).astype('i')
        i+=CX;j+=CY
        if not (0<=i<NX and 0<=j<NY):return
        r=int(16.+width);i0=max(0,i-r);j0=max(0,j-r)
        region=np.s_[j0:min(NY,j+r+1),i0:min(NX,i+r+1)]
        h=self.h[region];d2=(X[region]-anchor[0])**2+(Y[region]-anchor[1])**2
        wet=(h>.06)&self.ok[region]&~self.blocked[region]&(d2<r*r)
        if not wet[j-j0,i-i0]:return
        connected=np.zeros_like(wet);connected[j-j0,i-i0]=True
        for _ in range(2*r):
            nxt=connected.copy()
            nxt[1:]|=connected[:-1];nxt[:-1]|=connected[1:]
            nxt[:,1:]|=connected[:,:-1];nxt[:,:-1]|=connected[:,1:]
            nxt&=wet
            if np.array_equal(nxt,connected):break
            connected=nxt
        avail=np.maximum(0.,h-.45)*connected*(1.-d2/(r*r))**2
        total=float(avail.sum())
        if total<.01:return
        qty=min(total*.52,demand,dt*7200.*gain*scale)
        take=avail*(qty/total)
        self.impact[region]*=np.maximum(0.,1.-take/np.maximum(h,1.e-9))[...,None]
        h-=take;self.held[k]+=qty;self.pick+=qty;self.drawn_volume[k]+=qty
    def carry(self,k,p,depth,dt,B):
        # The contact reservoir owns both the coating and its suspended neck.
        # At break-up only the lower fraction goes back onto the ball.
        mu=self.mu;stick=self.adhesion;solid=self.solid;ext=self.string
        if depth>.015:self.contacts+=int(k<5);self.recoil[k]=0.
        elif dt>0.:self.recoil[k]*=math.exp(-dt/(.034+.11*mu))
        if self.anchor[k] is None:
            self.patch_area[k]*=math.exp(-dt/(.12+.65*stick*mu))
        old=self.prev_pin[k];self.prev_pin[k]=p.copy();v=np.zeros(3)
        if old is not None and dt>1.e-7:
            if np.linalg.norm(p-old)>47.:self.anchor[k]=None
            else:v=np.clip((p-old)/dt,-850.,850.)
        d=p[2]-float(self.hand_floor(*p[:2]));anchor=self.anchor[k];before=self.links[k]
        self.links[k]=self.pulls[k]=0.;q=p;radius=sag=stretch=0.
        if self.held[k]<.4 or ext<=.05:self.anchor[k]=None
        elif anchor is not None:
            if depth<=.015:anchor=self.slide_root(k,p,dt)
            base=float(sample(self.base,*anchor));layer=float(sample(self.h,*anchor,0.))
            q=np.array([*anchor,base+max(.035,layer*.91)])
            length=float(np.linalg.norm(p-q));separation=p[2]-q[2]
            if base<-100.:self.anchor[k]=None
            elif depth<=.015 and length>.48:
                self.age[k]+=dt
                amount=min(1.,self.held[k]/110.)**.29
                rate=1.+.18*math.tanh((max(v[2],0.)-65.)/135.)
                # High viscosity slows capillary thinning. A high yield stress
                # can hold a ridge but a paste fractures rather than drawing out.
                gravity=1.+.19*self.gweight;limit=(1.2+ext*(7.+59.*mu)*(.42+.58*stick))*(.25+.75*amount)*rate*(1.-.58*solid**2)/gravity
                lifetime=(.042+ext*(.18+1.64*mu**1.35))*(1.-.65*solid**2)/gravity
                # The fluid supply, not the action name, sets the draw budget. A
                # sustained bridge must survive deceleration at the top of a lift.
                supply=min(1.,self.cohesion)*ease((self.held[k]-35.)/430.)
                limit*=1.+.39*supply*math.sqrt(self.contact_width(k)/7.)
                lifetime*=1.+.95*supply
                stretch=math.hypot(length/limit,self.age[k]/lifetime)
                if stretch<1. and separation>.48:self.draw_supply(k,anchor,dt,length)
                share=(.21+.56*ext)*self.held[k]*math.exp(-self.age[k]*self.gweight/(.12+1.55*mu+2.3*supply))
                radius=min(3.8,math.sqrt(share/(pi*max(1.,length))))
                if stretch<1. and radius>.115 and separation<=.48:
                    # Still sliding along the surface. No free-standing mesh
                    # until there is vertical space for the liquid to emerge.
                    pass
                elif stretch<1. and radius>.115:
                    self.links[k]=pi*radius**2*max(1.,length);self.bridges+=1
                    self.thread_mm=max(self.thread_mm,length)
                    self.pulls[k]=(1.1+2.2*mu)*ext*sat(self.links[k]/38.)*(1.-.54*stretch**2)
                    sag=min(.28*separation,.20*length*self.gweight*max(0.,1.-.67*mu))*sat(np.linalg.norm(p[:2]-q[:2])/8.)
                else:
                    back=max(0.,self.held[k]-self.coat_cap[k]*.68,
                             min(self.held[k]*.55,max(before,share*.45)*(.34+.22*sat(self.gweight/2.))))
                    if back>0 and dt>0.:
                        self.held[k]-=back;self.give+=back;self.mark(*anchor,2.3+back**(1/3)*1.12,back,mu)
                        # A sub-frame failed bridge can transfer liquid, but
                        # is not a rupture of a previously visible filament.
                        if before>0.:
                            self.ruptures+=1
                            self.recoil[k]=ext*sat(before/38.)*(1.-.63*solid)
                    self.anchor[k]=None;radius=0.
        # Drain by mass, not by changing gravity acceleration. Accumulate a
        # pendant drop before releasing a parcel to the regular flight solver.
        if depth<=.015 and d>1.6 and dt>0. and self.gravity>0. and self.held[k]>.01 and not self.links[k]:
            rate=(.06+6.8*(1.-stick)**2)*self.gweight*(1.-solid**1.35)**2/(.28+1.7*mu*mu)
            self.drained[k]+=max(0.,self.held[k]-self.drained[k])*(1.-math.exp(-dt*rate))
            drip=min(self.held[k],self.drained[k]);cut=(.48+6.8*stick+8.*mu)/self.density
            if drip>=cut and len(self.jet.items)<MAX_DROPS-2:
                self.drained[k]=0.;self.held[k]-=drip;self.give+=drip;self.jet.shed+=drip
                self.jet.add(p-np.array([0.,0.,1.]),v*.28+np.array([0.,0.,-22.]),drip,3)
        else:self.drained[k]=0.
        self.coating[k]=(p,self.held[k]-self.links[k],d,dt,B)
        self.strain[k]=min(1.,stretch)

# Solid boundaries for the volume columns. No Blender evaluation is requested
# from inside a depsgraph handler: use the same posed coordinates as Live.Contact.
def lower_envelope(a,r=1):
    for axis in (0,1):
        l,h=(np.s_[:-1,:],np.s_[1:,:]) if axis==0 else (np.s_[:,:-1],np.s_[:,1:])
        for _ in range(r):
            b=a.copy();np.minimum(a[l],b[h],out=a[l]);np.minimum(a[h],b[l],out=a[h])
    return a

def obstacle_stamp(ob):
    if not ob:return ()
    return (ob.as_pointer(),ob.data.as_pointer(),*np.array(ob.matrix_world).ravel())

def solid_span(pts,tri):
    """Sample both faces of a solid on the bowl's 1 mm grid, in bowl space."""
    low=np.full_like(X,1.e4);high=-low
    # Bound temporary memory even for large triangles projected over the entire bowl.
    chunk=64 if len(tri)<1024 else 512
    for start in range(0,len(tri),chunk):
        p=pts[tri[start:start+chunk]]
        x0,y0=np.ceil(np.clip(p[:,:,:2].min(1),[-CX,-CY],[CX,CY])).astype('i').T
        x1,y1=np.floor(np.clip(p[:,:,:2].max(1),[-CX,-CY],[CX,CY])).astype('i').T
        nx=x1-x0+1;size=nx*(y1-y0+1)
        ids=np.repeat(np.arange(len(size)),size)
        if not len(ids):continue
        n=np.arange(len(ids))-np.repeat(size.cumsum()-size,size)
        x=x0[ids]+n%nx[ids];y=y0[ids]+n//nx[ids]
        a,b,c=p[ids].transpose(1,0,2)
        b-=a;c-=a;dx=x-a[:,0];dy=y-a[:,1]
        det=b[:,0]*c[:,1]-b[:,1]*c[:,0]
        ok=abs(det)>1.e-10;det[~ok]=1.
        u=(dx*c[:,1]-dy*c[:,0])/det;v=(dy*b[:,0]-dx*b[:,1])/det
        ok&=(u>=-1.e-7)&(v>=-1.e-7)&(u+v<=1.0000001)
        ij=(y[ok]+CY,x[ok]+CX);z=(a[:,2]+b[:,2]*u+c[:,2]*v)[ok]
        np.minimum.at(low,ij,z);np.maximum.at(high,ij,z)
    return low,high

def obstacle_shape(ob,world_to_bowl=None):
    # Use finite spans inside a bowl and a lower envelope on shallow receivers.
    mesh=ob.data;mesh.calc_loop_triangles();M=np.array(ob.matrix_world)
    if world_to_bowl is not None:M=world_to_bowl@M
    pts=getpts(mesh)@M[:3,:3].T+M[:3,3];faces=np.empty(len(mesh.loop_triangles)*3,'i')
    mesh.loop_triangles.foreach_get('vertices',faces)
    if not len(faces):raise ValueError('排液碰撞体需要有表面的网格')
    tree=BVHTree.FromPolygons(pts.tolist(),faces.reshape(-1,3).tolist(),all_triangles=True)
    if world_to_bowl is not None:
        low,high=solid_span(pts,faces.reshape(-1,3))
        return tree,low,float(pts[:,2].max()),high
    roof=np.full_like(X,1.e4);lo=pts.min(0);hi=pts.max(0);z=float(lo[2]-1.);length=float(hi[2]-z+1.)
    for j in range(max(0,CY+math.floor(lo[1])),min(NY,CY+math.ceil(hi[1])+1)):
        for i in range(max(0,CX+math.floor(lo[0])),min(NX,CX+math.ceil(hi[0])+1)):
            hit=tree.ray_cast((i-CX,j-CY,z),(0,0,1),length)[0]
            if hit is not None:roof[j,i]=hit.z
    return tree,lower_envelope(roof),float(hi[2]),None

class SolidContact:
    def solid_setup(self):
        self.block_key=();self.block_tree=None;self.block_floor=None;self.block_hi=0.;self.block_active=False
        self.blocked=np.zeros_like(self.ok);self.capacity=np.full_like(X,1.e4)
        self.hull=np.full((301,301),1.e4);self.skin_z=self.hull[150-CY:151+CY,150-CX:151+CX]
        self.vessel_roof=None;self.vessel_floor=None;self.vessel_lip=None;self.vessel_cell=None
        self.coating=[None]*6;self.joined=np.zeros(6);self.column_gap=np.full_like(X,1.e4)
        self.block_move=np.zeros(3);self.block_loc=None;self.redistributed=self.push_volume=0.
        self.shell_volume=self.join_volume=0.;self.hand_tree=None;self.hand_hit_id=None
        # The single-owner skin stays topologically constant while the wrist moves.
        me=self.o['hand'].data;me.calc_loop_triangles();idx=np.empty(len(me.loop_triangles)*3,'i')
        me.loop_triangles.foreach_get('vertices',idx);self.faces=idx.reshape(-1,3)
        edge=np.empty(2*len(me.edges),'i');me.edges.foreach_get('vertices',edge);a,b=edge.reshape(-1,2).T
        self.split=[];self.part_faces=[]
        for ids in [p[9] for p in self.parts]+[np.arange(len(self.palm))]:
            # Include edge midpoints to close gaps between sparsely spaced skin rings.
            rev=np.full(len(me.vertices),-1,'i');rev[ids]=np.arange(len(ids));valid=(rev[a]>=0)&(rev[b]>=0)
            self.split.append((rev[a[valid]],rev[b[valid]]))
            self.part_faces.append(rev[self.faces[rev[self.faces[:,0]]>=0]])
    def obstacle(self,s):
        obj=s.get('flow_obstacle')
        stamp=obstacle_stamp(obj)+(tuple(self.inverse.ravel()) if obj and self.vessel else ())
        self.block_move.fill(0.)
        if stamp!=self.block_key:
            if obj:
                self.block_tree,self.block_floor,self.block_hi,self.block_top=obstacle_shape(obj,self.inverse if self.vessel else None)
                loc=self.local_point(obj.matrix_world.translation)
                if self.block_loc is not None:self.block_move=np.clip(loc-self.block_loc,-16.,16.)
                self.block_loc=loc
            else:self.block_tree=self.block_floor=self.block_loc=None
            self.block_key=stamp
        if self.block_floor is None:
            self.block_active=False;self.blocked.fill(False)
        else:
            # Keep a selected plate active even when it is hovering.  Its
            # channel height is still a valid ceiling for volume and its BVH
            # remains available for swept parcels; `blocked` only marks cells
            # whose lower face actually enters the receiver.
            self.block_active=True
            self.blocked[:]=self.block_floor<self.base+.16
    def skin_bounds(self,pos,B):
        if self.vessel:self.entry_low.fill(1.e4);self.entry_high.fill(-1.e4)
        # Resample the lower hull, including the heel, thumb and sides of bent
        # phalanges. Use world Z here so a lifted coat cannot clip the fingers.
        self.hull.fill(1.e4);self.column_gap.fill(1.e4);self.hand_tree=None;self.hand_hit_id=None
        need_tree=bool(self.jet.items or self.o['tube']['pressure']>.001)
        if need_tree:
            sweep=[self.local_point(self.o['tube'].location)] if self.o['tube']['pressure']>.001 else []
            for p,u,vol,kind,r,age in self.jet.items:sweep.extend((p,p+u*.055))
            bounds=np.array(sweep);low=bounds.min(0)-11.;high=bounds.max(0)+11.
        if not (self.has_pool or self.held.any() or need_tree):return
        if pos[1]<-285. or pos[2]>330.:return
        chunks=[];faces=[];owners=[];offset=0
        for k in range(6):
            if k==5:q=self.palm@B.T+pos
            else:
                q=self.prev_skin[k]
                if q is None:
                    if not need_tree and not self.vessel:continue
                    a,yaw=self.skin_pose[k];q=finger_xyz(self.parts[k],pos,B,-a,yaw)
            if need_tree:
                near=np.all((q>=low)&(q<=high),axis=1);tri=self.part_faces[k];tri=tri[near[tri].any(1)]
                if len(tri):
                    unique,rev=np.unique(tri.ravel(),return_inverse=True)
                    faces.append(rev.reshape(-1,3)+offset);owners.append(np.full(len(tri),k,'i'))
                    chunks.append(q[unique]);offset+=len(unique)
            if not self.has_pool and not self.held.any():continue
            if self.vessel and not self.held[k] and float(q[:,2].min())>bowl_brim_z()+6.:continue
            if self.vessel and q[:,2].min()<=bowl_brim_z()+6.:
                zmin,zmax=solid_span(q,self.part_faces[k])
                np.minimum(self.entry_low,zmin,out=self.entry_low)
                np.maximum(self.entry_high,zmax,out=self.entry_high)
            a,b=self.split[k];xyz=np.concatenate((q,.5*(q[a]+q[b])))
            x,y,z=xyz.T;i=np.rint(x).astype('i')+150;j=np.rint(y).astype('i')+150
            within=(i>=0)&(i<301)&(j>=0)&(j<301);np.minimum.at(self.hull,(j[within],i[within]),z[within])
            if self.bounded:
                ii=i-150+CX;jj=j-150+CY;near=(ii>=0)&(ii<NX)&(jj>=0)&(jj<NY)&(z<(55. if self.vessel else 195.))
                if near.any():
                    # Height relative to the curved receiver, not the lowest
                    # world Z of a different column on its downhill side.
                    row,col=jj[near],ii[near];dz=z[near]-self.hand_floor(x[near],y[near])
                    np.minimum.at(self.column_gap,(row,col),dz)
        if chunks:
            self.hand_tree=BVHTree.FromPolygons(np.concatenate(chunks).tolist(),np.concatenate(faces).tolist(),all_triangles=True)
            self.hand_hit_id=np.concatenate(owners)
        lower_envelope(self.hull,2)
    def skin_ceiling(self,x,y):
        i=np.clip(np.rint(x).astype('i')+150,0,300);j=np.clip(np.rint(y).astype('i')+150,0,300)
        z=self.hull[j,i]
        if self.block_floor is not None:
            z=np.minimum(z,np.where((abs(x)<CX)&(abs(y)<CY),self.block_floor[np.clip(j-150+CY,0,NY-1),np.clip(i-150+CX,0,NX-1)],1.e4))
        return np.where((abs(x)<150)&(abs(y)<150),z,1.e4)
    def solve_space(self,dt):
        # Reserve cells for the *complete* hand simultaneously, then project
        # excess volume to the nearest available meniscus, rather than clipping
        # the graphics and making the missing liquid disappear inside the hand.
        self.joined.fill(0.);self.join_volume=0.;self.push_volume=0.
        self.capacity.fill(1.e4);self.capacity[~self.ok]=0.
        if self.vessel:return self.immersion(dt)
        if self.block_floor is not None:
            cap=np.maximum(0.,self.block_floor-self.base-.14)
            np.minimum(self.capacity,cap,out=self.capacity);self.capacity[self.blocked]=0.
        if self.bounded:
            # Minimum gap over the corners touching each column. Include the
            # curvature of the deformed substrate and the skin's motion.
            gap=self.column_gap
            np.minimum(self.capacity,np.maximum(.09,gap-.112),out=self.capacity)
            np.minimum(self.capacity,self.roof,out=self.capacity)
        # A moving fingertip can advect successive columns onto the same
        # leading edge. Above one pad diameter, route the excess through the
        # same pressure bank as the squeeze, preserving all displaced volume.
        if self.bounded and self.wet_area and self.h.max()>16. and not self.vessel:
            # Soft-ball squeeze only: a thin press film. A bowl holds a deep
            # pool, so vessel scenes keep their full column capacity.
            np.minimum(self.capacity,16.,out=self.capacity)
        if dt>0. and (self.bounded or self.block_floor is not None):
            excess=np.maximum(0.,self.h-self.capacity);qty=float(excess.sum());self.push_volume=qty
            if qty>1.e-9:
                self.h-=excess;self.stress+=np.minimum(3.,excess*(.28+self.mu+self.solid))
                self.bank(self.h,excess,qty,self.block_move);self.redistributed+=qty
        # While immersed, a wet pad and the bank form one volume. Account for
        # the bonded fraction ONCE, in that closed mesh, until the pad emerges.
        self.bulk=self.h
        for k,entry in enumerate(self.coating):
            if entry is None:continue
            p,vol,d,dt0,B=entry
            if vol<=.001:continue
            r=(vol*.75/pi)**(1./3);q=self.skin_ceiling(*p[:2]);available=min(p[2],q)-float(self.hand_floor(*p[:2]))
            layer=float(sample(self.h,*p[:2],0.));free=available-layer
            fraction=1.-ease((free-.38*r-.32)/max(.85,r*1.55)) if d<100. else 0.
            merge=vol*fraction
            if merge>.001:
                if self.bulk is self.h:self.bulk=self.h.copy()
                self.joined[k]=merge;self.join_volume+=merge
                area=np.maximum(0.,1.-((X-p[0])**2+(Y-p[1])**2)/(2.5+r)**2)*self.ok
                if area.any():
                    unused=self.bank(self.bulk,area,merge,self.grip[k]*dt) or 0.
                    self.joined[k]-=unused;self.join_volume-=unused
                else:self.joined[k]=0.;self.join_volume-=merge
    def bank(self,h,source,amount,move):
        # A narrow pressure bank for cohesive fluids, a wider mobile front for
        # runny ones. Fill the open rim before a wider second and third pass.
        # A displaced coating occupies the narrow, mixed layer below the
        # hand. A gap between two digits must not absorb a whole coating as
        # one tall spike. Broaden the footprint before adding more depth.
        mixed=h is not self.h
        ceiling=np.minimum(self.capacity,8.+3.*self.mu) if mixed else self.capacity
        if self.vessel and self.soft is None:
            return self.bank_pool(h,source,amount,move,mixed)
        room=np.maximum(0.,ceiling-h);mobile=max(0.,1.-self.mu)**1.5*(1.-self.solid)
        x0=float((X*source).sum()/source.sum());y0=float((Y*source).sum()/source.sum())
        dx=X-x0;dy=Y-y0;dist=np.hypot(dx,dy);along=(dx*move[0]+dy*move[1])/(dist+1.)
        bias=np.exp(np.clip(along*.38,-1.6,1.6))/(1.+(.06+.30*mobile)*h)
        bias*=np.minimum(1.,room/(.5+2.*mobile))
        radii=(10,18,32,90) if mixed else (round(3.+5.*mobile),12,32,90)
        for radius in radii:
            weights=reach(source,radius)*bias
            for _ in range(3):
                norm=weights.sum()
                if norm<1.e-12:break
                add=np.minimum(room,weights*(amount/norm));h+=add;amount-=float(add.sum())
                if amount<1.e-9:return
                room-=add;weights*=room>1.e-9
        # Entire domain occluded or flooded: only material that cannot fit
        # anywhere escapes. A joined coat is a view of held volume, not a loss.
        if not mixed:self.out+=max(0.,amount)
        return max(0.,amount)

def sample(field,x,y,out=-10000.):
    x=np.asarray(x)+CX;y=np.asarray(y)+CY
    i=np.clip(x.astype('i'),0,NX-2);j=np.clip(y.astype('i'),0,NY-2);u=x-i;v=y-j
    # Two flat bases cover both rows of the bilinear stencil; identical float
    # expression to field[j,i]/field[j,i+1]/field[j+1,i]/field[j+1,i+1].
    f=field.ravel();k=j*NX+i
    h=(1-v)*((1-u)*f[k]+u*f[k+1])+v*((1-u)*f[k+NX]+u*f[k+NX+1])
    return np.where((x>=0)&(x<NX-1)&(y>=0)&(y<NY-1),h,out)

def extract(part,idx):return (*part[:3],*(a[idx] for a in part[3:]))

# Wrist-local film. Mesh sampling is lazy: ordinary pokes and grips need
# neither a second collision tree nor a second fluid solve.
class PalmBasin:
    BAS_NX,BAS_NY=85,109
    def palm_basin_setup(self):
        nx,ny=self.BAS_NX,self.BAS_NY
        self.bas_step=step=2.
        self.bas_area=step**2
        self.bas_x=step*(np.arange(nx)-(nx-1)/2)
        self.bas_y=step*np.arange(ny)-10.
        self.bas_gx,self.bas_gy=np.meshgrid(self.bas_x,self.bas_y)
        self.bas_corners=np.stack(np.meshgrid(np.r_[self.bas_x-step/2,self.bas_x[-1]+step/2],
                                              np.r_[self.bas_y-step/2,self.bas_y[-1]+step/2]),axis=-1)
        self.bas_h=np.zeros((ny,nx));self.bas_signature=None
        self.basin=self.basin_in=self.basin_out=self.basin_peak=0.
        self.basin_drops=0;self.basin_shown=bool(len(self.o['palmwater'].data.vertices))
        self.gap_vol=np.zeros(3);self.gap_landed=0.
        self.outlets={}
    def _digit_grid(self,q,faces):
        # Rasterize the actual skin on the same 1 mm lattice as the former
        # upwards ray casts. Reuse unchanged digits and retain the owner of
        # the first hit at each sample. There is no proxy collision mesh.
        step=.5*self.bas_step;w=2*self.BAS_NX-1;h=2*self.BAS_NY-1
        x=(q[:,0]-self.bas_x[0])/step;y=(q[:,1]-self.bas_y[0])/step
        a,b,c=faces.T
        def bounds(p,n):
            lo=np.maximum(0,np.ceil(np.minimum(np.minimum(p[a],p[b]),p[c])-1.e-7).astype('i'))
            hi=np.minimum(n-1,np.floor(np.maximum(np.maximum(p[a],p[b]),p[c])+1.e-7).astype('i'))
            return lo,np.maximum(0,hi-lo+1)
        x0,nx=bounds(x,w);y0,ny=bounds(y,h)
        n=nx*ny;cum=n.cumsum()
        tri=np.repeat(np.arange(len(n)),n);offset=np.arange(cum[-1])-(cum-n)[tri]
        i=x0[tri]+offset%nx[tri];j=y0[tri]+offset//nx[tri]
        a,b,c=faces[tri].T
        dx=x[b]-x[a];dy=y[b]-y[a];ex=x[c]-x[a];ey=y[c]-y[a]
        u=i-x[a];v=j-y[a];det=dx*ey-dy*ex
        rec=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1.e-10)
        k=(u*ey-v*ex)*rec;t=(v*dx-u*dy)*rec
        ok=(rec!=0.)&(k>=-1.e-7)&(t>=-1.e-7)&(k+t<=1.0000001)
        z=q[:,2]
        depth=z[a]+k*(z[b]-z[a])+t*(z[c]-z[a])
        level=np.full(h*w,np.inf)
        np.minimum.at(level,(j*w+i)[ok],depth[ok])
        return level.reshape(h,w)

    def _gap_blocked(self,origin,direction,length):
        # Exact ray/triangle occlusion only for the narrow group of triangles
        # on the path out through a finger gap. Both sides of the skin count.
        ray=direction/max(1.e-9,np.linalg.norm(direction));end=origin+length*ray
        lo=np.minimum(end,origin);hi=np.maximum(end,origin)
        for q,faces,low,high in self.bas_ray:
            test=((high[:,0]>=lo[0])&(low[:,0]<=hi[0])&
                  (high[:,1]>=lo[1])&(low[:,1]<=hi[1])&
                  (high[:,2]>=lo[2])&(low[:,2]<=hi[2]))
            if not test.any():continue
            a,b,c=q[faces[test]].transpose(1,0,2)
            e1=b-a;e2=c-a;p=np.cross(ray,e2);offset=origin-a
            def dot(x,y):return np.einsum('ij,ij->i',x,y)
            det=dot(e1,p);inv=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1.e-9)
            u=dot(offset,p)*inv;v=dot(offset,np.cross(e1,ray))*inv
            distance=dot(np.cross(offset,e1),e2)*inv
            if ((inv!=0.)&(u>=0.)&(v>=0.)&(u+v<=1.)&(distance>=0.)&(distance<=length)).any():return True
        return False

    def basin_sample(self):
        pose=getattr(self,'skin_pose',None)
        if pose is None:
            pose=[(self.relaxed(i,sat(self.o['wrist']['open'])),yaw)
                  for i,yaw in enumerate(map(self.finger_yaw,range(5)))]
        sig=np.asarray([(*a,yaw) for a,yaw in pose])
        shape=np.r_[self.squeeze,self.palm_press]
        if not hasattr(self,'_digits'):self._digits={}
        if self.vessel and self.soft is None:
            shape[-1]+=2.*self.cup_amount()
        changed=False
        for k in range(6):
            state=np.r_[sig[k],shape[k]] if k<5 else np.array([shape[k]])
            old=self._digits.get(k)
            if old is not None and np.max(abs(old[0]-state))<.012:continue
            q=self.palm.copy() if k==5 else finger_xyz(self.parts[k],np.zeros(3),np.eye(3),-pose[k][0],pose[k][1])
            self._cache_digit(k,state,q)
            changed=True
        if not changed:return
        self.bas_signature=sig
        self._assemble_digits()

    def _cache_digit(self,k,state,q):
        faces=self.part_faces[k]
        expected=len(self.palm) if k==5 else len(self.parts[k][3])
        if q.shape!=(expected,3) or state.shape!=((1,) if k==5 else (5,)):
            raise ValueError('掌心采样数量不匹配')
        grid=self._digit_grid(q,faces)
        a,b,c=faces.T
        low=np.minimum(np.minimum(q[a],q[b]),q[c])
        high=np.maximum(np.maximum(q[a],q[b]),q[c])
        self._digits[k]=(state,grid,(q,faces,low,high))

    def _assemble_digits(self):
        self.bas_ray=[self._digits[k][2] for k in range(6)]
        layers=np.stack([self._digits[k][1] for k in range(6)])
        z=layers.min(0);owner=layers.argmin(0).astype('i')
        invalid=~np.isfinite(z);owner[invalid]=-1;z[invalid]=0.
        self.fine_bed=z;self.fine_who=owner
        bed=z[::2,::2];who=owner[::2,::2]
        mask=who>=0;self.bas_bed=bed;self.bas_mask=mask
        # An outlet requires empty samples with two distinct adjacent digits
        # on either side. Keep the centre line inside the measured opening.
        self.bas_gap=np.full(mask.shape,-1,'i')
        self.gap_x=np.zeros_like(bed);self.gap_width=np.zeros_like(bed)
        for j,row in enumerate(who):
            occupied=np.flatnonzero(row>=0)
            for i,k in zip(occupied[:-1],occupied[1:]):
                if k-i<2 or row[i] not in (0,1,2) or row[k]!=row[i]+1:continue
                for col in (i,k):
                    self.bas_gap[j,col]=row[i]
                    self.gap_x[j,col]=(self.bas_x[i]+self.bas_x[k])*.5
                    self.gap_width[j,col]=(k-i-1)*self.bas_step
        # bas_h is depth in mm. Only convert to mm³ at reservoir boundaries.
        self.bas_owner=who
        self.bas_pairs=[]
        inner=mask.copy()
        for l,r in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])):
            self.bas_pairs.append((l,r,mask[l]&mask[r]))
            inner[l]&=mask[r];inner[r]&=mask[l]
        inner[[0,-1],:]=False;inner[:,[0,-1]]=False
        self.bas_edge=mask&~inner
        self.bas_sector=np.floor((np.arctan2(self.bas_gy-44.,self.bas_gx)+pi)*8/pi).astype(int)%16
        self.bas_z=self.corner_sum(bed)/np.maximum(1.,self.corner_sum(mask))
    @staticmethod
    def corner_sum(a):
        p=np.pad(a.astype(float,copy=False),1)
        return p[:-1,:-1]+p[1:,:-1]+p[:-1,1:]+p[1:,1:]
    # Equal-area section of a round stream. It narrows in free fall under
    # the same discharge relation used by water_strip(). A glancing contact
    # only transfers the intercepted fraction to the local wet surface.
    _section=np.array([(0.,0.)]+[(r*cos(a*math.tau/n),r*sin(a*math.tau/n))
        for n,r in ((6,.46),(12,.83)) for a in range(n)])
    def beam_contact(self,lo,hi,item):
        pos,B=self.bas_pose
        delta=hi-lo
        if delta[2]<=0. or hi[2]<-110. or lo[2]>48.:return False
        speed=max(55.,float(np.linalg.norm(item[1])))
        rad=math.sqrt(item[2]/(math.pi*item.dt*speed))
        if max(abs(hi[0]),abs(hi[1]-95.))>110.+rad+np.linalg.norm(delta):return False
        # Project a disk transverse to the incoming velocity onto the palm.
        xy=delta[:2]/delta[2]
        factor=math.sqrt(1.+float(xy@xy))
        disk=rad*(self._section+np.outer(self._section@xy,xy)/(1.+factor))
        impact=np.clip(-lo[2]/delta[2],0.,1.)
        for _ in range(2):
            samples=disk+lo[:2]+impact*delta[:2]
            i,j=np.rint((samples-(self.bas_x[0],self.bas_y[0]))/self.bas_step).astype(int).T
            valid=(i>=0)&(j>=0)&(i<self.BAS_NX)&(j<self.BAS_NY)
            np.clip(i,0,self.BAS_NX-1,out=i);np.clip(j,0,self.BAS_NY-1,out=j)
            valid&=self.bas_mask[j,i]
            if not valid.any():return False
            top=self.bas_bed[j,i]-self.bas_h[j,i]
            touched=valid&(top>=lo[2]-.24)&(top<=hi[2]+.24)
            if not touched.any():return False
            impact=float(np.clip((top[touched].mean()-lo[2])/delta[2],0.,1.))
        # A sloped patch can span two integration intervals. Include adjoining
        # surface samples, but do not bridge unrelated fingers or deep gaps.
        z=float(top[touched].mean())
        caught=valid&(abs(top-z)<max(2.5,1.8*rad))
        if not caught.any():return False
        share=float(caught.mean())
        weight=samples[caught].mean(0)
        z=float(top[caught].mean())
        uv=weight+delta[:2]*min(.4,.5*rad/max(.001,delta[2]))
        owner=self.bas_owner[j[caught],i[caught]]
        nearby=np.isin(self.bas_owner,owner)|(self.bas_owner==5)
        radius=max(4.,rad*(4.5-.9*self.mu))
        d2=(self.bas_gx-uv[0])**2+(self.bas_gy-uv[1])**2
        kernel=np.maximum(0.,1.-d2/radius**2)*nearby
        total=float(kernel.sum())
        if total<=1.e-9:return False
        vol=item[2]*share
        self.bas_h+=kernel*(vol/(total*self.bas_area))
        self.basin+=vol;self.basin_in+=vol
        self.jet.impact=pos+B@np.array([weight[0],weight[1],z]);self.jet.neck=rad*math.sqrt(share)
        if share<1.:
            # Keep the unused momentum and volume on the open side. This
            # parcel remains eligible for a later finger or receiver impact.
            spread=disk[~caught].mean(0)
            rest=item[2]-vol
            p=item[0]+B[:,:2]@spread
            self.jet.add(p,item[1],rest,2)
        return True

    def basin_take(self,old,p,item):
        pos,B=self.bas_pose
        lo=B.T@(old-pos);hi=B.T@(p-pos)
        if item[3]==0 and not self.vessel:return self.beam_contact(lo,hi,item)
        i=math.floor((hi[0]-self.bas_x[0])/self.bas_step+.5)
        j=math.floor((hi[1]-self.bas_y[0])/self.bas_step+.5)
        if not (0<=i<self.BAS_NX and 0<=j<self.BAS_NY and self.bas_mask[j,i]):return False
        surf=self.bas_bed[j,i]-self.bas_h[j,i]
        reach=.24 if item[3]==0 else item[4]
        if item[3] and self.bas_h[j,i]>.035 and hi[2]>lo[2]:
            speed=np.linalg.norm(item[1]);u=float(item[1]@B[:,2])/max(1.e-6,speed)
            stretch=1.+min(1.1,speed/880.)*(.62+.38*self.mu)
            reach*=math.sqrt((1.-u*u)/stretch+(u*stretch)**2)
        if not lo[2]<=surf<=hi[2]+reach:return False
        # Spread incoming parcels over their impact footprint, including
        # at the rim, without losing the part outside the hand mask.
        radius=max(5.,item[4]*(3.8-.8*self.mu))
        dx=self.bas_gx-hi[0];dy=self.bas_gy-hi[1]
        contact=self.bas_owner[j,i]
        nearby=(self.bas_owner==contact)|(self.bas_owner==5) if contact!=5 else self.bas_mask
        weight=np.maximum(0.,1.-(dx*dx+dy*dy)/radius**2)*nearby
        vol=item[2];self.bas_h+=weight*(vol/(weight.sum()*self.bas_area))
        self.basin+=vol;self.basin_in+=vol
        if item[3]==0:
            self.jet.impact=pos+B@np.array([hi[0],hi[1],surf]);self.jet.neck=item[4]
        return True
    def basin_rewet(self,q,d):
        pos,B=self.bas_pose
        x,y,z=B.T@(q-pos)
        i=round((x-self.bas_x[0])/self.bas_step);j=round((y-self.bas_y[0])/self.bas_step)
        if not (0<=i<self.BAS_NX and 0<=j<self.BAS_NY):return False
        sl=np.s_[max(0,j-3):j+4,max(0,i-3):i+4]
        dist=(self.bas_gx[sl]-x)**2+(self.bas_gy[sl]-y)**2
        weights=np.maximum(0.,20.-dist)*self.bas_mask[sl]*(abs(self.bas_bed[sl]-z)<5.)
        total=weights.sum()
        if total<.01:return False
        self.bas_h[sl]+=weights*(d[2]/(self.bas_area*total))
        self.basin+=d[2];self.basin_in+=d[2]
        return True
    def basin_shed(self,release,dump=False):
        # Coalesce adjacent runoff into one free parcel per angular sector.
        # When the parcel pool is full, retain unissued liquid for the next tick.
        # 'dump' routes the draining fraction downhill as the hand opens.
        pos,B=self.bas_pose
        h=self.bas_h
        for sector in np.unique(self.bas_sector[release>0.]):
            if len(self.jet.items)>=MAX_DROPS-8:break
            take=np.where(self.bas_sector==sector,release,0.)
            vol=float(take.sum())*self.bas_area
            if self.hand_up and not dump and vol<1.6:continue
            j,i=np.unravel_index(take.argmax(),h.shape)
            x=self.bas_x[i];y=self.bas_y[j]
            normal=np.array([x,y-44.,0.]);normal/=max(1.,np.linalg.norm(normal))
            loc=np.array([x,y,self.bas_bed[j,i]-h[j,i]-.2])
            if self.hand_up:loc+=normal*(2.+(vol*.75/pi)**(1./3))
            v=(B@normal)*(48.-20.*self.mu)+np.array([0.,0.,-42.])
            if dump:v=np.array([0.,0.,-90.])+B[:,1]*18.
            q=pos+B@loc
            # A rim sector can drain into an already flowing finger slot.
            # Route it through the same open channel during this substep.
            # Never draw overlapping end caps at an identical outlet.
            slot=None;nearest=5.**2
            if self.hand_up:
                for d in reversed(self.jet.items):
                    if d.tick!=self.jet.tick:break
                    if d[3]!=6:continue
                    sep=d[0]-q;dist=float(sep@sep)
                    if dist<nearest and dist<(d[4]+(vol*.75/pi)**(1./3))**2:
                        nearest=dist;slot=d
            if slot is None:
                self.jet.add(q,v,vol,3,source=10+int(sector) if self.hand_up else None)
            else:
                slot[2]+=vol;slot[4]=(slot[2]*.75/pi)**(1./3)
                self.gap_vol[slot.source-1]+=vol
            h-=take;self.basin_out+=vol;self.basin_drops+=1;self.jet.shed+=vol
    def basin_unload(self,dt,mu):
        # Opening the fingers increases the discharge continuously. Retain
        # unissued volume when the parcel budget is exhausted.
        if dt<=0. or self.basin<=0. or self.gravity<=0.:return
        leak=(1.-self.cup_amount())**2*(28./(1.+.88*mu))*self.gweight
        if leak>0.:
            self.basin_shed(self.bas_h*(-math.expm1(-dt*leak)),dump=True)
            self.basin=float(self.bas_h.sum())*self.bas_area
    def basin_scoop(self,dt,mu,stick):
        # Vessel only: an upturned hand lowered into a standing pool fills its
        # palm cup with the liquid above the palm bed. Mass leaves the pool's
        # height field and enters the palm basin; lifting keeps it in the cup.
        if not self.vessel or self.soft is not None or dt<=0.:return
        cup=self.cup_amount()
        if cup<=0. or not self.has_pool:return
        pos,B=self.bas_pose
        # World position of each palm-floor cell.
        wx=pos[0]+B[0,0]*self.bas_gx+B[0,1]*self.bas_gy+B[0,2]*self.bas_bed
        wy=pos[1]+B[1,0]*self.bas_gx+B[1,1]*self.bas_gy+B[1,2]*self.bas_bed
        wz=pos[2]+B[2,0]*self.bas_gx+B[2,1]*self.bas_gy+B[2,2]*self.bas_bed
        ix=np.clip(np.rint(wx).astype(int)+CX,0,NX-1);jy=np.clip(np.rint(wy).astype(int)+CY,0,NY-1)
        inb=(wx*wx+wy*wy<BOWL_R**2)&self.bas_mask
        # A hand edge crossing the free surface can admit water into the cup.
        # Fill the palm only across a submerged edge from adjacent wet
        # columns. Pick actual donors, then debit each exactly once below.
        inb&=self.bas_edge&self.ok[jy,ix]
        if not inb.any():return
        cells=np.nonzero(inb)
        i=ix[cells];j=jy[cells]
        surf=np.full_like(wz,-1.e4)
        level=surf[cells]
        for dx,dy in ((0,0),(3,0),(-3,0),(0,3),(0,-3),(2,2),(-2,2),(2,-2),(-2,-2)):
            u=np.clip(i+dx,0,NX-1);v=np.clip(j+dy,0,NY-1)
            candidate=self.free_z[v,u] if self.vessel and self.entry_active else self.base[v,u]+self.h[v,u]
            wet=self.ok[v,u]&(self.h[v,u]>.04)&(candidate>level)
            replace=cells[0][wet],cells[1][wet]
            ix[replace]=u[wet];jy[replace]=v[wet];level[wet]=candidate[wet]
        surf[cells]=level
        # Cap the depth one scoop can take and let fresh liquid enter only as
        # fast as the palm cup can accept it, so the hand dips and fills.
        sub=np.where(inb,np.clip((surf-wz)/max(.25,-B[2,2]),0.,14.*cup),0.)
        room=np.maximum(0.,sub-self.bas_h)*self.bas_area   # mm3 per palm cell
        # Rate limit so the scoop fills over a few frames, not in one tick, and
        # let the digits reaching the surface set how deep the cup may fill:
        # a hand that is already being lifted holds what it has and takes no more.
        total=float(room.sum())
        if total<1.e-6:return
        # How much of the hand's underside is under the surface sets the rate:
        # a hand that is being lifted uncovers its rim and stops taking more.
        frac=float((inb&(surf>wz)).sum())/max(1,int(self.bas_edge.sum()))
        reach=sat(frac*3.)
        if reach<=0.:return
        cap=dt*26500.*reach*cup/(1.+.65*mu)
        if total>cap:room*=cap/total
        # Debit the pool. Several palm cells can map onto one height cell.
        need=room/self.bas_area
        idx=jy*NX+ix
        unique,inv=np.unique(idx[inb],return_inverse=True)
        # Volumes in mm3: pool cells hold h*1mm2, palm cells need*4mm2.
        demand=np.bincount(inv,weights=need[inb]*self.bas_area,minlength=len(unique))
        pool=self.h.ravel()[unique]
        take_frac=np.where(demand>0.,np.minimum(1.,pool/np.maximum(demand,1.e-12)),0.)
        taken=demand*take_frac
        self.h.ravel()[unique]-=taken
        # Credit each palm cell exactly what was debited (even when two palm
        # cells share a height cell), so palm volume == pool debit.
        per_cell=np.where(demand>0.,taken/np.maximum(demand,1e-12),0.)[inv]
        add=np.zeros_like(self.bas_h)
        add[inb]=need[inb]*per_cell
        # Flood connected submerged cells from the measured lip. A height
        # field alone would leave dry skin under the centre of the palm.
        vol=float(taken.sum())
        if vol<=1.e-9:return
        flooded=add>0.
        level=float(np.average(surf[flooded],weights=add[flooded]))
        below=self.bas_mask&(wz<level)
        for _ in range(16):
            next_wet=flooded.copy()
            for l,r,valid in self.bas_pairs:
                next_wet[l]|=flooded[r]&valid&below[l]
                next_wet[r]|=flooded[l]&valid&below[r]
            if np.array_equal(next_wet,flooded):break
            flooded=next_wet
        target=np.where(flooded,np.maximum(0.,np.clip((level-wz)/max(.25,-B[2,2]),0.,14.*cup)-self.bas_h),0.)
        spread=min(vol,float(target.sum())*self.bas_area)
        self.bas_h+=target*(spread/max(1.e-12,target.sum()*self.bas_area))+add*(1.-spread/vol)
        self.basin+=vol;self.basin_in+=vol;self.jet.caught+=vol
    def basin_step(self,dt,mu,stick,solid):
        if dt<=0. or self.basin<=0.:return
        h=self.bas_h
        self.basin_peak=max(self.basin_peak,self.basin)
        if not self.hand_up:
            self.basin_shed(h.copy())
        elif self.gravity>0.:
            pos,B=self.bas_pose
            # Moving fingers can uncover a previously supported column.
            if h[~self.bas_mask].any():self.basin_shed(h*(~self.bas_mask))
            bed=B[2,0]*self.bas_gx+B[2,1]*self.bas_gy+B[2,2]*self.bas_bed
            rate=(22.+145.*math.exp(-2.5*mu))*self.gweight
            n=max(1,min(24,math.ceil(dt*rate/.42)))
            coef=min(.45,dt*rate/n)
            for _ in range(n):
                for l,r,valid in self.bas_pairs:
                    # Recompute the head after the other axis has drained.
                    delta=(bed[l]-bed[r]+(h[l]-h[r])*(-B[2,2]))*valid
                    flux=np.clip(delta*coef,-.45*h[r],.45*h[l])
                    h[l]-=flux;h[r]+=flux
            rim=.04+.17*stick+.08*solid
            # A cupped palm holds its pocket: rim cells stop spilling while the
            # digits curl up, and shed again as soon as the cup relaxes.
            hold=1.-(.78*self.cup_amount() if self.vessel else 0.)
            release=np.maximum(0.,h-rim)*self.bas_edge*(1.-math.exp(-rate*dt))*hold
            for slot in range(3):
                take=np.where((self.bas_gap==slot)&(self.gap_width>=4.),release,0.)
                if not take.any() or len(self.jet.items)>=MAX_DROPS-6:continue
                # A wetted outlet stays pinned while fed. Suppress switching
                # to a distant maximum on the opposite end of the same slot.
                prev=self.outlets.get(slot)
                if prev and self.jet.tick-prev[0]<=2:
                    score=take*(.12+.88*np.exp(-.5*((self.bas_gy-prev[1])/5.)**2))
                else:score=take
                j,i=np.unravel_index(score.argmax(),take.shape)
                # Coalesce only nearby cells on this same pair of digits.
                take*=abs(self.bas_gy-self.bas_y[j])<=8.
                vol=float(take.sum())*self.bas_area
                if vol<.12:continue
                x=self.gap_x[j,i];y=self.bas_y[j]
                z=self.bas_bed[j,i]-h[j,i]
                # Reject a channel if the world-vertical path meets skin
                # below it. Tilt can close even a locally open slot.
                if self._gap_blocked(np.array([x,y,z]),-B[2],60.):continue
                q=pos+B@np.array([x,y,z])
                # Gauge discharge along the finger from the upstream head
                # and the liquid arriving on both sides. Pin the lip, not
                # the flight velocity. Recheck the new line against the skin.
                head=float((take*h).sum())*self.bas_area/vol
                slope=float((take*(self.bas_gy-y)).sum())*self.bas_area/vol
                forward=math.sqrt(2.*self.gravity*1000.*head)*(.48-.22*min(mu,1.))
                forward*=np.clip(1.-.19*slope,.2,1.55)
                if prev and self.jet.tick-prev[0]<=2:forward=.68*prev[2]+.32*forward
                v=np.array([0.,0.,-105.])+B[:,1]*forward
                if self._gap_blocked(np.array([x,y,z]),B.T@v,45.):
                    v=np.array([0.,0.,-105.])
                self.outlets[slot]=(self.jet.tick,y,forward)
                self.jet.add(q,v,vol,6,source=1+slot)
                self.gap_vol[slot]+=vol;self.basin_out+=vol;self.basin_drops+=1
                h-=take;self.jet.shed+=vol
            # Parts of a cell's front edge may face a gap narrower than the
            # usable radius. Keep that liquid on the digit until it drains.
            self.basin_shed(np.where(self.bas_gap<0,release,0.))
        self.basin=float(h.sum())*self.bas_area
    def palm_contour(self):
        # Refine only the displayed surface. Cache posed skin samples until
        # finger angles change. Unknown half-cell samples are traced on demand.
        h=self.bas_h
        fine=np.empty((2*h.shape[0]-1,2*h.shape[1]-1),float)
        fine[::2,::2]=h
        fine[1::2,::2]=.5*(h[1:]+h[:-1])
        fine[:,1::2]=.5*(fine[:,2::2]+fine[:,:-1:2])
        if not hasattr(self,'fine_bed'):self.basin_sample()
        z=self.fine_bed;who=self.fine_who
        step=.5*self.bas_step;x0=self.bas_x[0];y0=self.bas_y[0]
        # A change between two digits may straddle an opening too narrow
        # to hit a 1 mm sample. Keep a seam, except where a palm supports it.
        valid=who>=0
        for a,b in ((who[:,:-1],who[:,1:]),(who[:-1],who[1:])):
            seam=(a>=0)&(b>=0)&(a<5)&(b<5)&(a!=b)
            if a.shape[1]<who.shape[1]:valid[:,1:]&=~seam
            else:valid[1:]&=~seam
        if self.vessel and self.soft is None:
            # Water cupped under the palm inside the ceramic wall is not part
            # of the outside view: hide display samples beneath the glazed
            # shell so a dipped palm never paints liquid through the bowl.
            pos,B=self.bas_pose
            fx=x0+np.arange(fine.shape[1])*step;fy=y0+np.arange(fine.shape[0])*step
            wx=pos[0]+B[0,0]*fx[None,:]+B[0,1]*fy[:,None]+B[0,2]*z
            wy=pos[1]+B[1,0]*fx[None,:]+B[1,1]*fy[:,None]+B[1,2]*z
            wz=pos[2]+B[2,0]*fx[None,:]+B[2,1]*fy[:,None]+B[2,2]*z
            rw=np.hypot(wx,wy)
            rtop=bowl_profile()[2];self.bowl_rtop=rtop
            valid&=(rw>=rtop)|(wz>=bowl_outer_z(rw)+.15)
            if self.entry_active:
                # Draw a single interface while the palm is flooded. Reject a
                # high fingertip reached only by interpolation over a skin seam.
                waterline=sample(self.free_z,wx,wy)
                valid&=(rw>=BOWL_R)|(wz-B[2,2]*fine>waterline-.08)
            # Do not extend a thin puddle up an adjacent finger's vertical wall.
            support=soften(np.where(valid,z,0.))/np.maximum(.001,soften(valid.astype(float)))
            valid&=(z>=support-1.2)
        fine[~valid]=0.
        # Bounded signed values give the waterline a continuous subcell
        # position even at steep edges and varying liquid depths.
        phi=(fine-.035)/(fine+.035)
        signed=.30*phi+.70*soften(phi)
        signed[~valid]=np.minimum(signed[~valid],-.35)
        signed[[0,-1],:]=-1.;signed[:,[0,-1]]=-1.
        wet=signed>0.
        if not wet.any():return None
        width=fine.shape[1]
        mask=wet.ravel()
        a=np.flatnonzero((wet[:-1,:-1]|wet[1:,:-1]|wet[1:,1:]|wet[:-1,1:]).ravel())
        a+=a//(width-1)
        b=a+width;c=b+1;d=a+1
        # Split diagonal-only fluid into distinct components. A dry
        # diagonal cannot be spanned by either of the resulting triangles.
        flip=mask[a]&mask[c]&~mask[b]&~mask[d]
        quad=np.stack((a,b,c,d),axis=1)
        quad[flip]=quad[flip][:,[1,2,3,0]]
        tri=np.vstack((quad[:,[0,1,2]],quad[:,[0,2,3]]))
        inside=np.flatnonzero(mask)
        ids=np.full(mask.size,-1,'i');ids[inside]=np.arange(len(inside))
        on=mask[tri];count=on.sum(axis=1)
        top=[ids[tri[count==3]]]
        # Rotate mixed triangles so the odd corner is always first.
        one=count==1;two=count==2
        p=np.vstack((tri[one],tri[two]))
        odd=np.r_[on[one].argmax(axis=1),on[two].argmin(axis=1)]
        p,q,r=np.take_along_axis(p,(odd[:,None]+np.arange(3))%3,axis=1).T
        k=int(one.sum())
        # Share each cut point between the two adjacent clipped triangles.
        key=np.column_stack((q,r))
        key[:k]+=mask.size*p[:k,None]
        key[k:]=key[k:]*mask.size+p[k:,None]
        edges,cuts=np.unique(key.ravel(),return_inverse=True)
        u,v=np.divmod(edges,mask.size)
        ab,ac=(cuts.reshape(-1,2)+len(inside)).T
        top.extend((np.column_stack((ids[p[:k]],ab[:k],ac[:k])),
                    np.column_stack((ab[k:],ids[q[k:]],ids[r[k:]])),
                    np.column_stack((ab[k:],ids[r[k:]],ac[k:]))))
        top=np.vstack(top)
        left=np.r_[ab[:k],ac[k:]];right=np.r_[ac[:k],ab[k:]]
        sig=signed.ravel()
        t=np.clip(sig[u]/(sig[u]-sig[v]),.045,.955)
        def grid(indices):
            return np.column_stack((indices%width,indices//width))*step+(x0,y0)
        xy=grid(inside);rim=grid(u)+(grid(v)-grid(u))*t[:,None]
        # Use the real curved bed on both sides when present. At an opening
        # only the supported side contributes to the meniscus height.
        bed=z.ravel()
        rz=bed[u]+np.where(valid.ravel()[v],(bed[v]-bed[u])*t,0.)
        xy=np.vstack((xy,rim));floor=np.r_[bed[inside],rz]
        smooth=soften(fine)/np.maximum(.1,soften(valid.astype(float)))
        depth=(.42*fine+.58*smooth).ravel()[inside]
        depth*=.38+.62*np.minimum(1.,sig[inside]*2.2)
        depth=np.r_[depth,np.full(len(u),.018)]
        n=len(depth)
        # Round wet patches over the crests of the articulated joints.
        # Limit interpolation across a crease to keep the rim on the skin.
        zpad=np.pad(z,1,mode='edge')
        support=np.pad(valid,1)
        crest=z.copy()
        for dj,di in ((0,1),(2,1),(1,0),(1,2)):
            block=np.s_[dj:dj+z.shape[0],di:di+z.shape[1]]
            np.minimum(crest,np.where(support[block],zpad[block],z),out=crest)
        lift=np.clip((z-crest).ravel()[inside]-.3,0.,.65)
        skin=np.r_[.22+lift,np.full(len(u),.066)]
        xyz=np.vstack((np.column_stack((xy,floor-depth-skin)),np.column_stack((xy,floor+.1))))
        sides=np.vstack((np.column_stack((right,left,left+n)),np.column_stack((right,left+n,right+n))))
        faces=np.vstack((top,top[:,::-1]+n,sides)).astype('i',copy=False)
        pos,B=self.bas_pose
        return xyz@B.T+pos,faces,len(top)
    def publish_palm(self,me,verts,faces,top_count):
        if fused_surface(self,'palmwater',me,verts,faces,top_count):return
        publish_triangles(me,verts,faces)
    def basin_draw(self):
        o=self.o.get('palmwater')
        if o is None:return
        me=o.data
        result=self.palm_contour() if (self.bas_h>.035).any() else None
        if result is None:
            if self.basin_shown:me.clear_geometry();self.basin_shown=False
            return
        verts,faces,top_count=result
        self.publish_palm(me,verts,faces,top_count)
        self.basin_shown=True

class Field(BowlDomain,Runoff,SolidContact,WetContact,PalmContact,LiveContact,PalmBasin):
    def __init__(self,s,restoring=False):
        self.o=o=roles(s)
        from . import ground
        ground.init(self,s)
        self.vessel=bool(s.get('flow_vessel')) and bool(s.get('flow_external'))
        self.base=read_support(s,o,self.vessel)
        self.ok=self.base>-9999
        self.center=np.zeros(3);self.axes=np.eye(3);self.up=self.axes[2];self.inverse=np.eye(4)
        self.drawing=True
        self.bed=np.where(self.ok,self.base,-40.);self.h=np.zeros_like(X);self.held=np.zeros(6)
        self.total=self.out=self.pick=self.give=self.elapsed=self.ms=0.;self.contacts=0;self.maxdepth=0.;self.frame=None;self.sig=None;self.last=time.perf_counter()
        self.anchor=[None]*6;self.bridges=0;self.pads=None;self.pulse=0.
        self.rest_parts,self.palm,self.cushions=rig_parts(o['rig'],o['hand'])
        self.parts=list(self.rest_parts);self.small=[extract(p,slice(None,None,4)) for p in self.parts]
        self.lag=np.zeros(5);self.squeeze=np.zeros(5);self.tip=[]
        # Upturned palm basin (v5): water that lands on the palm-side of the
        # inverted hand pools there, spills over the rim as real free parcels
        # and drains steadily on the soft ball. Bookkeeping stays conservative.
        self.hand_up=False
        self.age=np.zeros(6);self.links=np.zeros(6);self.thread_mm=0.;self.ruptures=0
        self.density=1.;self.string=0.;self.aim=False;self.style=-1
        self.palm_rest=self.palm.copy();self.palm_key=o['hand'].data.shape_keys.key_blocks['Pad.Palm']
        pts=np.empty((len(o['hand'].data.vertices),3),'f');self.palm_key.data.foreach_get('co',pts.ravel())
        self.palm_delta=pts[:len(self.palm)]-self.palm_rest
        self.bottom=np.flatnonzero(self.palm[:,2]<-5.)
        self.palm_press=0.;self.palm_gap=1.e4;self.palm_wet=0.;self.palm_work=0.;self.palm_pick=0.
        self.palm_origin=None;self.slap_drops=0;self.slap_volume=0.;self.slap_source_volume=0.;self.cooldown=0.
        # Persistent surface impulse couples palm/parcel impacts back into the
        # same height field; it is pressure, not a second visual liquid object.
        self.impact=np.zeros((NY,NX,2),float)
        self.mat=o['film'].data.materials[0];self.contact_setup();self.wet_setup()
        if o['tube'].get('pulse_jet'):
            o['ball'].location=(0.,0.,0.);o['film'].location=(0.,0.,0.)
        self.wave=np.zeros_like(self.h);self.wave_v=np.zeros_like(self.h)
        self.wrap_setup();self.jet=Jet();self.gravity=9.81;self.splash=1.;self.rounding=1.
        self.rest=self.base.copy();self.soft=None if s.get('flow_external') else Elastic(o['ball']);self.solid_setup();self.palm_basin_setup()
        self.pool_center=np.zeros(3)
        if self.vessel or s.get('flow_pour'):
            self.pool_center=np.asarray(o['bowl'].location).copy()
        self.pool_velocity=np.zeros(3)
        self.slosh=np.zeros(2)
        self.slosh_speed=np.zeros(2)
        self.pour_active=False
        self.release=[]
        self.domain_setup()
        self.contact_faces=self.part_faces.copy()
        local=np.full(len(self.palm),-1,'i')
        local[self.bottom]=np.arange(len(self.bottom))
        bottom_faces=local[self.part_faces[-1]]
        self.contact_faces[-1]=bottom_faces[(bottom_faces>=0).all(axis=1)]
        self.slopes=(np.diff(self.bed,axis=0),np.diff(self.bed,axis=1))
        if not restoring and not s.get('flow_empty') and s.get('flow_demo') and s.get('flow_prewet'):self.prewet(s)
        if not s.get("flow_empty") and self.vessel and self.soft is None and float(s.get('flow_prefill',0.))>0.:vessel_fill(self,float(s['flow_prefill']))
        self.pour_setup(s)
    # ---- Bowl carried above the soft ball: a tilted container whose contents
    # pour over the low rim as ordinary jet parcels onto the live receiver. ----
    def pour_setup(self,s):
        self.pour_active=bool(s.get('flow_pour')) and self.soft is not None and self.o.get('bowl') is not None
        if not self.pour_active:return
        n=99;step=2.0;ax=(np.arange(n)-(n-1)/2)*step
        gx,gy=np.meshgrid(ax,ax);r=np.hypot(gx,gy)
        self.pour_gx=gx;self.pour_gy=gy;self.pour_cell=step;self.pour_area=step*step
        R,H,zb,wall=BOWL_R,BOWL_DEPTH,BOWL_FOOT,BOWL_WALL
        rs=(R*R+H*H)/(2*H);zin=lambda q:zb+rs-np.sqrt(np.maximum(0.,rs*rs-q*q))
        # Keep the rim solver cells inside the true inner lip; rim crest
        # overflow hands volume to the free jet, whose landing conserves it
        # in the same surface ledger.
        self.pour_mask=r<=R-.5
        self.pour_bed=np.where(self.pour_mask,zin(r),0.)
        self.pour_lip=bowl_brim_z()
        self.pour_capacity=np.where(self.pour_mask,self.pour_lip-self.pour_bed,0.)
        self.pour_h=np.zeros_like(gx);self.pour_out=0.;self.pour_peak=0.
        vol=0. if s.get("flow_empty") else max(0.,float(s.get('flow_pour_volume',48000.)))
        lo=float(self.pour_bed[self.pour_mask].min());hi=self.pour_lip
        for _ in range(36):
            mid=(lo+hi)*.5
            if float(np.maximum(0.,mid-self.pour_bed[self.pour_mask]).sum())*self.pour_area<vol:lo=mid
            else:hi=mid
        self.pour_h[:]=np.where(self.pour_mask,np.maximum(0.,hi-self.pour_bed),0.)
        self.pour_total=float(self.pour_h.sum())*self.pour_area
        # The pre-filled bowl is part of the same conserved ledger. Without
        # this the pour volume lives outside v.total and the sidebar shows 0.
        self.total+=self.pour_total
        self.pour_obj=self.o['bowl']
        ob=self.o.get('bowlwater')
        mat=self.o['film'].data.materials[0]
        if ob is None:
            d=bpy.data.meshes.new('Flow / bowlwater');ob=object_for(s,'bowlwater','Flow / 碗中液体',d);ob.hide_select=True
        self.o['bowlwater']=ob
        if not ob.data.materials:ob.data.materials.append(mat)
        self.pour_mesh=ob
        # The pour surface is true geometry resting on the inner bowl wall; the
        # ceramic must occlude it so a brimful pool is never painted over the
        # outer wall or the rim.
        ob.show_in_front=False
        # last released point feeds parabolic streak; publication is cached.
        self.pour_sig=None
        self.pour_cap=0
    def pour_draw(self):
        me=self.pour_mesh.data
        if not (self.pour_h>.085).any():
            if len(me.vertices):me.clear_geometry()
            self.pour_sig=None;return
        # Keep a common vertex at each wet sample. Unlike disconnected quads,
        # the contour now indexes the total vertex count, not the batch count.
        if not hasattr(self,'pour_xy'):
            n=self.pour_h.shape[0];axis=np.linspace(self.pour_gx[0,0],self.pour_gx[0,-1],2*n-1)
            self.pour_xy=np.stack(np.meshgrid(axis,axis),axis=2).reshape(-1,2)
            radius2=(self.pour_xy**2).sum(1)
            rs=(BOWL_R**2+BOWL_DEPTH**2)/(2.*BOWL_DEPTH)
            self.pour_floor=BOWL_FOOT+rs-np.sqrt(np.maximum(0.,rs**2-radius2))
            self.pour_edge=BOWL_R-.25-np.sqrt(radius2)
            self.pour_norm=np.maximum(.0001,soften(self.pour_mask.astype(float)))
        bed=self.pour_floor
        hd=np.minimum(self.pour_h,np.maximum(0.,self.pour_lip-self.pour_bed))
        for _ in range(3):hd=soften(hd*self.pour_mask)/self.pour_norm
        size=2*len(hd)-1
        fine=np.empty((size,size))
        fine[::2,::2]=hd
        fine[1::2,::2]=(hd[1:]+hd[:-1])*.5
        fine[:,1::2]=(fine[:,:-1:2]+fine[:,2::2])*.5
        height=np.minimum(fine.ravel(),np.maximum(0.,self.pour_lip-bed))
        signed=np.minimum(height-.18,self.pour_edge)
        wet=(signed>0.).reshape(size,size)
        if not wet.any():
            if len(me.vertices):me.clear_geometry()
            self.pour_sig=None;return
        changed=not np.array_equal(wet,self.pour_sig)
        if changed:
            self.pour_sig=wet
            self.pour_cells=clip_grid(wet)
        inside,a,b,tri=self.pour_cells
        weight=np.clip(signed[a]/(signed[a]-signed[b]),.002,.998)
        xy=self.pour_xy
        rim=xy[a]+(xy[b]-xy[a])*weight[:,None]
        z=bed+height
        top=np.r_[z[inside],z[a]+(z[b]-z[a])*weight]
        local=np.column_stack((np.vstack((xy[inside],rim)),top))
        m=np.asarray(self.pour_obj.matrix_basis)
        world=local@m[:3,:3].T+m[:3,3]
        if changed or len(me.vertices)!=len(world):publish_triangles(me,world,tri)
        else:put(me,world)
    def pour_step(self,dt,mu,stick,solid):
        M=np.asarray(self.pour_obj.matrix_basis,dtype=float)
        amount,down=self.relax_bowl(self.pour_h,self.pour_bed,self.pour_gx,
            self.pour_gy,self.pour_capacity,M,dt,mu,solid,self.pour_area)
        self.pour_total=float(self.pour_h.sum())*self.pour_area
        self.pour_out+=amount
        self.pour_peak=max(self.pour_peak,amount)
        self.spill_packets(amount,down,dt,M)
        if self.drawing:self.pour_draw()
    def prewet(self,s):
        # Initial condition for gesture scenes: run the SAME incompressible spray solver
        # silently (no displayed nozzle) for PREWET_STEPS, then let poke/slap start on
        # the resulting wet surface. The pool, drops and dent remain live solver state.
        t=self.o['tube'];w=self.o['wrist'];tp=(tuple(t.location),tuple(t.rotation_euler),float(t['pressure']),float(t['rate']));wp=(tuple(w.location),tuple(w.rotation_euler),float(w['open']),float(w['grip']))
        speed=s['flow_speed']
        try:
            w.location=(4.,-451.,236.);w['open']=1.
            for f in range(1,PREWET_STEPS+1):
                x,y,z,pr=key_eval(TUBE_KEYS,f);rx,ry,rz=key_eval(TUBE_ROT_KEYS,f)
                t.location=(x,y,z);t.rotation_euler=tuple(math.radians(k) for k in (rx,ry,rz));t['pressure']=float(pr);t['rate']=key_eval(RATE_KEYS,f)[0]
                s['flow_speed']=.45 if f<=43 else 1.
                self.update(s,1./24.,draw=False)
        finally:
            t.location=tp[0];t.rotation_euler=tp[1];t['pressure']=tp[2];t['rate']=tp[3];w.location=wp[0];w.rotation_euler=wp[1];w['open']=wp[2];w['grip']=wp[3]
            s['flow_speed']=speed
    def mark(self,x,y,r,v,kind=0.):
        # Normalized footprint: one square millimetre per cell, heights in mm, volume in mm³.
        R=max(1.6,float(r));i=int(x)+CX;j=int(y)+CY;u=int(R)+2
        ys=slice(max(0,j-u),min(NY,j+u+1));xs=slice(max(0,i-u),min(NX,i+u+1))
        if not 0<=i<NX or not 0<=j<NY:self.out+=v;return None
        dx=X[ys,xs]-x;dy=Y[ys,xs]-y;rho=(dx*dx+dy*dy)/R**2
        shape=np.maximum(0,1-rho)**max(.08,1.45-.94*kind);shape*=self.ok[ys,xs];mass=shape.sum()
        if mass>1e-8:
            amount=shape*(v/mass);self.h[ys,xs]+=amount
            return (ys,xs,amount)
        self.out+=v;return None
    def pour(self,dt,mu):
        t=self.o['tube'];p,basis=self.local_pose(t);a=basis[:,2];force=sat(t['pressure']);bore=max(3.,min(15.,float(t['bore'])));rate=max(0.,float(t['rate']))*force
        for key in ['mouth','hole','thread0','thread1','thread2']:
            ob=self.o[key];factor=bore/9.
            if abs(ob.scale.x-factor)>.0001:ob.scale.x=ob.scale.y=factor
        key=self.o['body'].data.shape_keys.key_blocks['Squeeze']
        if abs(key.value-force)>.00001:key.value=force
        # The outlet follows the orientation of the container. Packets fly from the
        # nozzle to the sampled top instead of drawing a pre-baked liquid path.
        q=p.copy();q[2]=float(sample(self.base,*p[:2]));ok=False
        if a[2]>.25:
            if self.soft:
                # Analytic ray-to-sphere intersection also works when the nozzle is
                # far off to one side, where projecting an outside point onto the
                # crown would start on a none-sampled cell.
                d=-a;oc=p-np.array([0.,0.,RADIUS]);b=float(oc@d);disc=b*b-float(oc@oc-RADIUS*RADIUS)
                if disc>0.:
                    t=max(.1,-b-math.sqrt(disc));q=p+d*t;q[2]=float(sample(self.base,*q[:2]));ok=q[2]>-100 and p[2]>q[2]+.3
            else:
                for _ in range(3):
                    if q[2]<-100.:q[2]=20.
                    q[:2]=p[:2]-a[:2]*max(.1,p[2]-q[2])/(a[2]+.23*max(.05,1.-mu));q[2]=float(sample(self.base,*q[:2]))
                ok=q[2]>-100 and p[2]>q[2]+.3
        self.pulse_jet=bool(self.soft and self.o['tube'].get('pulse_jet',False))
        self.aim=ok or self.pulse_jet
        self.jet.update(self,p,a,force,bore,rate,mu,dt)
    def inject_impact(self,region,amount,velocity,mu,scale=1.):
        # Depth-integrated momentum / density on the 1 mm lattice, mm²/s.
        # Only the displaced fraction of a mixed column receives the impulse.
        mass=np.minimum(amount,self.h[region])*self.ok[region]*(~self.blocked[region])
        gain=scale*(1.-self.solid*.87)/(1.+4.5*mu**1.45/self.density)
        self.impact[region]+=mass[...,None]*velocity*gain
    def surface_waves(self,dt,mu):
        if self.vessel and self.entry_active:return
        # Damped shallow-water displacement on the 1 mm bed. The underlying
        # film owns the mass. Project back to its volume in build_film.
        w=self.wave;v=self.wave_v
        if dt<=0. or max(np.max(abs(v)),np.max(abs(w)))<.0001:return
        support=np.clip(self.h*.95,0.,1.)
        c2=min(14000.,self.gravity*1350.)
        n=max(1,math.ceil(dt*math.sqrt(c2)/.6));ds=dt/n
        damping=math.exp(-ds*(7.+26.*mu))
        for _ in range(n):
            lap=w[2:,1:-1]+w[:-2,1:-1]+w[1:-1,:-2]+w[1:-1,2:]-4.*w[1:-1,1:-1]
            v[1:-1,1:-1]+=ds*c2*lap
            v*=damping*support
            w+=ds*v;w*=support
        np.clip(w,-.85,.85,out=w)
    def spread(self,dt,mu,stick,solid):
        if dt<=0.:return
        if self.vessel:return self.spread_pool(dt,mu,stick,solid)
        h=self.h;mom=self.impact;residue=.022+stick*.17
        mom[(h<=residue)|self.blocked|~self.ok]=0.
        if not h.any():return
        gravity=self.gravity*self.density/9.81
        # Carry downhill acceleration on the soft cap even after the
        # inlet closes. Hydrostatic head includes the moving elastic bed.
        downhill=self.soft is not None and gravity>0. and float(h.max())>residue
        active=downhill or np.max(np.abs(mom))>.002
        if not active:mom.fill(0.)
        if not gravity and not active:return
        yield_slope=(.002+solid**1.8*2.35)/max(.0001,gravity)
        mobility=(.03+1.90*math.exp(-4.10*mu))*gravity
        # Bound the diffusion number per substep. Additional pressure from
        # deep layers acts even for honey, and vanishes with gravity.
        relaxation=gravity*(.072+.90*math.exp(-2.55*mu))
        slump=gravity*1.1/(1.+mu)
        depth_ratio=sat((float(h.max())-4.)/14.)
        n=max(1,math.ceil(dt*24.*min(9.,(relaxation+slump*depth_ratio)/.23)))
        # Time-based drag and substeps, independent of gravity and frame rate.
        if active:n=max(n,math.ceil(dt*96.))
        ds=dt/n;step=mobility*ds*24.;decay=math.exp(-ds*(4.8+54.*mu**1.5/self.density+66.*solid+3.*stick))
        # At most one grid edge is crossed in a flux pass. A halo of n+2
        # makes cropping to the active film mathematically equivalent to
        # integrating every dry cell, including when the runoff chart is hit.
        j=np.flatnonzero(h.any(axis=1));i=np.flatnonzero(h.any(axis=0))
        if not len(i) or not len(j):return
        pad=n+2
        roi=np.s_[max(0,j[0]-pad):j[-1]+pad+1,max(0,i[0]-pad):i[-1]+pad+1]
        h=h[roi];mom=mom[roi];x=X[roi];y=Y[roi];bed=self.bed[roi]
        blocked=self.blocked[roi];ok=self.ok[roi]
        slopes=(np.diff(bed,axis=0),np.diff(bed,axis=1))
        metric=np.maximum(.24,1.-(x*x+y*y)/RADIUS**2) if self.soft else None
        run=sat((.36-mu)/.36)**2*(1.-stick)*(1.-solid) if self.soft else 0.
        faces=((np.s_[:-1,:],np.s_[1:,:],1),(np.s_[:,:-1],np.s_[:,1:],0))
        restricted=self.bounded or self.block_active
        if restricted:
            cap=np.maximum(.09,self.column_gap[roi]-.112) if self.bounded else np.full_like(h,1.e4)
            if self.bounded:np.minimum(cap,self.roof[roi],out=cap)
            if self.block_active:np.minimum(cap,self.block_floor[roi]-self.base[roi]-.14,out=cap)
        for _ in range(n):
            free=np.maximum(h-residue,0.);L=h+bed
            drift=free*min(.0215,step*.215)
            if run:drift+=free*min(.047,step*.125)*run*free/(free+.24)
            if self.soft:drift*=metric
            if active:
                if downhill:
                    # Bound the explicit gravity-wave Courant number at
                    # 1 mm cell spacing. Face advection remains conservative.
                    gdt=np.minimum(self.gravity*1000.*ds*.34,.15/(ds*np.maximum(.05,h)))
                    drive=free*gdt/(1.+3.*mu**1.5/self.density)
                    for i in range(2):
                        slope=np.gradient(L,axis=1-i)
                        grad=np.sign(slope)*np.maximum(abs(slope)-yield_slope,0.)
                        mom[:,:,i]-=drive*np.clip(grad,-1.,1.)
                velocity=np.clip(mom/np.maximum(h,.05)[...,None],-108.,108.)
                velocity[free<=0.]=0.
                np.multiply(velocity,h[...,None],out=mom)
            outgoing=np.zeros_like(h);fluxes=[]
            if restricted:incoming=np.zeros_like(h)
            for (l,r,k),slope in zip(faces,slopes):
                delta=L[l]-L[r];source=np.where(delta>0.,free[l],free[r])
                head=np.maximum(abs(delta)-yield_slope,0.)
                # Thin films retain viscosity-dependent drag. Apply the same
                # time scaling to pressure and drift, with no per-frame floor.
                depth=np.clip((source-4.)/14.,0.,1.)
                coef=np.minimum(.235,ds*24.*(relaxation+slump*depth))
                flux=np.sign(delta)*np.minimum(source*.42,head*coef)
                if self.soft:flux*=(0.35+0.65*(metric[l]+metric[r])*0.5)*(0.2400+0.7600*source/(source+.18))
                flux+=np.where(slope>0.,-drift[r],drift[l])*np.clip((abs(slope)-.012-solid*.46)*6.,0.,1.)
                if active:
                    # Upwind momentum crosses exactly the face crossed by the liquid.
                    u=velocity[:,:,k];adv=np.maximum(u[l],0.)*free[l]+np.minimum(u[r],0.)*free[r]
                    if self.soft:adv*=.5*(metric[l]+metric[r])
                    flux+=ds*adv
                if self.block_active:flux[blocked[l]|blocked[r]]=0.
                plus=np.maximum(flux,0.);minus=np.maximum(-flux,0.)
                outgoing[l]+=plus;outgoing[r]+=minus
                if restricted:incoming[r]+=plus;incoming[l]+=minus
                fluxes.append(flux)
            # One donor budget for all four faces and all driving terms. At the
            # edge of the cap the same outgoing flux enters the meridian chart.
            limit=np.minimum(1.,free/np.maximum(outgoing,1.e-14))
            if restricted:room=np.minimum(1.,np.maximum(0.,cap-h)/np.maximum(incoming,1.e-14))
            for (l,r,k),flux in zip(faces,fluxes):
                forward=flux>0.;factor=np.where(forward,limit[l],limit[r])
                if restricted:np.minimum(factor,np.where(forward,room[r],room[l]),out=factor)
                flux*=factor;h[l]-=flux;h[r]+=flux
                if active:
                    for component in range(2):
                        u=velocity[:,:,component];p=mom[:,:,component]
                        transfer=flux*np.where(forward,u[l],u[r]);p[l]-=transfer;p[r]+=transfer
            edge=~ok
            if h[edge].any():
                self.leave_cap(x[edge],y[edge],h[edge]);h[edge]=0.
                if active:mom[edge]=0.
            border=float(h[0,:].sum()+h[-1,:].sum()+h[1:-1,0].sum()+h[1:-1,-1].sum())
            if border>0.:self.out+=border
            h[[0,-1],:]=0.;h[:,[0,-1]]=0.
            if active:mom*=decay;mom[h<=residue]=0.
    def compress_pads(self,pos,B,force,op,dt):
        # Match the evaluated shape keys exactly, BEFORE solving finger clearance.
        # Rebuild from Basis rather than integrating vertex offsets on every squeeze.
        softness=slider_value(self.o['wrist']['pad_soft']);self.pad_settled=True
        for i,rest in enumerate(self.rest_parts):
            key,da,db,du=self.cushions[i];target=0.
            if force and softness and abs(pos[1])<310. and pos[2]<245.:
                yaw=self.finger_yaw(i)
                q=finger_xyz(extract(rest,slice(None,None,6)),pos,B,-self.relaxed(i,op),yaw)
                dz=sample(self.base,*q[:,:2].T)-q[:,2]
                travel=max(0.,float(dz.max()))
                target=force*softness*(1.-math.exp(-travel/5.8))
            old=self.squeeze[i]
            alpha=1. if not dt else 1.-math.exp(-dt*(39. if target>old else 22.))
            u=lerp(old,target,alpha)
            if u<.0001:u=0.
            if abs(u-target)>.0001:self.pad_settled=False
            if abs(key.value-u)>.00001:key.value=u
            if u==old:continue
            self.squeeze[i]=u
            part=(*rest[:3],rest[3]+da*u,rest[4]+db*u,rest[5]+du*u,*rest[6:]) if u else rest
            self.parts[i]=part;self.small[i]=extract(part,slice(None,None,4))
    def fit(self,k,origin,basis,free,yaw,force,mu):
        # A smooth one-parameter tendon opens when the finger meets the solid or film.
        p=self.parts[k];small=self.small[k];start=np.array([-.53,.025,.013]);skin=.235-1.48*self.squeeze[k]
        # A_fit/R_fit depend only on the finger and the wrist frame, not on the
        # trial parameter u: cache their exact values for this fit call.
        rzT=rot_z(yaw).T if yaw else None
        pc=[p,small];geo=[(basis@part[1],origin+basis@part[0],part[3],part[4],part[5],part[6]) for part in pc]
        def eval_at(u,part):
            gi=0 if part is p else 1
            a=lerp(start,free,u)
            mat,base,aa,bb,uu,fixed=geo[gi]
            ca=np.cumsum(-a);c=np.cos(ca);s=np.sin(ca)
            flex=np.column_stack((uu,aa@c-bb@s,aa@s+bb@c))
            if yaw:flex=flex@rzT
            q=(fixed+flex)@mat.T + base
            x,y,z=q.T;floor=self.hand_floor(x,y)
            if self.vessel and self.soft is None and basis[2,2]<-.45:
                floor=self.scoop_floor(x,y,floor)
            d=z-floor
            j=int(np.argmin(d));v=q[j];extra=0.
            if self.has_pool and d[j]<self.headroom+2.:
                wet=float(sample(self.depth_map,*v[:2],0.))
                extra=min(1.55,wet*(.04+.40*mu+.12*self.solid))*(1.-force*.30)
            return float(d[j]-skin-extra),v,a
        if self.vessel and self.soft is None and basis[2,2]<-.45:
            # On an upturned hand extending a finger lowers its tip. Curl
            # it instead, but only if that improves the measured clearance.
            start=free+np.array([.55,.12,.04])
            d,pt,a=eval_at(1.,p)
            if d>=0.:return pt,a,d
            raised=eval_at(0.,p)
            if raised[0]<=d:return pt,a,d
            if raised[0]<0.:return raised[1],raised[2],raised[0]
        d,pt,a=eval_at(1.,p)
        if d<0:
            lo=0.;hi=1.
            for _ in range(9):
                u=(lo+hi)*.5
                if eval_at(u,small)[0]<0:hi=u
                else:lo=u
            d,pt,a=eval_at(lo,p)
            if d<-.08:
                lo=max(0.,lo-(-d+.16)/65.);d,pt,a=eval_at(lo,p)
        if d>50.:pt=finger_xyz(p,origin,basis,-a,yaw)[-48:].mean(0)
        return pt,a,d
    def finger_yaw(self,i):
        # Spread the free fingers on inversion. Use the same pose for soft
        # contact, the collision mesh, surface sampling and the actual rig.
        B=self.o['wrist'].rotation_euler.to_matrix()
        up=ease((-B[2][2]-.48)/.42)*sat(self.o['wrist']['open'])
        return (.036,.006,-.035,-.065,.07)[i]+self.lag[i]+up*(.16,.055,-.055,-.16,0.)[i]
    def cup_amount(self):
        # Upturned hand: how much the digits curl up to form a pocket.
        B=self.o['wrist'].rotation_euler.to_matrix()
        return sat(self.o['wrist'].get('cup',0.))*ease((-B[2][2]-.30)/.40)*sat(self.o['wrist']['open'])
    def relaxed(self,i,op):
        # Only the open-hand posture engages palmar grasp. Force and wrist
        # approach, not a shot number or an animated curl, drive the tendons.
        grip=sat(self.o['wrist'].get('grip',0.))
        cup=self.cup_amount()
        # A vessel has no ball to wrap: the unloaded hand stays relaxed so its
        # free fingers hang by their tendon solve instead of a palmar grasp.
        grasp=0. if (self.vessel and self.soft is None) else self.palmar_grip
        if i==4:return np.array([.04,.09,.07])+op*grasp*np.array([.25+.50*grip,.25+.36*grip,.14+.18*grip])+cup*np.array([.28,.38,.24])
        single=np.array([.32,.45,.27]) if i==0 else np.array([-.125,.31,.28])
        broad=np.array([.07,.12,.07])+grasp*(np.array([.58,.63,.48])+grip*np.array([.44,.42,.30]))
        curl=(.44,.50,.36) if i in (0,1) else ((.48,.52,.38) if i==2 else (.52,.54,.40))
        return lerp(single,broad,op)+cup*np.array(curl)
    @staticmethod
    def scoop_floor(x,y,floor):
        # The outer rolled lip lies just beyond the pool's height field.
        r2=x*x+y*y
        return np.where((r2>(BOWL_R-1.)**2)&(r2<=(BOWL_R+6.)**2),53.,floor)
    def fingers(self,dt,mu,stick):
        w=self.o['wrist'];rig=self.o['rig'];pos,B=self.local_pose(w)
        rig.location=w.location;rig.rotation_euler=w.rotation_euler
        force=slider_value(w['force']);op=slider_value(w['open']);self.contacts=0;self.tip=[];self.maxdepth=0.;self.drag=0.;self.bridges=0
        self.output[:]=self.bind;self.patch_size=self.touch_count=self.palm_nodes=0;self.fit_mm=0.;self.clearances.fill(10000.)
        self.compress_pads(pos,B,force,op,dt);self.thread_mm=0.
        self.palm_soften(pos,B,force,dt)
        if self.vessel and self.soft is None and self.hand_up:
            # Curl the palm arch together with the fingers. Use the same
            # surface for the visible shape key, clearance and the basin.
            cup=self.cup_amount()
            x,y,z=self.palm.T
            arch=np.clip(1.-(x/37.)**2-((y-46.)/44.)**2,0.,1.)
            offset=9.*cup*arch**1.35*np.clip(-z/10.,0.,1.)
            self.palm=self.palm.copy();self.palm[:,2]+=offset
            self.output[:len(self.palm),2]+=offset
        q=self.palm[self.bottom]@B.T+pos
        lift=max(0.,.32-(q[:,2]-self.hand_floor(*q[:,:2].T)).min()-3.25*self.palm_press)
        if self.vessel and self.soft is None:
            lift=0.
            if B[2,2]<-.45:
                # The dorsal side, not the old palmar contact subset, rests
                # against the ceramic when the wrist turns upside down.
                x,y,z=(self.palm@B.T+pos).T
                lift=max(0.,.55+float((self.scoop_floor(x,y,self.hand_floor(x,y))-z).max()))
        pos[2]+=lift
        # At the rim a proximal link can reach the surface before the palm. If the
        # fingers have exhausted their opening range, support the whole wrist instead.
        poses=[]
        for attempt in range(4):
            poses.clear()
            for i in range(5):
                yaw=self.finger_yaw(i)
                free=self.relaxed(i,op)
                poses.append((*self.fit(i,pos,B,free,yaw,force,mu),yaw))
            gap=min(pose[2] for pose in poses)
            if gap>=-.065:break
            correction=.21-gap;lift+=correction;pos[2]+=correction
            if attempt==3:
                # A joint next to the palm may have no articulation left. A last
                # pure vertical translation preserves its sampled XY clearance.
                poses=[(p+np.array([0.,0.,correction]),a,d+correction,yaw) for p,a,d,yaw in poses]
        # Seat against the final wrist, not the tentative pre-knuckle position.
        self.palm_fit(pos,B)
        rig.pose.bones['Palm.R'].location=tuple(B.T@np.array([0.,0.,lift]))
        sleeve=self.o['sleeve'];sleeve.location=tuple(B.T@np.array([0.,0.,lift]))
        for i,(p,a,d,yaw) in enumerate(poses):
            for j in range(3):
                b=rig.pose.bones[bone(i,j)];b.rotation_mode='XYZ';b.rotation_euler=(-a[j],0.,yaw if not j else 0.)
            p,d=self.digit_fit(i,pos,B,p,a,d,yaw)
            self.tip.append(p);depth=0.;motion=np.zeros(3);pin=p
            if self.digit_skin is not None:
                skin,clearance=self.digit_skin
                depth,motion=self.exchange(i,skin,clearance,B,dt,force)
                if self.bind_at[i] is not None:pin=skin[self.bind_at[i]]
            else:self.prev_skin[i]=None
            self.maxdepth=max(self.maxdepth,depth)
            # Count a load-bearing layer only when a real wet column is within
            # reach of the final pad. Do not report contact from a thread alone.
            if depth>.015 and self.clearances[i]>=.8 and self.squeeze[i]>.01:
                x,y,z=skin.T;liquid=sample(self.h,x,y,0.)
                support=(liquid>.08)&(clearance<3.7)&(clearance-liquid<.45)
                if support.any():self.touch_count+=1;self.patch_size+=int(support.sum())
            if dt>0.:
                eta=mu*mu*(.33+.67*stick);load=min(1.,depth/.32)
                target=np.clip(np.dot(motion,B[:,0])/dt*.0015*eta*load,-.072,.072)
                self.lag[i]=lerp(self.lag[i],target,1.-math.exp(-dt/(.045+.085*mu)))
            self.drag=max(self.drag,abs(self.lag[i]));self.carry(i,pin,depth,dt,B)
        self.finish_contact()
        self.palm_contact(pos,B,force,dt)
        self.pads=np.asarray(self.tip)+np.array([0.,0.,6.])
        self.skin_pose=[(a,yaw) for _,a,_,yaw in poses]
        if self.vessel and self.soft is None:
            # Palm.R carries the collision correction; the rig object and
            # wrist retain the uncorrected input transform.
            self.bas_pose=pos.copy(),B
        self.skin_bounds(pos,B)
        if self.breakup is not None:self.slap(*self.breakup)
        self.solve_space(dt)
    def update(self,s,dt,draw=True):
        before=time.perf_counter()
        self.drawing=draw
        if self.catchfloor:self.wrap_before=self.wrap[0].copy()
        self.sync_domain()
        if self.style!=s['flow_style']:
            self.style=int(s['flow_style']);_shade_field(self)
            if s.get('flow_label')!=STYLES[self.style][0]:s['flow_label']=STYLES[self.style][0]
        mu=min(MU_MAX,max(0.,float(s['flow_mu'])));stick=sat(s['flow_stick']);solid=sat(s['flow_yield'])
        self.gravity=max(0.,min(25.,float(s['flow_gravity'])));self.splash=max(0.,min(3.,float(s['flow_splash'])));self.adhesion=stick
        dt*=max(.1,sat(s['flow_speed']))
        self.rounding=sat(s['ball_round']);self.density=max(.5,min(2.2,float(s['flow_density'])));self.string=sat(s['flow_string'])
        self.prepare_wet(dt,mu,solid);self.approach();self.obstacle(s)
        if self.soft is not None:self.soft.controls(s)
        # Palm basin, palm pinning and runoff belong to the soft-ball experiment.
        # A vessel scene (bowl with hand inside) uses the same finger, palm and
        # sphere-free wet contact but no wrap chart.
        active=self.soft is not None or self.vessel
        if active:
            w=self.o['wrist']
            self.bas_pose=self.local_pose(w)
            self.hand_up=bool(-w.rotation_euler.to_matrix()[2][2]>.45 and self.bas_pose[0][2]<340.)
        if self.pour_active:self.pour_step(dt,mu,stick,solid)
        vessel_only=self.vessel and self.soft is None
        if vessel_only:
            # The hand settles against the bowl first; the scoop then measures
            # the standing pool against the hand's actual resting position.
            self.spread(dt,mu,stick,solid);self.wet_begin();self.fingers(dt,mu,stick)
            if self.hand_up:
                self.basin_sample()
                self.basin_unload(dt,mu);self.basin_scoop(dt,mu,stick)
            self.pour(dt,mu)
            if dt>0.:self.trim_pool()
            if self.basin and not self.hand_up:self.basin_step(dt,mu,stick,solid)
        else:
            if active and self.hand_up:
                self.basin_sample()
            self.pour(dt,mu)
            if active and self.basin and not self.hand_up:self.basin_step(dt,mu,stick,solid)
            if self.soft is not None:self.soft.tick(self,dt)
            self.spread(dt,mu,stick,solid);self.wet_begin();self.fingers(dt,mu,stick)
        last_tick=self.jet.runoff_tick
        if not self.vessel:self.drain_wrap(dt)
        if last_tick==self.jet.runoff_tick:self.jet.runoff_root=None
        if self.soft:self.wet_load=self.soft.wet_pressure
        self.surface_waves(dt,mu)
        self.before_weld=None
        t=self.o['tube'];self.jet.prepare_streams(self,self.local_point(t.location),float(t['pressure']),mu)
        if draw:
            build_film(self)
            if self.basin or self.basin_shown:self.basin_draw()
            self.jet.draw(self,mu)
        elif self.links.any() or self.held.any():
            build_film(self)
        if self.catchfloor:
            from . import ground
            ground.evolve(self,dt,draw)
        self.elapsed+=dt;self.ms=(time.perf_counter()-before)*1000

# Six colored liquids share every input track. Only the nozzle, wrist and input
# sliders receive keyframes; fingers, pads, ball, drops and liquid films are outputs.
GESTURES=('斜向喷溅','单指戳压','拍压握揉','掌接竖流','单掌拍打')
REEL=tuple((fluid,0) for fluid in range(6))

def phase(kind,i):
    if kind==3:
        if i<18:return '手掌上翻  ·  移至球顶'
        if i<22:return '喷口正上方  ·  垂直向下'
        if i<53:return '液体经过指缝  ·  落到球面'
        return '停流  ·  掌心水沿球面流下'
    if kind==0:
        if i<37:return '右上斜喷  ·  0.45× 慢看飞溅'
        if i<44:return '停挤  ·  水流离开管口'
        if i<52:return '第二次重挤  ·  集中出液'
        if i<58:return '关闭管口  ·  飞滴落球'
        if i<104:return '积液铺展  ·  黏度差异'
        return '静置残留  ·  即将并排对照'
    if kind==1:
        if i<37:return '湿球预置  ·  手待机'
        if i<63:return '食指靠近顶部液池'
        if i<70:return '食指戳压  ·  球面下陷'
        if i<107:return '戳住球面  ·  手腕绕圈转动'
        if i<118:return '抬指  ·  黏附与拉丝'
        return '提起  ·  球面回弹'
    if i<37:return '湿球预置  ·  手待机'
    if i<56:return '抬掌靠近顶部液池'
    if i<68:return '手掌拍下  ·  挤压液面'
    if i<78:return '五指收紧  ·  抓住球  ·  球受压'
    if i<111:return '紧握球面  ·  原地来回揉动'
    if i<119:return '指腹贴合积液'
    return '松劲  ·  抬手回弹'

# Wrist in mm, angles in degrees. Kind 1 is a single index poke; kind 2
# slaps down, tightens the grip and rubs while the soft ball stays compressed;
# kind 3 turns the palm upward above the ball to receive a vertical pour.
MOTIONS=(
    [(1,10,-451,236,0,0,0),(60,10,-451,236,0,0,0),(144,10,-451,236,0,0,0)],
    # 1.9 v5: hand enters early (~f38), pokes the crown pool by wrist motion and
    # leaves sooner, then rests off-screen; no long idle wait.
    [(1,20,-451,236,0,0,0),(36,20,-451,236,0,0,0),
     (48,25,-240,228,-2,0,-1),(58,30,-192,210,0,0,-1),
     (64,31.5,-170,178,0,1,-2),(69,32,-164,165,0,2,-2),
     (77,42,-164,163.5,0,3,-2),(85,32,-154,163.5,0,2,-2),
     (93,22,-164,163.5,0,1,-2),(101,32,-174,164,0,2,-2),
     (106,32,-164,164,0,2,-2),
     (112,33,-173,186,0,0,-1),(118,44,-260,245,0,0,0),
     (124,44,-451,236,0,0,0),(144,44,-451,236,0,0,0)],
    # 1.9 v5: slap down earlier (~f50 approach, f64 contact), tighter grip and
    # living in-place kneading rub (weight shifts, palm roll, yaw), then release
    # and clear the frame by ~f136.
    [(1,0,-451,236,0,0,0),(36,0,-451,236,0,0,0),
     (48,0,-165,225,2,0,0),(56,0,-72,224,6,0,0),
     (60,0,-69,196,4,0,0),(64,0,-69,150,2,0,0),
     (68,0,-70,144,1,0,0),(74,0,-76,140,3,0,-6),
     (78,-8,-82,138.5,5,0,-8),(81,18,-77,138.0,7,2,5),
     (84,27,-84,138.8,5,-1,13),(87,8,-89,139.5,3,-2,7),
     (90,-20,-84,138.2,6,1,-12),(93,-27,-76,138.8,8,2,-14),
     (96,-10,-72,139.4,5,1,-4),(99,18,-78,138.2,7,-2,12),
     (102,25,-88,139.0,4,-1,14),(105,4,-91,139.8,3,-2,4),
     (108,-22,-84,139.0,6,1,-13),(111,-13,-105,141.,4,1,-6),
     (115,-4,-130,140.,1,0,0),(118,-4,-132,141.,1,0,0),
     (121,-3,-133,155.,1,0,0),(126,-11,-141,204.,0,0,0),
     (131,-19,-149,226.,0,0,0),(135,-22,-175,244.,0,0,0),
     (139,10,-300,261.,0,0,0),(144,0,-451,236,0,0,0)],
    # 1.9 v5: palm turns up above the ball like a receiving basin. The hand
    # enters immediately, holds still under a vertical stream from straight
    # above; water pools in the cupped palm, spills off its edges and drains
    # vertically down the ball. Hand lowers/turns out after the pour ends.
    [(1,0,-451,236,0,0,0),(4,0,-451,236,0,0,0),
     (12,0,-30,215,90,0,0),(20,0,89,233,196,0,0),
     (26,0,89,233,196,0,0),(128,0,89,233,196,0,0),
     (136,0,-80,212,90,0,0),(144,0,-200,240,0,0,0)])
# Grip tightens after the palm lands and stays tight through the in-place kneading rub.
GRIP_KEYS={0:[(1,0.),(144,0.)],
           1:[(1,0.),(144,0.)],
           2:[(1,0.),(54,0.),(62,.10),(68,.30),(72,.55),(76,.85),(82,1.),(108,1.),(114,.7),(121,.25),(128,0.),(144,0.)],
           3:[(1,0.),(144,0.)]}
# 1.9 v5: pressing force and pad softness ramp up during the grip/rub.
FORCE_KEYS={0:[(1,.82),(144,.82)],
            1:[(1,.82),(144,.82)],
            2:[(1,.82),(48,.82),(62,.88),(70,.93),(76,.96),(108,.96),(114,.92),(120,.85),(128,.82),(144,.82)],
            3:[(1,.12),(144,.12)]}
PADSOFT_KEYS={0:[(1,.88),(144,.88)],
              1:[(1,.88),(144,.88)],
              2:[(1,.88),(58,.88),(68,.90),(76,.93),(110,.93),(118,.89),(128,.88),(144,.88)],
              3:[(1,.88),(144,.88)]}

# A separate open-palm strike. It has no grip keys or lateral rub.
MOTIONS+=([(1,0,-451,236,0,0,0),(36,0,-451,236,0,0,0),
           (48,0,-165,226,2,0,0),(56,0,-69,223,6,0,0),
           (61,0,-69,196,4,0,0),(65,0,-69,146,2,0,0),
           (69,0,-69,150,2,0,0),(78,0,-69,214,4,0,0),
           (96,0,-260,246,0,0,0),(108,0,-451,236,0,0,0),
           (144,0,-451,236,0,0,0)],)
GRIP_KEYS[4]=[(1,0.),(144,0.)]
FORCE_KEYS[4]=[(1,.74),(56,.76),(65,.98),(78,.25),(144,.25)]
PADSOFT_KEYS[4]=[(1,.88),(65,.92),(144,.88)]
# Vertical-pour chapter (kind 3): nozzle straight above the upturned palm.
TUBE_UP_KEYS=[(1,0,0,302,0),(18,0,0,302,0),(21,0,0,302,.42),(24,0,0,301,.84),
              (35,0,0,298,.90),(45,0,0,296,.86),(53,0,0,295,0.),
              (63,0,0,295,0.),(144,0,0,295,0.)]
TUBE_UP_ROT=(0.,0.,0.)

# Nozzle tilts toward the crown from upper-left; its rotation is an input key.
# 1.8: mirrored across the camera's vertical axis -> pours in from upper-right.
TUBE_ROT_KEYS=[(1,16.11,0.,-64.36),(3,16.11,0.,-64.36),(8,14.71,0.,-64.06),
               (22,13.61,0.,-63.56),(34,12.91,0.,-62.56),(43,12.11,0.,-62.06),
               (47,12.01,0.,-61.96),(58,68.66,0.,-5.11),(70,68.66,0.,-5.11),
               (84,14.0,0.,-62.16),(144,14.0,0.,-62.16)]

# Same aimed nozzle and input pressure for all six liquids. The 0.45 time
# multiplier makes the initial spray readable and is released after it ends.
# The second squeeze is one continuous high-volume discharge. Increase
# the pump rate while the valve is shut, then return to nominal after closing.
RATE_KEYS=[(1,16.),(37,16.),(43,36.),(52,36.),(58,16.),(144,16.)]
TUBE_KEYS=[(1,-20.3,-3.5,270.5,0),(3,-20.3,-3.5,270.5,0),(4,-20.3,-3.5,270.5,.86),
           (8,-14.2,1.3,267.0,1.),(22,-8.9,4.9,263.3,.98),(34,-3.8,7.5,258.2,.98),
           (37,-2.2,8.6,256.6,0.),(40,-1.3,9.5,255.4,0.),
           (43,-.7,10.,254.8,0.),(44,.1,10.3,254.,1.),
           (51,1.7,11.4,252.,1.),(52,1.8,11.5,251.8,0.),
           (58,28.9,-73.9,249.5,0),(144,28.9,-73.9,249.5,0)]
TUBE_PARK=(320.,260.,290.)

def key_eval(keys,f):
    # Smooth scalar interpolation between control keys, used only for the silent pre-roll.
    if f<=keys[0][0]:return tuple(float(v) for v in keys[0][1:])
    if f>=keys[-1][0]:return tuple(float(v) for v in keys[-1][1:])
    for a,b in zip(keys,keys[1:]):
        if a[0]<=f<=b[0]:
            u=ease((f-a[0])/(b[0]-a[0]));return tuple(lerp(float(x),float(y),u) for x,y in zip(a[1:],b[1:]))

def sequence(s):
    gesture=int(s.get('flow_compare',-1))
    return tuple((i,gesture) for i in range(6)) if 0<=gesture<4 else REEL

def animate(s,t,w,solo=None):
    for obj,label in ((t,'01 | Squeeze'),(w,'02 | Wrist only'),(s,'03 | Liquid')):
        act=bpy.data.actions.new('Flow / '+label);ad=obj.animation_data_create();slot=act.slots.new(id_type=obj.id_type,name='Flow');ad.action=act;ad.action_slot=slot
    shots=((int(solo[1]['flow_style']),solo[0]),) if solo else sequence(s)
    for j,(index,kind) in enumerate(shots):
        start=j*STEPS;preset(s,index)
        if solo:
            for key,value in solo[1].items():s[key]=value
        for key in LIQUID_INPUTS:s.keyframe_insert(data_path='["'+key+'"]',frame=start+1)
        s.timeline_markers.new(STYLES[index][0]+' / '+GESTURES[kind],frame=start+1)
        if kind==0:
            for f,speed in ((1,.45),(43,.45),(44,1.)):
                s['flow_speed']=speed;s.keyframe_insert(data_path='["flow_speed"]',frame=start+f)
            markers=[(7,'第一次挤压'),(37,'停挤'),(44,'一次重挤'),(52,'停流'),(58,'积水')]
            for f,rate in RATE_KEYS:
                t['rate']=float(rate);t.keyframe_insert('["rate"]',frame=start+f)
            for f,x,y,z,pr in TUBE_KEYS:
                t.location=(x,y,z);t['pressure']=float(pr);t.keyframe_insert('location',frame=start+f);t.keyframe_insert('["pressure"]',frame=start+f)
            for f,rx,ry,rz in TUBE_ROT_KEYS:
                t.rotation_euler=tuple(math.radians(k) for k in (rx,ry,rz));t.keyframe_insert('rotation_euler',frame=start+f)
        elif kind==3:
            # Palm-up vertical-pour chapter: dry ball, visible nozzle straight above.
            s['flow_speed']=1.;s.keyframe_insert(data_path='["flow_speed"]',frame=start+1)
            for f,x,y,z,pr in TUBE_UP_KEYS:
                t.location=(x,y,z);t['pressure']=float(pr);t.keyframe_insert('location',frame=start+f);t.keyframe_insert('["pressure"]',frame=start+f)
            t.rotation_euler=TUBE_UP_ROT;t.keyframe_insert('rotation_euler',frame=start+1)
            markers=[(6,'正上方喷口'),(18,'掌心上翻承接'),(21,'垂直水流'),(53,'水流停止'),(70,'溢流沿球下落')]
        else:
            # Poke and slap/rub scenes start pre-wetted; the nozzle is parked out of view
            # and never emits in these chapters. Only the hand inputs are animated.
            s['flow_speed']=1.;s.keyframe_insert(data_path='["flow_speed"]',frame=start+1)
            t.location=TUBE_PARK;t.rotation_euler=(0.,0.,0.);t['pressure']=0.
            t.keyframe_insert('location',frame=start+1);t.keyframe_insert('rotation_euler',frame=start+1);t.keyframe_insert('["pressure"]',frame=start+1)
            markers=[(14,'预湿完成'),(38,'手入画'),(69,'戳压'),(80,'戳住转圈'),(124,'手离画')] if kind==1 else [(14,'预湿完成'),(38,'手入画'),(64,'拍下'),(82,'抓住揉动'),(126,'抬手拉丝'),(139,'手离画')]
            if kind==4:markers=[(14,'预湿完成'),(38,'手靠近'),(65,'单掌拍下'),(78,'抬手')]
        for f,tag in markers:s.timeline_markers.new(tag,frame=start+f)
        w['open']=float(kind in (2,3,4));w.keyframe_insert('["open"]',frame=start+1)
        for f,g in GRIP_KEYS[kind]:
            w['grip']=float(g);w.keyframe_insert('["grip"]',frame=start+f)
        for f,v in FORCE_KEYS[kind]:
            w['force']=float(v);w.keyframe_insert('["force"]',frame=start+f)
        for f,v in PADSOFT_KEYS[kind]:
            w['pad_soft']=float(v);w.keyframe_insert('["pad_soft"]',frame=start+f)
        for f,x,y,z,rx,ry,rz in MOTIONS[kind]:
            w.location=(x,y,z);w.rotation_euler=tuple(math.radians(k) for k in (rx,ry,rz));w.keyframe_insert('location',frame=start+f);w.keyframe_insert('rotation_euler',frame=start+f)
    for obj in (s,t,w):
        channels=obj.animation_data.action.fcurves
        for fc in channels:
            for k in fc.keyframe_points:
                k.interpolation='CONSTANT' if obj==s or fc.data_path in ('["open"]','["grip"]') or k.co.x%STEPS==0 else 'BEZIER'
                k.handle_left_type=k.handle_right_type='AUTO_CLAMPED'
            # Do not let a new shot's first key bend the outgoing wrist path.
            # Local automatic tangents depend on the previous and next key only.
            fc.auto_smoothing='NONE'
            fc.update()
            if obj!=s and fc.data_path not in ('["open"]','["grip"]'):
                for p in fc.keyframe_points:
                    if int(p.co.x)%STEPS in (0,1):
                        p.handle_left_type=p.handle_right_type='FREE'
                        p.handle_left=(p.co.x-1.,p.co.y);p.handle_right=(p.co.x+1.,p.co.y)
                fc.update()

# Live scene integration. Only the container, wrist and input sliders may be keyed.
_states={};_lock=False;_error='';_last_draw=0.

def preset(s,index):
    label,*values=STYLES[index]
    for attr,value in zip(RHEOLOGY,values):s[attr]=value
    s['flow_label']=label;s['flow_style']=int(index)

def signature(s,o):
    t=o['tube'];w=o['wrist'];b=o.get('bowl')
    return (s.frame_current,*obstacle_stamp(s.get('flow_obstacle')),*t.location,*t.rotation_euler,t['pressure'],t['bore'],t['rate'],*w.location,*w.rotation_euler,w['force'],w['open'],w['pad_soft'],w.get('grip',0.),w.get('cup',0.),*( (*b.location,*b.rotation_euler) if b is not None else () ),*(s[k] for k in LIQUID_INPUTS),s['flow_gravity'],s['flow_splash'],s['flow_speed'],s['ball_soft'],s['ball_load'],s['ball_kick'],s['ball_damp'],s['ball_round'])

# Numeric checkpoints live in the .blend file. Decode data only, never code or
# pickle. No object pointers or paths are carried across load/undo boundaries.
import base64
import json
import zlib
from collections import OrderedDict

_SNAPSHOT='_touchlab_flow_110'
_LIMIT=32*1024*1024
# Exclude references to RNA, BVHs, rest geometry and transient visual buffers.
_HISTORY="""h wrap splat wave wave_v impact capacity held lag squeeze age links anchor
    bind_at prev_skin prev_pin grip strain recoil patch_area flow_axis drained pulls
    pads palm_origin palm_press palm_gap palm_work palm_wet palm_pick hand_up
    slap_drops slap_volume slap_source_volume cooldown touch_count fit_mm patch_size
    wet_area wet_mm traction pad_settled bridges thread_mm ruptures out total pick
    give elapsed pulse wrap_in wrap_shed wrap_drops shell_hit shell_last
    redistributed block_loc basin basin_in basin_out basin_peak basin_drops
    basin_shown gap_vol gap_landed bas_h outlets pool_spill pour_h pour_total
    pour_peak pour_out gravity density string aim mu solid adhesion contacts maxdepth
    palm_nodes ms immersed entry_tilt entry_low entry_high free_z entry_active entry_level pool_center pool_velocity slosh slosh_speed""".split()
_JET="""pressure shock last ends runoff_root runoff_tick runoff_id tick delta emitted
    bounced landed recovered shed peak neck caught solid_hits skin_hits drop_merges
    stream_merges stream_gain""".split()
_SOFT="""depth vel dent pad impulse offset drift shell_momentum shell_axis last_basis
    relax_pad active peak hit load pad_depth contacts speed ready palm_force squash
    rate radial az side_depth side_rate shell_loaded gain damping kick mass density
    wet_pressure""".split()

def _encode(x,budget=None):
    if isinstance(x,np.ndarray):
        if budget is not None:
            budget[0]+=x.nbytes
            return x.copy()
        a=np.ascontiguousarray(x)
        if a.dtype.str not in ('<f8','<f4','<i4','<i8','|b1') or not np.isfinite(a).all():
            raise ValueError('无法保存非有限数值')
        return {'a':base64.b64encode(a).decode('ascii'),'s':a.shape,'t':a.dtype.str}
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {'d':[(_encode(k,budget),_encode(v,budget)) for k,v in x.items()]}
    if isinstance(x,tuple):return {'tup':[_encode(k,budget) for k in x]}
    if isinstance(x,list):return [_encode(k,budget) for k in x]
    return x

def _decode(x):
    if isinstance(x,np.ndarray):return x.copy()
    if isinstance(x,list):return [_decode(k) for k in x]
    if not isinstance(x,dict):
        if isinstance(x,float) and not math.isfinite(x):raise ValueError('无效数值')
        return x
    if 'd' in x:return {_decode(k):_decode(v) for k,v in x['d']}
    if 'tup' in x:return tuple(_decode(k) for k in x['tup'])
    typ=x['t'];shape=x['s']
    if typ not in ('<f8','<f4','<i4','<i8','|b1') or not 1<=len(shape)<=3:
        raise ValueError('不支持的缓存字段')
    if not all(isinstance(i,int) and 0<=i<=200000 for i in shape):
        raise ValueError('缓存尺寸异常')
    a=np.frombuffer(base64.b64decode(x['a'],validate=True),dtype=typ).reshape(shape)
    if not np.isfinite(a).all():raise ValueError('缓存含无效数值')
    return a.copy()

def _fields(obj,keys,budget):
    return {k:_encode(getattr(obj,k),budget) for k in keys if hasattr(obj,k)}

def _store_state(v,*,memory=False):
    budget=[16384] if memory else None
    jet=v.jet
    data={'v':1,'frame':v.frame,'mode':[v.vessel,v.pour_active,v.soft is not None],
          'state':_fields(v,_HISTORY,budget),'jet':_fields(jet,_JET,budget),'rng':jet.rng.bit_generator.state,
          'drops':[_encode([*item,item.source,item.tick,item.dt],budget) for item in jet.items]}
    if hasattr(v,'_digits'):
        data['basin']=[_encode((v._digits[i][0],v._digits[i][2][0]),budget) for i in range(6)]
    if v.soft:data['soft']=_fields(v.soft,_SOFT,budget)
    if memory:return budget[0],data
    raw=json.dumps(data,allow_nan=False,separators=(',',':')).encode('ascii')
    if len(raw)>_LIMIT:raise ValueError('模拟状态过大，无法写入检查点')
    return base64.b64encode(zlib.compress(raw,2)).decode('ascii')

def _read_state(blob):
    if not isinstance(blob,str) or len(blob)>2*_LIMIT:raise ValueError('检查点无效')
    stream=zlib.decompressobj()
    raw=stream.decompress(base64.b64decode(blob,validate=True),_LIMIT+1)
    if not stream.eof or len(raw)>_LIMIT:raise ValueError('检查点不完整')
    data=json.loads(raw)
    if data['v']!=1 or len(data['drops'])>MAX_DROPS:raise ValueError('检查点版本不匹配')
    return data

def _apply_fields(obj,data,keys):
    for k in keys:
        if k not in data:continue
        value=_decode(data[k]);old=getattr(obj,k,None)
        if isinstance(old,np.ndarray) and (not isinstance(value,np.ndarray) or old.shape!=value.shape):
            raise ValueError('检查点尺寸不匹配 '+k)
        if isinstance(old,list) and (not isinstance(value,list) or len(value)!=len(old)):
            raise ValueError('检查点数量不匹配 '+k)
        setattr(obj,k,value)

def _restore_state(s,data):
    v=Field(s,restoring=True)
    if data['mode']!=[v.vessel,v.pour_active,v.soft is not None]:raise ValueError('接收面已变化')
    _apply_fields(v,data['state'],_HISTORY)
    if v.soft:
        _apply_fields(v.soft,data['soft'],_SOFT)
        e=v.soft
        roof=e.az*(1.+np.sqrt(np.maximum(0.,1.-RHO2/(RADIUS*e.radial)**2)))
        v.base[:]=np.where(v.ok,roof-e.dent,v.rest);v.bed[:]=np.where(v.ok,v.base,-40.)
        v.slopes=(np.diff(v.bed,axis=0),np.diff(v.bed,axis=1))
        e.xyz[:]=getpts(e.ball.data)
    if 'basin' in data:
        v._digits={}
        if len(data['basin'])!=6:raise ValueError('掌心数据不完整')
        for i,pair in enumerate(data['basin']):v._cache_digit(i,*_decode(pair))
        v._assemble_digits()
    jet=v.jet;_apply_fields(jet,data['jet'],_JET);jet._field=v
    jet.rng.bit_generator.state=data['rng']
    for row in data['drops']:
        d=_decode(row)
        if len(d)!=9 or d[0].shape!=(3,) or d[1].shape!=(3,) or d[2]<0.:raise ValueError('飞滴缓存异常')
        p=WaterPacket(d[:6]);p.source,p.tick,p.dt=d[6:];jet.items.append(p)
    accounted=v.h.sum()+v.wrap.sum()+v.held.sum()+v.basin+v.out+jet.volume+getattr(v,'pour_total',0.)
    if abs(accounted-v.total)>.01 or min(v.total,v.h.min(),v.held.min())<-.001:
        raise ValueError('检查点液量校验失败')
    v.frame=int(data['frame']);v.last=time.perf_counter()
    v.sig=signature(s,v.o);v.bas_pose=v.local_pose(v.o['wrist'])
    if v.vessel and v.soft is None:
        pos,B=v.bas_pose
        v.bas_pose=pos+B@vec(v.o['rig'].pose.bones['Palm.R'].location),B
    v.style=int(s['flow_style']);v.bulk=v.h
    if v.vessel:_shade_field(v)
    return v

def _persistent_sig(sig):
    # Blender object pointers are process-local. Omit them for obstacle scenes.
    return tuple(round(float(x),5) for x in (sig[:1]+sig[3:] if len(sig)>45 else sig))

def _key(s,sig):
    return (s.session_uid,int(s.get('_flow_edit',0)),_persistent_sig(sig))

_undo_cache=OrderedDict()
def _remember(s,v):
    if v is None or v.sig is None or v.frame is None or s.get('flow_demo'):return
    k=_key(s,v.sig)
    _undo_cache[k]=_store_state(v,memory=True);_undo_cache.move_to_end(k)
    while len(_undo_cache)>32 or sum(x[0] for x in _undo_cache.values())>64*1024*1024:
        _undo_cache.popitem(last=False)

def _stash(s,v):
    if v.frame is None or v.sig is None:return
    blob=_store_state(v)
    s[_SNAPSHOT]=blob
    s[_SNAPSHOT+'_sig']=json.dumps(_persistent_sig(v.sig),separators=(',',':'))

def _restore(s,o,undo=False):
    sig=signature(s,o)
    blob=_undo_cache.get(_key(s,sig)) if undo else None
    if not blob and _SNAPSHOT in s:
        if tuple(json.loads(s.get(_SNAPSHOT+'_sig','[]')))==_persistent_sig(sig):
            blob=s[_SNAPSHOT]
    if blob:
        data=blob[1] if isinstance(blob,tuple) else _read_state(blob)
        if data['frame']==s.frame_current:return _restore_state(s,data)
    return None
_errors={};_rendering=set();_undoing=False;_needs_restore=set()
_REQUIRED=('wrist','tube','rig','hand','film','support','ball','spray','palmwater','strand','sleeve')
def _prune():
    alive={sc.as_pointer() for sc in bpy.data.scenes if sc.get('ballflow_ready')}
    for cache in (_states,_errors):
        for k in cache.keys()-alive:cache.pop(k,None)
    _rendering.intersection_update(alive)
    _needs_restore.intersection_update(alive)
    uids={sc.session_uid for sc in bpy.data.scenes}
    for key in tuple(_undo_cache):
        if key[0] not in uids:_undo_cache.pop(key,None)

def _input_refs(s):
    o=roles(s)
    missing=[k for k in _REQUIRED if k not in o]
    if missing:raise ValueError('缺少 Flow 对象，请撤销删除：'+', '.join(missing))
    for k,v in {'open':0.,'grip':0.,'force':.82,'pad_soft':.88,'cup':0.}.items():
        if k not in o['wrist']:prop(o['wrist'],k,v,0.,1.,'手部输入')
    return o

def _curves(s,o):
    for ob,paths in input_paths(s,o):
        ad=ob.animation_data
        if not ad or not ad.action:continue
        action=ad.action
        if action.is_action_layered:
            slot=ad.action_slot
            if not slot:continue
            curves=[fc for layer in action.layers for strip in layer.strips
                    if hasattr(strip,'channelbag') and (bag:=strip.channelbag(slot)) for fc in bag.fcurves]
        else:curves=action.fcurves
        for fc in curves:
            path=fc.data_path
            if path not in paths or fc.mute or (fc.group and fc.group.mute):continue
            if path.startswith('['):
                k=path[2:-2]
                yield ob,k,None,fc,ob[k]
            else:
                i=fc.array_index
                yield ob,path,i,fc,getattr(ob,path)[i]

def _sample(tracks,frame=None):
    for ob,k,i,fc,prior in tracks:
        value=prior if frame is None else fc.evaluate(frame)
        if i is None:
            ob[k]=int(round(value)) if k=='flow_style' else value
        else:getattr(ob,k)[i]=value

def _start(s,frame):
    period=max(1,int(s.get('pulse_period',STEPS)))
    if s.get('flow_demo'):return 1+((frame-1)//period)*period
    return min(frame,s.frame_start,int(s.get("flow_start",1)))

def _replay(s,o,frame,tracks,previous=None):
    """Replay inputs only. Do not recursively invoke scene.frame_set()."""
    start=_start(s,frame)
    dt=s.render.fps_base/s.render.fps
    # A forward skip continues from the exact previous simulation, including
    # any unkeyed material the user poured before the jump.
    if previous is not None and start<=previous.frame<frame:
        v=previous;begin=previous.frame+1
    else:
        v=None;begin=start
    try:
        for f in range(begin,frame):
            _sample(tracks,f)
            if v is None:v=Field(s)
            v.update(s,0. if f==start else dt,draw=False)
            v.frame=f
    finally:
        _sample(tracks)
    if v is None:v=Field(s)
    v.update(s,0. if frame==start else dt)
    return v

def _invalidate(s):
    key=s.as_pointer()
    _remember(s,_states.pop(key,None))
    s['_flow_edit']=int(s.get('_flow_edit',0))+1
    for prop_name in (_SNAPSHOT,_SNAPSHOT+'_sig'):
        if prop_name in s:del s[prop_name]

def reset(s):
    _invalidate(s)
    return tick(s,force='start')

def rebuild(s):
    _invalidate(s)
    return tick(s,force='rebuild')

def realtime(s):return not s.get('flow_demo') and s.get('flow_live',True)

def tick(s,clock=False,force=None):
    global _lock,_error,_last_draw
    if _lock or _undoing or not s or not s.get('ballflow_ready'):return
    if s.get('tl_fixed_v24') or s.get('tl_blocks_v29'):return
    key=s.as_pointer()
    if key in _rendering and force!='render':return
    if not s.get('flow_enabled') and not force:return _states.get(key)
    _lock=True
    try:
        state=_states.get(key);now=time.perf_counter();fr=s.frame_current
        o=_input_refs(s)
        if state is not None and any(o.get(k)!=state.o.get(k) for k in _REQUIRED):
            _states.pop(key,None);state=None
        tracks=None
        if force in ('render','rebuild'):
            _sample(tuple(_curves(s,o)),fr)
            # Re-snapshot the destination, not the previous frame, before pre-roll.
            tracks=tuple(_curves(s,o))
        sig=signature(s,o)
        if state is None and force not in ('start','rebuild'):
            try:
                state=_restore(s,o,key in _needs_restore)
            except (KeyError,IndexError,ValueError,TypeError,OverflowError,AttributeError,zlib.error) as exc:
                print('TouchLab: 无法读取检查点，将从输入重算',exc)
                state=None
            _needs_restore.discard(key)
            if state is not None:
                _states[key]=state;_error='';_errors.pop(key,None)
                return state
        if state is not None and state.sig==sig and not (clock and now-state.last>=.032):
            _error='';_errors.pop(key,None)
            return state
        change=fr-state.frame if state is not None and state.frame is not None else 0
        jump=state is None or change<0 or change>1 or (change and _start(s,fr)!=_start(s,state.frame))
        if force=='start':
            state=Field(s);state.update(s,0.)
        elif jump:
            if tracks is None:tracks=tuple(_curves(s,o))
            state=_replay(s,o,fr,tracks,state if change>1 else None)
        else:
            if not change and state.sig and state.sig!=sig and not bpy.app.background:
                _remember(s,state)
            if change:dt=s.render.fps_base/s.render.fps
            elif not realtime(s):dt=0.
            else:dt=max(0.,min(.07 if clock else .045,now-state.last))
            if clock and state.total<=0 and o['tube']['pressure']<=0 and sig==state.sig:
                if not state.palm_press and not state.squeeze.any() and (not state.soft or not state.soft.active):return state
                if state.pad_settled and (not state.soft or (state.soft.speed<.002 and (state.soft.contacts or state.soft.palm_force))):return state
            if state.pulse>0.:
                if not realtime(s) or o['tube']['pressure']<.999:state.pulse=0.
                else:
                    state.pulse=max(0.,state.pulse-dt*sat(s['flow_speed']))
                    if state.pulse==0.:
                        o['tube']['pressure']=0.;o['tube'].update_tag()
            state.update(s,dt)
        state.frame=fr;state.sig=signature(s,state.o);state.last=now
        _states[key]=state;_errors.pop(key,None);_error=''
        if not bpy.app.background and force!='render' and (change or now-_last_draw>.075):
            _last_draw=now
            for win in bpy.context.window_manager.windows:
                for area in win.screen.areas:
                    if area.type=='VIEW_3D':area.tag_redraw()
        return state
    except (ReferenceError,KeyError,RuntimeError,ValueError,AttributeError,IndexError,TypeError,ArithmeticError) as exc:
        if str(exc)!=_errors.get(key):traceback.print_exc()
        _errors[key]=_error=str(exc)
        if isinstance(exc,ReferenceError):_states.pop(key,None)
    finally:_lock=False
@persistent
def _graph(s,dg=None):
    if _lock or _undoing or (dg is not None and dg.mode!='VIEWPORT'):return
    _prune();tick(s)
@persistent
def _frame(s,dg=None):
    if not _lock and not _undoing and (dg is None or dg.mode=='VIEWPORT'):
        _prune();tick(s)
@persistent
def _render_init(s,*args):
    if s.get('ballflow_ready') and s.get('flow_enabled'):
        _rendering.add(s.as_pointer())
@persistent
def _before_frame(s,*args):
    if s.as_pointer() in _rendering:tick(s,force='render')
@persistent
def _render_end(s,*args):_rendering.discard(s.as_pointer())
@persistent
def _save(*args):
    global _lock
    if _lock:return
    _lock=True
    try:
        for s in getattr(bpy.data,'scenes',()):
            v=_states.get(s.as_pointer())
            if v is not None and s.get('ballflow_ready'):
                try:_stash(s,v)
                except (TypeError,ValueError,RuntimeError,ReferenceError) as exc:
                    _errors[s.as_pointer()]='保存检查点失败 '+str(exc);traceback.print_exc()
    finally:_lock=False
@persistent
def _forget(*args):
    global _error,_undoing
    _states.clear();_errors.clear();_rendering.clear();_needs_restore.clear();_undo_cache.clear()
    _error='';_undoing=False
@persistent
def _undo_pre(*args):
    global _undoing
    _undoing=True
    for s in bpy.data.scenes:
        _remember(s,_states.get(s.as_pointer()))
@persistent
def _undo_post(*args):
    global _undoing,_error
    _undoing=False;_states.clear();_errors.clear();_error=''
    _needs_restore.update(s.as_pointer() for s in bpy.data.scenes if s.get('ballflow_ready'))
    _prune()
    tick(bpy.context.scene)
def _timer():
    c=bpy.context
    if not _lock and not _undoing and not _rendering:
        _prune()
        if c.scene and c.scene.get('ballflow_ready') and not (c.screen and c.screen.is_animation_playing) and realtime(c.scene):tick(c.scene,True)
    return .035

def stage(s,context,demo,solo=None,bowl_ready=False):
    global _lock
    if s.get('ballflow_ready'):raise RuntimeError('本场景已包含 Flow')
    _lock=True
    try:
        s.unit_settings.system='METRIC';s.unit_settings.scale_length=.001;s.unit_settings.length_unit='MILLIMETERS'
        s.render.fps=24;s.render.fps_base=1.;s.sync_mode='NONE';s.frame_start=1;s.frame_end=(STEPS if solo else STEPS*len(REEL)) if demo else 480;s.frame_set(1)
        prop(s,'flow_mu',.93,0.,MU_MAX,'相对黏度，越高越不易流动；最高档可超过 1.0');prop(s,'flow_stick',.77,0.,1.,'手上黏附及物体残留');prop(s,'flow_yield',.83,0.,1.,'屈服阈值：停流后保留轮廓，独立于黏度')
        prop(s,'flow_density',1.32,.5,2.2,'密度 g/mL。同体积下改变动量、积液重量、沿面流动和离手滴落，不改变自由落体加速度')
        prop(s,'flow_string',.38,0.,1.,'拉丝性：控制抬手后液桥的伸长量、变细和断裂；0 不拉丝')
        prop(s,'flow_gravity',9.81,0.,25.,'向下的重力加速度，m/s²。影响飞行、落点、流挂和离手滴落')
        prop(s,'flow_splash',1.65,0.,3.,'离开管口和撞击表面的喷溅强度，0 只保留主流')
        prop(s,'flow_speed',1.,.1,1.,'模拟时间倍率，降低可慢看飞溅，单位时间挤出的量也相应减少')
        prop(s,'ball_soft',.78,0.,1.,'0 锁定为硬球，1 最软；同时响应指压、液重与冲击')
        prop(s,'ball_damp',.33,.14,1.,'越高回弹越平稳，越低余振越明显')
        prop(s,'ball_kick',1.10,0.,2.,'按实际撞击位置、液量与速度传递给球面的动量')
        prop(s,'ball_load',1.00,0.,2.,'积液重量带来的持续形变，随重力和液体分布改变')
        prop(s,'ball_round',.90,0.,1.,'边缘平滑只影响显示，不改变模拟液量')
        s['flow_external']=False
        s['flow_enabled']=True;s['flow_demo']=demo;s['flow_live']=not demo;s['flow_label']='蜂蜜';s['flow_style']=3;s['flow_solo']=-1 if not solo else int(solo[0]);s['flow_prewet']=1 if (demo and (int(solo[0]) if solo else int(s.get('flow_compare',-1))) in (1,2,4)) else 0;preset(s,3)
        s['flow_start']=s.frame_start
        receiver(s);t=tube(s);w=hand(s,context);w.location=(7,-306,215);t.location=(-32,-5,193);cam=object_for(s,'camera','Flow / Fixed',bpy.data.cameras.new('Flow / Fixed'))
        cam.data.type='ORTHO';cam.data.ortho_scale=306;cam.data.clip_end=3000;v=Vector((-.95,.63,.67));cam.location=Vector((0,0,115))+v.normalized()*740;cam.rotation_euler=(-v).to_track_quat('-Z','Y').to_euler();s.camera=cam;cam.data.passepartout_alpha=.25
        setup_fluid(s)
        if demo:animate(s,t,w,solo)
        for a in context.screen.areas if context.screen else []:
            if a.type=='VIEW_3D':
                sp=a.spaces.active;sp.shading.type='MATERIAL';sp.shading.studio_light='studio.exr';sp.shading.color_type='MATERIAL';sp.shading.show_specular_highlight=True;sp.shading.show_cavity=False;sp.shading.show_object_outline=False;sp.shading.cavity_type='WORLD';sp.shading.curvature_ridge_factor=.65;sp.shading.curvature_valley_factor=.85
                sp.overlay.show_floor=False;sp.overlay.show_axis_x=False;sp.overlay.show_axis_y=False;sp.overlay.show_cursor=False;sp.overlay.show_extras=False;sp.overlay.show_text=False;sp.overlay.show_relationship_lines=False;sp.overlay.show_outline_selected=False;sp.camera=cam;sp.region_3d.view_perspective='CAMERA';sp.region_3d.view_camera_zoom=20;sp.region_3d.view_camera_offset=(.055,0.);sp.show_region_ui=True
        s['ballflow_ready']=True;s.frame_set(1);context.view_layer.update();context.view_layer.objects.active=t;t.select_set(True)
    finally:_lock=False
    if not bowl_ready:return reset(s)

def capture_receiver(context,ob):
    s=context.scene;dg=context.evaluated_depsgraph_get();ev=ob.evaluated_get(dg);d=ev.data;M=np.array(ev.matrix_world);coords=getpts(d)@M[:3,:3].T+M[:3,3];d.calc_loop_triangles()
    tris=np.empty(len(d.loop_triangles)*3,dtype='i');d.loop_triangles.foreach_get('vertices',tris);tree=BVHTree.FromPolygons(coords.tolist(),tris.reshape(-1,3).tolist(),all_triangles=True)
    height=np.full(X.size,-10000.,np.float32)
    for k,(x,y,_) in enumerate(GRID):
        p,n,_,_=tree.ray_cast((float(x),float(y),250.),(0,0,-1),248.)
        if p is not None:height[k]=p.z
    if (height>0).sum()<100:raise ValueError('物体需覆盖工作区 XY，且位于 Z 2–250 mm')
    o=roles(s);write_support(o,height);o['ball'].hide_viewport=o['ball'].hide_render=True
    switch_receiver(s,o,external=True);reset(s)

BOWL_PREFILL=600000.
BOWL_POUR=(600000.,600000.,600000.,600000.,600000.,600000.)
def vessel_loose(volume):
    # Free-surface height of a settled pool of `volume` mm3 in the bowl cavity.
    R,H,zb=BOWL_R,BOWL_DEPTH,BOWL_FOOT
    pts,zrim,rtop=bowl_profile();rs=(R*R+H*H)/(2*H)
    zin=lambda r:zb+rs-np.sqrt(np.maximum(0.,rs*rs-r*r))
    n=int(R)+1;g=np.arange(-n,n+1,dtype=float);gx,gy=np.meshgrid(g,g);m=np.hypot(gx,gy)<=R
    bed=zin(np.hypot(gx,gy));lo,hi=zb,zrim
    for _ in range(40):
        mid=(lo+hi)*.5
        if float(np.maximum(0.,mid-bed)[m].sum())<volume:lo=mid
        else:hi=mid
    return hi
# Per-shot (frames 1..144) input keys. Only the wrist, the bowl and the hand
# sliders are keyed; the fingers and liquid remain live solver outputs.
BOWL_MARKERS=(
 ((1,'碗中盛满液体'),(14,'食指伸入碗中'),(26,'画圈搅动  ·  液体绕流'),(128,'抬起手指'),(144,'液面回落')),
 ((1,'掌心翻上  ·  杯状收拢'),(10,'手掌沉入液体'),(62,'托起一捧水'),(100,'松开杯形  ·  水从指间落回'),(130,'手掌抬高')),
 ((1,'碗中盛满液体'),(9,'倾斜碗口  ·  液体涌向低侧'),(40,'越过碗沿  ·  落到软球上'),(90,'沿球面铺展')))
def bowl_stir_keys(s,L,rx,open_):
    # Circular stirring path in bowl XY. The wrist offset is the solved
    # fingertip position for this pose, so the fingertip follows the circle.
    v0=_states.get(s.as_pointer());B=vec(Euler((math.radians(rx),0.,0.)).to_matrix())
    if v0 is not None:
        q=finger_xyz(v0.rest_parts[0],np.zeros(3),B,-v0.relaxed(0,open_),0.)
        off=q[int(np.argmin(q[:,2]))]
    else:off=np.array([-36.8,117.2,-120.2])
    keys=[(1,0.,0.,L+40.),(14,0.,24.,L-7.)]
    for k in range(0,37):
        u=k/36.;ang=math.radians(90)+u*math.tau*2.25
        keys.append((14+int(round(u*106)),24.*math.cos(ang),24.*math.sin(ang),L-7.+1.2*math.sin(u*math.tau*3)))
    keys+=[(130,0.,24.,L+6.),(144,0.,14.,L+44.)]
    return [(f,tx-off[0],ty-off[1],tz-off[2],rx,0.,0.) for f,tx,ty,tz in keys]
def bowl_keys(kind,prefill):
    if kind==0:
        L=vessel_loose(prefill)
        return dict(open=0.,force=.82,soft=.88,cup=[(1,0.),(144,0.)],wrist=None,L=L,rx=-30.)
    if kind==1:
        L=vessel_loose(prefill)
        return dict(open=1.,force=.12,soft=.45,cup=[(1,0.),(4,.55),(9,1.),(100,1.),(110,0.),(144,0.)],
            wrist=[(1,0.,40.,128.,96.,0.,0.),(6,0.,40.,122.,146.,0.,0.),(10,0.,40.,112.,180.,0.,0.),
                   (32,0.,40.,-10.,180.,0.,0.),(62,0.,40.,-10.,180.,0.,0.),
                   (100,0.,40.,112.,180.,0.,0.),(112,0.,40.,118.,180.,0.,0.),
                   (130,0.,40.,150.,180.,0.,0.),(144,0.,40.,164.,180.,0.,0.)],L=L)
    return dict(open=0.,force=.82,soft=.88,cup=[(1,0.),(144,0.)],
        wrist=[(1,320.,260.,290.,0.,0.,0.),(144,320.,260.,290.,0.,0.,0.)],
        bowl=[(1,111.,0.,236.,0.),(10,111.,0.,236.,0.),(40,111.,0.,234.,-84.),(144,111.,0.,234.,-84.)])
def animate_bowl(s,t,w,bowl_ob,kind):
    objs=[(s,'01 | 六种液体'),(w,'02 | 手腕')]
    if kind==2:objs.append((bowl_ob,'03 | 碗'))
    acts={}
    for obj,label in objs:
        act=bpy.data.actions.new('Flow / '+label);ad=obj.animation_data_create();slot=act.slots.new(id_type=obj.id_type,name='Flow');ad.action=act;ad.action_slot=slot;acts[obj]=act
    prefill=float(s.get('flow_prefill',0.))
    for j in range(6):
        start=j*STEPS;preset(s,j)
        for key in LIQUID_INPUTS:s.keyframe_insert(data_path='["'+key+'"]',frame=start+1)
        s['flow_speed']=1.;s.keyframe_insert(data_path='["flow_speed"]',frame=start+1)
        s.timeline_markers.new(STYLES[j][0]+' / '+BOWL_GESTURES[kind],frame=start+1)
        for f,tag in BOWL_MARKERS[kind]:s.timeline_markers.new(tag,frame=start+f)
        pr=bowl_keys(kind,prefill)
        if kind==2:
            s['flow_pour_volume']=float(BOWL_POUR[j])
            for f,x,y,z,ang in pr['bowl']:
                bowl_ob.location=(x,y,z);bowl_ob.rotation_euler=(0.,math.radians(ang),0.)
                bowl_ob.keyframe_insert('location',frame=start+f);bowl_ob.keyframe_insert('rotation_euler',frame=start+f)
            w['open']=0.;w['force']=.82;w['pad_soft']=.88;w['grip']=0.;w['cup']=0.
            keys=pr['wrist']
        else:
            w['open']=float(pr['open']);w['force']=float(pr['force']);w['pad_soft']=float(pr['soft']);w['grip']=0.
            for f,v in pr['cup']:w['cup']=float(v);w.keyframe_insert('["cup"]',frame=start+f)
            keys=pr['wrist'] if kind==1 else bowl_stir_keys(s,pr['L'],pr['rx'],pr['open'])
        for k in ('open','force','pad_soft','grip','cup'):w.keyframe_insert('["'+k+'"]',frame=start+1)
        for f,x,y,z,rx,ry,rz in keys:
            w.location=(x,y,z);w.rotation_euler=tuple(math.radians(k) for k in (rx,ry,rz))
            w.keyframe_insert('location',frame=start+f);w.keyframe_insert('rotation_euler',frame=start+f)
        t.location=TUBE_PARK;t.rotation_euler=(0.,0.,0.);t['pressure']=0.
        t.keyframe_insert('location',frame=start+1);t.keyframe_insert('rotation_euler',frame=start+1);t.keyframe_insert('["pressure"]',frame=start+1)
    for obj in acts:
        for fc in obj.animation_data.action.fcurves:
            for k in fc.keyframe_points:
                k.interpolation='CONSTANT' if obj==s else 'BEZIER';k.handle_left_type=k.handle_right_type='AUTO_CLAMPED'
            fc.auto_smoothing='NONE';fc.update()
    return keys
def stage_bowl(s,context,kind):
    stage(s,context,False,bowl_ready=True)
    o=roles(s);bowl_ob=bowl(s);o['bowl']=bowl_ob
    if kind==2:
        s['flow_pour_volume']=float(BOWL_POUR[0]);s['flow_pour']=True;s['flow_prefill']=0.
        bowl_ob.location=(111.,0.,236.);bowl_ob.rotation_euler=(0.,math.radians(-84),0.)
    else:
        s['flow_prefill']=BOWL_PREFILL;s['flow_vessel']=1
        bowl_ob.location=(0.,0.,0.);bowl_ob.rotation_euler=(0.,0.,0.);setup_bowl(s,o)
    s['flow_demo']=True;s['flow_live']=False;s['flow_bowl_kind']=int(kind);s['flow_compare']=4+int(kind)
    s.frame_start=1;s.frame_end=STEPS*6;s['pulse_period']=STEPS
    cam=s.camera;cam.data.type='ORTHO';cam.data.ortho_scale=(430. if kind==0 else 455. if kind==1 else 410.);cam.data.clip_end=3000
    look=(0.,0.,118.) if kind==0 else (0.,0.,132.) if kind==1 else (10.,0.,150.)
    v=Vector((-.92,.60,.62));cam.location=Vector(look)+v.normalized()*760;cam.rotation_euler=(-v).to_track_quat('-Z','Y').to_euler();cam.data.passepartout_alpha=.25
    t=o['tube'];w=o['wrist'];t['pressure']=0.
    # A first silent tick lets the finger solver produce the rest tip offsets.
    s.frame_set(1);context.view_layer.update()
    animate_bowl(s,t,w,bowl_ob,kind)
    s.frame_set(1);context.view_layer.update();reset(s);return s
def stage_bowl_manual(s,context):
    # Interactive bowl bench: the pool is pre-filled and the wrist/bowl are
    # free controls. Dragging the wrist, changing sliders or cup stirs, scoops
    # and pours in real time; keyframes may be recorded on inputs.
    stage(s,context,False,bowl_ready=True)
    o=roles(s);bowl_ob=bowl(s);o['bowl']=bowl_ob
    preset(s,WATER)
    s['flow_prefill']=BOWL_PREFILL;s['flow_vessel']=1;s['flow_bowl_kind']=0;s['flow_compare']=-1
    bowl_ob.location=(0.,0.,0.);bowl_ob.rotation_euler=(0.,0.,0.);setup_bowl(s,o)
    s.frame_end=480;s['flow_demo']=False;s['flow_live']=True
    cam=s.camera;cam.data.type='ORTHO';cam.data.ortho_scale=430.;cam.data.clip_end=3000
    v=Vector((-.92,.60,.62));cam.location=Vector((0.,0.,118.))+v.normalized()*760;cam.rotation_euler=(-v).to_track_quat('-Z','Y').to_euler();cam.data.passepartout_alpha=.25
    t=o['tube'];w=o['wrist'];t.location=TUBE_PARK;t['pressure']=0.;t['rate']=16.;t['bore']=10.
    w.location=(-20.,-117.,160.);w.rotation_euler=(math.radians(-30.),0.,0.);w['open']=0.;w['force']=.82;w['pad_soft']=.88;w['grip']=0.;w['cup']=0.
    s.frame_set(1);context.view_layer.update();reset(s);return s

_FIELDS=(*LIQUID_INPUTS,'flow_gravity','flow_splash','flow_speed',
         'ball_soft','ball_kick','ball_load','ball_damp','ball_round')
_CONTROL_FIELDS={'wrist':('force','open','pad_soft','grip','cup'),
                 'tube':('pressure','rate','bore'),'bowl':()}

def input_paths(s,o):
    yield s,tuple('["'+key+'"]' for key in _FIELDS)
    for role,keys in _CONTROL_FIELDS.items():
        if role not in o or (role=='bowl' and not (s.get('flow_vessel') or s.get('flow_pour'))):continue
        ob=o[role]
        if ob.rotation_mode not in ('XYZ','XZY','YXZ','YZX','ZXY','ZYX'):
            raise ValueError('输入控制器需使用欧拉角旋转')
        yield ob,('location','rotation_euler',*('["'+k+'"]' for k in keys))

def record_inputs(s,o):
    channels=tuple(input_paths(s,o))
    ok=True
    for ob,paths in channels:
        for path in paths:
            if not ob.keyframe_insert(data_path=path,frame=s.frame_current):ok=False
    return ok
class TFB_OT_create(bpy.types.Operator):
    bl_idname='flowball.create';bl_label='新建独立实验场景';bl_options={'REGISTER','UNDO'}
    demo:bpy.props.BoolProperty(default=False)
    compare:bpy.props.IntProperty(default=-1,min=-1,max=6)
    bowl:bpy.props.BoolProperty(default=False)
    @classmethod
    def poll(cls,context):
        return context.window is not None and context.mode=='OBJECT'
    def execute(self,context):
        if self.bowl:
            s=bpy.data.scenes.new('Flow Ball / 碗 · 手动');context.window.scene=s
            stage_bowl_manual(s,context);return {'FINISHED'}
        if self.compare>=4:
            kind=self.compare-4
            s=bpy.data.scenes.new('Flow Ball / 六种 / '+BOWL_GESTURES[kind]);context.window.scene=s
            stage_bowl(s,context,kind);return {'FINISHED'}
        label=('六种 / '+GESTURES[self.compare]) if self.compare>=0 else ('对比' if self.demo else '手动')
        s=bpy.data.scenes.new('Flow Ball / '+label);context.window.scene=s;s['flow_compare']=self.compare
        stage(s,context,self.demo or self.compare>=0);return {'FINISHED'}
class TFB_OT_action(bpy.types.Operator):
    bl_idname='flowball.action';bl_label='Flow 操作';bl_options={'UNDO'}
    code:bpy.props.StringProperty()
    @classmethod
    def poll(cls,context):
        s=getattr(context,'scene',None)
        if not s or not s.get('ballflow_ready') or context.mode!='OBJECT':return False
        return all(k in roles(s) for k in ('wrist','rig','tube','hand','support','film','ball'))
    def execute(self,context):
        s=context.scene;o=roles(s);k=self.code
        if k in ('tube','wrist'):
            for ob in context.selected_objects:ob.select_set(False)
            context.view_layer.objects.active=o[k];o[k].select_set(True)
        elif k=='place' and not s.get('flow_demo'):
            # Reposition only the two user controls. No keys or direct bone edits.
            t=o['tube'];w=o['wrist'];t['pressure']=0.;t.location=(112,78,253);t.update_tag()
            v=_states.get(s.as_pointer());x,y=-20.,-12.
            if v and v.h.max()>.1:
                j,i=np.unravel_index(soften(v.h).argmax(),v.h.shape)
                x,y=float(X[j,i]),float(Y[j,i])
            w.location=(x+34.,y-161.,226.);w['open']=0.;w.rotation_euler=(0.,0.,0.);w.update_tag()
            for ob in context.selected_objects:ob.select_set(False)
            context.view_layer.objects.active=w;w.select_set(True)
        elif k=='palm' and not s.get('flow_demo'):
            t=o['tube'];w=o['wrist'];t['pressure']=0.;t.location=(112,78,253);t.update_tag()
            w.location=(0,-66,210);w.rotation_euler=(0.,0.,0.);w['open']=1.;w.update_tag()
            for ob in context.selected_objects:ob.select_set(False)
            context.view_layer.objects.active=w;w.select_set(True)
        elif k in ('poke','pat','rub') and not s.get('flow_demo'):
            j={'poke':1,'pat':4,'rub':2}[k]
            options={key:s[key] for key in (*LIQUID_INPUTS,'ball_soft','ball_kick','ball_load','ball_damp','ball_round','flow_gravity','flow_splash')}
            target=bpy.data.scenes.new('Flow Ball / '+STYLES[int(s['flow_style'])][0]+' / '+GESTURES[j]);context.window.scene=target
            stage(target,context,True,(j,options))
            controls=roles(target)
            for role,keys in (('tube',('rate','bore')),):
                for key in keys:controls[role][key]=o[role][key]
                controls[role].update_tag()
            reset(target);return {'FINISHED'}
        elif k=='home' and not s.get('flow_demo'):
            t=o['tube'];w=o['wrist'];t['pressure']=0.;w.location=(7,-306,215);w.update_tag()
            t.location=(-32,-5,193);t.rotation_euler=tuple(map(math.radians,(-14,-29,-5)));t.update_tag()
        elif k in ('reset','clear','rebuild'):
            if k=='clear' and s.get('flow_demo'):return {'CANCELLED'}
            if k!='rebuild':
                s['flow_empty']=bool(k=='clear')
                if not s.get('flow_demo'):o['tube']['pressure']=0.;o['tube'].update_tag()
                reset(s)
            else:rebuild(s)
        elif k=='pause':s['flow_enabled']=not s['flow_enabled']
        elif k=='pulse':
            if not s['flow_enabled'] or not realtime(s):return {'CANCELLED'}
            state=tick(s)
            if not state:return {'CANCELLED'}
            state.pulse=.21;state.jet.shock=1.;state.last=time.perf_counter()
            o['tube']['pressure']=1.;o['tube'].update_tag()
        elif k=='clock':
            v=_states.get(s.as_pointer())
            if v and v.pulse:v.pulse=0.;o['tube']['pressure']=0.;o['tube'].update_tag()
            s['flow_live']=not s['flow_live']
        elif k=='rig':
            if context.area and context.area.type=='VIEW_3D':
                overlay=context.area.spaces.active.overlay;overlay.show_overlays=True;overlay.show_bones=True
            for b in o['rig'].data.bones:
                if b.name!='Palm.R':b.hide=not b.hide
        elif k=='manual':
            # Do not remove an animator's actions: create a separate manual scene instead.
            return bpy.ops.flowball.create(demo=False)
        elif k=='restore':
            write_support(o,np.where(BALL_OK,SPHERE,-10000.))
            o['ball'].hide_viewport=o['ball'].hide_render=False
            switch_receiver(s,o,external=False);reset(s)
        elif k=='block' and not s.get('flow_demo'):
            ob=context.active_object
            if not ob or ob.type!='MESH' or ob.get('flow_role') or not len(ob.data.polygons):
                self.report({'WARNING'},'请先选中一个独立的实体网格');return {'CANCELLED'}
            s['flow_obstacle']=ob;s.update_tag()
            v=_states.get(s.as_pointer())
            if v:v.block_key=();v.sig=None
        elif k=='unblock' and 'flow_obstacle' in s:
            del s['flow_obstacle'];s.update_tag()
        elif k=='sample':
            ob=context.active_object
            if not ob or ob.type!='MESH' or ob.get('flow_role'):self.report({'WARNING'},'选择独立的静态网格');return {'CANCELLED'}
            try:capture_receiver(context,ob)
            except ValueError as exc:self.report({'WARNING'},str(exc));return {'CANCELLED'}
        elif k=='record':
            if s.get('flow_demo'):
                self.report({'WARNING'},'请在手动场景中记录输入');return {'CANCELLED'}
            if not record_inputs(s,o):
                self.report({'WARNING'},'部分输入被锁定或无法插帧，请检查动作通道');return {'CANCELLED'}
        elif k=='stop':o['tube']['pressure']=0.;o['tube'].update_tag()
        elif k=='on':o['tube']['pressure']=.78;o['tube'].update_tag()
        elif k.isdigit() and int(k)<len(STYLES):preset(s,int(k));s.update_tag()
        else:
            self.report({'WARNING'},'此操作不适用于当前场景');return {'CANCELLED'}
        tick(s)
        if _errors.get(s.as_pointer()):
            self.report({'WARNING'},_errors[s.as_pointer()]);return {'CANCELLED'}
        return {'FINISHED'}

BOWL_GESTURES=('碗内搅动','翻掌捞水','倾碗倒球')
def bowl_phase(kind,i):
    if kind==0:
        if i<14:return '食指伸入碗中'
        if i<123:return '手指在碗内搅动  ·  液体绕流'
        return '抬起手指  ·  液面回落'
    if kind==1:
        if i<11:return '掌心翻上  ·  杯状收拢'
        if i<35:return '手掌沉入液体'
        if i<63:return '掌心托起一捧水'
        if i<104:return '翻掌升起  ·  水留在掌心'
        if i<114:return '松开杯形  ·  水从指间落回'
        return '手掌抬高  ·  落水回碗'
    if i<9:return '碗中盛满液体'
    if i<40:return '倾斜碗口  ·  液体涌向低侧'
    if i<168:return '液体越过碗沿  ·  落到软球上铺展'
    return '球面残液'
def button(row,code,label):row.operator('flowball.action',text=label).code=code
def slider(l,ob,k,text):l.prop(ob,'["'+k+'"]',text=text,slider=True)
class TFB_PT_main(bpy.types.Panel):
    bl_idname='TFB_PT_touchlab';bl_label='Flow  1.12  /  碗内搅动 · 翻掌捞水 · 倾碗倒球';bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='Flow Ball'
    def draw(self,context):
        l=self.layout;s=context.scene
        ready=s.get('ballflow_ready')
        if not ready:l.operator('flowball.create',text='新建软球实验台').demo=False
        if not ready or not s.get('flow_demo') or s.get('flow_compare',-1)>=0:
            l.operator('flowball.create',text='六色液体 · 六段斜喷').demo=True
        row=l.row(align=True)
        for name,k in (('六液斜喷',0),('掌心接水',3),('六液戳压',1),('六液握揉',2)):
            row.operator('flowball.create',text=name).compare=k
        row=l.row(align=True)
        for name,k in (('碗内搅动',4),('翻掌捞水',5),('倾碗倒球',6)):
            row.operator('flowball.create',text=name).compare=k
        l.operator('flowball.create',text='碗 · 手动实时实验台').bowl=True
        if not ready:return
        if s.as_pointer() in _errors:l.label(text=_errors[s.as_pointer()][:70],icon='ERROR')
        o=roles(s);t=o.get('tube');w=o.get('wrist');v=_states.get(s.as_pointer());demo=s.get('flow_demo')
        if not t or not w:return
        if demo:
            period=max(1,int(s.get('pulse_period',STEPS)))
            i=min(len(REEL)-1,max(0,(s.frame_current-1)//period));solo=s['flow_solo']
            act=sequence(s)[i][1] if solo<0 else solo
            label=STYLES[int(s['flow_style'])][0]
            l.label(text=(('%02d / 06   '%(i+1)) if solo<0 else '')+label+'  ·  '+BOWL_GESTURES[int(s['flow_bowl_kind'])] if 'flow_bowl_kind' in s else (('%02d / 06   '%(i+1)) if solo<0 else '')+label+'  ·  '+s.get('pulse_name',GESTURES[act]),icon='MOD_FLUIDSIM')
            button(l,'manual','另建软球手动场景')
        else:l.label(text='手动实验  /  '+('实时' if realtime(s) else '跟随时间轴'),icon='MOD_FLUIDSIM')
        if not demo:
            for group in ((WATER,),(0,1,2),(3,4,5)):
                row=l.row(align=True)
                for i in group:
                    op=row.operator('flowball.action',text=STYLES[i][0],depress=s['flow_style']==i and all(abs(s[k]-v0)<1.e-5 for k,v0 in zip(RHEOLOGY,STYLES[i][1:])))
                    op.code=str(i)
            row=l.row(align=True)
            for code,label in zip(('poke','pat','rub'),('另建戳起','另建拍打','另建揉动')):button(row,code,label)
        else:
            local=(s.frame_current-1)%STEPS+1
            if 'pulse_name' in s:
                l.label(text='握紧出液' if roles(s)['tube']['pressure']>.001 else '松开停流')
                l.label(text=bowl_phase(int(s['flow_bowl_kind']),local) if 'flow_bowl_kind' in s else (('单掌拍下' if local<70 else '抬手回弹') if act==4 else phase(act,local)))
        box=l.box();slider(box,s,'flow_mu','黏度');slider(box,s,'flow_density','密度 g/mL');slider(box,s,'flow_yield','保形阈值');slider(box,s,'flow_stick','附着');slider(box,s,'flow_string','拉丝性')
        box=l.box();slider(box,s,'flow_gravity','重力 m/s²');slider(box,s,'flow_splash','喷溅强度');slider(box,s,'flow_speed','时间倍率')
        box=l.box();slider(box,s,'ball_round','液缘平滑')
        if not s.get('flow_external'):
            slider(box,s,'ball_soft','球体柔软度');slider(box,s,'ball_kick','液滴冲击');slider(box,s,'ball_load','积液负重');slider(box,s,'ball_damp','回弹阻尼')
            if v and v.soft:
                if v.pour_active:box.label(text=f'碗中 {v.pour_total/1000.:.2f} mL  ·  已倒出 {v.pour_out/1000.:.2f} mL',icon='MOD_FLUIDSIM')
                box.label(text=('手球联动中' if s['flow_enabled'] else '已暂停求解')+f'  ·  下陷 {v.soft.peak:.1f} mm',icon='MOD_SOFT' if s['flow_enabled'] else 'PAUSE')
                box.label(text=('掌心贴合' if v.palm_gap<.85 else ('掌心隔液' if v.palm_wet else '掌心离开'))+f'  ·  承压 {v.touch_count} 指')
                if v.wet_area or v.bridges or v.held.sum()>.25:
                    box.label(text=f'夹层 {v.wet_mm:.2f} mm  ·  液丝 {v.thread_mm:.1f} mm')
                    box.label(text=f'随手 {v.held.sum()/1000.:.3f} mL  ·  拖曳 {v.traction:.2f}')
                else:box.label(text=f'局部贴合 {v.fit_mm:.2f} mm  ·  接触点 {v.patch_size}')
                if v.hand_up:box.label(text=f'掌上 {v.basin/1000.:.2f} mL  ·  指缝流出 {v.gap_vol.sum()/1000.:.2f} mL')
                else:box.label(text=f'掌心挤移累计 {v.palm_work/1000:.2f} mL')
                if v.vessel:box.label(text=f'碗内 {v.h.sum()/1000.:.2f} mL  ·  捞起 {v.basin_in/1000.:.2f} mL')
                if v.slap_drops:box.label(text=f'拍起飞滴 {v.slap_drops}  ·  掌心带料 {v.held[5]/1000.:.3f} mL')
        box=l.box();button(box,'tube','选择软管  /  管口');slider(box,t,'pressure','挤压力');slider(box,t,'rate','流量 mL/s');slider(box,t,'bore','口径 mm')
        if not demo:
            row=box.row(align=True);button(row,'on','挤出');button(row,'stop','停止')
            if realtime(s) and s['flow_enabled']:button(box,'pulse','急挤一次  /  喷溅')
        box=l.box();button(box,'wrist','选择手腕')
        if not demo:
            row=box.row(align=True);button(row,'place','单指就位');button(row,'palm','掌心就位');button(row,'home','管口归位')
            box.prop(w,'location',index=2,text='手腕高度')
        slider(box,w,'force','按压力');slider(box,w,'pad_soft','指腹与掌心柔软度');slider(box,w,'grip','握揉收紧');slider(box,w,'cup','掌心收拢杯状');slider(box,w,'open','单指 → 四指')
        if v:
            box=l.box()
            box.label(text=f'总量含预填 {v.total/1000.:.2f} mL  ·  离场 {v.out/1000.:.2f} mL')
            if v.vessel:
                box.label(text=f'碗内 {v.h.sum()/1000.:.2f} mL  ·  累计越沿 {v.pool_spill/1000.:.2f} mL')
            else:
                if v.pour_active:box.label(text=f'碗内 {v.pour_total/1000.:.2f} mL')
                box.label(text=f'接收面 {v.h.sum()/1000.:.2f} mL  ·  侧面 {v.wrap.sum()/1000.:.2f} mL')
            box.label(text=f'掌心 {v.basin/1000.:.3f} mL  ·  手部附着 {v.held.sum()/1000.:.3f} mL')
            box.label(text=f'空中 {v.jet.volume/1000.:.3f} mL  ·  飞滴 {v.jet.nfree}')
            box.label(text=f'液丝 {v.bridges}    长 {v.thread_mm:.1f} mm   ·   断开 {v.ruptures}')
            if not v.aim and t['pressure']>0:box.label(text='请把管口朝向接收面',icon='INFO')
        row=l.row(align=True)
        if not demo:button(row,'clear','清空液体')
        if demo or s.get('flow_vessel'):button(row,'reset','恢复预填' if not demo else '重置当前帧')
        button(row,'pause','暂停求解' if s['flow_enabled'] else '恢复求解')
        button(l,'rebuild','从起点重算至当前帧')
        if not demo:
            button(l,'clock','改用时间轴计时' if realtime(s) else '改用实时计时')
            button(l,'record','记录输入关键帧')
            box=l.box();button(box,'block','选中网格作排液碰撞体')
            if s.get('flow_obstacle'):
                box.label(text=s['flow_obstacle'].name,icon='MESH_CUBE');button(box,'unblock','解除排液碰撞体')
            button(l,'sample','采样静态物体上表面')
            if s.get('flow_external'):button(l,'restore','恢复软球')
        button(l,'rig','显示 / 隐藏指骨')
        l.label(text='保存工程会写入当前模拟状态')
        if not demo:l.label(text='跨帧重算仅重放已插帧的输入')

_classes=(TFB_OT_create,TFB_OT_action,TFB_PT_main)
_hooks=(('load_post',_forget),('save_pre',_save),('undo_pre',_undo_pre),('redo_pre',_undo_pre),
        ('undo_post',_undo_post),('redo_post',_undo_post),('frame_change_post',_frame),
        ('depsgraph_update_post',_graph),('render_init',_render_init),('frame_change_pre',_before_frame),
        ('render_complete',_render_end),('render_cancel',_render_end))
def register():
    tag='TouchLabFlowBallV14';old=bpy.app.driver_namespace.get(tag)
    if old and old!=unregister:old()
    if getattr(bpy.types,'TFB_PT_touchlab',None):return
    for cls in _classes:bpy.utils.register_class(cls)
    for name,f in _hooks:
        h=getattr(bpy.app.handlers,name)
        if f not in h:h.append(f)
    if not bpy.app.background and not bpy.app.timers.is_registered(_timer):bpy.app.timers.register(_timer,first_interval=.15,persistent=True)
    bpy.app.driver_namespace[tag]=unregister
    # Blender restricts scene access while enabling a legacy add-on from Preferences.
    tick(getattr(bpy.context,'scene',None))
def unregister():
    _save()
    if bpy.app.timers.is_registered(_timer):bpy.app.timers.unregister(_timer)
    for name,f in _hooks:
        h=getattr(bpy.app.handlers,name)
        if f in h:h.remove(f)
    for cls in reversed(_classes):
        if cls.is_registered:bpy.utils.unregister_class(cls)
    _forget()
    if bpy.app.driver_namespace.get('TouchLabFlowBallV14')==unregister:bpy.app.driver_namespace.pop('TouchLabFlowBallV14')
if __name__=='__main__':register()
