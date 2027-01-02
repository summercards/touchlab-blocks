"""Milk jet and discrete parcels moving against two changing inner surfaces."""
import math,bpy
import numpy as np
from . import touchlab_flow_ball as f
SOURCE=np.array([-59.,0.,239.])
JET=np.array([585.,0.,-735.])
FLOOR=75.
def obj(s,name,role,mat):
    o=bpy.data.objects.new(name,bpy.data.meshes.new(name));o['gap_role']=role
    o.data.materials.append(mat);s.collection.objects.link(o);o.hide_select=True
    return o

def setup(s):
    mat=bpy.data.materials.new('Flow / 牛奶 · 中缝')
    mat.use_nodes=True;mat.diffuse_color=(*f.FLOW_COLORS[4],1.)
    bs=next(x for x in mat.node_tree.nodes if x.type=='BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value=(*f.FLOW_COLORS[4],1.)
    bs.inputs['Roughness'].default_value=.22;bs.inputs['Coat Weight'].default_value=.23
    bs.inputs['Emission Color'].default_value=(.97,.95,.90,1.);bs.inputs['Emission Strength'].default_value=.31
    jet=obj(s,'Flow / 奶束','jet',mat)
    fluid=obj(s,'Flow / 牛奶','pool',mat)
    floor=obj(s,'Flow / 摊开液面','ground',mat)
    ng=bpy.data.node_groups.new('Flow / 牛奶液面','GeometryNodeTree')
    for io in ('INPUT','OUTPUT'):ng.interface.new_socket(name='Geometry',in_out=io,socket_type='NodeSocketGeometry')
    def node(name,x):
        a=ng.nodes.new(name);a.location=(x,0);return a
    inp=node('NodeGroupInput',-1020)
    point=node('GeometryNodeMeshToPoints',-800)
    vol=node('GeometryNodePointsToVolume',-570);vol.resolution_mode='VOXEL_SIZE'
    vol.inputs['Density'].default_value=1.;vol.inputs['Voxel Size'].default_value=1.35;vol.inputs['Radius'].default_value=5.0
    mesh=node('GeometryNodeVolumeToMesh',-340);mesh.inputs['Threshold'].default_value=.43
    shade=node('GeometryNodeSetShadeSmooth',-110)
    sm=node('GeometryNodeSetMaterial',100);sm.inputs['Material'].default_value=mat
    out=node('NodeGroupOutput',330)
    for a,b in zip((inp,point,vol,mesh,shade,sm),(point,vol,mesh,shade,sm,out)):
        ng.links.new(a.outputs[0],b.inputs[0])
    fluid.modifiers.new('牛奶液面','NODES').node_group=ng
    m=fluid.modifiers.new('表面张力','SMOOTH');m.factor=.8;m.iterations=6
    from mathutils import Vector
    d=Vector(JET).normalized()
    for i,(r,l,y,color) in enumerate([(5.,11.,5.,(.40,.62,.70)),(8.,23.,21.,(.035,.19,.21)),(8.6,2.,12.,(.80,.72,.48)),(8.8,2.,30.,(.80,.72,.48)),(6.,80.,70.,(.037,.105,.14))]):
        bpy.ops.mesh.primitive_cylinder_add(vertices=48,radius=r,depth=l,location=Vector(SOURCE)-d*y)
        ob=bpy.context.object;ob.rotation_euler=d.to_track_quat('Z','Y').to_euler();ob.name='Flow / 注奶管'
        mm=bpy.data.materials.new('Flow / 喷口');mm.diffuse_color=(*color,1.);mm.metallic=.43;mm.roughness=.28;ob.data.materials.append(mm)
        m=ob.modifiers.new('圆角','BEVEL');m.width=.48;m.segments=3
        ob.select_set(False)
class Surface:
    # Reconstruct the inward-facing boundary from the actual deformed
    # meridians, including the curved region where they meet the ground.
    def __init__(self,p,rot):
        self.rot=rot
        ring=p.reshape(194,256,3)[97:,-1::-1,:][:,127:,:]
        self.x=np.arange(-154,155,1.)
        self.z=ring[:,0,2]
        xx=self.x
        inner=np.empty((len(ring),len(xx)))
        for i,row in enumerate(ring):
            inner[i]=np.interp(xx,row[:,0],row[:,1],left=-130.,right=-130.)
        self.inner=inner
        # Invert each visible branch. Deep narrow openings are resolved
        # on the centre line so that a continuous seam can carry a stream.
        yy=np.arange(-108.,109.)
        self.roof=np.full((len(xx),len(yy)),75.)
        for i in range(154):
            for j in (154-i,155+i):
                y=inner[:,j];imax=int(np.argmax(y))
                if y[imax]<-100.:continue
                self.roof[j]=np.interp(yy,y[imax:][::-1],self.z[imax:][::-1],left=self.z[-1],right=75.)
        self.roof=np.maximum(self.roof,self.roof[::-1,::-1])
        self.roof[154]=np.maximum(self.roof[153],self.roof[155])
        self.roof[:,108]=np.where(inner.max(axis=0)>-.22,np.maximum(self.roof[:,107],self.roof[:,109]),75.)
    def height(self,xy):
        u=xy@self.rot.T
        x=np.clip(u[:,0]+154.,0.,307.99);y=np.clip(u[:,1]+108.,0.,215.99)
        i=x.astype(int);j=y.astype(int);a=x-i;b=y-j
        m=self.roof
        return np.where((np.abs(u[:,0])>153.)|(np.abs(u[:,1])>107.),75.,(m[i,j]*(1.-a)+m[i+1,j]*a)*(1.-b)+(m[i,j+1]*(1.-a)+m[i+1,j+1]*a)*b)
def pressure(p,v,dt,visc):
    # Compact particle-grid pressure projection with a trilinear kernel.
    # Use local bounds, retaining disconnected parcels between updates.
    if len(p)<2:return
    s=6.8
    cell=p/s
    lo=np.floor(cell.min(axis=0)).astype(int)-2
    cell-=lo
    base=cell.astype(int);a=cell-base
    sy,sz=base.max(axis=0)[1:]+4
    index=(base[:,0]*sy+base[:,1])*sz+base[:,2]
    offsets=np.array([0,sz*sy,sz,sz*sy+sz,1,sz*sy+1,sz+1,sz*sy+sz+1])
    idx=index[:,None]+offsets
    w=np.where(BITS[None,:,:],a[:,None,:],1.-a[:,None,:])
    weights=w[:,:,0]*w[:,:,1]*w[:,:,2]
    total=np.bincount(idx.ravel(),weights.ravel(),minlength=int(idx.max()+sz*sy+2))
    density=total[idx]
    ratio=np.clip((density-4.4)*.24,0.,3.)
    grad=SIGN[None,:,:]*weights[:,:,None]/np.maximum(.001,w)
    impulse=(grad*ratio[:,:,None]).sum(1)
    v-=impulse*dt*5200.
    for j in range(3):
        mean=np.bincount(idx.ravel(),(weights*v[:,j,None]).ravel())[idx]/np.maximum(density,1.e-7)
        v[:,j]+=np.minimum(.7,(18.+80.*visc)*dt)*((mean*weights).sum(1)-v[:,j])
BITS=np.array([[(i>>k)&1 for k in range(3)]for i in range(8)])
SIGN=2.*BITS-1.
class Pour:
    def __init__(self,s):
        self.o={o.get('gap_role'):o for o in s.objects if o.get('gap_role')}
        self.p=np.empty((0,3));self.v=self.p.copy()
        self.rng=np.random.default_rng(6005);self.air=[];self.rate=0.;self.near=0.;self.out=0.
        self.deposited=self.total=0.;self.mass=np.empty(0);self.last=0.;self.stats={}
        self.flash=0.;self.impact=None
    def advance(self,s,dt,p,rot,pump,draw):
        rate=pump*s['duo_rate']*1000.
        if not (rate or self.air or len(self.p)):
            if draw:self.publish()
            self.stats=dict(total=0.,near=0.,air=0.,floor=0.,lost=0.,count=0,impact=0.,error=0.)
            return 0.
        surf=Surface(p,rot);mu=s['duo_mu']
        g=s['flow_gravity']*1000.
        n=max(3,math.ceil(dt*144));h=dt/n
        self.impact=None;impact=0.
        # Ballistic flight retains separate emission times. The Flow strip
        # uses packet masses and velocities so its thickness follows discharge.
        nb=max(1,math.ceil(h*400));sub=h/nb
        for _ in range(n):
            added=[];speed=[];mass=[]
            for ii in range(nb):
                if rate>5.:
                    item=f.WaterPacket([SOURCE.copy(),JET.copy(),rate*sub,0,0.,0.])
                    item.dt=sub;item.source='gap'
                    self.air.append(item);self.total+=item[2]
                for a in self.air:
                    a[0]+=a[1]*sub;a[0][2]-=.5*g*sub*sub
                    a[1][2]-=g*sub;a[5]+=sub
                if not self.air:continue
                end=self.air[0][0]
                # The stream spans several mm even over a sub-cell slot.
                z=max(surf.height(end[:2]+PROBES))
                if end[2]<z+1.2:
                    a=self.air.pop(0);loc=a[0].copy();loc[2]=z+2.1
                    self.impact=loc.copy()
                    self.impact[2]-=1.6
                    impact+=a[2];self.deposited+=a[2]
                    loc[:2]+=self.rng.normal(0.,1.68,2)
                    vel=self.rng.normal(0.,98.,3)
                    vel[0]+=25.;vel[2]=abs(vel[2])*.77
                    if self.rng.random()<.06:vel+=np.array([110.,0.,315.])
                    added.append(loc);speed.append(vel);mass.append(a[2])
            if added:
                self.p=np.vstack((self.p,added));self.v=np.vstack((self.v,speed));self.mass=np.r_[self.mass,mass]
            if not len(self.p):continue
            x=self.p;v=self.v
            pressure(x,v,h,mu)
            v[:,2]-=g*h;v*=math.exp(-h*1.5)
            v[:]=np.clip(v,-710.,710.);x+=h*v
            xy=x[:,:2];bed=surf.height(xy)
            contact=x[:,2]<bed+1.72
            if contact.any():
                at=xy[contact]
                dx=surf.height(at+DELX)-surf.height(at-DELX)
                dy=surf.height(at+DELY)-surf.height(at-DELY)
                normal=np.column_stack((-dx,-dy,np.full(len(dx),5.)))
                normal/=np.maximum(.01,np.linalg.norm(normal,axis=1))[:,None]
                rise=bed[contact]+1.72-x[contact,2]
                vel=v[contact]
                vel-=np.minimum(0.,(normal*vel).sum(1))[:,None]*normal*1.035
                vel+=normal*np.clip((rise-1.)*25.,0.,180.)[:,None]
                vel*=np.where((bed[contact]>75.2)[:,None],.923,.836)
                v[contact]=vel
                x[contact,2]=bed[contact]+1.72
            kept=(np.abs(x[:,0])<211.)&(np.abs(x[:,1])<168.)
            if not kept.all():
                self.out+=float(self.mass[~kept].sum())
                self.p=x[kept];self.v=v[kept];self.mass=self.mass[kept]
        self.rate=rate
        if draw:self.publish()
        self.flash=max(min(1.,impact/280.),self.flash*math.exp(-dt*5.))
        air=sum(d[2] for d in self.air)
        near=(np.abs(self.p[:,0])<48.)&(np.abs(self.p[:,1])<22.)
        self.stats=dict(total=self.total*.001,near=float(self.mass[near].sum())*.001,air=air*.001,floor=float(self.mass[self.p[:,2]<78.6].sum())*.001,lost=self.out*.001,count=len(self.p),impact=impact*.001,error=abs(self.total-air-self.mass.sum()-self.out)*.001)
        return self.flash
    def publish(self):
        if not self.o:return
        data=self.o['pool'].data
        floor=self.p[:,2]<78.6
        liquid_floor(self.o['ground'].data,self.p[floor],self.mass[floor])
        free=self.p[~floor]
        if len(data.vertices)!=len(free):
            data.clear_geometry()
            if len(free):data.vertices.add(len(free))
        if len(free):data.vertices.foreach_set('co',np.ascontiguousarray(free,'f').ravel())
        data.update()
        me=self.o['jet'].data
        path=f.water_strip(self.air[::-1],SOURCE if self.rate>0 else None,self.impact) if self.air else None
        if path is None:
            if len(me.vertices):me.clear_geometry()
            return
        a=np.arange(len(path)).reshape(-1,f.WATER_N)
        b=np.roll(a,-1,axis=1)
        tri=np.vstack((np.column_stack([a[:-1].ravel(),b[:-1].ravel(),b[1:].ravel()]),np.column_stack([a[:-1].ravel(),b[1:].ravel(),a[1:].ravel()])))
        f.publish_triangles(me,path,tri)
PROBES=np.array([[0.,0.],[0.,1.8],[0.,-1.8]])
DELX=np.array([2.5,0.]);DELY=DELX[::-1]

def liquid_floor(me,pts,volume):
    # Reconstruct film height from the actual floor parcel volume.
    if not len(pts):
        if len(me.vertices):me.clear_geometry()
        return
    step=1.45
    low=np.floor(pts[:,:2].min(0)/step)-16
    uv=pts[:,:2]/step-low
    width,height=(np.ceil(uv.max(0)).astype(int)+18)
    bed=np.zeros((height,width))
    i,j=uv.astype(int).T;a,b=(uv-uv.astype(int)).T
    v=volume/(step*step)
    for ix,wx in ((i,1.-a),(i+1,a)):
        for jy,wy in ((j,1.-b),(j+1,b)):
            np.add.at(bed,(jy,ix),v*wx*wy)
    for _ in range(3):
        for z in (bed,bed.T):
            temp=np.pad(z,((0,0),(3,3)))
            c=np.cumsum(temp,axis=1)
            z[:]=(c[:,6:]-temp[:,6:]*.5-c[:,:-6]+temp[:,:-6]*.5)/6.
    inside,left,right,tri=f.clip_grid(bed>.105)
    flat=bed.ravel()
    frac=(.105-flat[left])/(flat[right]-flat[left])
    xi=np.r_[inside%width,left%width+(right%width-left%width)*frac]
    yi=np.r_[inside//width,left//width+(right//width-left//width)*frac]
    h=np.r_[flat[inside],np.full(len(frac),.001)]
    h=h*volume.sum()/max(.001,h.sum()*step*step)
    p=np.column_stack(((xi+low[0])*step,(yi+low[1])*step,75.+h))
    f.publish_triangles(me,p,tri)
