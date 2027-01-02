"""3D view layer. Depth-tested skin, independently projected bone axes and legend."""
import bpy, blf, gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils.kdtree import KDTree
from . import palm, monitor, cushion as c

PALETTE=np.array([[.105,.32,.86],[.03,.78,1.],[.14,.91,.69],[1.,.86,.19],[1.,.40,.055],[1.,.07,.10]],'f')
INK=(.02,.044,.094,1.)
WHITE=(.95,.98,1.,1.)
SOFT=(.66,.76,.88,1.)
CIRCLE=np.stack((np.cos(np.arange(20)*np.pi/10),np.sin(np.arange(20)*np.pi/10)),1).astype('f')

def ramp(weight):
    q=np.clip(np.asarray(weight),0,1)*(len(PALETTE)-1)
    i=np.minimum(q.astype(int),len(PALETTE)-2)
    return PALETTE[i]+(PALETTE[i+1]-PALETTE[i])*np.expand_dims(q-i,-1)

def context():
    ctx=bpy.context
    s=ctx.scene
    if not s or not s.get('palm620') or not s.tl_inspect.enabled:return
    if ctx.mode!='OBJECT' or not ctx.region_data:return
    roles=palm.objects(s)
    if not all(k in roles for k in ('gel','hand')):return
    data=monitor.state(s)
    if data:return ctx,s.tl_inspect,roles,data

def array(items,key,width,dtype='f'):
    a=np.empty((len(items),width),dtype=dtype)
    items.foreach_get(key,a.ravel())
    return a

def geometry(ctx,obj,item,gel):
    key=('geo',obj.as_pointer())
    if key in item:return item[key]
    mesh=obj.evaluated_get(ctx.evaluated_depsgraph_get()).data
    p=array(mesh.vertices,'co',3)
    edges=array(mesh.edges,'vertices',2,'i')
    if not gel:
        item[key]=(p,edges,None,None)
        return item[key]
    faces=array(mesh.loop_triangles,'vertices',3,'i')
    if 'soft_count' in item:
        edges=edges[edges.max(1)<item['soft_count']]
        faces=faces[faces.max(1)<item['soft_count']]
    normals=array(mesh.vertices,'normal',3)
    heat=item['heat']
    if len(p)!=len(heat):
        # The baked tear adds a rim and uses Weld + subdivision. Transfer the
        # underlying pre-tear pressure field onto the displayed limit surface.
        tree=KDTree(len(heat))
        for i,pt in enumerate(item['xyz']):tree.insert(pt,i)
        tree.balance()
        sample=np.array([tree.find(pt)[1] for pt in p])
        v=heat[sample]
        a,b=edges.T
        total=np.bincount(a,v[b],len(p))+np.bincount(b,v[a],len(p))
        degree=np.bincount(edges.ravel(),minlength=len(p))
        heat=.35*v+.65*total/np.maximum(1,degree)
    # A fixed key light maintains readable volume while comparing frames.
    light=.67+.33*np.maximum(0,normals@np.array([-.48,-.54,.69]))
    colors=np.column_stack((ramp(heat)*light[:,None],np.ones(len(p)))).astype('f')
    item[key]=(p,edges,faces,colors)
    return item[key]

def triangles(pos,color,idx=None):
    sh=gpu.shader.from_builtin('SMOOTH_COLOR')
    batch=batch_for_shader(sh,'TRIS',{'pos':pos,'color':color},indices=idx)
    sh.bind()
    batch.draw(sh)

def surface():
    values=context()
    if not values:return
    ctx,o,roles,item=values
    old=(gpu.state.blend_get(),gpu.state.depth_test_get(),gpu.state.depth_mask_get())
    try:
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.blend_set('ALPHA')
        towards=ctx.region_data.view_matrix.inverted().col[2].xyz
        for role,wire in [('gel',o.surface),('hand',o.skin)]:
            gel=role=='gel'
            ob=roles[role]
            if not (wire or (gel and o.heat)) or not ob.visible_get(viewport=ctx.space_data):continue
            p,edges,faces,col=geometry(ctx,ob,item,gel)
            mat=ob.matrix_world.copy()
            mat.translation+=towards*.09
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(mat)
                if gel and o.heat:triangles(p,col,faces)
                if wire:
                    sh=gpu.shader.from_builtin('UNIFORM_COLOR')
                    batch=batch_for_shader(sh,'LINES',{'pos':p},indices=edges)
                    sh.bind()
                    sh.uniform_float('color',(.014,.042,.098,o.alpha*(1 if gel else .52)))
                    batch.draw(sh)
    finally:
        gpu.state.blend_set(old[0])
        gpu.state.depth_test_set(old[1])
        gpu.state.depth_mask_set(old[2])

class Canvas:
    def __init__(self):
        self.p=[]
        self.rgba=[]
        self.words=[]
    def quad(self,a,b,c,d,color,right=None):
        self.p.extend((a,b,c,a,c,d))
        r=right or color
        self.rgba.extend((color,r,r,color,r,color))
    def rect(self,x,y,w,h,color,right=None):
        self.quad((x,y),(x+w,y),(x+w,y+h),(x,y+h),color,right)
    def disk(self,xy,r,color):
        v=CIRCLE*r+xy
        for j in range(len(v)):
            self.p.extend((xy,v[j-1],v[j]))
            self.rgba.extend((color,)*3)
    def segment(self,a,b,w,color):
        dx,dy=b-a
        v=np.array([-dy,dx])*(w*.5/max(.001,np.hypot(dx,dy)))
        self.quad(a+v,b+v,b-v,a-v,color)
    def text(self,x,y,size,label,color=WHITE):
        self.words.append((x,y,size,label,color))
    def draw(self):
        if self.p:triangles(np.asarray(self.p,'f'),np.asarray(self.rgba,'f'))
        for x,y,size,label,color in self.words:
            blf.position(0,round(x),round(y),0)
            blf.size(0,round(size))
            blf.color(0,*color)
            blf.draw(0,label)

def skeleton(ctx,cv,ob,data,scale):
    matrix=np.array(ctx.region_data.perspective_matrix@ob.matrix_world)
    bones=data['bones']
    q=bones@matrix[:,:3].T+matrix[:,3]
    r=ctx.region
    xy=(1+q[:,:,:2]/np.maximum(q[:,:,3:],1.e-7))*[r.width*.5,r.height*.5]
    for pts,clip,color in zip(xy,q,ramp(data['added'])):
        if np.any(clip[:,3]<=0) or np.all(np.abs(clip[:,2])>clip[:,3]):continue
        rgb=(*color,1.)
        for w,col in [(6.4,INK),(3.4,rgb)]:
            for a,b in zip(pts,pts[1:]):cv.segment(a,b,scale*w,col)
        for j,pt in enumerate(pts):
            rad=(5.5 if j==0 else 4.5)*scale
            cv.disk(pt,rad+1.6*scale,INK)
            cv.disk(pt,rad,rgb)
            if j!=len(pts)-1:cv.disk(pt,rad*.48,WHITE)

def legend(ctx,cv,data,k):
    # Anchor clear of the toolbar and use the space inside the view's safe area.
    reg=ctx.region
    left=max([0]+[v.width for v in ctx.area.regions if v.type=='TOOLS' and v.width>2])
    x=left+18*k
    y=18*k
    w=204*k
    h=242*k
    if reg.width<380 or reg.height<300:return
    cv.rect(x,y,w,h,(.023,.047,.093,.94))
    cv.rect(x,y+h-2*k,w,2*k,(.18,.80,.94,1.))
    x+=16*k
    cv.text(x,y+212*k,16*k,'五指加力')
    cv.text(x+113*k,y+213*k,12*k,'F  %03d'%data['frame'],SOFT)
    for j,(name,amount,rgb) in enumerate(zip(c.NAMES,data['added'],ramp(data['added']))):
        base=y+(183-22*j)*k
        cv.text(x,base,k*12,name)
        cv.rect(x+49*k,base+2*k,79*k,6*k,(.115,.18,.268,1.))
        cv.rect(x+49*k,base+2*k,79*k*amount,6*k,(*rgb,1.))
        cv.text(x+137*k,base,k*12,'%3.0f%%'%(100*amount))
    cv.rect(x,y+79*k,172*k,1*k,(.18,.25,.36,1.))
    cv.text(x,y+55*k,13*k,'球内压',SOFT)
    cv.text(x+60*k,y+55*k,14*k,'%.3f'%data['stats']['pressure'])
    cv.text(x+122*k,y+55*k,12*k,'相对值',SOFT)
    for i,(a,b) in enumerate(zip(PALETTE,PALETTE[1:])):
        dx=172*k/(len(PALETTE)-1)
        cv.rect(x+i*dx,y+34*k,dx,8*k,(*a,1.),(*b,1.))
    cv.text(x,y+13*k,12*k,'低',SOFT)
    cv.text(x+56*k,y+13*k,12*k,'局部受压')
    cv.text(x+159*k,y+13*k,12*k,'高',SOFT)

def lines():
    values=context()
    if not values:return
    ctx,o,roles,data=values
    if 'info' in data:
        from . import grav_hud
        return grav_hud.draw(ctx,o,roles,data)
    k=max(.78,min(1.65,ctx.region.height/740))
    canvas=Canvas()
    if o.bones and roles['hand'].visible_get(viewport=ctx.space_data):
        skeleton(ctx,canvas,roles['hand'],data,k)
    if o.legend:legend(ctx,canvas,data,k)
    old=(gpu.state.blend_get(),gpu.state.depth_test_get())
    try:
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('ALPHA')
        canvas.draw()
    finally:
        gpu.state.blend_set(old[0])
        gpu.state.depth_test_set(old[1])

