"""Supported jelly spheres, sliding on the Y axis and sharing a contact plane."""
import math, bpy
import numpy as np
from types import SimpleNamespace
from . import jelly_face as face
R=56.
FLOOR=75.
_busy=False
_last={}
def solve(s):
    # Integrate the equal and opposite contact force in the symmetry frame.
    # Sample only the input animation. Rewinding never feeds output back in.
    end=s.frame_current
    a=s.animation_data.action if s.animation_data else None
    curve=next((x for x in a.fcurves if x.data_path=='["pair_push"]'),None) if a else None
    fps=s.render.fps/s.render.fps_base
    sub=max(4,math.ceil(300./fps));dt=1./(fps*sub)
    depth=s['pair_push'];elastic=s['pair_elastic'];soft=s['pair_softness']
    start=max(s.frame_start,end-160) if curve else end-45
    d=84.;v=w=u=emote=0.
    for i in range(start,end+1):
        drive=curve.evaluate(i) if curve and i!=end else depth
        goal=84.-89.*drive
        for _ in range(sub):
            h=max(0.,R-d)
            # Hertz-like normal stiffness, contact damping only in compression.
            spring=h**1.5*(290.-145.*soft)
            contact=max(0.,spring-min(0.,v)*min(1.,h*.22)*13.)
            v+=((goal-d)*525.-v*(24.-12.*elastic)+contact)*dt
            d+=v*dt
            if d<21.:d=21.;v=max(0.,v)
            if d>97.:d=97.;v=min(0.,v)
            # Internal transverse mode excited on impact and on separation.
            u+=((h-w)*(29.-6.*soft)**2-(18.-12.*elastic)*u)*dt
            w+=u*dt
            emote=max(emote*math.exp(-dt*7.),min(1.,h/11.))
    return d,w,emote,v

def limit(x,top,span):
    t=np.maximum(0.,span-np.abs(x-top))
    return np.minimum(x,top)-t*t/(4.*span)

def volume(x):
    p=x.reshape(194,256,3)
    a=p[:-1];b=np.roll(a,-1,axis=1);d=p[1:];c=np.roll(d,-1,axis=1)
    return abs(np.einsum('ijk,ijk->',a-c,np.cross(b,d))/6.)

def points(f,d,w,side):
    x,y,z=((f.BALL_REST.astype(float)-(0.,0.,75.))/75.).T
    h=max(0.,R-d)
    # After separation the tissue can still oscillate. The projection limits
    # only the near side, leaving the free side and circumference compliant.
    longitudinal=R-.35*h-.18*w
    y=side*(d-limit(-side*y*longitudinal,d-.018,min(6.,.65*h+.04)))
    bulge=max(-.12,min(.45,(.27*h+.32*w)/R))
    z=R*(.91+.61*bulge)*(z+.80)
    z=-limit(-z,0.,6.)
    x=x*R*(1.+bulge)*(1.+.12*bulge*(1.-(z/52.-1.)**2))
    p=np.stack((x,y,z),axis=1)
    # Project the final solid to its original volume along the free axis.
    p[:,0]*=(4.*math.pi*R**3/3.)/volume(p)
    p[:,2]+=FLOOR
    return p

def make(s,source,f):
    f.prop(s,'pair_push',0.,0.,1.,'两个软球的相向推进量')
    f.prop(s,'pair_softness',.83,0.,1.,'相同推进量下的压缩程度')
    f.prop(s,'pair_elastic',.87,0.,1.,'放手后的回弹和余振')
    for side,name in [(-1,'杏桃'),(1,'薄荷')]:
        data=source.data.copy()
        ball=bpy.data.objects.new('Jelly / '+name,data);s.collection.objects.link(ball)
        ball['pair_side']=side
        m=source.material_slots[0].material.copy()
        for node in m.node_tree.nodes:
            if node.type=='MAP_RANGE':
                node.inputs[1].default_value=75.;node.inputs[2].default_value=165.
            if node.type=='VALTORGB' and side==1:
                for p,color in zip(node.color_ramp.elements,[(.012,.30,.48),(.016,.61,.58),(.075,.86,.64),(.43,1.,.74)]):p.color=(*color,1.)
        data.materials[0]=m
        ink=face.find(source)
        ob=bpy.data.objects.new('Jelly / '+name+'表情',ink.data.copy());s.collection.objects.link(ob)
        ob.parent=ball;ob['jelly_ink']=True;ob.visible_shadow=False;ob.hide_select=True
    s['jelly_pair']=True
    update(s,True)

def update(s,force=False):
    global _busy
    if _busy or not s.get('jelly_pair'):return
    from . import flow as f
    key=s.as_pointer()
    sign=(s.frame_current,s['pair_push'],s['pair_softness'],s['pair_elastic'],s.render.fps,s.render.fps_base)
    if not force and _last.get(key,(None,))[0]==sign:return _last[key][1]
    _busy=True
    try:
        d,w,mood,v=solve(s)
        stats=dict(distance=2.*d,depth=max(0.,R-d),speed=v,mode=w,expression=mood)
        for ob in s.objects:
            side=ob.get('pair_side')
            if not side:continue
            p=points(f,d,w,side);f.put(ob.data,p,moving=True)
            ink=face.find(ob)
            if ink:
                smile=max(0.,min(1.,(v-20.)/230.))*(1.-mood)
                uv,_=face.decals([mood,0.,smile,0.])
                uv[:,1]-=22.
                f.put(ink.data,face.follow(SimpleNamespace(xyz=p),uv,-side*5.),moving=True)
        _last[key]=(sign,stats)
        return stats
    finally:_busy=False

@bpy.app.handlers.persistent
def changed(s,dg=None):
    if s and s.get('jelly_pair'):update(s)
@bpy.app.handlers.persistent
def clear(*args):_last.clear()
def hooks(install):
    clear()
    h=bpy.app.handlers
    for ls,fn in ((h.frame_change_post,changed),(h.depsgraph_update_post,changed),(h.load_pre,clear),(h.undo_pre,clear),(h.redo_pre,clear)):
        if install and fn not in ls:ls.append(fn)
        if not install and fn in ls:ls.remove(fn)
def panel(l,s):
    b=l.box();b.label(text='双球碰撞   /   挤压回弹',icon='MOD_PHYSICS')
    for k,n in (('pair_push','相向推进'),('pair_softness','柔软程度'),('pair_elastic','反馈弹性')):
        b.prop(s,'["'+k+'"]',text=n,slider=True)
    row=_last.get(s.as_pointer())
    if row:
        b.label(text='单侧压缩   %.2f mm'%row[1]['depth'])
        b.label(text='中心间距   %.2f mm'%row[1]['distance'])
