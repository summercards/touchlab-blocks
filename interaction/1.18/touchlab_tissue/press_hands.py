"""Two articulated hands press the shoulders of the domes in their common frame."""
import math,bpy
import numpy as np
from . import pair
SIZE=.78
def setup(f,s):
    source=next(a for a in bpy.data.scenes if a.get('demo_id')==1)
    h=f.roles(source)['hand']
    for side in (-1,1):
        mesh=h.data.copy()
        o=bpy.data.objects.new('Press / 左手' if side<0 else 'Press / 右手',mesh)
        s.collection.objects.link(o);o['press_hand']=side;o.hide_select=True
        o.shape_key_clear()
        if side<0:mesh.flip_normals()
    f.prop(s,'press_enter',0.,0.,1.,'双手靠近，1 表示掌指接触')
    s['press_lab']=True
def read(f):
    o=f.roles(next(a for a in bpy.data.scenes if a.get('demo_id')==1))
    hand=o['hand']
    return f.rig_parts(o['rig'],hand)[0],f.getpts(hand.data)
def smoothlim(x,span):
    a=np.maximum(0.,span-np.abs(x))
    return np.maximum(x,0.)+a*a/(4.*span)
def pose(f,bind,effort,enter):
    parts,rest=bind
    p=rest.copy()
    for i,part in enumerate(parts):
        angles=np.array([-.42,-.43,-.21])*(.61+.32*enter+.13*effort)
        if i==4:angles=np.array([-.22,-.14,-.09])*(.84+.33*effort)
        p[part[-1]]=f.finger_xyz(part,np.zeros(3),np.eye(3),angles,0.)
    p*=SIZE;p[:,0]*=-1.
    p[:,1]-=42.
    return p
def contact(f,bind,s,side,effort,enter,rot,D,source,draw):
    # Coordinates are (across palm, along finger, outward along palm normal).
    # Both hands are evaluated from the same 15-joint rig. Reflect the base,
    # not the input force, to produce anatomically opposite hands.
    y=-side
    a=.831+.036*effort
    co,si=math.cos(a),math.sin(a)
    M=np.array([[1.,0.,0.],[0.,co,si],[0.,-si,co]])
    p=source.copy();p[:,0]*=y
    o=np.array([0.,-D,75.])
    surf=(p-o)@M.T
    x,u,n=surf.T
    h=pose(f,bind,effort,enter)
    # Sample the nearest skin side into a 1 mm grid, fill the narrow slots
    # between adjacent contact samples with a gently receding envelope.
    hx,hu,hn=h.T
    bed=np.full((231,201),100.)
    np.minimum.at(bed,(np.rint(hu).astype(int)+105,np.rint(hx).astype(int)+100),hn)
    for j in range(11):
        shifted=np.minimum(np.minimum(np.roll(bed,1,0),np.roll(bed,-1,0)),np.minimum(np.roll(bed,1,1),np.roll(bed,-1,1)))
        bed=np.minimum(bed,shifted+(.05 if j<3 else .64))
    bed=np.minimum(bed,20.)
    for j in range(3):bed=(4.*bed+np.roll(bed,1,0)+np.roll(bed,-1,0)+np.roll(bed,1,1)+np.roll(bed,-1,1))/8.
    xx=np.clip(x+100.,0.,199.99);uu=np.clip(u+105.,0.,229.99)
    i=xx.astype(int);j=uu.astype(int);b=xx-i;c=uu-j
    skin=(1.-c)*((1.-b)*bed[j,i]+b*bed[j,i+1])+c*((1.-b)*bed[j+1,i]+b*bed[j+1,i+1])
    active=(np.abs(x)<77.)&(u>-74.)&(u<95.)&(p[:,2]>75.01)
    free=float((n-skin)[active].max())
    high=max(free-12.*effort,76.-effort*3.)
    approach=(1.-enter)
    h[:,2]+=high
    # Indent only the loaded shoulder and displace material laterally.
    if enter>.99:
        cap=skin+high-.47
        dep=smoothlim(n-cap,3.)*active
        dep*=np.clip((p[:,2]-75.)/4.,0.,1.)
        surf[:,2]-=dep
        p=surf@M+o
        stress=np.max(dep)
        if stress>.0001:
            mask=np.clip((p[:,2]-75.)/12.,0.,1.)*np.clip((np.abs(x)-47.)/18.,0.,1.)
            wide=p.copy();wide[:,0]*=1.+mask
            V=pair.volume(p)
            p[:,0]*=1.+mask*((pair.volume(source)-V)/(pair.volume(wide)-V))
    else:stress=0.
    hand=h@M+o
    hand[:,1]-=approach*164.;hand[:,2]+=approach*52.
    low=hand[:,2].min()
    hand[:,1]*=y
    hand[:,:2]=hand[:,:2]@rot
    p[:,0]*=y
    if draw:
        ob=next(o for o in s.objects if o.get('press_hand')==side)
        hide=enter<=.0001
        if ob.hide_viewport!=hide:ob.hide_viewport=ob.hide_render=hide
        f.put(ob.data,hand,moving=True)
    return p,float(stress),float(low)
