"""Bridge the unmodified Jelly 4.2.1 constraints to the Flow contact patch.

The upper sheet has a 6 mm sample spacing. A pinned skirt closes the volume.
The hand and the water use the projected result through the same Flow surface.
"""
import math
import numpy as np
from . import jelly_surface_solver as js

STATE=('jelly_position','jelly_velocity','jelly_error','jelly_steps')

def build(f,dome=False):
    x,y=f.SX[::2,::2],f.SY[::2,::2]
    wet=x*x+y*y<=(f.RADIUS-2.)**2
    i=np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel()
    j=i+x.shape[1]
    faces=np.vstack([np.column_stack((i,i+1,j+1)),np.column_stack((i,j+1,j))])
    faces=faces[wet.ravel()[faces].all(1)]
    nodes,rev=np.unique(faces.ravel(),return_inverse=True)
    top=rev.reshape(-1,3)
    ring={}
    for u,v,w in top:
        for a,b in ((u,v),(v,w),(w,u)):
            if (b,a) in ring:del ring[b,a]
            else:ring[a,b]=1
    # Close each outer edge against a fixed lower vertex with reverse winding.
    bottom=len(nodes)
    tri=np.vstack([top,[(b,a,bottom) for a,b in ring]]).astype('i')
    pairs=np.vstack((top[:,[0,1]],top[:,[1,2]],top[:,[2,0]]))
    edges=np.unique(np.sort(pairs,axis=1),axis=0)
    u,v=x.ravel()[nodes],y.ravel()[nodes]
    roof=f.RADIUS+np.sqrt(f.RADIUS**2-u*u-v*v)
    base=np.vstack([np.column_stack((u,v,roof)),[0.,0.,f.RADIUS if dome else 0.]])
    pins=np.zeros(len(base),bool)
    pins[list({a for a,b in ring})]=True
    pins[-1]=True
    d=dict(rest=base,tri=tri,edges=edges,pins=pins,nodes=nodes,
           degree=np.maximum(1,np.bincount(edges.ravel(),minlength=len(base))),
           edge_lengths=np.linalg.norm(base[edges[:,1]]-base[edges[:,0]],axis=1))
    d['volume']=js.volume_only(base,tri)
    assert d['volume']>0
    return d

def interp(f,d,x):
    v=np.zeros_like(f.SX)
    v[::2,::2]=np.bincount(d['nodes'],weights=x,minlength=v[::2,::2].size).reshape(v[::2,::2].shape)
    v[1::2,:]=.5*(v[::2,:][:-1]+v[2::2,:])
    v[:,1::2]=.5*(v[:,::2][:,:-1]+v[:,2::2])
    return v

def project(f,e,target,dt,mix,stiff):
    if not hasattr(e,'_jelly_cage'):e._jelly_cage=build(f,e.dome_enabled)
    d=e._jelly_cage
    base=d['rest']
    if not hasattr(e,'jelly_position'):
        e.jelly_position=base.copy()
        e.jelly_velocity=np.zeros_like(base)
        e.jelly_steps=0
    take=lambda a:a[::2,::2].ravel()[d['nodes']]
    force=take(target)
    guide=base.copy()
    guide[:-1,2]-=force
    guide[:-1,:2]+=np.column_stack([take(k) for k in e.tissue_shear])*.6
    p=e.jelly_position
    d['x']=p
    vel=e.jelly_velocity
    influence=np.maximum(.025,np.exp(-.46*np.maximum(force,0.)))
    d['influence']=np.r_[influence,0.]
    # Strong coupling in the contact footprint. Unloaded regions can
    # redistribute the missing volume and carry a damped free wave.
    k=np.r_[.34+.66*(1.-influence),0.][:,None]
    count=max(1,round(dt*120.))
    h=dt/count if dt>0. else 1./110.
    if not dt or not e.gain:
        p[:]=guide
        vel.fill(0.)
    for _ in range(count):
        old=p.copy()
        if dt>0.:
            vel[:-1,2]-=take(e.impulse)*e.gain*e.kick/count
            vel+=h*(33.**2*k*(guide-p)-(17.+9.*e.damping)*vel)
            p+=h*vel
        p[d['pins']]=base[d['pins']]
        js.edge_solve(d,base,h,24.+40.*stiff)
        js.volume_solve(d,d['volume'])
        # Cap artificial separation from the contact driver on the pressed side.
        p[:-1,2]=np.minimum(p[:-1,2],guide[:-1,2]+1.8+19.*influence)
        p[d['pins']]=base[d['pins']]
        if dt>0.:vel[:]=np.clip((p-old)/h,-620.,620.)
        e.jelly_steps+=1
    e.jelly_error=abs(js.volume_only(p,d['tri'])/d['volume']-1.)*100.
    e.speed=max(e.speed,float(np.max(np.abs(vel))))
    offset=p[:-1]-base[:-1]
    for axis in range(2):
        shear=interp(f,d,offset[:,axis])
        e.tissue_shear[axis]+=(np.clip(shear,-6.,6.)-e.tissue_shear[axis])*mix*.42
    e.tissue_drag=float(np.hypot(*e.tissue_shear).max())
    # Convert material displacement to vertical depth at the moved XY.
    rr=np.sum(p[:-1,:2]**2,axis=1)
    depth=f.RADIUS+np.sqrt(np.maximum(0.,f.RADIUS**2-rr))-p[:-1,2]
    z=interp(f,d,depth)*e._edge
    return np.clip(z,-10.,30.)
