"""Liquid film on the deformed dome, including the pinned rim drain."""
import numpy as np
from . import touchlab_flow_ball as f
from . import dome

def coords(field,xy):
    e=field.soft;R=f.RADIUS;H=R-e.dome_sag;A=e.foot_radius
    r=np.linalg.norm(xy,axis=1)
    unit=xy/np.maximum(.00001,r)[:,None]
    # Continue the cap from the edge of the Cartesian flow solver down
    # to the foot. Shear, bend and belly are the same as the tissue mesh.
    p=unit*np.minimum(r,f.SEAM)[:,None]
    t=np.clip((dome.cap(f,e,*p.T)-R)/H,0.,1.)
    t*=np.clip(1.-(r-f.SEAM)/f.NW,0.,1.)
    rad=A*np.sqrt(np.maximum(0.,(1.-t)*(1.+t+e.belly*t)))
    center=t[:,None]*(e.dome_q[1:]+(1.-t[:,None])*e.bend)
    p=np.where((r>f.SEAM)[:,None],center+rad[:,None]*unit,p)
    z=R+H*t-f.sample(e.film_indent,*p.T,0.)
    dr=A*A*(e.belly-2.*t*(1.+e.belly))/(2.*np.maximum(.01,rad))
    dr+=np.sum(unit*(e.dome_q[1:]+(1.-2.*t[:,None])*e.bend),axis=1)
    d=np.column_stack((H*unit,-dr))
    d/=np.maximum(.01,np.linalg.norm(d,axis=1))[:,None]
    blend=np.clip((r-64.)/10.,0.,1.)[:,None]
    d=d*blend+(1.-blend)*np.array([0.,0.,1.])
    d/=np.maximum(.01,np.linalg.norm(d,axis=1))[:,None]
    return np.column_stack((p,z))+(.095+.235*np.clip((r-32.)/16.,0.,1.)*np.clip((136.-r)/12.,0.,1.))[:,None]*d,d,r

def drain(v,dt,remnant):
    # Run off at the fixed edge, distributing mobile volume to available
    # jet packets. Keep any unsent liquid in the field until capacity frees up.
    m=v.wrap
    mobile=np.maximum(0.,m[-2:]-remnant[-2:])
    capacity=96 if v.catchfloor else max(0,min(18,f.MAX_DROPS-20-len(v.jet.items)))
    density=v.density;speed=110./(1.+4.*v.mu)
    frac=-np.expm1(-dt*32.*v.gweight/(1.+4.*v.mu+6.*v.solid+v.adhesion))
    for ids in np.array_split(np.arange(f.NA),max(1,capacity)):
        if capacity<=0:break
        vol=mobile[:,ids]*frac
        total=float(vol.sum())
        if total<(.02 if v.catchfloor else 1.):continue
        theta=float(np.dot(vol.sum(axis=0),ids)/total)*np.pi*2./f.NA
        d=np.array([np.cos(theta),np.sin(theta),0.])
        p=d*(v.soft.foot_radius+1.3);p[2]=f.RADIUS
        vel=d*15.;vel[2]=-speed
        if v.catchfloor:
            from . import ground
            ground.add(v,p[:2],total)
            m[-2:,ids]-=vol;v.wrap_shed+=total
            continue
        before=len(v.jet.items)
        v.jet.runoff_id+=1
        v.jet.add(p,vel,total,5,source=('film',v.jet.runoff_id))
        if len(v.jet.items)>before:
            m[-2:,ids]-=vol
            v.jet.runoff_tick+=1
            item=v.jet.items[-1];item.dt=dt;item.tick=v.jet.runoff_tick
            v.wrap_shed+=total;v.wrap_drops+=1
