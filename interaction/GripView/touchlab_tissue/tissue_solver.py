"""Damped tissue contact on Flow's 3 mm grid. Lengths in mm, time in s."""
import math
import numpy as np
from . import jelly_bridge, dome, squeeze

STATE = ('grip_effort','tissue_history','tissue_shear','tissue_stick','tissue_crest','tissue_slow',
         'tissue_drag','tissue_guard','tissue_limit','tissue_load','lateral_spread','local_rise','local_volume','contact_trace','last_indent','load_share','patch_area','patch_mean','indent')

def kernel(f, width):
    dist=f.SX[0,:,None]-f.SX[0,None,:]
    m=np.exp(-.5*(dist/width)**2)
    return m/m.sum(axis=1,keepdims=True)

def smooth(m,a):
    return m@a@m.T

def compliance(z,limit,stiff):
    # Inverse of an increasing load law, with no negative incremental stiffness.
    u=np.maximum(0.,z)/limit
    return limit*u/np.sqrt(1.+(.25+1.65*stiff)*u*u)

def press_map(f,soft,v,pos,B,force,stiff):
    R=f.RADIUS
    pressure=soft.pad
    pressure.fill(0.)
    e_load=soft.tissue_load=np.zeros(6)
    if soft.dome_enabled:squeeze.begin(soft)
    soft.contacts=0
    soft.palm_force=0.
    soft.pad_depth=0.
    soft.tissue_limit=0.
    if not (force and abs(pos[1])<300. and pos[2]<235.):return
    grasp=f.sat(v.o['wrist'].get('grip',0.))
    op=f.slider_value(v.o['wrist']['open'])
    def travel(q):
        x,y,z=q.T
        r=R*R-x*x-y*y
        surface=R+np.sqrt(np.maximum(0.,r))
        if getattr(soft,'dome_enabled',False):
            surface=dome.cap(f,soft,x,y,rest=True)
            return np.where(surface>R,surface-z,-10000.)
        return np.where(r>0.,surface-z,-10000.)
    def stamp(q,z):
        use=z>.001
        if not use.any():return
        i,j=np.rint((q[use,:2]+f.CX)/3.).astype(int).T
        inside=(i>=0)&(j>=0)&(i<pressure.shape[1])&(j<pressure.shape[0])
        np.maximum.at(pressure,(j[inside],i[inside]),z[use][inside])
    # The undistorted palm is a displacement boundary. Remove wrist travel
    # taken by the arm support before distributing pressure to the fingers.
    palm=v.palm_rest[v.bottom]@B.T+pos
    dz=travel(palm)
    depth=max(0.,float(dz.max()))
    strength=soft.gain*force
    seat=float(compliance(depth,32.+5.*grasp,stiff))*strength
    # At the two compliant interfaces the hand feels the same loading
    # that produces the indentation. A stiffer receiver compresses pads more.
    e_load[5]=force*(-math.expm1(-depth/6.))*(1.-.15*soft.gain/(1.+stiff*depth/3.))
    lift=max(0.,depth-seat)
    if depth>.01:
        soft.palm_force=seat
        travel_z=np.maximum(0.,dz-lift)
        stamp(palm,travel_z)
        if soft.dome_enabled:squeeze.footprint(f,soft,5,palm,travel_z)
    origin=pos.copy()
    origin[2]+=lift
    start=np.array([-.53,.025,.013])
    for k,part in enumerate(v.small):
        yaw=v.finger_yaw(k)
        free=v.relaxed(k,op)
        def probe(t):
            q=f.finger_xyz(part,origin,B,-f.lerp(start,free,t),yaw)
            return q,travel(q)
        q,z=probe(1.)
        depth=float(z.max())
        if depth<=.01:continue
        # Contact is bounded by skin travel. A fully curled fingertip deep
        # inside the rest sphere cannot produce an arbitrarily large load.
        target=float(compliance(depth,15.+6.*grasp,stiff))*strength
        e_load[k]=force*(-math.expm1(-depth/12.))*(1.-.38*soft.gain/(1.+stiff*depth/4.))
        soft.contacts+=1
        left=0.
        right=1.
        for _ in range(8):
            mid=.5*(left+right)
            if probe(mid)[1].max()>target:right=mid
            else:left=mid
        q,z=probe(right)
        travel_z=np.clip(z,0.,max(target,seat))
        stamp(q,travel_z)
        if soft.dome_enabled:squeeze.footprint(f,soft,k,q,travel_z)
    # Reconstruct a solid underside from spaced skin rings. Extend only
    # through a narrow neighbourhood, keeping separate digits distinguishable.
    high=pressure.copy()
    for axis in (0,1):
        high=np.maximum(high,np.maximum(np.roll(high,1,axis),np.roll(high,-1,axis))-.95)
    pressure[:]=.74*smooth(soft._skin_kernel,high)+.26*smooth(soft._pad_kernel,high)
    pressure*=soft._edge
    if soft.dome_enabled:
        # Combine the grasp into a distributed load BEFORE integrating the
        # fast layer, creep, inertia and the elastic projection. Participation
        # ratio lets a lone fingertip keep its original narrow profile.
        parts=np.sqrt(soft.patch_area)*e_load
        count=parts.sum()**2/max(1.e-8,parts@parts)
        blend=np.clip((count-1.)/1.8,0.,1.)
        blend*=blend*(3.-2.*blend)
        if blend>0.:
            bulk=smooth(soft._bulk_kernel,pressure)*soft._edge
            bulk*=min(1.45,pressure.sum()/max(.01,bulk.sum()))
            pressure+=.84*blend*(bulk-pressure)
    soft.pad_depth=float(pressure.max())
    soft.tissue_limit=lift

def shear_map(f,e,v,pos,B,dt,traction,stiff):
    # Translate the loaded material relative to the anchored core. The skin
    # sticks for small displacements and slips when shear exceeds a finite cap.
    pull=e.tissue_shear
    area=np.minimum(1.,e.pad/5.)
    patch=smooth(e._drag_kernel,area)
    dome.transfer(f,e,v,pos,B,dt,traction,patch)
    old=e.tissue_stick
    if v.palm_origin is not None and dt>0. and traction and patch.any() and old.any():
        move=pos-v.palm_origin
        if np.linalg.norm(move)<29.:
            rot=B@getattr(e,'last_basis',B).T-np.eye(3)
            x=f.SX-v.palm_origin[0]
            y=f.SY-v.palm_origin[1]
            z=e._rest_z-v.palm_origin[2]
            wet=smooth(e._pad_kernel,v.h[::3,::3])
            contact=np.minimum(old,patch)*traction/(1.+.7*wet+stiff*e.pad/25.)
            for j in range(2):
                pull[j]+=contact*(move[j]+rot[j,0]*x+rot[j,1]*y+rot[j,2]*z)
    if not dt or not e.gain or not traction:pull.fill(0.)
    else:
        pull*=np.exp(-dt*(12.-10.3*patch))
        size=np.hypot(*pull)
        pull*=np.minimum(1.,(7.5*traction)/np.maximum(1.e-8,size))
        for j in range(2):pull[j]=smooth(e._skin_kernel,pull[j])*e._edge
        # Bound the largest local displacement gradient to prevent a folded
        # material mesh even under a direction reversal or abrupt scrubbing.
        grad=sum(np.max(np.abs(np.diff(pull,axis=ax)))**2 for ax in (1,2))**.5
        if grad>1.15:pull*=1.15/grad
    e.tissue_stick=patch
    e.tissue_drag=float(np.hypot(*pull).max())
    v.palm_origin=pos.copy()
    e.last_basis=B.copy()

def update(f,e,v,dt,settings):
    creep,tau,bulge,stiff,traction,mix=settings
    R=f.RADIUS
    if not hasattr(e,'_skin_kernel'):
        e._skin_kernel=kernel(f,2.7)
        e._pad_kernel=kernel(f,6.)
        e._drag_kernel=kernel(f,10.)
        e._rim_kernel=kernel(f,13.)
        e._bulk_kernel=kernel(f,14.5)
        r2=f.SX**2+f.SY**2
        e._rest_z=R+np.sqrt(np.maximum(0.,R**2-r2))
        edge=np.clip((R-1.-np.sqrt(r2))/12.,0.,1.)
        e._edge=edge*edge*(3.-2.*edge)
    if not hasattr(e,'tissue_history'):e.tissue_history=np.zeros_like(e.pad)
    if not hasattr(e,'tissue_shear'):
        e.tissue_shear=np.zeros((2,*e.pad.shape))
        e.tissue_stick=np.zeros_like(e.pad)
    w=v.o['wrist']
    pos,B=v.local_pose(w)
    force=f.slider_value(w['force'])
    radius=e.foot_radius if e.dome_enabled else R
    if getattr(e,'_support_radius',None)!=radius:
        e._support_radius=radius
        edge=np.clip((radius-1.-np.hypot(f.SX,f.SY))/12.,0.,1.)
        e._edge=edge*edge*(3.-2.*edge)
    press_map(f,e,v,pos,B,force,stiff)
    if e.dome_enabled:
        from . import grasp
        squeeze.reaction(e,force,dt,stiff,e.resistance)
        grasp.intent(f,v,e,stiff)
    if hasattr(e,'dome_shear'):e.tissue_shear[:]=e.dome_shear
    shear_map(f,e,v,pos,B,dt,traction,stiff)
    # Retain the loaded fluid film and actual incoming parcel momentum.
    mass=f.LOAD@v.h@f.LOAD.T
    weight=6.8*np.tanh(mass*(.72*e.mass*e.density*v.gravity/9.81/6.8))
    wet=4.8*np.tanh((f.LOAD@v.stress@f.LOAD.T)/4.8) if dt else np.zeros_like(mass)
    e.load=float(weight.max())*e.gain
    e.wet_pressure=float(wet.max())*e.gain
    e.hit=float(e.impulse.max())*e.gain*e.kick
    target=e.pad+e.gain*(weight+wet)*f.CLAMP
    for k,volume in enumerate(v.links):
        if dt and volume>0. and v.anchor[k] is not None:
            x,y=v.anchor[k]
            target-=e.gain*v.pulls[k]*f.CLAMP*np.exp(-((f.SX-x)**2+(f.SY-y)**2)/106.)
    if not e.dome_enabled:e.shell_step(v,dt)
    else:
        e.shell_momentum.fill(0.)
        e.shell_loaded=False
    # Two time scales. Normal contact follows the hand quickly. The slower
    # layer creeps under a held load and retains a shallow dent on release.
    mem=e.tissue_history
    if dt<=0. or not e.gain:
        mem[:]=target
        e.depth[:]=target
        e.vel.fill(0.)
    else:
        count=max(1,math.ceil(dt*240.))
        h=dt/count
        damping=.98+.48*e.damping
        drive=e.gain*e.kick*e.impulse*f.CLAMP/count
        for _ in range(count):
            mem+=(target-mem)*(-math.expm1(-h/tau))
            omega=np.where(target>e.depth,66.,37.)
            e.vel+=h*(omega**2*(target-e.depth)-2.*damping*omega*e.vel)+drive
            e.depth+=h*e.vel
        np.clip(e.depth,-3.,34.,out=e.depth)
    e.tissue_slow=creep*float(mem.max())
    z=e.depth*(1.-creep)+mem*creep
    # Only a small fraction moves the whole support. Pressure is otherwise
    # local. Compensating volume first fills free skin near the loaded area.
    positive=np.maximum(z,0.)
    displaced=float(positive.sum())*9.
    e.rate=0.
    e.squash=min(2.6,displaced/44000.)
    e.az=R-.5*e.squash
    fraction=0.
    if e.dome_enabled:
        fraction=squeeze.prepare(f,e,dt,tau,1.)
    if displaced>.001 and fraction<1.:
        rim=smooth(e._rim_kernel,positive)*np.exp(-positive*.43)*e._edge
        # Forward compression and a trailing hollow during a lateral stroke.
        sx,sy=e.tissue_shear
        compression=-(np.gradient(sx,axis=1)+np.gradient(sy,axis=0))/3.
        rim*=np.clip(1.+3.*compression,.3,2.)
        lift=bulge*displaced*rim/max(.1,9.*float(rim.sum()))
        z-=(1.-fraction)*6.8*np.tanh(lift/6.8)
    # A paused real-time scene may only sleep once both layers have settled.
    e.speed=max(float(np.abs(e.vel).max()),float(np.abs(mem-target).max())/tau,float(np.max(np.abs(e.tissue_shear)))*1.7)
    # Grip history is a material displacement. The passive elastic field
    # must never be integrated back into it on the following frame.
    e.dome_shear=e.tissue_shear.copy()
    if mix>0.:
        projected=jelly_bridge.project(f,e,target,dt,mix,stiff)
        z+=(projected-z)*mix
        e.squash*=1.-.7*mix
        e.az=R-.5*e.squash
    if fraction>0.:
        z-=squeeze.redistribute(f,e,z,fraction,bulge)
    e.active=bool(e.shell_loaded or e.speed>.003 or abs(z).max()>.001 or
                  abs(mem).max()>.001 or e.tissue_drag>.001)
    if not e.active:
        e.depth.fill(0.)
        e.vel.fill(0.)
        mem.fill(0.)
        e.tissue_shear.fill(0.)
        z.fill(0.)
        e.squash=0.
        e.az=R
    e.dent=f.SPLINE@z@f.SPLINE.T
    if e.dome_enabled:
        dome.publish(f,e,v,dt)
        return
    e.tissue_crest=max(0.,float(-e.dent.min()))
    # Recover the residual volume in the supported core. The same deformed
    # surface is sampled by Flow's hand solver, runoff and displayed triangles.
    volume=4.*math.pi/3.*R**3
    e.radial=math.sqrt(max(.95,1.+float(e.dent.sum())/volume)*R/e.az)
    roof=e.az*(1.+np.sqrt(np.maximum(0.,1.-f.RHO2/(R*e.radial)**2)))
    v.base[:]=np.where(v.ok,roof-e.dent,v.rest)
    v.bed[:]=np.where(v.ok,v.base,-40.)
    v.slopes=(np.diff(v.bed,axis=0),np.diff(v.bed,axis=1))
    e.xyz[:,:2]=f.BALL_REST[:,:2]*e.radial
    e.xyz[:,2]=f.BALL_REST[:,2]*(e.az/R)
    ids=f.CAP
    if e.tissue_drag>.0001:
        orig=f.BALL_REST[ids,:2]
        for j in range(2):
            disp=f.SPLINE@e.tissue_shear[j]@f.SPLINE.T
            e.xyz[ids,j]+=f.sample(disp,*orig.T,0.)
    x,y=e.xyz[ids,:2].T
    rr=(x*x+y*y)/(R*e.radial)**2
    e.xyz[ids,2]=e.az*(1.+np.sqrt(np.maximum(0.,1.-rr)))-f.sample(e.dent,x,y,0.)
    if not e.active:e.xyz[:]=f.BALL_REST
    if e.shell_loaded:
        d=(f.BALL_REST-np.array([0.,0.,R]))/R
        e.xyz-=d*e.shell_profile(d)[:,None]
    e.peak=max(0.,float(np.max(f.BALL_REST[:,2]-e.xyz[:,2])))
    f.put(e.ball.data,e.xyz)
    e.ready=True

def compress(f,v,dt):
    e=v.soft
    softness=f.slider_value(v.o['wrist']['pad_soft'])
    v.pad_settled=True
    for i,rest in enumerate(v.rest_parts):
        key,da,db,du=v.cushions[i]
        target=softness*e.tissue_load[i]
        old=v.squeeze[i]
        rate=39. if target>old else 22.
        u=f.lerp(old,target,-math.expm1(-dt*rate) if dt else 1.)
        if u<.0001:u=0.
        if abs(u-target)>.0001:v.pad_settled=False
        if abs(key.value-u)>.00001:key.value=u
        if u==old:continue
        v.squeeze[i]=u
        set_pad(f,v,i,u)

def set_pad(f,v,i,u):
    rest=v.rest_parts[i]
    _,da,db,du=v.cushions[i]
    part=(*rest[:3],rest[3]+da*u,rest[4]+db*u,rest[5]+du*u,*rest[6:]) if u else rest
    v.parts[i]=part
    v.small[i]=f.extract(part,slice(None,None,4))

def restore_pads(f,v):
    for i,u in enumerate(v.squeeze):
        set_pad(f,v,i,u)
