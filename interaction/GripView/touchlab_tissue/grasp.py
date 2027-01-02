"""Force-limited hand control on a moving supported dome. Distances in mm."""
import numpy as np

def intent(f,v,e,stiff):
    w=v.o['wrist']
    closing=f.ease((f.slider_value(w.get('grip',0.))-.30)/.32)
    drive=f.slider_value(w['force'])*closing*f.ease(f.slider_value(w['open'])/.45)
    # Require a supported palm or multiple loaded fingers. Never attract
    # a free hand to the receiver based on the force slider alone.
    loaded=f.ease(float(e.pad.sum())/250.)*f.ease(float(e.patch_area.sum())/380.)
    support=max(f.ease(float(e.patch_area[5])/80.),f.ease(float(np.partition(e.patch_area[:5],-2)[-2])/40.))
    v.grip_effort=drive*loaded*support if not (v.vessel or v.hand_up or float(v.h.max())>.025) else 0.
    e.grip_effort=v.grip_effort
    v.grip_hold=v.grip_effort*e.gain/(1.+.65*stiff)
    v.grip_gaps=np.full(5,1.e4)

def support(f,e,v,local):
    # Compliance shared by palm and bulk. The rigid remainder is handled
    # by Flow's ordinary whole-hand nonpenetration correction.
    if v.grip_hold<=0.:return
    pos,B=v.local_pose(v.o['wrist'])
    p=v.palm_rest[v.bottom]@B.T+pos
    from . import dome
    R=f.RADIUS
    e.belly=4.*(e.volume_height-R+e.dome_sag)/(R-e.dome_sag)
    deficit=dome.cap(f,e,*p[:,:2].T)-f.sample(local,*p[:,:2].T,0.)-p[:,2]
    cost=deficit.max()
    if cost<=0.:return
    a=np.exp((deficit-cost)/2.)
    x,y=(a@p[:,:2])/a.sum()
    depth=min(cost+1.3,16.)*v.grip_hold
    width=min(1.,(e.foot_radius-R)/12.)
    depth+=min(cost*.16,1.8)*width*v.grip_hold
    local+=depth*np.exp(-((f.X-x)**2+(f.Y-y)**2)/(2.*(29.+3.*width)**2))


def distance(f,e,p,normal=False):
    # Invert the same vertical shear and horizontal latitude map used
    # by dome.publish. This stays regular even on the overhanging flank.
    R=f.RADIUS
    x,y,z=p.T
    H=R-e.dome_sag
    t=(z-R+f.sample(e.grip_local,x,y,0.))/H
    a,b=e.dome_q[1:];u,v=e.bend
    dx=x-t*(a+u*(1.-t));dy=y-t*(b+v*(1.-t))
    phi=dx*dx+dy*dy-e.foot_radius**2*(1.-t)*(1.+t+e.belly*t)
    nz=(e.foot_radius**2*(2.*t*(1.+e.belly)-e.belly)-2.*(dx*(a+u*(1.-2.*t))+dy*(b+v*(1.-2.*t))))/H
    gx=2.*dx;gy=2.*dy
    if normal:
        gx+=nz*f.sample(e.grip_dx,x,y,0.)
        gy+=nz*f.sample(e.grip_dy,x,y,0.)
    mag=np.maximum(.01,np.sqrt(gx*gx+gy*gy+nz*nz))
    gap=phi/mag
    foot=np.where(x*x+y*y<=e.foot_radius**2,z-(R+.25),1.e4)
    if not normal:return np.minimum(gap,foot)
    n=np.column_stack((gx,gy,nz))/mag[:,None]
    n[foot<gap]=(0.,0.,1.)
    return np.minimum(gap,foot),n

def close(f,v,i,pos,B,free,yaw,prior):
    e=v.soft;power=v.grip_effort
    _,angle,_=prior
    # Bias closure towards the PIP and distal joint. The dorsal surface
    # of a curled finger can contact first, so test the whole finger.
    tendon=np.array([.54,.71,.56]) if i!=4 else np.array([.72,.27,.16])
    spring=power*(np.array([-.14,.10,.14]) if i!=4 else np.array([-.20,.24,.31]))
    if i==4:
        # Interpolate a neutral opposed pose when a vertical fit has fully
        # opened the thumb in response to a near-vertical flank.
        neutral=np.array([.03,.31,.18])
        angle=angle+f.ease(power/.65)*(neutral-angle)
    bias=angle+spring
    broad=f.ease((e.foot_radius-f.RADIUS)/10.)*f.ease(power/.7)
    if i!=4 and broad>0.:
        # Keep flexion tension in the distal links when the knuckle is
        # unloaded by the palm. The tendon search still limits closure.
        bias+=broad*(np.array([.12,.815,.625])-bias)
    small=v.small[i];part=v.parts[i]
    aim=.22-.95*v.squeeze[i]*power
    def probe(d,p):
        a=bias+d*tendon
        q=f.finger_xyz(p,pos,B,-a,yaw)
        g=distance(f,e,q)
        if i==4 or broad>0.:
            # The base can compress without blocking thumb opposition.
            base=v.phalanx[i] if p is part else v.phalanx[i][::4]
            g+=np.where(base==0,((1.05+.22*broad)*power if i==4 else 1.18*broad),0.)
        j=int(np.argmin(g))
        return g[j]-aim,q[j],a
    low=-.60 if i==4 else -.32;high=(.65 if i==4 else .24+.45*broad)*power
    if probe(low,small)[0]<0.:return prior
    for _ in range(10):
        mid=(low+high)*.5
        if probe(mid,small)[0]<0.:high=mid
        else:low=mid
    d,p,a=probe(low,part)
    if d<-.13:
        for _ in range(3):
            low+=max(-.035,d/87.)
            d,p,a=probe(low,part)
            if d>-.13:break
    if d<-.35:return prior
    gaps=distance(f,e,f.finger_xyz(part,pos,B,-a,yaw))
    end=v.phalanx[i]==2
    if broad>0. and gaps[end].min()>.12:
        # If the proximal segment limits motion, curl the remaining links
        # independently. Keep every digit within its compression allowance.
        mobile=v.phalanx[i]!=0
        axis=np.array([0.,.50,1.])
        lo=0.;hi=min(.51*broad,max(0.,1.31-a[2]))
        for _ in range(9):
            t=.5*(lo+hi)
            pose=a+t*axis
            trial=f.finger_xyz(part,pos,B,-pose,yaw)
            check=distance(f,e,trial)
            if check[mobile].min()>=aim-.05:
                lo=t;gaps=check;p=trial[check.argmin()];d=check.min()-aim
            else:hi=t
        a=a+lo*axis
    worst=gaps.min()
    if worst < -2.:return prior
    return p,a,max(0.,d)

def seat(f,v,i,pos,B,a,yaw):
    from . import squeeze
    e=v.soft;part=v.parts[i];idx=part[9]
    q=f.finger_xyz(part,pos,B,-a,yaw)
    g,n=distance(f,e,q,True)
    if g.min()>.85 and v.squeeze[i]:
        from . import tissue_solver
        rest=v.rest_parts[i]
        uncompressed=f.finger_xyz(rest,pos,B,-a,yaw)
        if distance(f,e,uncompressed).min()>.75:
            e.tissue_load[i]=v.squeeze[i]=v.cushions[i][0].value=0.
            tissue_solver.set_pad(f,v,i,0.)
            part=rest;q=uncompressed
            g,n=distance(f,e,q,True)
    aim=.17
    # A finite pad conforming band under compressive force. No adhesion
    # beyond contact. Limit tangential changes to the pad, never the root.
    load=float(v.squeeze[i])*v.grip_effort
    width=.05+2.3*load
    delta=g-aim
    fade=np.clip(delta/width,0.,1.)
    move=-delta*(1.-fade*fade*(3.-2.*fade))
    shift=n*move[:,None]
    q+=shift
    g,n=distance(f,e,q,True)
    extra=np.maximum(0.,aim-g)
    shift+=extra[:,None]*n;q+=extra[:,None]*n
    g+=extra
    tip=v.phalanx[i]==2
    v.grip_gaps[i]=float(g[tip].min())
    valid=g.min()<.75
    if not valid:e.tissue_load[i]=0.
    squeeze.shares(e)
    rest=part[1];ang=-np.cumsum(a)
    M=B@rest@f.rot_z(yaw)
    for j in range(3):
        cs=np.cos(ang[j]);sn=np.sin(ang[j])
        mat=M@np.array([[1.,0.,0.],[0.,cs,-sn],[0.,sn,cs]])@rest.T
        take=v.phalanx[i]==j
        v.output[idx[take]]+=shift[take]@mat
    v.fit_mm=max(v.fit_mm,float(np.max(np.linalg.norm(shift,axis=1))))
    v.digit_skin=(q,g)
    v.clearances[i]=g.min()
    v.touch_count+=int(valid)
    v.patch_size+=int((g<.8).sum())
    j=int(np.argmin(g))
    return q[j].copy(),float(g[j])
