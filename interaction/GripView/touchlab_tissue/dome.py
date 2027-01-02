"""Fixed hemisphere. Variable footprint with a fixed support plane at z=75 mm."""
import math
import numpy as np
from . import jelly_finish

STATE=('film_indent','foot_radius','volume_height','dome_q','dome_v','dome_goal','dome_reference','dome_peak','dome_sag','dome_motion',
       'belly','bend','mid','mid_v','dome_weight','dome_enabled','dome_initial','dome_contact','dome_shear','dome_anchor','dome_touch','dome_kick','dome_follow')

def drive(e,v,s,dt):
    """Input-only support tests. Replay advances v.frame, not scene time."""
    mode=s.get('tissue_drive',0)
    if not mode:return
    i=v.frame+1 if dt>0. and v.frame is not None else s.frame_current
    dt0=s.render.fps_base/s.render.fps
    if mode==1:
        if i==6 and dt>0.:
            axis=np.array(s.get('tissue_axis',(1.,0.)),float)
            e.dome_v[1:]+=axis/max(1.e-6,float(np.linalg.norm(axis)))*float(np.clip(s.get('tissue_push',397.),0.,480.))
    elif mode==2:
        def travel(j):
            t=(j-6)*dt0
            if not 0.<t<2.:return 0.
            ramp=math.sin(.5*math.pi*min(1.,t/.35,(2.-t)/.35))**2
            return float(np.clip(s.get('tissue_stroke',11.5),0.,15.))*ramp*math.sin(5.*math.pi*t)
        if dt>0.:
            e.dome_v[0]+=.235*(travel(i+1)-travel(i)-travel(i-1)+travel(i-2))/dt0
        if v.drawing:
            if not hasattr(e,'_plate'):
                e._plate=next((obj for obj in s.objects if obj.get('tissue_plate')),None)
            if e._plate:
                e._plate.delta_location.z=travel(i)
            e.ball.delta_location.z=travel(i)

def start(f,e,v,s,dt):
    e.dome_enabled=bool(s.get('tissue_dome',False))
    if not e.dome_enabled:return
    e.jelly_bounce=float(np.clip(s.get('jelly_bounce',0.),0.,1.))
    if 'dome_foot' not in s:
        f.prop(s,'dome_foot',75.,75.,88.,'固定底面半径（毫米），控制侧面的展开程度')
    e.foot_radius=float(np.clip(s['dome_foot'],75.,88.))
    # Volume is defined by an equivalent ellipsoid, independent of the
    # current load. A wide base removes the undercut at resting gravity.
    e.volume_height=f.RADIUS-11.5*min(1.,(e.foot_radius-f.RADIUS)/12.)
    if not hasattr(e,'dome_q'):
        e.dome_q=np.zeros(3)
        e.dome_v=np.zeros(3)
        e.dome_initial=True
        e.dome_contact=0.
    if not hasattr(e,'mid'):
        e.mid=np.zeros(2)
        e.mid_v=np.zeros(2)
        e.bend=np.zeros(2)
        e.belly=0.
    if not hasattr(e,'_height'):
        e._height=np.clip((f.BALL_REST[f.CAP,2]-f.RADIUS)/f.RADIUS,0.,1.)
    drive(e,v,s,dt)
    e.resistance=float(np.clip(s.get('tissue_resistance',1.),0.,1.))
    e.transition=float(np.clip(s.get('tissue_transition',.90),0.,1.))
    e.travel_distance=float(np.clip(s.get('tissue_spread',.85),0.,1.))
    e.surround=float(np.clip(s.get('tissue_surround',1.),0.,1.))
    e.dome_follow=float(np.clip(s.get('dome_follow',.94),0.,1.25))
    e.dome_weight=float(np.clip(s.get('dome_weight',1.),0.,2.))
    # Gravity drives the unconstrained portion, with progressive stiffening.
    e.dome_reference=gravity_sag(v.gravity,e.gain,e.dome_weight)


# The three presets are tactile design targets, not measured tissue constants.
PRESET_KEYS=('ball_soft','ball_damp','tissue_creep','tissue_relax','tissue_bulge',
             'tissue_stiff','tissue_traction','tissue_jelly','dome_weight','dome_follow')
PRESETS=((1.,.29,.39,.295,.91,.34,.95,.22,1.04,.94),
         (.82,.62,.27,.18,.78,.78,.80,.26,.74,.71),
         (1.,.22,.31,.38,.94,.145,1.,.17,1.04,1.20))
def apply(f,s,kind):
    if 'dome_follow' not in s:
        f.prop(s,'dome_follow',.94,0.,1.25,'深层横移范围与剪切柔顺性')
    else:
        s.id_properties_ui('dome_follow').update(max=1.25,soft_max=1.25)
    for key,value in zip(PRESET_KEYS,PRESETS[kind]):
        s[key]=value
    if not s.get('jelly_face'):jelly_finish.finish(f.roles(s)['ball'])
    s.update_tag()

def transfer(f,e,v,pos,B,dt,traction,patch):
    """Integrate tangential travel at the contact, separately from skin slip."""
    if not e.dome_enabled:return
    if not hasattr(e,'dome_anchor'):
        e.dome_anchor=np.zeros(2)
        e.dome_touch=0.
    e.dome_kick=0.
    mass=e.pad.sum()
    a=e.pad/max(1.,mass)
    held=min(1.,mass/640.)
    old=e.dome_touch
    e.dome_touch=held
    if v.palm_origin is None or dt<=0 or not e.gain:
        e.dome_anchor.fill(0.)
        return
    delta=pos-v.palm_origin
    if np.linalg.norm(delta)>90.:
        e.dome_anchor.fill(0.)
        return
    if held:
        pivot=np.array([(a*g).sum() for g in (f.SX,f.SY,e._rest_z)])
        delta=delta+(B@getattr(e,'last_basis',B).T-np.eye(3))@(pivot-v.palm_origin)
        # Impact momentum is applied only as new material enters contact.
        velocity=max(0.,-delta[2]/dt-120.)
        e.dome_kick=min(158.,velocity*.25)*max(0.,held-old)*e.gain
        wet=float((v.h[::3,::3]*a).sum())
        stick=traction*min(1.,e.dome_follow)*e.gain*min(held,old)/(1.+.52*wet)
        e.dome_anchor+=delta[:2]*stick
    if not held or not traction:
        e.dome_anchor.fill(0.)
    else:
        limit=16.*e.dome_follow*e.gain*held**.5
        e.dome_anchor*=min(1.,limit/max(1.e-6,np.linalg.norm(e.dome_anchor)))*math.exp(-dt*.64)

def cap(f,e,x,y,rest=False):
    """Upper branch of the deformed family of horizontal sections.
    The undeformed latitude is t=z/R. Each section remains circular
    before the local indentation and is allowed to overhang the foot.
    """
    R=f.RADIUS
    sag=e.dome_reference if rest else e.dome_sag
    H=R-sag
    A=e.foot_radius
    k=4.*(e.volume_height-H)/H if rest else e.belly
    a,b=e.dome_q[1:]
    rr=x*x+y*y
    # Exact root for the linear shear. Refine on the curved neutral axis.
    p=a*x+b*y+.5*k*A**2
    m=A*A*(1.+k)+a*a+b*b
    D=p*p+m*(A*A-rr)
    t=np.maximum(0.,(p+np.sqrt(np.maximum(0.,D)))/m)
    if not rest and e.bend@e.bend>1.e-7:
        # The upper root must be bracketed near the silhouette where
        # a Newton step alone would jump to the underside.
        ax,ay=e.bend
        u=np.clip(p/m,0.,1.)
        for _ in range(2):
            dx=x-u*(a+ax*(1.-u));dy=y-u*(b+ay*(1.-u))
            vx=a+ax*(1.-2.*u);vy=b+ay*(1.-2.*u)
            slope=A*A*(k-2.*u*(1.+k))+2.*(dx*vx+dy*vy)
            u=np.clip(u+.5*slope/(A*A*(1.+k)+vx*vx+vy*vy+2.*(dx*ax+dy*ay)),0.,1.)
        dx=x-u*(a+ax*(1.-u));dy=y-u*(b+ay*(1.-u))
        D=A**2*(1.-u)*(1.+u+k*u)-dx*dx-dy*dy
        t=u+np.sqrt(np.maximum(0.,D)/m)
        for _ in range(3):
            dx=x-t*(a+ax*(1.-t));dy=y-t*(b+ay*(1.-t))
            err=A**2*(1.-t)*(1.+t+k*t)-dx*dx-dy*dy
            slope=A**2*(2.*t*(1.+k)-k)-2.*(dx*(a+ax*(1.-2.*t))+dy*(b+ay*(1.-2.*t)))
            t=np.maximum(u,t+np.where(D>0.,err/np.maximum(1.,slope),0.))
    return np.where((D>=0.)&(t>0.),R+H*t,R)

def body(f,e,v,dt):
    # Damped global modes. Forces are in mm/s². Hand pressure, eccentric
    # loading, water impacts and lateral pull act on the supported mass.
    R=f.RADIUS
    load=e.pad+f.LOAD@v.h@f.LOAD.T*.55
    load=np.maximum(0.,load)*e._edge
    amount=float(load.sum())
    a=load/max(1.,amount)
    moment=np.array([(a*f.SX).sum(),(a*f.SY).sum()])/R
    pull=np.sum(e.tissue_shear*a,axis=(1,2))
    g=e.dome_reference
    goal=np.zeros(3)
    goal[0]=g+min(6.,amount*.00105)
    goal[1:]=e.dome_anchor+.20*pull-moment*min(amount/920.,1.8)
    # More compliant supports allow greater shear before slip. Keep the
    # original travel and stiffness for all settings through 1.0.
    extra=max(0.,e.dome_follow-1.)
    goal[1:]*=min(1.,(16.*(1.+extra))/max(.001,np.linalg.norm(goal[1:])))
    q=e.dome_q;u=e.dome_v
    omega,damp=mode_coefficients(e.gain,e.damping,e.jelly_bounce,e.dome_follow)
    # A second mass for the interior. Couple it elastically to the
    # crown and a fixed base. Give the coupled spring equal opposing
    # forces, plus internal damping proportional to the relative speed.
    if not e.gain:
        q.fill(0.);u.fill(0.)
        e.mid.fill(0.);e.mid_v.fill(0.)
    elif dt>0.:
        n=max(1,math.ceil(dt*300.));h=dt/n
        u[0]+=(min(30.,e.hit*.018)+e.dome_kick)*(1.+.62*e.jelly_bounce)
        for _ in range(n):
            link=330.*(q[1:]-e.mid)+8.*(u[1:]-e.mid_v)
            e.mid_v+=h*(1.55*link-340.*e.mid-5.8*e.mid_v)
            e.mid+=h*e.mid_v
            u+=h*(omega**2*(goal-q)-2.*damp*omega*u)
            u[1:]+=h*.25*(132.*q[1:]-link)
            q+=h*u
    else:
        q[:]=goal;u.fill(0.)
        e.mid[:]=q[1:]*(511.5/851.5);e.mid_v.fill(0.)
    q[0]=np.clip(q[0],-3.,23.)
    # Bound oscillation before the slope turns vertical.
    size=float(np.linalg.norm(q[1:]))
    stop=20.*(1.+extra)
    if size>stop:
        normal=q[1:]/size
        q[1:]=normal*stop
        u[1:]-=normal*max(0.,float(normal@u[1:]))
    e.dome_initial=False
    e.dome_goal=goal
    e.dome_sag=float(q[0])
    e.dome_motion=float(np.linalg.norm(q[1:]))
    e.speed=max(e.speed,float(abs(u).max()),float(abs(goal-q).max())*15.)
    # Match the moving interior and crown with a quadratic in height.
    r=4.*(e.mid-.5*q[1:])
    e.bend=r*(11.*math.tanh(float(np.linalg.norm(r))/11.)/max(1.e-8,float(np.linalg.norm(r))))
    e.speed=max(e.speed,float(abs(e.mid_v).max()))

def contact_roof(roof):
    # The overhanging shoulder has a vertical silhouette. Conservative
    # sampling just at that discontinuity avoids blending it into empty space.
    wide=np.maximum.reduce([roof,np.roll(roof,1,axis=0),np.roll(roof,-1,axis=0)])
    wide=np.maximum.reduce([wide,np.roll(wide,1,axis=1),np.roll(wide,-1,axis=1)])
    return roof+np.maximum(0.,wide-roof-1.3)*.85

def publish(f,e,v,dt):
    R=f.RADIUS
    body(f,e,v,dt)
    from . import grasp
    A=e.foot_radius
    local=e.dent.copy()
    grasp.support(f,e,v,local)
    # Keep local pressure inside the anchored footprint. Translation of
    # z by this field has unit Jacobian. The whole wall takes up the loss.
    fade=np.clip((A-np.sqrt(f.RHO2))/10.,0.,1.)
    local*=fade*fade*(3.-2.*fade)
    if v.grip_effort>0.:
        e.grip_local=local
        e.grip_dy,e.grip_dx=np.gradient(local)
    H=R-e.dome_sag
    # Integral of pi A² [1-t²+k t(1-t)] H dt equals rest + removed.
    e.belly=(4.*(e.volume_height-H)+6.*float(local.sum())/(math.pi*A**2))/H
    e.film_indent=local
    roof=cap(f,e,f.X,f.Y)-local
    e.contact_roof=contact_roof(roof)
    e.dent[:]=f.SPHERE-roof
    e.squash=e.dome_sag
    e.az=R;e.radial=1.
    e.tissue_crest=max(0.,float(-e.dent.min()))
    e.peak=float(e.dent.max())
    e.dome_peak=float(max(0.,local.max()+e.dome_sag-e.dome_reference))
    e.active=bool(e.speed>.002 or abs(local).max()>.001)
    e.offset.fill(0.);e.drift.fill(0.)
    e.ball.location=(0.,0.,0.);v.o['film'].location=(0.,0.,0.)
    v.base[:]=np.where(v.ok,roof,v.rest)
    v.bed[:]=np.where(v.ok,v.base,-40.)
    v.slopes=(np.diff(v.bed,axis=0),np.diff(v.bed,axis=1))
    ids=f.CAP
    e.xyz[:]=f.BALL_REST
    e.xyz[:ids[0],:2]*=A/R
    e.xyz[:ids[0],2]=R
    t=e._height
    # The deformation acts on complete latitudes, including the flanks.
    # The fixed disk remains exactly pinned. Local impressions are a
    # vertical shear of this solid, evaluated at the displaced position.
    scale=(A/R)*np.sqrt(1.+e.belly*t/(1.+t))
    xy=f.BALL_REST[ids,:2]*scale[:,None]+t[:,None]*(e.dome_q[1:]+(1.-t[:,None])*e.bend)
    e.xyz[ids,:2]=xy
    e.xyz[ids,2]=R+H*t-f.sample(local,*xy.T,0.)
    f.put(e.ball.data,e.xyz)
    e.ready=True

def setup(f,s):
    s['tissue_dome']=True
    f.prop(s,'tissue_resistance',1.,0.,1.,'多点受力反馈权重')
    f.prop(s,'tissue_surround',1.,0.,1.,'让指腹挤开的组织优先向接触边缘移动')
    f.prop(s,'dome_weight',1.,0.,2.,'固定底面以上的自重载荷')
    b=f.roles(s)['ball']
    apply(f,s,2)
    f.prop(s,'dome_foot',87.,75.,88.,'固定底面半径（毫米）')
    s.update_tag()

def gravity_sag(gravity,gain,weight):
    return 15.8*math.tanh(.84*gravity/9.81*gain*weight)

def mode_coefficients(gain,damping,bounce,follow):
    extra=max(0.,follow-1.)
    omega=np.array([24.,16.,16.])*(1.15-.22*gain)
    omega/=1.+.62*extra
    damp=np.array([.14,.105,.105])+.56*max(.14,damping)
    damp*=1.-bounce*np.array([.56,.23,.23])
    return omega,damp
