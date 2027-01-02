"""Moving symmetric supports. Only the inputs are animated."""
import bpy,math
import numpy as np
from types import SimpleNamespace
from . import pair,dome,press_hands as hands,jelly_face as face,milk
_states={}
NAMES=('pair_push','duo_slide','duo_offset','duo_pump')
def clear():_states.clear()
def add_inputs(s,f):
    s['slide_duo']=True
    for k,v,lo,hi,tip in [('duo_slide',0.,-40.,40.,'每个底面的前后位移，毫米'),('duo_offset',22.,0.,35.,'每侧沿两中心连线拉开的距离，毫米'),('duo_pump',0.,0.,1.,'中缝喷嘴开度'),('duo_rate',23.,0.,40.,'牛奶满开流量，毫升每秒'),('duo_mu',.104,.01,1.45,'牛奶黏度')]:
        f.prop(s,k,v,lo,hi,tip)
    s['duo_manual']=False
def panel(l,s):
    b=l.box();b.label(text='移动双半球   /   牛奶',icon='MOD_PHYSICS')
    if s.get("press_lab"):b.prop(s,'["press_enter"]',text='双手靠近',slider=True)
    b.prop(s,'["duo_manual"]',text='手动调整')
    for name,label in [('duo_offset','拉开距离'),('duo_slide','前后错动'),('duo_force' if s['duo_manual'] else 'pair_push','相向挤压'),('ball_soft','两侧柔软度'),('ball_damp','组织阻尼'),('jelly_bounce','反馈弹性')]:
        b.prop(s,'["'+name+'"]',text=label,slider=True)
    b=l.box()
    for name,label in [('duo_pump','喷嘴开度'),('duo_rate','流量 mL/s'),('duo_mu','黏度')]:
        b.prop(s,'["'+name+'"]',text=label,slider=True)
    c=_states.get(s.as_pointer())
    if c and c.stats:
        b.label(text='两侧前后差    %.1f mm'%abs(c.stats['offset']))
        b.label(text='接触面间距    %.3f mm'%c.stats['gap'])
        b.label(text='已喷出    %.2f mL'%c.stats['total'])
        b.label(text='中缝附近    %.2f mL'%c.stats['near'])

class Live:
    def __init__(self,s):
        self.frame=s.frame_start-1;self.sig=None;self.stats=None
        self.q=self.u=self.mid=self.mv=self.z=self.w=self.slow=self.mood=0.
        self.lag=self.lagv=0.;self.last_x=None;self.last_v=0.
        self.milk=milk.Pour(s)
        self.hands=None
    def step(self,s,controls,draw):
        from . import flow as f
        push,x,spread,pump=controls[:4]
        enter=controls[4] if len(controls)>4 else 0.
        A,H,k,_=pair.material(s)
        D=A+.85+spread
        if self.hands is not None or s.get('press_lab'):
            D-=push*12.
            if self.hands is None:self.hands=hands.read(f)
        theta=math.asin(x/D)
        sn=math.sin(theta);cs=math.cos(theta)
        # The coordinates follow the instantaneous line between the two
        # support centres. Skin lags in its tangential direction.
        dt=s.render.fps_base/s.render.fps
        vx=0. if self.last_x is None else (x-self.last_x)/dt
        ax=(vx-self.last_v)/dt
        self.last_x=x;self.last_v=vx
        g=s['ball_soft'];stiff=s['tissue_stiff']
        omega,loss=dome.mode_coefficients(g,s['ball_damp'],s['jelly_bounce'],s['dome_follow'])
        o=float(omega[1]);dz=float(loss[0]);dy=float(loss[1]);oz=float(omega[0])
        count=max(4,math.ceil(dt*300.));h=dt/count
        q,u,mid,v,z,w,slow=self.q,self.u,self.mid,self.mv,self.z,self.w,self.slow
        samples=[(i/24,A*math.sqrt((1.-i/24)*(1.+(1.+k)*i/24))) for i in range(1,24)]
        for j in range(count):
            bend=11.*math.tanh(4.*(mid-.5*q)/11.)
            indent=max(0.,max(rad+t*((2.-t)*q+(1.-t)*bend)-D for t,rad in samples))
            react=indent*(.90+.55*stiff+.033*indent)+.018*max(0.,u)*min(1.,indent/3.)
            link=330.*(q-mid)+8.*(u-v)
            v+=h*(1.55*link-340.*mid-5.8*v-.28*react*o*o)
            mid+=v*h
            u+=h*(o*o*(g*push*47.-q-react)-2.*dy*o*u+.25*(132.*q-link))
            q+=u*h
            slow+=h*(indent-slow)/max(.04,s['tissue_relax'])
            target=(indent*(1.-s['tissue_creep'])+slow*s['tissue_creep'])*s['tissue_bulge']
            w+=h*(oz*oz*(target-z)-2.*dz*oz*w);z+=h*w
            self.mood=max(min(1.,indent/6.),self.mood*math.exp(-h*8.))
            friction=min(1.,indent/5.)*s['tissue_traction']*10.
            self.lagv+=h*(-o*o*self.lag-(2.*dy*o+friction)*self.lagv-ax*.52-friction*vx)
            self.lag+=h*self.lagv
        self.q,self.u,self.mid,self.mv,self.z,self.w,self.slow=q,u,mid,v,z,w,slow
        bend=11.*math.tanh(4.*(mid-.5*q)/11.)
        state=q,mid,bend,z,u,self.mood,slow
        p,depth=pair.points(f,s,state,D)
        t=np.maximum(0.,(p[:,2]-75.)/(H+.44*z+.14*depth))
        lag=13.*math.tanh(self.lag/13.)
        p[:,0]-=lag*t*(2.-t)
        rot=np.array([[cs,-sn],[sn,cs]])
        both={};force=0.;low=0.
        if self.hands is not None:
            for side in (-1,1):
                both[side],force,low=hands.contact(f,self.hands,s,side,push,enter,rot,D,p,draw)
            p=both[-1]
        wet=self.milk.advance(s,dt,p,rot,pump,draw)
        self.frame+=1
        if draw:
            for ob in s.objects:
                side=ob.get('pair_side')
                if not side:continue
                pts=p.copy()
                if side>0:
                    pts=np.roll(both.get(1,p).reshape(194,256,3),128,axis=1).reshape(-1,3)
                    pts[:,:2]*=-1.
                pts[:,:2]=pts[:,:2]@rot
                f.put(ob.data,pts,moving=True)
                ink=face.find(ob)
                if ink:
                    happy=max(0.,min(1.,(-u-50.)/340.))*(1.-self.mood)
                    damp=min(1.,wet*.72)
                    uv,_=face.decals([self.mood*(1.-damp),0.,happy*(1.-damp),damp])
                    f.put(ink.data,face.follow(SimpleNamespace(xyz=pts),uv,side*4.+.88*math.degrees(theta)),moving=True)
        self.stats=dict(hand=enter,compression=force,low=low,frame=self.frame,axis=q,offset=x*2.,spacing=2.*D*cs,depth=depth,lag=lag,gap=float(-2.*p[:,1].max()),height=float(p[:,2].max()-75.),**self.milk.stats)

def update(s,force=False):
    key=s.as_pointer();frame=s.frame_current
    cfg=(*(s[k] for k in pair.KEYS),s.render.fps,s.render.fps_base,s['duo_mu'],s['duo_rate'],s['duo_manual'])
    names=(*NAMES,'press_enter') if s.get('press_lab') else NAMES
    now=tuple(float(s[k]) for k in names)
    if s['duo_manual']:now=(s['duo_force'],*now[1:])
    sig=(frame,*cfg,*now)
    c=_states.get(key)
    if c and c.sig==sig and not force:return c.stats
    if c is None or frame<=c.frame or c.cfg!=cfg:
        c=Live(s);_states[key]=c
        if s['duo_manual']:
            c.frame=frame-1
            for _ in range(28):
                c.step(s,(*now[:3],0.,*now[4:]),False);c.frame-=1
    c.cfg=cfg
    curves={fc.data_path:fc for fc in s.animation_data.action.fcurves} if s.animation_data and s.animation_data.action else {}
    if c.frame>=frame:c.frame=frame-1
    while c.frame<frame:
        i=c.frame+1
        vals=now if i==frame or s['duo_manual'] else tuple(curves['["'+k+'"]'].evaluate(i) if '["'+k+'"]' in curves else value for k,value in zip(names,now))
        c.step(s,vals,i==frame)
    c.sig=sig
    return c.stats
