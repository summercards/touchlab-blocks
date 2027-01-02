"""Symmetric soft contact between two equal, clamped tissue domes.
Length in mm. Both bodies use the same live material inputs as dome.py.
"""
import math,numpy as np,bpy
from types import SimpleNamespace
from . import jelly_face as face,dome
_busy=False
_last={}
FLOOR=75.
KEYS=(*dome.PRESET_KEYS,'jelly_bounce','dome_foot','flow_gravity')
def configure(s,source):
    for name in KEYS:
        s[name]=source[name]
        s.id_properties_ui(name).update_from(source.id_properties_ui(name))
    s['duo_fixed']=True
    s['duo_manual']=False
    from . import flow
    flow.prop(s,'duo_force',0.,0.,1.,'暂停时手动改变外侧推力')
    s.id_properties_ui('pair_push').update(description='相向挤压的载荷曲线')
def limit(x,stop,w):
    # Rounded contact edge with a true planar patch inside the active region.
    a=np.maximum(0.,w-np.abs(x-stop))
    return np.minimum(x,stop)-a*a/(4.*w)
def material(s):
    A=s['dome_foot'];gain=s['ball_soft'];b=s['jelly_bounce']
    H=FLOOR-dome.gravity_sag(s['flow_gravity'],gain,s['dome_weight'])
    k=4.*(FLOOR-11.5*min(1.,(A-FLOOR)/12.)-H)/H
    return A,H,k,A+3.8
def solve(s):
    # Integrate the shared lateral, interior and vertical modes. Mirror symmetry
    # makes contact a unilateral constraint at the midplane. The reaction force
    # acts on both the bulk and the crown and vanishes when they separate.
    A,H,k,D=material(s)
    g=s['ball_soft'];stiff=s['tissue_stiff'];damp=s['ball_damp'];bounce=s['jelly_bounce']
    omega,loss=dome.mode_coefficients(g,damp,bounce,s['dome_follow'])
    o=float(omega[1]);dz=float(loss[0]);dy=float(loss[1]);oz=float(omega[0])
    frame=s.frame_current;samp=frame+s.frame_subframe
    anim=s.animation_data.action if s.animation_data else None
    curve=next((x for x in anim.fcurves if x.data_path=='["pair_push"]'),None) if anim and not s['duo_manual'] else None
    f=s.render.fps/s.render.fps_base
    n=max(4,math.ceil(300./f));dt=1./(f*n)
    q=u=mid=v=z=w=slow=react=mood=0.
    start=max(s.frame_start,frame-int(f*10)) if curve else frame-int(f*2)
    amount=s['duo_force'] if s['duo_manual'] else s['pair_push']
    samples=[(i/20,A*math.sqrt((1.-i/20)*(1.+(1.+k)*i/20))) for i in range(1,20)]
    for i in range(start,frame+1):
        force=curve.evaluate(i) if curve and i!=frame else amount
        for j in range(n):
            # Load applied on the free outside wall. Same clamped base and
            # coupled internal mass as the hand-contact scene.
            bend=11.*math.tanh(4.*(mid-.5*q)/11.)
            indent=max(0.,max(rad+t*((2.-t)*q+(1.-t)*bend)-D for t,rad in samples))
            react=indent*(.90+.55*stiff+.033*indent)+.018*max(0.,u)*min(1.,indent/3.)
            link=330.*(q-mid)+8.*(u-v)
            v+=dt*(1.55*link-340.*mid-5.8*v-.28*react*o*o)
            mid+=v*dt
            u+=dt*(o*o*(g*force*47.-q-react)-2.*dy*o*u+.25*(132.*q-link))
            q+=u*dt
            slow+=dt*(indent-slow)/max(.04,s['tissue_relax'])
            target=(indent*(1.-s['tissue_creep'])+slow*s['tissue_creep'])*s['tissue_bulge']
            w+=dt*(oz*oz*(target-z)-2.*dz*oz*w)
            z+=dt*w
            mood=max(min(1.,indent/6.),mood*math.exp(-dt*8.))
    bend=11.*math.tanh(4.*(mid-.5*q)/11.)
    return q,mid,bend,z,u,mood,slow

def volume(p):
    rings=p.reshape(194,256,3)
    a=rings[:-1];b=np.roll(a,-1,axis=1);d=rings[1:];c=np.roll(d,-1,axis=1)
    return abs(np.einsum('ijk,ijk->',a-c,np.cross(b,d))/6.)
def points(f,s,state,distance=None):
    A,H,k,D=material(s);q,mid,bend,z,u,mood,slow=state
    if distance is not None:D=distance
    rest=f.BALL_REST.astype(float)
    t=np.clip((rest[:,2]-FLOOR)/FLOOR,0.,1.)
    scale=(A/FLOOR)*np.sqrt(1.+k*t/(1.+t))
    x=rest[:,0]*scale;y=rest[:,1]*scale
    # A shoulder can spread more than the crown. No translation or
    # volume correction is allowed to move a support vertex.
    shift=t*((2.-t)*q+(1.-t)*bend)
    free=y+shift
    depth=max(0.,float(free.max()-D))
    c=np.clip((depth*.70+z*.30)/A,0.,.32)
    outward=np.maximum(0.,-y/A)
    free+=A*c*.94*outward*t*(2.-t)
    free-=.31*shift*outward**2
    free-=D
    limitwidth=2.1+min(9.,depth*.60)
    wall=limit(free,-.012,limitwidth)
    # Inward compression expands the exposed upper shoulder and raises
    # the crown. Apply a volume correction *only* in the free direction.
    lift=.44*z+.14*depth
    p=np.column_stack((x,wall,FLOOR+t*(H+lift)))
    r=np.column_stack((x,y,FLOOR+t*H))
    v0=volume(r);v=volume(p)
    side=t*(2.-t)*(.83+.32*np.maximum(0.,y/A))
    wide=p.copy();wide[:,0]*=1.+side
    p[:,0]*=1.+side*((v0-v)/(volume(wide)-v))
    if not s.get('press_lab'):p[t==0.]=np.column_stack((x[t==0.],y[t==0.]-D,np.full((t==0.).sum(),FLOOR)))
    return p,depth
def update(s,force=False):
    global _busy
    if _busy or not s.get('jelly_pair'):return
    if s.get('slide_duo'):
        from . import slide
        if _busy:return
        _busy=True
        try:return slide.update(s,force)
        finally:_busy=False
    if not s.get('duo_fixed'):
        from . import pair_legacy
        return pair_legacy.update(s,force)
    from . import flow as f
    key=s.as_pointer()
    sign=(s.frame_current,s.frame_subframe,s['pair_push'],s['duo_manual'],s['duo_force'],*(s[k] for k in KEYS),s.render.fps,s.render.fps_base)
    if not force and _last.get(key,(None,))[0]==sign:return _last[key][1]
    _busy=True
    try:
        state=solve(s);q,mid,bend,z,u,mood,slow=state
        p,depth=points(f,s,state)
        gap=-2.*p[:,1].max()
        stats=dict(depth=depth,speed=u,mode=mid,expression=mood,height=float(p[:,2].max()-FLOOR),axis=q,width=float(np.ptp(p[:,0])),gap=float(gap))
        for ob in s.objects:
            side=ob.get('pair_side')
            if not side:continue
            pts=p
            if side==1:
                pts=p.reshape(194,256,3)[:,(-np.arange(256))%256,:].reshape(-1,3).copy()
                pts[:,1]*=-1.
            f.put(ob.data,pts,moving=True)
            ink=face.find(ob)
            if ink:
                happy=max(0.,min(1.,(-u-50.)/340.))*(1.-mood)
                uv,_=face.decals([mood,0.,happy,0.])
                f.put(ink.data,face.follow(SimpleNamespace(xyz=pts),uv,side*4.),moving=True)
        _last[key]=(sign,stats)
        return stats
    finally:_busy=False

@bpy.app.handlers.persistent
def changed(s,dg=None):
    if s and s.get('jelly_pair'):update(s)
@bpy.app.handlers.persistent
def clear(*args):
    from . import pair_legacy
    from . import slide
    slide.clear()
    _last.clear();pair_legacy.clear()
def hooks(install):
    clear()
    h=bpy.app.handlers
    for ls,fn in ((h.frame_change_post,changed),(h.depsgraph_update_post,changed),(h.load_pre,clear),(h.undo_pre,clear),(h.redo_pre,clear)):
        if install and fn not in ls:ls.append(fn)
        if not install and fn in ls:ls.remove(fn)
def panel(l,s):
    if s.get('slide_duo'):
        from . import slide
        return slide.panel(l,s)
    if not s.get('duo_fixed'):
        from . import pair_legacy
        return pair_legacy.panel(l,s)
    b=l.box();b.label(text='固定双半球   /   同材质',icon='MOD_PHYSICS')
    b.prop(s,'["duo_manual"]',text='手动施力')
    if s['duo_manual']:b.prop(s,'["duo_force"]',text='相向推力',slider=True)
    else:b.prop(s,'["pair_push"]',text='动画推力',slider=True)
    for k,n in (('ball_soft','两侧柔软度'),('ball_damp','组织阻尼'),('jelly_bounce','反馈弹性'),('tissue_relax','慢层回弹时间'),('tissue_bulge','周围隆起')):
        b.prop(s,'["'+k+'"]',text=n,slider=True)
    row=_last.get(s.as_pointer())
    if row:
        b.label(text='单侧受阻    %.2f mm'%row[1]['depth'])
        b.label(text='当前高度    %.2f mm'%row[1]['height'])
        b.label(text='最小间隙    %.2f mm'%row[1]['gap'])
