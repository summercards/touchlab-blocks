"""Viewport diagnostics for the gravity lab. All loads come from the current step."""
import blf
import gpu
import numpy as np
from . import overlay as ov
from .cushion import NAMES

NORMAL=(.15,.94,1.,1.)
FRICTION=(1.,.40,.86,1.)
SLIDE=(1.,.66,.14,1.)
MINT=(.34,.94,.70,1.)
SUPPORT=(.64,1.,.24,1.)
RULE=(.18,.26,.38,1.)


def _mark(cv,xy,slip,k):
    if slip:
        for radius,color in [(7,ov.INK),(5,SLIDE)]:
            a=np.array([radius*k,0.])
            b=a[::-1]
            cv.quad(xy+a,xy+b,xy-a,xy-b,color)
    else:
        cv.disk(xy,5.8*k,ov.INK)
        cv.disk(xy,3.6*k,ov.WHITE)


def _arrow(cv,start,vector,color,k):
    length=np.linalg.norm(vector)
    if not np.isfinite(length) or length<2*k:return
    direction=vector/length
    end=start+min(length,62*k)*direction
    half=min(length*.28,4.5*k)
    base=end-2.*half*direction
    offset=half*np.array([-direction[1],direction[0]])
    for extra,col in [(1.4*k,ov.INK),(0.,color)]:
        cv.segment(start,base+direction*half,2.4*k+2*extra,col)
        flank=offset*(1+1.35*extra/half)
        tip=end+2*extra*direction
        cv.quad(base+flank-extra*direction,tip,base-flank-extra*direction,base,col)


def _contacts(ctx,cv,items,o,k,pickup=False):
    """Project only visible origins. A force parallel to the view has no arrow."""
    matrix=np.asarray(ctx.region_data.perspective_matrix,dtype=float)
    half=np.array([ctx.region.width,ctx.region.height])*.5
    points=[]
    for hit in items:
        q=matrix[:,:3]@hit['pos']+matrix[:,3]
        if not np.isfinite(q).all() or q[3]<=1.e-7 or np.any(abs(q[:3])>q[3]):continue
        ndc=q[:2]/q[3]
        xy=(ndc+1)*half
        if o.arrows:
            # Local screen-space derivative at the contact, in px/mm. This
            # avoids projecting a vector endpoint behind a perspective camera.
            jac=(matrix[:2,:3]-ndc[:,None]*matrix[3,:3])*half[:,None]/q[3]
            for key,color in [('fn',NORMAL),('ft',FRICTION)]:
                _arrow(cv,xy,jac@hit[key]*7.,color,k)
        if o.contacts:points.append((xy,hit['slip'],pickup and hit.get('segment')==15))
    for xy,slip,palm in points:
        if palm:
            cv.disk(xy,10*k,ov.INK)
            cv.disk(xy,8.5*k,MINT)
            cv.disk(xy,6.8*k,ov.INK)
        _mark(cv,xy,slip,k)


def _floor(ctx,cv,info,o,k):
    """Draw the vertical reaction at the current centre of ground pressure."""
    point=info.get('floor_point')
    load=info['floor']
    if point is None or load<=0.:return
    m=np.asarray(ctx.region_data.perspective_matrix,dtype=float)
    q=m[:,:3]@point+m[:,3]
    if not np.isfinite(q).all() or q[3]<=1.e-7 or np.any(abs(q[:3])>q[3]):return
    half=np.array([ctx.region.width,ctx.region.height])*.5
    ndc=q[:2]/q[3]
    xy=(1.+ndc)*half
    if o.arrows:
        direction=(m[:2,2]-ndc*m[3,2])*half/q[3]
        _arrow(cv,xy,direction*load*7.,SUPPORT,k)
    if o.contacts:
        cv.disk(xy,6*k,ov.INK)
        cv.disk(xy,4*k,SUPPORT)


def legend(ctx,cv,data,k):
    info=data['info']
    left=max([0]+[v.width for v in ctx.area.regions if v.type=='TOOLS' and v.width>2])
    width=ctx.region.width-left
    if width<360 or ctx.region.height<240:return
    wave='field' in info
    compact=ctx.region.height<420 or width<610
    pickup='height' in info
    extra=40 if pickup else 0
    height=(204 if compact else 416)+extra
    if wave:
        # Leave room for recording margins and large deformations.
        height=254 if compact else 448
        k=min(k,1.10,(ctx.region.height-48)/height,max(.75,width/1000))
        x=left+24
        y=24
    else:
        k=min(k,(ctx.region.height-32)/height,max(.75,width/1000))
        x=left+14*k
        y=16*k
    cv.rect(x,y,222*k,height*k,(.023,.047,.093,.95))
    cv.rect(x,y+(height-2)*k,222*k,2*k,NORMAL)
    x+=14*k
    top=y+height*k
    def at(dx,dy):
        return np.array([x+dx*k,top-dy*k])
    def label(dx,dy,text,size=13,color=ov.WHITE,max_width=0):
        if max_width:
            blf.size(0,round(size*k))
            if blf.dimensions(0,text)[0]>max_width*k:
                while text and blf.dimensions(0,text+'…')[0]>max_width*k:text=text[:-1]
                text+='…'
        cv.text(*at(dx,dy),size*k,text,color)
    def rule(dy):
        cv.rect(*at(0,dy),194*k,k,RULE)
    hits=info['contacts']
    label(0,28,str(info['name']),16,max_width=194)
    label(0,51,info['status'],14,MINT if hits or (wave and info['floor']>0.) else SLIDE,110)
    label(126,51,'%.2f s'%info['time'],13,ov.SOFT)
    rule(64)
    if wave:
        if info.get('mounted'):
            label(0,86,'组织最大位移',13,ov.SOFT)
            label(0,111,'%.2f mm'%info['peak'],17)
            label(0,133,'手部行程' if info['fruit'] else '板面位移',13,ov.SOFT)
            label(106,133,'%+.1f mm'%info['movement'],14,NORMAL)
            label(0,155,'固定处偏移',13,ov.SOFT)
            label(106,155,'%.3f mm'%info['anchor'],13)
            label(0,178,'接触 / 滑动',13,SUPPORT)
            label(106,178,'%d / %d'%(len(hits),sum(h['slip'] for h in hits)),14,SUPPORT)
        else:
            # All dimensions are measured on the actual surface. A positive loss
            # of height indicates flattening relative to the unloaded sphere.
            loss=100.*(1.-info['size_z']/max(info['rest'],1.e-6))
            label(0,86,'球高 / 横宽',13,ov.SOFT)
            label(106,86,'单位 mm',12,ov.SOFT)
            label(0,111,'%.1f / %.1f'%(info['size_z'],info['size_x']),17,max_width=194)
            label(0,133,'竖向压缩',13,ov.SOFT)
            label(106,133,'%+.1f%%'%loss,14,NORMAL)
            label(0,155,'球底离地',13,ov.SOFT)
            label(106,155,'%.1f mm'%info['height'],13,max_width=88)
            _arrow(cv,at(0,173),np.array([19*k,0.]),SUPPORT,k)
            label(28,178,'地面反力',13,SUPPORT)
            label(106,178,'%.2f N'%info['floor'],14,SUPPORT,max_width=88)
        rule(190)
        label(0,211,info['field'],13,max_width=194)
        dx=194*k/(len(ov.PALETTE)-1)
        for i,(a,b) in enumerate(zip(ov.PALETTE,ov.PALETTE[1:])):
            cv.rect(*at(i*dx/k,225),dx,7*k,(*a,1.),(*b,1.))
        label(0,241,'低',11,ov.SOFT)
        label(182,241,'高',11,ov.SOFT)
        if compact:return
        rule(252)
        for i,(caption,value) in enumerate([
                ('最大相对速度' if info.get('mounted') else '球速','%.3f m/s'%info['speed']),('质量','%.3f kg'%info['mass']),
                ('重力加速度','%.2f m/s²'%info['g']),('掌心法向力','%.2f N'%info['palm'])]):
            dy=272+20*i
            label(0,dy,caption,13,ov.SOFT)
            label(106,dy,value,13,max_width=88)
        for i,(title,key,color) in enumerate([('手部法向力','normal',NORMAL),('手部摩擦力','friction',FRICTION)]):
            dy=354+21*i
            _arrow(cv,at(0,dy-5),np.array([19*k,0.]),color,k)
            label(28,dy,title,13,color)
            label(106,dy,'%.2f N'%info[key],13,max_width=88)
        rule(388)
        loads=np.zeros(5)
        for h in hits:
            if 0<=h['digit']<5:loads[h['digit']]+=h.get('load',np.linalg.norm(h['fn']))
        label(0,406,'各指法向力  N',12,ov.SOFT)
        for i,(name,rgb,load) in enumerate(zip(NAMES,ov.ramp(data['added']),loads)):
            label(40*i,421,name,11,ov.SOFT)
            label(40*i,437,'%.1f'%load,12,(*(.50+.5*rgb),1.),max_width=34)
        return
    if pickup:
        rows=[('掌心法向力','%.2f N'%info['palm']),('桌面支撑力','%.2f N'%info['floor']),
              ('球底离桌','%.1f mm'%info['height']),('合手指令','%.0f%%'%(100*info['drive']))]
    else:
        rows=[]
    rows.extend([('质量','%.3f kg'%info['mass']),('重力加速度','%.2f m/s²'%info['g'])])
    if not pickup:rows.append(('握力指令','%.2f N'%info['grip']))
    rows.append(('静摩擦系数','%.2f'%info['mu']))
    if not pickup:rows.append(('下坠距离','%.1f mm'%info['drop']))
    rows.append(('最大相对速度' if info.get('mounted') else '球速','%.3f m/s'%info['speed']))
    for i,(caption,value) in enumerate(rows):
        dy=84+20*i
        palm=pickup and i==0 and info['palm']>0.
        label(0,dy,caption,13,MINT if palm else ov.SOFT)
        label(95,dy,value,13,MINT if palm else ov.WHITE,max_width=99)
    if compact:return
    top-=extra*k
    rule(198)
    for i,(title,key,color) in enumerate([('法向力','normal',NORMAL),('摩擦力','friction',FRICTION)]):
        dy=220+22*i
        _arrow(cv,at(0,dy-5),np.array([19*k,0.]),color,k)
        label(28,dy,('手部'+title) if pickup else (title+'总量'),13,color)
        label(122,dy,'%.2f N'%info[key],13,max_width=72)
    count=sum(bool(h['slip']) for h in hits)
    for dx,slip,text in [(5,False,'静接触  %d'%(len(hits)-count)),(112,True,'滑动  %d'%count)]:
        _mark(cv,at(dx,262),slip,k)
        label(dx+12,267,text,12)
    rule(281)
    label(0,300,'各指法向力',12,ov.SOFT)
    label(138,300,'单位 N',12,ov.SOFT)
    loads=np.zeros(5)
    for hit in hits:
        digit=hit['digit']
        if 0<=digit<5:loads[digit]+=np.linalg.norm(hit['fn'])
    for i,(name,rgb,amount) in enumerate(zip(NAMES,ov.ramp(data['added']),data['added'])):
        dy=321+20*i
        label(0,dy,name,12)
        cv.rect(*at(49,dy-2),85*k,6*k,RULE)
        cv.rect(*at(49,dy-2),85*k*np.clip(amount,0.,1.),6*k,(*rgb,1.))
        label(145,dy,'%.2f'%loads[i],12,max_width=49)


def draw(ctx,o,roles,data):
    k=max(.78,min(1.65,ctx.region.height/740))
    cv=ov.Canvas()
    if o.bones and roles['hand'].visible_get(viewport=ctx.space_data):
        ov.skeleton(ctx,cv,roles['hand'],data,k)
    if (o.contacts or o.arrows) and roles['gel'].visible_get(viewport=ctx.space_data):
        _contacts(ctx,cv,data['info']['contacts'],o,k,'height' in data['info'])
        if 'field' in data['info']:_floor(ctx,cv,data['info'],o,k)
    if o.legend:legend(ctx,cv,data,k)
    if o.arrows:
        m=np.asarray(ctx.region_data.perspective_matrix,dtype=float)
        q=m[:,:3]@data['info']['center']+m[:,3]
        if q[3]>1.e-7 and np.all(abs(q[:3])<=q[3]):
            half=np.array([ctx.region.width,ctx.region.height])*.5
            xy=(1.+q[:2]/q[3])*half
            weight=data['info']['mass']*data['info']['g']
            direction=-(m[:2,2]-q[:2]*m[3,2]/q[3])*half/q[3]
            _arrow(cv,xy,direction*weight*7.,(1.,.89,.32,1.),k)
            cv.disk(xy,k*4,ov.INK)
            cv.disk(xy,k*2.5,(1.,.89,.32,1.))
            cv.rect(xy[0]+7*k,xy[1]-20*k,67*k,20*k,(.02,.04,.09,.88))
            cv.text(xy[0]+11*k,xy[1]-15*k,11*k,'G %.2f N'%weight,(1.,.89,.32,1.))
    old=(gpu.state.blend_get(),gpu.state.depth_test_get())
    try:
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('ALPHA')
        cv.draw()
    finally:
        gpu.state.blend_set(old[0])
        gpu.state.depth_test_set(old[1])
