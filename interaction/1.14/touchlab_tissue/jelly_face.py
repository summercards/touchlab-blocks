"""Touch-driven expressions. Coordinates track the material rings of the dome."""
import bpy, math
import numpy as np

STATE=('jelly_mood','jelly_last_wet','jelly_bounce')
LABELS=('挤眼','歪嘴','眯眼笑','惊讶')
PALETTE=(('墨莓',(.035,.009,.027)),('糖霜',(1.,.97,.86)),('桃红',(.94,.071,.13)),('莓心',(1.,.19,.24)),('蜜光',(1.,.54,.34)))
def gel(ball):
    m=bpy.data.materials.new('Jelly / 蜜桃凝露')
    m['fruit_glaze']=True
    m.diffuse_color=(1.,.27,.055,1.)
    m.use_nodes=True
    m.roughness=.21
    tree=m.node_tree;new=tree.nodes.new;link=tree.links.new
    b=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
    for key,val in [('Roughness',.225),('Specular IOR Level',.35),('IOR',1.38),
       ('Coat Weight',.36),('Coat Roughness',.14),('Transmission Weight',.19),
       ('Subsurface Weight',.17),('Subsurface Scale',3.8),('Emission Strength',.28)]:
        b.inputs[key].default_value=val
    geo=new('ShaderNodeNewGeometry');geo.location=(-1060,180)
    z=new('ShaderNodeSeparateXYZ');z.location=(-870,180);link(geo.outputs['Position'],z.inputs[0])
    ratio=new('ShaderNodeMapRange');ratio.location=(-680,180)
    link(z.outputs['Z'],ratio.inputs[0]);ratio.inputs[1].default_value=74.;ratio.inputs[2].default_value=141.
    ramp=new('ShaderNodeValToRGB');ramp.location=(-470,180)
    r=ramp.color_ramp;r.interpolation='B_SPLINE'
    r.elements[0].color=(1.,.085,.062,1.);r.elements[1].color=(1.,.51,.115,1.)
    r.elements.new(.24).color=(1.,.165,.045,1.)
    r.elements.new(.72).color=(1.,.29,.045,1.)
    link(ratio.outputs[0],ramp.inputs[0])
    ao=new('ShaderNodeAmbientOcclusion');ao.location=(-390,-120);ao.samples=12;ao.inputs['Distance'].default_value=12.
    mult=new('ShaderNodeMixRGB');mult.location=(-105,180);mult.blend_type='MULTIPLY';mult.inputs[0].default_value=.76
    link(ramp.outputs[0],mult.inputs[1]);link(ao.outputs[0],mult.inputs[2])
    link(mult.outputs[0],b.inputs['Base Color']);link(mult.outputs[0],b.inputs['Emission Color'])
    slot=ball.material_slots[0];slot.link='OBJECT';slot.material=m

def ink(name,color):
    m=bpy.data.materials.new('Jelly / '+name)
    m.diffuse_color=(*color,1.);m.use_nodes=True
    t=m.node_tree
    b=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value=(*color,1.)
    b.inputs['Specular IOR Level'].default_value=0.
    b.inputs['Roughness'].default_value=.7
    b.inputs['Emission Color'].default_value=(*color,1.)
    b.inputs['Emission Strength'].default_value=.82 if name=='糖霜' else .28
    return m

# Every patch uses a regular grid with rounded edges. Keep topology fixed
# through all expressions so the draw step only updates vertex positions.
X,Y=np.meshgrid(np.sin(np.linspace(-math.pi/2,math.pi/2,29)),np.linspace(-1.,1.,7))
U=X.ravel();V=Y.ravel()
O=V*np.sqrt(np.maximum(.0001,1.-U*U))
def decals(weights):
    hit,poke,rub,wet=weights
    uv=[];colors=[]
    def patch(i,x,y,lift=0.):
        uv.append(np.column_stack((x+U*0.,y+U*0.,np.full_like(U,.15+lift))))
        colors.append(i)
    def oval(i,x,y,w,h,lift=0.,tilt=0.):
        patch(i,x+U*w,y+O*h+tilt*U,lift)
    for side in (-1,1):
        # Rosy cheeks with two little sugar flecks.
        x=side*37.;y=22.-hit*2.+rub*1.7
        oval(2,x,y,7.6+rub,3.2+rub*.45,0.,side*.42)
        for d in (-1,1):oval(4,x+1.7*d,y+.2,.65,1.33,.095,1.)
        # Alternate between bean eyes, a wink, curved happy eyes and > < .
        squint=hit+rub+(poke if side<0 else 0.)
        open_=max(0.,1.-squint)
        center=side*(23.5+2.4*wet-1.5*hit)
        cy=31.5+2.*wet+rub*1.2-1.5*hit
        w=5.9*open_+8.*squint+1.9*wet
        h=7.5*open_+2.*wet
        tip=hit+(poke if side<0 else 0.)
        edge=np.sqrt(np.clip((1.-np.abs(U))/.08,.001,1.))
        if tip>rub:
            # Keep the lid single valued at every intermediate blink.
            xx=center+tip**2*side*(9.*np.abs(U)-5.)-O*w*(1.-tip)-tip*V*1.8*edge
            yy=cy+U*(h+6.3*tip)
            patch(0,xx,yy)
        else:
            patch(0,center+w*U,cy+rub*(3.2-6.4*U*U)+O*h+(rub*1.65)*edge*V)
        hi=max(.0001,open_**1.6)
        highlight=center-tip**2*side*3.1
        oval(1,highlight-1.85*hi,cy+2.65*hi+rub*2.8,2.12*hi,2.12*hi,.09)
        oval(1,highlight+1.85*hi,cy-2.64*hi+rub*2.8,1.0*hi,1.0*hi,.09)
        brow=44.+wet*4.-hit*3.+(3.5*poke if side>0 else 0.)
        patch(0,center+4.3*U,brow+1.25*(1.-U*U)+side*U*(2.1*hit-.55)+O*.84)
    # Smile, open laugh with tongue, puckered pout or round surprised mouth.
    idle=max(0.,1.-sum(weights))
    x=3.5*poke
    base=22.4-1.6*rub+1.6*wet
    width=6.8*idle+7.4*hit+4.3*poke+9.5*rub+4.9*wet
    path=base+(3.5*idle+2.4*rub)*U**2+hit*(1.3*np.cos(U*math.pi*2.2))+poke*2.1*U
    a=idle*1.38+rub*5.8+hit*1.7+poke*2.8+wet*6.4
    patch(0,x+width*U,path+O*a)
    oval(3,x,base-2.1*rub,5.6*rub+.01,2.55*rub+.01,.08)
    return np.vstack(uv),colors

def follow(e,uv,angle):
    # 194 latitudes and 256 meridians, in exactly the same order as Flow.
    rings=e.xyz.reshape(194,256,3)
    lat=(.5+np.arcsin(np.clip(uv[:,1]/64.,-.94,.94))/np.pi)*193.
    lon=(uv[:,0]/85.+math.radians(angle))*256./math.tau
    i=lat.astype(int);j=np.floor(lon).astype(int)
    a=(lat-i)[:,None];b=(lon-j)[:,None]
    j%=256;h=(j+1)%256
    pa=rings[i,j];pb=rings[i,h];pc=rings[i+1,j];pd=rings[i+1,h]
    point=(1.-a)*((1.-b)*pa+b*pb)+a*((1.-b)*pc+b*pd)
    normal=np.cross((1.-a)*(pb-pa)+a*(pd-pc),(1.-b)*(pc-pa)+b*(pd-pb))
    normal/=np.maximum(1.e-6,np.linalg.norm(normal,axis=1))[:,None]
    return point+normal*uv[:,2,None]

def find(ball):
    return next((x for x in ball.children if x.get('jelly_ink') and x.type=='MESH'),None)

def setup(f,s):
    o=f.roles(s);ball=o['ball']
    for key,val,lo,hi,note in [('jelly_bounce',.88,0.,1.,'增强冲击和回弹，降低振动阻尼'),
       ('jelly_angle',0.,-180.,180.,'五官朝向（度）'),('jelly_react',1.,0.,1.,'接触表情幅度')]:
        if key not in s:f.prop(s,key,val,lo,hi,note)
    face=find(ball)
    if face is None:
        uv,colors=decals(np.zeros(4))
        p=np.arange(len(uv)).reshape(-1,*X.shape)
        faces=np.stack([p[:,:-1,:-1],p[:,:-1,1:],p[:,1:,1:],p[:,1:,:-1]],axis=-1).reshape(-1,4)
        data=bpy.data.meshes.new('Jelly / 表情色片')
        data.from_pydata(np.zeros_like(uv).tolist(),[],faces.tolist())
        for name,color in PALETTE:data.materials.append(ink(name,color))
        data.polygons.foreach_set('material_index',np.repeat(np.array(colors,dtype='i'),(X.shape[0]-1)*(X.shape[1]-1)))
        data.update()
        face=bpy.data.objects.new('Jelly / 表情',data)
        s.collection.objects.link(face);face.parent=ball;face['jelly_ink']=True
        face.hide_select=True;face.visible_shadow=False
    if not ball.material_slots[0].material.get('fruit_glaze'):gel(ball)
    s['jelly_face']=True;s.update_tag()

def reaction(f,e,v,dt,s):
    if not s.get('jelly_face'):return
    v0=v.o['wrist']
    wet=float(v.h.sum()+v.wrap.sum())
    arrival=max(0.,wet-getattr(e,'jelly_last_wet',0.))
    e.jelly_last_wet=wet
    previous=getattr(e,'jelly_mood',np.zeros(4))
    pressed=min(1.,max(0.,float(e.pad.sum())/145.))
    held=min(1.,getattr(v,'grip_effort',0.)*1.4)*pressed
    single=f.ease((.62-float(v0['open']))/.36)*pressed
    target=np.array([pressed*(1.-single)*(1.-held),single,held,
                   f.ease(max(arrival/65.,float(e.hit)/70.))])
    if max(target)>.01:target/=max(1.,float(target.sum()))
    # Shortest memory for a slap, longer for a stream breaking into droplets.
    decay=np.exp(-max(0.,dt)/np.array([.115,.15,.18,.29]))
    mood=np.maximum(target,previous*decay)
    e.jelly_mood=mood/max(1.,float(mood.sum()))
    if not v.drawing:return
    face=find(e.ball)
    if face is None:return
    uv,_=decals(e.jelly_mood*f.slider_value(s.get('jelly_react',1.)))
    if len(face.data.vertices)==len(uv):
        f.put(face.data,follow(e,uv,s.get('jelly_angle',0.)),moving=True)

def mood_name(e):
    m=getattr(e,'jelly_mood',np.zeros(4))
    return LABELS[int(m.argmax())] if m.max()>.28 else '微笑'
