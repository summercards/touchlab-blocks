"""Optional continuation of the live grip. Pressure failure and Flow are outside the matched interval."""
from types import SimpleNamespace
import bpy, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import cushion as c, palm

DT=1./120
LAST=135

def pose(sim,frame,force,loss,roll=1.,weights=(1.,)*5,include_hand=True):
    """Same pre-discharge state for the integrator and random-access inspection."""
    if frame<=77:
        return sim.evaluate(frame,force,roll=roll,weights=weights,include_hand=include_hand)
    dt=frame-77
    load=.77418+.22582*c.smooth(dt/4.)-.44*c.smooth((dt-22.)/34.)
    curl=.27*c.smooth(dt/6.)*(1.-c.smooth((dt-17.)/30.))*force
    return sim.evaluate(77,force*(load-.43)/.57,True,roll=roll,weights=weights,curl=curl,
                        target=c.TARGET-loss/c.MM**3,include_hand=include_hand)

class Test:
    def __init__(self,sim,flow,strength=.365,force=1.,roll=1.,weights=(1.,)*5):
        self.roll=roll
        self.weights=weights
        self.sim=sim
        self.force=force
        self.threshold=strength
        self.loss=0.
        self.opening=0.
        self.max_water=115000.
        self.jet=flow.Jet()
        self.rng=np.random.default_rng(2106)
        self.field=SimpleNamespace(gravity=9.81,up=np.array([0.,0.,1.]),
            base=np.full((flow.NY,flow.NX),-10000.),h=np.zeros((flow.NY,flow.NX)),
            vessel=False,pads=None,hand_up=False,block_tree=None,hand_tree=None,
            hand_hit_id=np.zeros(len(sim.top.faces),int),coat_cap=np.zeros(1),
            held=np.zeros(1),pick=0.,pulse_jet=True,shell_contact=lambda *a:False,
            catchfloor=False,out=0.)
        self.jet._field=self.field
        self.jet.delta=DT/4.
        self.limit=flow.MAX_DROPS
        self.weak_patch()

    def weak_patch(self):
        # Split a one-ring at a designated weak spot. Until failure all its
        # centre vertices coincide, preserving the input surface exactly.
        d=self.sim.surface.direction
        self.center=int(np.argmax(d@c.unit(np.array([-.23,.79,.65]))))
        tri=self.sim.surface.faces
        incident=(tri==self.center).any(axis=1)
        arc={}
        for face in tri[incident]:
            _,a,b=np.roll(face,-np.argmax(face==self.center))
            arc[a]=b
        ring=[next(iter(arc))]
        for j in range(len(arc)-1):ring.append(arc[ring[-1]])
        self.ring=np.array(ring)
        assert arc[ring[-1]]==ring[0]
        self.keep=np.flatnonzero(np.arange(len(d))!=self.center)
        idx=np.arange(len(d))
        idx[self.keep]=np.arange(len(self.keep))
        n=len(ring)
        at=len(self.keep)
        a=idx[self.ring]
        b=np.roll(a,-1)
        low=np.arange(at,at+n)
        high=np.roll(low,-1)
        self.faces=np.vstack((idx[tri[~incident]],np.stack([low,a,b],1),np.stack([low,b,high],1),
                np.stack([low+n,low,high],1),np.stack([low+n,high,high+n],1),
                np.stack((np.full(n,at+2*n),low+n,high+n),1))).astype('i')

    def aperture(self,p):
        center=p[self.center].copy()
        v=p[self.ring]-center
        normal=c.unit(np.sum(np.cross(v,np.roll(v,-1,axis=0)),axis=0))
        delta=p-center
        r=np.linalg.norm(delta,axis=1)
        # Radial retraction decays away from the torn edges.
        disp=8.*self.opening
        keep=c.unit(delta-normal[None,:]*(delta@normal)[:,None])
        rest=p+self.opening*np.exp(-r[:,None]/14.)*(keep*7.1+normal*2.6)
        lip=center+disp*c.unit(v)+self.opening*normal*2.3
        inner=lip-10.*self.opening*normal
        q=np.vstack((rest[self.keep],lip,inner,center-13.*self.opening*normal))
        area=.5*np.sum(np.cross(lip-center,np.roll(lip,-1,axis=0)-center)@normal)
        return q,center,normal,area

    def water(self,body,hand,origin,n,area,pressure):
        if self.opening<=0:return
        f=self.field
        f.hand_tree=BVHTree.FromPolygons(hand.tolist(),self.sim.top.faces.tolist(),all_triangles=True)
        f.block_tree=BVHTree.FromPolygons(body.tolist(),self.faces.tolist(),all_triangles=True)
        # Normalized elastic pressure mapped to a vent speed (mm/s).
        speed=1000.*math.sqrt(2.*max(0.,pressure-.19)*11000./1000.)
        out=min(self.max_water-self.loss,.72*area*speed*DT)
        count=min(self.limit-len(self.jet.items),10,math.ceil(out/95.))
        if count>0:
            weights=self.rng.lognormal(0.,.77,count)
            for amount in weights*(out/weights.sum()):
                axis=c.unit(n+self.rng.normal(0.,.32,3))
                r=(.75*amount/math.pi)**(1./3)
                offset=self.rng.normal(0.,1.7,3)
                pos=origin+n*(r+.6)+(offset-n*(offset@n))*self.opening
                self.jet.add(pos,axis*speed*self.rng.uniform(.55,1.1),amount,1)
                self.loss+=amount
        for _ in range(4):self.jet.advance(f,DT/4.,.003)
        if self.jet.items:self.jet.coalesce(.003)
        assert abs(self.loss-self.jet.volume-f.out)<.001

    def step(self,frame):
        # Only the hand command is timed. Failure follows measured pressure.
        p,h,stats,*_=pose(self.sim,frame,self.force,self.loss,self.roll,self.weights)
        pressure=stats['pressure']
        drive=pressure/self.threshold-(.6 if self.opening>0 else 1.)
        self.opening=min(1.,self.opening+DT*52.*math.sqrt(max(0.,drive)))
        body,origin,n,area=self.aperture(c.world(p).astype(float))
        hand=c.world(h)
        self.water(body,hand,origin,n,area,pressure)
        stats.update(frame=frame,area_mm2=area,damage=self.opening,out_ml=self.loss/1000.,
                     hand_hits=self.jet.skin_hits,packets=len(self.jet.items))
        return body,hand,stats

def key(ob,data,frame):
    if not ob.data.shape_keys:
        ob.shape_key_add(name='Basis',from_mix=False)
        ob.data.shape_keys.use_relative=False
    k=ob.shape_key_add(name='Sample %03d'%frame,from_mix=False)
    k.data.foreach_set('co',np.ascontiguousarray(data,dtype='f').ravel())
    k.interpolation='KEY_LINEAR'
    keys=ob.data.shape_keys
    keys.eval_time=k.frame
    keys.keyframe_insert('eval_time',frame=frame)

def create_spray(s,flow):
    meta=bpy.data.metaballs.new('Water')
    meta.resolution=meta.render_resolution=1.25
    spray=flow.object_for(s,'spray','Flow620_'+str(meta.as_pointer()),meta)
    material=bpy.data.materials.new('Water')
    material.diffuse_color=(.015,.59,1.,1.)
    material.roughness=.16
    meta.materials.append(material)
    return spray

def droplets(test,pool,frame,last):
    n=len(test.jet.items)
    for k in range(max(n,last)):
        el=pool[k]
        if k>=last:
            el.radius=0.
            el.keyframe_insert('radius',frame=frame-1)
        if k<n:
            pos,v,vol,_,radius,age=test.jet.items[k]
            el.co=pos
            el.radius=radius/math.sqrt(1.-(.6/el.stiffness)**(1/3.))
            aspect=1.+min(1.32,np.linalg.norm(v)/850.)*.84
            el.rotation=Vector(v).to_track_quat('Z','Y')
            el.size_x=el.size_y=aspect**-.5
            el.size_z=aspect
            for path in ('co','rotation','size_x','size_y','size_z'):
                el.keyframe_insert(path,frame=frame)
        else:el.radius=0.
        el.keyframe_insert('radius',frame=frame)
    return n

def bake(context,force=1.,threshold=.365):
    from . import flow,fixed
    sim=c.solver(flow,fixed)
    current=context.scene
    _,_,roll,weights=palm.cfg(current) if current.get('palm620') else (1.,False,1.,(1.,)*5)
    s=palm.build(context)
    from . import monitor
    monitor.forget(s)
    s['palm620_roll']=roll
    for i,w in enumerate(weights):s['palm620_d%d'%i]=w
    s['palm620_baked']=True
    s['palm620_force']=force
    s['palm620_threshold']=threshold
    s.name='V6.20  /  握压与破裂试验'
    s.frame_end=LAST
    s.display.shading.color_type='MATERIAL'
    for area in context.screen.areas if context.screen else []:
        if area.type=='VIEW_3D':area.spaces.active.shading.color_type='MATERIAL'
    test=Test(sim,flow,threshold,force,roll,weights)
    obs=palm.objects(s)
    ball,hand=obs['gel'],obs['hand']
    spray=create_spray(s,flow)
    pool=[spray.data.elements.new(type='ELLIPSOID') for _ in range(test.limit)]
    for el in pool:el.radius=0.
    last=0
    rows=[]
    for frame in range(1,LAST+1):
        p,h,row=test.step(frame)
        if frame==1:
            c.clay_cycle.upload(ball,p,test.faces)
            weld=ball.modifiers.new('Closed skin','WELD')
            weld.merge_threshold=.0001
            sub=ball.modifiers.new('Smooth torn edge','SUBSURF')
            sub.levels=1
            sub.render_levels=1
            sub.show_viewport=True
            mat=bpy.data.materials.new('Inner gel')
            mat.diffuse_color=(.34,.028,.074,1.)
            ball.data.materials.append(mat)
            for face in list(ball.data.polygons)[-len(test.ring)*3:]:face.material_index=1
        key(hand,h,frame)
        key(ball,p,frame)
        last=droplets(test,pool,frame,last)
        if row['damage'] and rows and not rows[-1]['damage']:s.timeline_markers.new('压力越过阈值',frame=frame)
        rows.append(row)
    if spray.data.animation_data:
        for curve in spray.data.animation_data.action.fcurves:
            for keypoint in curve.keyframe_points:keypoint.interpolation='CONSTANT'
    s['tl_discharge_ml']=[float(r['out_ml']) for r in rows]
    s.frame_set(1)
    for area in context.screen.areas if context.screen else []:
        if area.type=='VIEW_3D':area.spaces.active.overlay.show_overlays=False
    return s,rows

class TLT_OT_crush620(bpy.types.Operator):
    bl_idname='tlt.crush620'
    bl_label='新建并烘焙捏爆试验'
    bl_description='从标准握姿重新计算，输出独立场景。不会改写当前场景'
    force:bpy.props.FloatProperty(name='握力',default=1.,min=0.,max=1.)
    threshold:bpy.props.FloatProperty(name='破裂阈值',default=.365,min=.36,max=.8)
    def invoke(self,context,event):
        self.force=context.scene.get('palm620_force',1.)
        return context.window_manager.invoke_props_dialog(self)
    def execute(self,context):
        scene,rows=bake(context,self.force,self.threshold)
        self.report({'INFO'},'累计排出 %.1f mL'%rows[-1]['out_ml'])
        return {'FINISHED'}

