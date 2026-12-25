# Real-time palmar support: independent phalanx constraints, plus a single
# transient correction on the skin. All distances are measured in mm.
CONTACT='Live.Pads'

def enable_fit(s):
    if s.get(MARK):return
    assert s.get('tl_grip_v21') and s.objects[SKIN].data.shape_keys is None
    w=s.objects[SKIN];r=s.objects[RIG]
    w.shape_key_add(name='Basis',from_mix=False)
    k=w.shape_key_add(name=CONTACT,from_mix=False);k.value=1.;k.slider_min=0.;k.slider_max=1.
    prop(r,'pad_fit',1.,0.,1.,'指腹受力后局部压平，接触范围随握紧程度变化')
    prop(r,'peel_gap',.07,.06,1.2,'香蕉表面的安全间距，单位毫米。与其他工位分开调整。')
    s['tl_grip_v21']=False;s[MARK]=True


def setup_contact(live,w):
    live.rest=mesh_points(w.data).astype('f');live.pads_active=True;live.bands=0
    live.segments=[];live.pad_masks=[];live.skin_axes=[]
    for i,p in enumerate(live.parts):
        t=live.axial[i];l=p[2];ends=[8.,l[0],l[:2].sum(),200.] if i<4 else [51.,74.,200.]
        bands=[(t>=a)&(t<b) for a,b in zip(ends,ends[1:])]
        live.pad_masks.append(bands)
        live.segments.append([subset(p,np.flatnonzero(mask)[::5]) for mask in bands])
        local=(live.rest[p[9]]-p[0])@p[1]
        live.skin_axes.append(local)


def set_contact(w,arr):
    keys=w.data.shape_keys
    keys.key_blocks[CONTACT].data.foreach_set('co',arr.ravel());keys.update_tag();w.data.update()


def clear_contact(live,w):
    if live.pads_active:
        set_contact(w,live.rest);live.pads_active=False
    live.bands=0


def bend_axes(p,a,yaw):
    # Columns are the deformed axes of the three bones in wrist space.
    acc=-np.cumsum(a);axes=np.zeros((3,3,3));axes[:,0,0]=1.
    axes[:,1,1]=axes[:,2,2]=np.cos(acc);axes[:,2,1]=np.sin(acc);axes[:,1,2]=-np.sin(acc)
    return (p[1]@rot_z(yaw))@axes


THUMB_FINAL=[thumb_axes(d,n) for d,n in zip(((-.342,.557,-.76),(-.35,.55,-.75),(-.175,.98,-.013)),((-.2,-1.,.15),(-.14,-.58,-.85),(-.11,.1,-1.)))]

def opposition(part,t,offsets):
    prev=Matrix(part[1]);local=[];axes=[];extra=Matrix.Identity(3)
    for j,(begin,end) in enumerate(zip(THUMB_OPEN,THUMB_FINAL)):
        rot=begin.slerp(end,min(1.,t)).to_matrix()
        if offsets[j]:extra=extra@rot@Matrix.Rotation(-offsets[j],3,'X')@rot.transposed()
        mat=extra@rot;local.append((prev.transposed()@mat).to_euler('XYZ'));prev=mat
        axes.append(np.array(mat))
    return local,np.array(axes)


def wrap(live,i,t,w,origin,basis,sc,allow,enabled):
    part=live.parts[i];key=CTRL[i];offsets=np.array([w[key+str(j)] for j in range(3)])*RAD
    if i==4:
        def evaluate(x,p):
            pose,axes=opposition(part,x,offsets);q=opposed_xyz(p,axes,origin,basis)
            return float(fruit_d(q/sc).min()),pose,axes,q
        x=min(1.,t);d,pose,axes,q=evaluate(x,part);limit=allow[2]
        if enabled and d<limit:
            lo=0.;hi=x
            for _ in range(10):
                mid=(lo+hi)*.5
                if evaluate(mid,live.coarse[i])[0]<limit:hi=mid
                else:lo=mid
            x=lo;d,pose,axes,q=evaluate(x,part)
            if d<limit-.06:
                x=max(0.,x-(limit-d)/54.);d,pose,axes,q=evaluate(x,part)
        return pose,axes,q,x
    yaw=w['spread']*(.155,.048,-.055,-.17)[i]+smooth(t)*(-.04,-.008,.065,.196)[i]
    start=np.array([4.,10.,5.]);end=np.array([(70.,71.,42.),(85.,72.,51.),(80.,72.,47.),(59.,59.,45.)][i])
    drive=start+(end-start)*np.array([t,t*(.65+.35*t),t*(.35+.65*t)])
    a=np.clip(drive*RAD+offsets,[-.225,-.066,-.066],[1.52,1.77,1.25])
    if enabled:
        # A blocked pad only limits its own hinge. Moving a more distal
        # joint cannot dislodge the support already found closer to the palm.
        for j,p in enumerate(live.segments[i]):
            def distance(angle):
                a[j]=angle;return float(fruit_d(finger_xyz(p,origin,basis,-a,yaw)/sc).min())
            limit=allow[j];hi=float(a[j]);lo=min(hi,(-.185,.008,.008)[j])
            if distance(hi)>=limit:continue
            if distance(lo)<limit:continue
            for _ in range(9):
                mid=(lo+hi)*.5
                if distance(mid)<limit:hi=mid
                else:lo=mid
            a[j]=lo
    pose=[(-a[j],0.,yaw if not j else 0.) for j in range(3)]
    return pose,bend_axes(part,a,yaw),finger_xyz(part,origin,basis,-a,yaw),float(a[0])


def pad_correction(live,i,q,axes,basis,sc,gap,pressure,output):
    # Correct the actual, posed skin, then pull this displacement back through
    # the exact blended bone transform before writing the single live key.
    # The input rest mesh, angles, wrist, banana and nails are never displaced.
    p=live.parts[i];local=live.skin_axes[i];h=q/sc;d=fruit_d(h);z=h[:,2]
    width=3.45*pressure;support=(local[:,1]>(8. if i<4 else 47.))&(local[:,2]<-.5)
    # The thumb webbing spans longer triangles when opposed. Give only
    # that transition a chord allowance, not the load-bearing pads.
    guard=np.clip((14.-z)/11.,0.,1.)*.38+np.clip((z-210.)/18.,0.,1.)*.32
    if i==4:
        weights=p[8].sum(1);u=np.clip((1.-weights)*6.,0.,1.)
        guard+=1.68*u*u*(3.-2.*u)*np.clip(weights*8.,0.,1.)
    idx=np.flatnonzero(((d<gap+guard)|((d<gap+width)&support))&(z>=-.35)&(z<=251.35))
    if len(idx):
        h=h[idx];z=h[:,2];x=h[:,0]-fruit_x(z);y=h[:,1];r=np.maximum(.001,np.hypot(x,y))
        d[idx]=r-fruit_radius(z,np.arctan2(y,x))
        delta=d[idx]-gap-guard[idx]
        # Smooth roll-off across the fleshy pad. Inside the loaded contact
        # patch the skin follows the actual five ribs, not a bounding cylinder.
        u=np.clip(delta/max(.001,width),0.,1.);fade=u*u*(3.-2.*u)
        shift=-delta*(1.-fade)
        step=(np.column_stack((x/r,y/r,np.zeros(len(r))))*(shift[:,None]*sc))@basis
        weights=p[8][idx];skin_mat=(weights@axes.reshape(3,9)).reshape(-1,3,3)@p[1].T
        skin_mat+=(1.-weights.sum(1))[:,None,None]*np.eye(3)
        unpose=np.linalg.solve(skin_mat,step[:,:,None])[:,:,0]
        output[p[9][idx]]+=unpose.astype('f');d[idx]+=shift
    count=sum(int(np.count_nonzero(mask&(d<gap+.155))>=8) for mask in live.pad_masks[i])
    return count,float(d.min()),len(idx)


def grasp(live,s,loc,B,frame_time):
    o=s.objects;w=o[SKIN];rig=o[RIG];enabled=bool(s['TL_enabled'])
    floc,R,sc=prepare_matrix(o[FRUIT]);origin=R.T@(loc-floc);basis=R.T@B
    gap=max(.06,float(rig['peel_gap']));firm=float(rig['pad_fit'])
    live.station=3;live.busy_tail=False;live.tail_end=0.;live.t=frame_time
    live.clear_surface(s,0);live.clear_surface(s,1)
    live.hist=[None]*5;live.lift=live.dent=live.drag=0.
    axis=basis[:2,2].copy();length=np.linalg.norm(axis)
    if length<.01:axis=np.array([0.,-1.])
    else:axis/=length
    correction=np.zeros(3)
    if enabled:
        p=live.grip_palm@basis.T+origin
        side=1. if np.dot(axis,origin[:2])>=0. else -1.
        x=p[:,0]/sc[0];y=p[:,1]/sc[1];p=p[(np.abs(y)<25.)&(x>-26.)&(x<91.)]
        if len(p):
            step=fruit_escape(p,sc,max(.16,gap),axis,side)
            correction[:2]=axis*(step*side);origin+=correction
    rig.location=w.location;rig.rotation_euler=w.rotation_euler
    drive=float(w['grip']);live.closures=[];clouds=[];matrices=[];loads=[];deficit=0.
    for i in range(5):
        onset=(.06,.025,0.,.015,.42)[i];t=max(0.,min(1.,(drive-onset)/(1.-onset)))
        t=max(0.,min(1.1,t+float(w[CTRL[i]])*.46+(w['curl']-.93)*.33))
        pressure=smooth((t-.55)/.44)*firm if enabled else 0.
        allow=gap-pressure*np.array([1.02 if i!=3 else .55,1.39,1.62])
        pose,axes,q,x=wrap(live,i,t,w,origin,basis,sc,allow,enabled)
        for j,e in enumerate(pose):rig.pose.bones[bone(i,j)].rotation_euler=e
        live.closures.append(x);clouds.append(q);matrices.append(axes);loads.append(pressure)
        if enabled:
            d=fruit_d(q/sc);deficit=max(deficit,gap-float(d.min())-max(.25,pressure*2.22))
    if enabled and deficit>0.:
        # Pinned open chains require palm escape. Compare both sides along
        # both horizontal directions, independent of playback history.
        pts=np.vstack([live.palm@basis.T+origin,*clouds]);offset=np.zeros(3)
        perp=np.array([-axis[1],axis[0]])
        for _ in range(2):
            moves=[]
            for direction in (axis,perp):
                for side in (-1.,1.):
                    dist=fruit_escape(pts,sc,gap,direction,side)
                    if dist>0.:moves.append((dist,direction*side))
            if not moves:break
            dist,direction=min(moves,key=lambda pair:pair[0]);delta=direction*(dist+.08)
            pts[:,:2]+=delta;offset[:2]+=delta
            if fruit_d(pts/sc).min()>=gap-.01:break
        correction+=offset;clouds=[q+offset for q in clouds]
    rig.pose.bones[ROOT].location=tuple(basis.T@correction)
    live.lift=float(np.linalg.norm(correction));live.bands=0;live.hits=0;live.finger_gap=[]
    if enabled:
        out=live.rest.copy();n=0
        for i,q in enumerate(clouds):
            count,d,moved=pad_correction(live,i,q,matrices[i],basis,sc,gap,loads[i],out)
            live.finger_gap.append(d);live.bands+=count;live.hits+=int(count>0);n+=moved
        if n:set_contact(w,out);live.pads_active=True
        else:clear_contact(live,w)
    else:clear_contact(live,w)


