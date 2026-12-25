
# Vertical fruit is swept along a bent centreline. The same section/rib
# function is used for the mesh and for testing the posed skin in fruit space.
from mathutils import Matrix
FRUIT='TL.04 | Banana'
GX=920.
MID=119.
SHAPE_Z=np.array([0.,2.,4.,6.,10.,17.,25.,39.,60.,82.,102.,123.,143.,163.,183.,198.,210.,216.,221.,225.,229.,236.,245.,249.,251.])
SHAPE_R=np.array([2.4,4.,4.6,6.,10.,14.4,17.,19.3,20.1,20.6,20.8,20.7,20.2,19.8,18.7,17.1,14.,11.,8.,6.1,5.7,5.9,6.6,7.3,7.2])

def fruit_x(z):
    h=z-118.
    return .00305*h*h+.039*h+.000002*h*h*h

def fruit_radius(z,theta):
    return np.interp(z,SHAPE_Z,SHAPE_R)*(1.+.031*np.cos(5*theta+.004*z+.2)+.009*np.cos(10*theta+.008*z+.4))

def fruit_d(q):
    z=q[:,2];x=q[:,0]-fruit_x(z);y=q[:,1]
    return np.maximum(np.hypot(x,y)-fruit_radius(z,np.arctan2(y,x)),np.maximum(-z,z-251.))

def grip_home(item):
    loc,R,sc=prepare_matrix(item)
    # Thumb uppermost, four fingers stacked vertically, palm facing +Y.
    B=np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    return loc+R@np.array([-80.,-35.2*sc[1],MID*sc[2]]),Matrix(R@B).to_euler('XYZ')


def fruit_view(sp,item):
    v=sp.region_3d;v.view_perspective='ORTHO'
    v.view_location=item.location+item.rotation_euler.to_matrix()@Vector((-48.,0.,124.))
    v.view_rotation=item.rotation_euler.to_quaternion()@Vector((-.26,-1.,-.21)).to_track_quat('-Z','Y')
    v.view_distance=394.


def thumb_axes(direction,up):
    f=Vector(direction).normalized();u=f.cross(Vector(up)).normalized();n=u.cross(f)
    return Matrix((u,f,n)).transposed().to_quaternion()


# An already abducted thumb in the open hand keeps the web on the opposite
# side of the fruit, even when closing the grip at a stationary wrist.
THUMB_OPEN=[thumb_axes(d,(-.32,-1.,.18)) for d in ((-.72,-.06,-.69),(-.71,.22,-.66),(-.62,.53,-.58))]
THUMB_CLOSED=[thumb_axes(d,up) for d,up in zip(((-.34,.15,-.93),(-.17,.83,-.53),(-.05,.91,.43)),((-.25,-1.,.02),(-.23,-.68,-.72),(-.21,-.36,-.92)))]

def thumb_pose(part,t,w):
    prev=Matrix(part[1]);local=[];global_axes=[];extra=Matrix.Identity(3)
    for j,(start,end) in enumerate(zip(THUMB_OPEN,THUMB_CLOSED)):
        goal=start.slerp(end,t).to_matrix()
        tweak=w['thumb'+str(j)]
        if tweak:extra=extra@goal@Matrix.Rotation(-tweak*RAD,3,'X')@goal.transposed()
        full=extra@goal
        local.append((prev.transposed()@full).to_euler('XYZ'));prev=full
        global_axes.append(np.array(full))
    return local,np.array(global_axes)


def opposed_xyz(part,axes,origin,basis):
    root,rest,L,a,b,u,fixed=part[:7]
    # First column per segment is the local cross-axis contribution.
    return (fixed@rest.T + part[7]@axes[:,:,0]+a@axes[:,:,1]+b@axes[:,:,2])@basis.T+(origin+basis@root)


def grip_pose(i,t,skin):
    # PIP and DIP lag the first knuckle slightly; the four chains have
    # different reach and therefore do not close in lockstep.
    k=CTRL[i];p=skin['spread']
    start=np.array([4.,10.,5.]);end=np.array([(68.,70.,49.),(72.,74.,48.),(70.,69.,44.),(61.,65.,43.)][i])
    angles=start+(end-start)*np.array([t,t*(.69+.31*t),t*(.48+.52*t)])
    angles+=np.array([skin[k+str(j)] for j in range(3)])
    yaw=(.155,.048,-.055,-.17)[i]*p+(t**1.2)*(-.065,-.009,.04,.105)[i]
    return np.clip(angles,[-13.,-4.,-4.],[86.,104.,75.])*RAD,yaw


def fruit_escape(points,sc,gap,axis,side):
    """Return the correction along a horizontal ray only if actual contact
    exists. The swept capping radius is an upper bound for every peel ridge.
    Take the nearest *consistent* side for the entire hand, not per vertex.
    """
    z=points[:,2]/sc[2];inside=(z>=-gap)&(z<=251.+gap)
    if not inside.any():return 0.
    q=points[inside]/sc;z=q[:,2];q[:,0]-=fruit_x(z)
    u=axis/sc[:2];scale=np.linalg.norm(u);u=u/scale
    across=q[:,0]*u[1]-q[:,1]*u[0];along=(q[:,0]*u[0]+q[:,1]*u[1])*side
    bound=np.interp(z,SHAPE_Z,SHAPE_R)*1.04+gap+.03
    mask=(np.abs(across)<bound)&(along<bound)
    if not mask.any():return 0.
    c=across[mask];a=along[mask];b=bound[mask];z=z[mask]
    r=fruit_radius(z,np.arctan2(q[mask,1],q[mask,0]))+gap
    if not (c*c+a*a<r*r).any():return 0.
    # For each vertical section intersect the projected ray with the ribs.
    end=np.sqrt(np.maximum(0.,b*b-c*c))
    for _ in range(4):
        theta=np.arctan2(u[1]*side*end-u[0]*c,u[0]*side*end+u[1]*c)
        radius=fruit_radius(z,theta)+gap+.035
        end=np.sqrt(np.maximum(0.,radius*radius-c*c))
    ok=(end>0.)|(c*c+a*a<r*r)
    return max(0.,float(np.max((end-a)[ok]))/scale)


def grasp(live,s,loc,B,frame_time):
    o=s.objects;w=o[SKIN];rig=o[RIG];item=o[FRUIT];enabled=s['TL_enabled']
    floc,R,sc=prepare_matrix(item);origin=R.T@(loc-floc);basis=R.T@B;gap=max(.32,float(rig['gap']))
    live.station=3;live.busy_tail=False;live.tail_end=0.;live.t=frame_time
    live.clear_surface(s,0);live.clear_surface(s,1)
    live.hist=[None]*5;live.lift=live.dent=live.drag=0.
    # Keep the user's wrist untouched. If the fruit is behind the palm,
    # correct toward the back instead of towing the hand across the scene.
    axis=basis[:2,2].copy();length=np.linalg.norm(axis)
    if length<.01:axis=np.array([0.,-1.])
    else:axis/=length
    correction=np.zeros(3)
    if enabled:
        p=live.grip_palm@basis.T+origin
        side=1. if np.dot(axis,origin[:2])>=0. else -1.
        # Reject distant samples before the relatively expensive rib test.
        x=p[:,0]/sc[0];y=p[:,1]/sc[1];p=p[(np.abs(y)<25.)&(x>-26.)&(x<91.)]
        if len(p):
            step=fruit_escape(p,sc,gap,axis,side)
            correction[:2]=axis*(step*side);origin+=correction
    rig.location=w.location;rig.rotation_euler=w.rotation_euler
    drive=float(w['grip']);results=[];live.closures=[];clouds=[];contacts=[]
    for i in range(5):
        part=live.parts[i];small=live.coarse[i];k=CTRL[i]
        # Activation offsets are a function of the single editable input, not time.
        t=max(0.,min(1.,(drive-(.06,.025,0.,.015,.42)[i])/(.94,.975,1.,.985,.58)[i]))
        desire=max(0.,min(1.1,t+float(w[k])*.46+(w['curl']-.93)*.33))
        def evaluate(x,p):
            if i==4:
                pose,axes=thumb_pose(p,min(x,1.),w);q=opposed_xyz(p,axes,origin,basis)
            else:
                a,yaw=grip_pose(i,x,w);q=finger_xyz(p,origin,basis,-a,yaw)
                pose=[(-a[j],0.,yaw if j==0 else 0.) for j in range(3)]
            return float(fruit_d(q/sc).min()),pose,q
        x=desire;d,pose,q=evaluate(x,part)
        if enabled and d<gap and x>0.:
            low=0.;hi=x
            for _ in range(10):
                mid=(low+hi)*.5;cd,_,_=evaluate(mid,small)
                if cd>=gap:low=mid
                else:hi=mid
            x=low;d,pose,q=evaluate(x,part)
            for _ in range(4):
                if d>=gap-.015 or x<=0:break
                x=max(0.,x-(gap-d+.01)/90.);d,pose,q=evaluate(x,part)
        for j,e in enumerate(pose):rig.pose.bones[bone(i,j)].rotation_euler=e
        results.append(d);live.closures.append(x);clouds.append(q)
    if enabled and min(results)<max(.22,gap-.06):
        # A fully open digit can still be pinned, for example by dragging
        # the fruit against the base of the thumb. Move on the shortest safe
        # ray rather than driving its joints beyond the anatomical stops.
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
            if fruit_d(pts/sc).min()>=.21:break
        correction+=offset;results=[float(fruit_d((p+offset)/sc).min()) for p in clouds]
    rig.pose.bones[ROOT].location=tuple(basis.T@correction)
    live.lift=float(np.linalg.norm(correction))
    live.hits=sum(d<gap+.85 for d in results) if enabled else 0;live.finger_gap=results


def arch_fit(live,i,free,yaw,origin,basis,height,gap):
    # Gate segments by distance from MCP. A point behind the knuckle cannot
    # be cleared by levering all three joints backwards. Drape the last two
    # joints independently once the proximal segment is supported.
    p=live.parts[i];coarse=live.coarse[i];L=p[2];position=live.axial[i]
    def clearance(part,angles,mask=None):
        q=finger_xyz(part,origin,basis,-angles,yaw)
        if mask is not None:q=q[mask]
        ds=q[:,2]-height(q[:,0],q[:,1]);j=ds.argmin();return float(ds[j]),q[j]
    def limit_chain(part,a,b):
        lo=0.;hi=1.
        if clearance(part,b)[0]>=gap:return b
        if clearance(part,a)[0]<gap:return a
        for _ in range(9):
            t=.5*(lo+hi);d,_=clearance(part,a+(b-a)*t)
            if d>=gap:lo=t
            else:hi=t
        return a+(b-a)*lo
    if clearance(p,free)[0]>gap:return free,*clearance(p,free)
    # First approximate the tendon path while limiting MCP extension. Then
    # allow distal flexion to keep following the convex far side of the arch.
    safe=np.minimum(free,[-.155,.025,.012]);a=limit_chain(live.mobile[i],safe,free)
    b=a.copy();b[1:]=np.maximum(a[1:],free[1:]);a=limit_chain(live.distal[i],a,b)
    d,v=clearance(p,a);return a,d,v
