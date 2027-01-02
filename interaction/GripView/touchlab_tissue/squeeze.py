"""Near-field volume transfer on the pressure grid. Units are millimetres."""
import math
import numpy as np

def prepare(f,e,dt,tau,amount):
    # Track the portion of pressure that came from contact. A pool of liquid
    # alone must not build a ring. Release follows the existing slow layer.
    if not hasattr(e,'contact_trace'):
        e.contact_trace=np.zeros_like(e.pad)
    mem=e.contact_trace
    if dt>0.:mem+=(e.pad-mem)*(-math.expm1(-dt/tau))
    else:mem[:]=e.pad
    if not e.gain:mem.fill(0.)
    e.lateral_spread=np.zeros((2,*e.pad.shape))
    e.local_rise=0.
    e.local_volume=0.
    contact=np.maximum(e.pad,mem)
    return amount*min(1.,float(contact.max())/1.2) if amount else 0.

def redistribute(f,e,depth,factor,bulge):
    """Diffuse contact over the surface before routing volume to free columns."""
    if not hasattr(e,'_disperse'):
        dx=f.SX[0,:,None]-f.SX[0,None,:]
        def kernel(scale):
            w=np.exp(-.5*(dx/scale)**2)
            return w/w[len(w)//2].sum()
        e._disperse=tuple(kernel(w) for w in (5.4,10.5,20.,4.0))
    skin,near,far,soft=e._disperse
    def diffuse(a,w):
        return w@a@w.T
    press=np.maximum(0.,depth)
    envelope=np.maximum(e.pad,e.contact_trace)
    # Only contact-driven material has a pressure source. Water and the
    # signed recoil field remain separate from this strain estimate.
    source=np.minimum(press,envelope*1.25)
    # Anchor the compressed core with local weighted least squares. Smoothing
    # an unanchored displacement would lift the hand out of its indentation.
    relaxed=diffuse(source,skin)
    w=source**3
    gain=diffuse(w*source,near)/np.maximum(.05,diffuse(w*relaxed,near))
    relaxed*=np.clip(gain,1.,1.38)
    delta=factor*e.transition*(relaxed-source)*e._edge
    moved=np.maximum(0.,source*factor+delta)
    # Smooth the receiving area too. The same linear blur on both axes
    # removes the sharp boundary of the raw pressure footprint.
    local=diffuse(moved,soft)
    free=e._edge*np.exp(-.32*local)
    sx,sy=e.dome_shear
    compress=-(np.gradient(sx,axis=1)+np.gradient(sy,axis=0))/3.
    free*=1.+.40*np.tanh(3.*diffuse(compress,soft))
    def move(kernel,load):
        capacity=diffuse(free,kernel)
        return free*diffuse(load/np.maximum(capacity,.045),kernel)
    # Let deeper loads travel farther instead of stacking up at the rim.
    outward=e.travel_distance*local/(local+4.)
    share=e.surround*(.62-.48*outward)
    lift=move(near,share*moved)+move(far,(1.-share)*moved)
    lift=diffuse(lift,soft)*e._edge
    lift=3.8*np.tanh(e.surround*bulge*lift/3.8)
    gy,gx=np.gradient(diffuse(moved,near),3.)
    spread=-np.stack([gx,gy])*e._edge*2.3
    slope=sum(np.max(np.abs(np.diff(spread,axis=ax)))**2 for ax in (1,2))**.5
    e.lateral_spread=spread*min(1.,.82/max(1.e-9,slope))
    e.local_volume=float(lift.sum())*.009
    e.local_rise=float(np.maximum(0.,lift-press-delta).max())
    return lift-delta

def begin(e):
    e.patch_area=np.zeros(6)
    e.indent=np.zeros(6)
    e.patch_mean=np.zeros(6)
    e.load_share=np.zeros(6)

def footprint(f,e,idx,pts,z):
    # Maximum penetration per projected column. Duplicate skin rings must
    # neither multiply the supporting area nor give a dense mesh more force.
    use=z>.001
    if not use.any():return
    ij=np.rint((pts[use,:2]+f.CX)/3.).astype(int)
    _,inverse=np.unique(ij,axis=0,return_inverse=True)
    column=np.zeros(int(inverse.max())+1)
    np.maximum.at(column,inverse,z[use])
    w=np.minimum(1.,column/1.5)
    e.patch_area[idx]=9.*w.sum()
    e.patch_mean[idx]=float(w@column)/max(1.,w.sum())
    e.indent[idx]=float(column.max())

def reaction(e,force,dt,stiff,response):
    # Normal resistance in [0,1], not Newtons. Peak travel, mean strain and
    # supporting area drive the response, with a bounded viscous rate term.
    if not hasattr(e,'last_indent'):e.last_indent=e.indent.copy()
    scale=np.array([12.,12.,12.,12.,13.,20.])
    area_scale=np.array([130.,130.,120.,100.,165.,800.])
    area=1.-np.exp(-e.patch_area/area_scale)
    strain=(.66*e.indent+.34*e.patch_mean)/scale
    speed=(e.indent-e.last_indent)/dt if dt>0. else np.zeros(6)
    e.last_indent=e.indent.copy()
    # A firm receiver yields less, so convert local strain to resistance
    # through a rising tangent stiffness including its supporting layer.
    hard=.63+.82*stiff+.92*(1.-e.gain)
    hard*=1.+(1.24*stiff+.8*(1.-e.gain))*np.minimum(1.,strain)
    elastic=1.-np.exp(-hard*strain*(1.+.26*strain))
    transient=.15*np.tanh(speed/145.)*np.minimum(1.,strain*2.)
    load=force*(.58+.42*area)*np.clip(elastic+transient,0.,1.)
    e.tissue_load[:]+=(load-e.tissue_load)*response
    e.tissue_load[e.patch_area<=0.]=0.
    shares(e)

def shares(e):
    weighted=e.tissue_load*e.patch_area
    e.load_share=weighted/max(1.e-8,float(weighted.sum()))
