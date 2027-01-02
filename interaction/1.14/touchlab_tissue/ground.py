"""Rim continuity and conservative deposits from the shot onto the floor."""
import numpy as np
from . import touchlab_flow_ball as f
from . import dome_water
N=291
X,Y=np.meshgrid((np.arange(N)-145.)*2.,(np.arange(N)-145.)*2.)
rr=np.hypot(X,Y)
j=np.arange(N*N).reshape(N,N)[:-1,:-1].ravel()
tri=np.vstack([np.column_stack((j,j+1,j+N)),np.column_stack((j+N,j+1,j+N+1))])
def init(v,s):
    v.catchfloor=next((o for o in s.objects if o.get('pool_plane')),None)
    if v.catchfloor:v.splat=np.zeros_like(X)
def add(v,xy,mass):
    # 'out' in Flow counts the liquid that has left the sphere/jet system.
    # splat is a spatial breakdown of that same runoff, not new material.
    v.out+=mass
    x,y=xy
    r=np.hypot(x,y)
    if r<v.soft.foot_radius+1.5:
        if r<.01:return
        u=(v.soft.foot_radius+1.5)/r;x*=u;y*=u
    i=int(round(145+x*.5));j=int(round(145+y*.5))
    if 0<i<N-1 and 0<j<N-1:v.splat[j,i]+=mass*.25
def evolve(v,dt,draw):
    if not v.catchfloor:return
    h=v.splat
    if not h.any():
        if draw and len(v.catchfloor.data.vertices):v.catchfloor.data.clear_geometry()
        return
    free=rr>=v.soft.foot_radius-.4
    if dt>0.:
        n=max(1,int(np.ceil(dt*86.)))
        for _ in range(n):
            for a in (h,h.T):
                l=a[:,:-1];r=a[:,1:];ok=free[:,:-1]&free[:,1:]
                flux=(l-r)*min(.22,dt/n*14./(1.+5.*v.mu))*ok
                l-=flux;r+=flux
    if draw:
        # Clip the triangles at the wet front so drops have rounded edges.
        z=h.ravel()
        active=tri[(z[tri]>.013).any(axis=1)]
        ids,t=np.unique(active,return_inverse=True)
        p=np.column_stack((X.flat[ids],Y.flat[ids],75.+np.where(z[ids]>.013,.048+z[ids],-.08)))
        f.publish_triangles(v.catchfloor.data,p,t.reshape(-1,3))
def shoulder(v,sheet,threshold):
    # Project vertical height into the local normal of the displaced cap.
    y,x=np.where((f.WRAD>=61.)&(f.WRAD<=81.))
    r=f.WRAD[y,x];p=np.column_stack((f.WX[y,x],f.WY[y,x]))
    _,d,_=dome_water.coords(v,p)
    sheet[y,x]*=np.where(r<=f.SEAM,np.maximum(.18,d[:,2]),1.)
    # Bridge only short dry gaps with a genuinely wet neighbour on BOTH
    # sides. Never connect across dry meridians or an interrupted stream.
    unit=p/r[:,None]
    def at(delta):
        sample=np.rint(unit*(r+delta)[:,None]).astype(int)+sheet.shape[0]//2
        return sheet[sample[:,1],sample[:,0]]
    inside,outside=[np.maximum.reduce([at(i*k) for k in (1.,2.,3.,4.,5.)]) for i in (-1.,1.)]
    join=(r>=66.)&(r<=79.)&(inside>.004)&(outside>.004)
    sheet[y,x]=np.maximum(sheet[y,x],np.where(join,.65*np.minimum(inside,outside),0.))
    # Match thresholds over the crown and side, not just the sample values.
    threshold[f.WRAD<61.]=np.minimum(threshold[f.WRAD<61.],.018+.034*v.mu)
    threshold[y,x]=np.minimum(threshold[y,x],np.interp(r,[61.,65.,80.,81.],[.018+.034*v.mu,.002,.002,.007]))
    v.seam_pairs=int(join.sum())
    v.seam_breaks=int((join&(sheet[y,x]<=threshold[y,x])).sum())

def opacity(me,depth,v):
    # The welded jet inherits the film material. Assign near-full density to
    # the inlet and use continuous optical depth for the thin receding edge.
    attr=me.attributes.get('coverage') or me.attributes.new('coverage','FLOAT','POINT')
    p=np.full(len(me.vertices),.85,'f')
    if v.style==4:
        cov=.92*(1.-np.exp(-depth/.63))+.025
    else:
        cov=.49*(1.-np.exp(-depth/.62))+.018
    n=len(depth)
    if len(p)>=n*2:p[:2*n]=np.tile(cov,2)
    attr.data.foreach_set('value',p)
    me.update()
