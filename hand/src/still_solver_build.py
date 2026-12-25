from pathlib import Path
base=Path(__file__).resolve().parents[1];src=(base/'touchlab_gray.py').read_text('utf8')
assert not (base/'TouchLab_Fixed.blend').exists()
src=src.replace('Gray | 灰模动作研究','Fixed | 固定表面贴合').replace('(2,3,0)','(2,4,0)').replace('tl_gray_v23','tl_fixed_v24').replace('TLG_','TLF_').replace('touchlab_gray.','touchlab_fixed.').replace('灰模实时接触','固定表面贴合').replace('TouchLab_Gray','TouchLab_Fixed')
a=src.index('def wrap(')
src=src[:a]+'''def seat_thumb(live,origin,basis,sc,axes,limit):
    # Two supports on the actual skin. Follow the fruit's changing radius and
    # centre independently at the base and tip, without moving the wrist.
    part=live.parts[4]; bands=live.segments[4]; h=np.zeros(4)
    def turn(u):
        c,s=math.cos(u[0]),math.sin(u[0]);rot=np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
        c,s=math.cos(u[3]),math.sin(u[3]);rot=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])@rot_z(u[1])@rot
        result=rot@axes;c,s=math.cos(u[2]),math.sin(u[2]);result[2]=np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])@result[2]
        return result
    # Keep the thumb above the index instead of solving both onto the same side.
    near=fruit_d(opposed_xyz(bands[0],axes,origin,basis)/sc).min()
    level=(basis@part[0])[2]+33.+11.*smooth((-near-1.)/7.)
    limit=np.r_[limit,level]
    def gaps(u):
        mats=turn(u)
        end=basis@(part[0]+part[2]@mats[:,:,1])
        return np.array([*[fruit_d(opposed_xyz(p,mats,origin,basis)/sc).min() for p in bands],end[2]])
    for k in range(6):
        d=gaps(h);e=limit-d
        if np.max(abs(e))<.025:break
        J=np.stack([(gaps(h+step)-d)/.002 for step in np.eye(4)*.002],axis=1)
        weights=np.array([1.,.48,1.2,1.]);P=J.T*weights[:,None]
        delta=P@np.linalg.solve(J@P+np.eye(3)*1.2,e)
        h=np.clip(h+delta/max(1.,np.max(abs(delta))/.165),[-.34,-.39,-.65,-.45],[.41,.39,.65,.45])
    mats=turn(h);q=opposed_xyz(part,mats,origin,basis)
    if fruit_d(q/sc).min() < -2.15:return None
    prev=Matrix(part[1]);pose=[]
    for mat in mats:
        curr=Matrix(mat);pose.append((prev.transposed()@curr).to_euler('XYZ'));prev=curr
    return pose,mats,q


'''+src[a:]
src=src.replace('        if enabled and d<limit:', '''        if enabled and x>=.98 and d<18. and allow[2]<0.:
            fit=seat_thumb(live,origin,basis,sc,axes,allow[1:])
            if fit is not None:return (*fit,x)
        if enabled and d<limit:''')
src=src.replace('    d,v=clearance(p,a);return a,d,v','''    # Resolve the last fractions of a millimetre on the full-resolution
    # finger instead of letting the palm float with the coarse sampling.
    d,v=clearance(p,a)
    if d<gap+.012:
        for _ in range(3):
            test=a+(safe-a)*.04;step=clearance(p,test)[0]-d
            if step<.0001:break
            a=a+(safe-a)*min(1.,max(0.,.04*(gap+.018-d)/step))
            d,v=clearance(p,a)
            if d>=gap:break
    return a,d,v''')
compile(src,'touchlab_fixed.py','exec');(base/'review/still_solver.py').write_text(src,'utf8')
