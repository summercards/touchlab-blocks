from pathlib import Path
root=Path(__file__).resolve().parents[1];source=(root/'src/fit_verify.py').read_text('utf8').split('motion=[];times=[]')[0].replace("assert bpy.data.texts[src.name].as_string().strip()==src.read_text('utf8').strip()",'')
exec(compile(source,'helper.py','exec'))
move(66);v=m._live;orig=it.location.copy();before=m.mesh_points(w.data)
for axis,delta in [(0,0.),(0,-5.),(2,10.),(2,55.),(2,105.)]:
    it.location=orig;it.location[axis]+=delta;refresh();p=check(str((axis,delta)));p-=np.array(it.location);dist=m.fruit_d(p);j=int(dist.argmin());print('motion',axis,delta,'min',float(dist[j]),'vertex',j,'loc',p[j].round(2),'lift',v.lift,'bands',v.bands,'times',v.ms)
    fl=tri[(dist[tri].min(1)<2.)];mid=p[fl].mean(1);dm=m.fruit_d(mid);idx=np.argmin(dm);fid=fl[idx];print('centroid',dm[idx],'face',fid, 'vertices',p[fid].round(2).tolist(),'d',dist[fid].round(2))
    if max(fid)<len(before):
        print('   rest',before[fid].round(1).tolist(),[[(w.vertex_groups[a.group].name,round(a.weight,3)) for a in w.data.vertices[x].groups] for x in fid]);print('   worst edges',np.max(np.linalg.norm(p[fl[:,0]]-p[fl[:,1]],axis=1)))
m.unregister()
