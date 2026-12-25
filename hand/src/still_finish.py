from pathlib import Path
import hashlib,json,numpy as np
root=Path(__file__).resolve().parents[1];rev=root/'review';r=json.loads((rev/'still_checked.json').read_text('utf8'));a=r['track'];old=json.loads((rev/'reel_checked.json').read_text('utf8'))['track']
assert len(a)==720 and r['triangles_tested'] and not r['intersections'];assert 'RECORD_COMPLETE 720' in (rev/'still_full.log').read_text('utf8',errors='replace')
assert all(t['hits']==5 and t['bands']==14 and t['support']>=45 and not t['lift'] for t in a[:192])
assert all(t['hits']==1 and t['gaps'][0]<.5 and min(t['gaps'][1:])>3 and not t['lift'] for t in a[192:336])
for sub,axis,dx in [(a[:192],2,65),(a[192:336],0,178)]:
 for k in ['loc','palm']:
  span=np.ptp([t[k] for t in sub],axis=0);print(k,span);assert np.allclose(span,np.eye(3)[axis]*dx,atol=.0001)
assert np.ptp([t['finger'][2] for t in a[192:336]])>25
assert len(set(tuple(t['banana']) for t in a[:192]))==1
for k in ['tip','hits','dent','drag','wave']:
 err=np.max(abs(np.array([row[k] for row in a[367:]])-np.array([row[k] for row in old[367:]])));print('old vs new',k,err);assert err<.02
assert all(t['hits']==1 for t in a[354:452])
for i in range(337,368):
 n='%04d.png'%i;dest=rev/'reel_fixed_final'/n;patch=(rev/'reel_fixed_transition'/n).read_bytes()
 if dest.read_bytes()!=patch:
  assert dest.read_bytes()==(rev/'reel_full'/n).read_bytes();dest.write_bytes(patch)
for path,target,key in [(rev/'still_stage.blend',root/'TouchLab_Fixed.blend','sha'),(rev/'touchlab_fixed.py',root/'touchlab_fixed.py','plugin')]:
 data=path.read_bytes();assert hashlib.sha256(data).hexdigest()==r[key]
 if not target.exists():
  with target.open('xb') as h:h.write(data)
 assert target.read_bytes()==data
src=Path(__file__).with_name('reel_finish.py').read_text('utf8').replace('reel_full','reel_fixed_final').replace('TouchLab_Gray','TouchLab_Fixed').replace('touchlab_gray','touchlab_fixed').replace('reel_checked','still_checked').replace('reel_encoded','still_encoded').replace('reel_video_check','still_video_check').replace('reel_preview','still_decoded').replace('reel_chapters','still_chapters').replace('香蕉 · 抓握与起伏搬运','固定香蕉 · 握姿上下滑动').replace('硬面 · 食指沿峰谷往返','固定波浪板 · 手腕等高横移').replace('灰模接触演示','固定物体与指节自适应').replace('[1,45,67,136','[1,40,92,228,245,45,67,136')
exec(src)
PYTHON=None
