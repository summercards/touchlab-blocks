"""Encode unretimed matched Blender viewports. Only the headers are added in post."""
from pathlib import Path
import json,subprocess as sp,os
import hashlib,tempfile
os.chdir(Path(__file__).resolve().parent)
CACHE=Path(os.environ.get('TL_MOUNT_CACHE') or (Path(os.environ.get('TEMP') or tempfile.gettempdir()) / 'touchlab-mount-127')).resolve()
root=CACHE/'mount_frames'
build=hashlib.sha256(Path('Mounted.blend').read_bytes()).hexdigest()
report=json.loads(Path('contact127-01-22.json').read_text(encoding='utf8'))
assert report['metadata']['project_sha256']==build and report['metadata']['version']==[1,27,0]
cases=report['cases']
assert [r['case'] for r in cases]==list(range(1,23))
for i in range(22):
    p=root/f'{i:02d}'/'capture.json'
    data=json.loads(p.read_text())
    if not data.get('matched') or data.get('build')!=build or data.get('version')!=[1,27,0]:
        raise ValueError(f'Incomplete or outdated recording in {p}')
checks={'scenes':[],'videos':{},'build':build}
groups=['Shake','Hold','Knead','GripShake','Combined','Banana']
def label(text,x,y,size,color='ffffff',enable='1'):
    return f"drawtext=fontfile='C\\:/Windows/Fonts/msyh.ttc':text='{text}':x={x}:y={y}:fontsize={size}:fontcolor=0x{color}:enable='{enable}'"
def check(name,n):
    a=json.loads(sp.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,r_frame_rate,nb_read_frames,codec_name,duration','-of','json',name]))['streams'][0]
    assert int(a['nb_read_frames'])==n and a['r_frame_rate']=='30/1' and a['codec_name']=='h264'
    assert Path(name).stat().st_size<99000000
    checks['videos'][name]=a
def render(args,stdin=None):
    sp.run(['ffmpeg','-nostdin','-v','error','-y',*args],input=stdin,check=True)
for g,group in enumerate(groups):
    clip=cases[g*4:g*4+4]
    inp=[]
    for take in ('clean','debug'):
        txt=root/f'{take}.txt'
        paths=[f"{r['case']-1:02d}/{take}{frame:03d}.png" for r in clip for frame in range(1,107)]
        assert all((root/p).stat().st_size>20000 for p in paths)
        txt.write_text(''.join(f'file {f}\n' for f in paths),encoding='utf8')
        inp+=['-r','30','-f','concat','-safe','0','-i',str(txt)]
    lines=[]
    for j,r in enumerate(clip):
        folder=root/f"{r['case']-1:02d}"
        receipt=json.loads((folder/'capture.json').read_text())
        h=receipt['mesh_hashes']
        assert len(h)==106 and receipt['matched'] and len(set(h))>25 and receipt['scene'].endswith(r['title'])
        checks['scenes'].append(dict(scene=receipt['scene'],frames=len(h),matches=receipt['matched'],
            camera=receipt['projection'],unique_states=len(set(h)),mesh_sequence=hashlib.sha256(''.join(h).encode()).hexdigest()))
        ena=f'between(n,{106*j},{106*j+105})'
        name=f"{r['case']:02d}    {r['title'].split('  /  ')[-1]}"
        if g:
            val=f"峰值法向力   {r['peak_normal_N']:.2f} N"
        else:
            val=f"停板后余振   {r['after_stop_mm']:.2f} mm" if 'after_stop_mm' in r else '自重与惯性余振'
        lines.append(label(name,36,22,38,enable=ena))
        lines.append(label(val,'w-tw-36',29,28,'85e5dc',ena))
    reference='相对自重平衡的位移    0 — 20 mm' if group=='Banana' else '相对原形的位移    0 — 25 mm'
    lines.append(label(reference,36,798,26,'e1e6ee'))
    lines.append(label('黄色   重力' if not g else '青色   法向力      粉色   摩擦力      黄色   重力','w-tw-36',798,24,'bbe0ef'))
    graph=';'.join(f'[{k}:v]setpts=N/(30*TB),crop=1248:800:10:10,scale=1080:692:flags=lanczos,setsar=1,pad=1080:{height}:0:{top}:color=0x121e2e[v{k}]' for k,height,top in [(0,778,86),(1,756,64)])
    graph+=';[v0][v1]vstack=inputs=2,'+','.join(lines)+'[pair]'
    output='Mounted-'+group+'.mp4'
    print(output,flush=True)
    render(inp+['-filter_complex',graph,'-map','[pair]','-an','-c:v','libx264','-threads','10','-crf','15','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',output])
    check(output,len(clip)*106)
    if not g:render(['-ss','4.8','-i',output,'-frames:v','1',str(root/'Mounted-preview.jpg')])
for take,name in [('clean','Gray'),('debug','Forces')]:
    txt=root/f'{take}.txt'
    txt.write_text(''.join(f'file {i:02d}/{take}{f:03d}.png\n' for i in range(22) for f in range(1,107)),encoding='utf8')
    output='Mounted-'+name+'.mp4'
    print(output,flush=True)
    render(['-r','30','-f','concat','-safe','0','-i',str(txt),'-vf','setpts=N/(30*TB),crop=1248:800:10:10','-an','-c:v','libx264','-threads','10','-crf','15','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',output])
    check(output,22*106)
# Resolve the six files in this directory even when PNGs use a different drive.
playlist=''.join(f'file file:Mounted-{g}.mp4\n' for g in groups).encode('ascii')
render(['-f','concat','-safe','0','-protocol_whitelist','file,pipe','-i','pipe:0',
        '-c','copy','-movflags','+faststart','Mounted.mp4'],playlist)
check('Mounted.mp4',22*106)
Path('mounted-video-checks.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False),encoding='utf8')
print('PASS',len(checks['scenes']),len(checks['videos']))

