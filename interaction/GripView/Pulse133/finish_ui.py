"""Blender 4.5 full-window recording and frame-matched diagnostic inset.
Run Blender with --factory-startup -p 0 0 1920 1080 -P take_ui.py -- cases 1 2 3 4 8 18 20.
Use film_mount.py with -p 20 30 1536 940 and the same cases for the diagnostic pass.
"""
from pathlib import Path
import hashlib, tempfile, os, csv, subprocess as sp, json
from PIL import Image
root=Path(__file__).resolve().parent
os.chdir(root)
tmp=Path(tempfile.gettempdir())
main=tmp/'touchlab-ui-133/mount_frames'
monitor=tmp/'touchlab-mount-133/mount_frames'
game=root.parents[1]/'JellyMint/V6.20/review/JellyMint-v6.20.mp4'
def ff(*args):
    sp.run(['ffmpeg','-y','-loglevel','error','-nostdin',*args],cwd=main,check=True)
def stamp(frame):
    cs=frame*100//30
    return '0:%02d:%02d.%02d'%(cs//6000,cs//100%60,cs%100)
def title(fr,end,x,y,sz,col,txt,align=4):
    events.append(f'Dialogue: 0,{stamp(fr)},{stamp(end)},Text,,0,0,0,,{{\\an{align}\\pos({x},{y})\\fs{sz}\\1c&H{col}&}}{txt}\n')
events=['''[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Text,Microsoft YaHei,26,&H00FFFFFF,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
''']
csvrows=list(csv.DictReader(open('contact133-01-22.csv',encoding='utf-8-sig')))
build=hashlib.sha256(Path('Mounted.blend').read_bytes()).hexdigest()
assert build==json.load(open('contact133-01-22.json',encoding='utf8'))['metadata']['project_sha256']
chap=[';FFMETADATA1\n']
logs=[]
frames=[[],[]]
for j,c in enumerate(range(1,23)):
    key=f'{c-1:02d}'
    scene=[json.loads((d/key/'capture.json').read_text('utf8')) for d in (main,monitor)]
    assert all(s['matched'] and s['build']==build and len(s['mesh_hashes'])==180 for s in scene)
    assert scene[0]['mesh_hashes']==scene[1]['mesh_hashes']
    samples=[r for r in csvrows if int(r['case'])==c]
    label=samples[0]['title']
    logs.append(dict(case=c,frames=180,title=label,mesh_sha=hashlib.sha256(''.join(scene[0]['mesh_hashes']).encode()).hexdigest()))
    start=j*180
    chap.append(f'[CHAPTER]\nTIMEBASE=1/60\nSTART={start*2}\nEND={(start+180)*2}\ntitle={label}\n')
    title(start,start+180,43,600,26,'F6F3EE',f'{c:02d}   {label}')
    if c<=4:title(start,start+180,393,600,21,'D4E886','受力监测',6)
    for k,r in enumerate(samples):
        if c>4:title(start+k,start+k+1,393,600,20,'D4E886','握力输入  %.2f'%float(r['drive']),6)
        assert int(r['frame'])==k+1
        for nd,(folder,name,size) in enumerate(((main,'clean',(1920,1080)),(monitor,'debug',(1268,822)))):
            p=folder/key/f'{name}{k+1:03d}.png'
            with Image.open(p) as im:assert im.size==size
            frames[nd].append("file '"+p.as_posix()+"'\n")
        left='最大位移   %.1f mm'%float(r['max_deformation_mm']) if c<=4 else '法向力   %.2f N'%float(r['normal_N'])
        right='峰值速度   %.2f m/s'%float(r['relative_peak_m_s']) if c<=4 else '摩擦力   %.2f N'%float(r['friction_N'])
        title(start+k,start+k+1,43,933,22,'D4E886',left)
        title(start+k,start+k+1,393,933,22,'FAF0E6',right,6)
for k,files in enumerate(frames):(main/f'{k}.txt').write_text(''.join(files),encoding='utf8')
(main/'status.ass').write_text(''.join(events),encoding='utf8')
chap.append('[CHAPTER]\nTIMEBASE=1/60\nSTART=7920\nEND=8832\ntitle=果冻铸币厂 V6.20 · 捏爆史莱姆\n')
(main/'index.ffmeta').write_text(''.join(chap),encoding='utf8')
graph=('[0:v]settb=1/30,setpts=N,setsar=1[desk];'
       '[1:v]settb=1/30,setpts=N,crop=990:748:270:38,scale=384:290:flags=lanczos,setsar=1,'
       'pad=388:382:2:46:color=0x14202C,drawbox=x=0:y=0:w=iw:h=ih:color=0x516273:t=2[inset];'
       '[desk][inset]overlay=24:574:shortest=1,ass=status.ass,format=yuv420p,fps=60,tpad=stop=2:stop_mode=clone,trim=end_frame=7920,settb=AVTB[demo];'
       '[2:v]split=2[back][fg];[back]scale=480:636,crop=480:270,boxblur=24:3,eq=brightness=-0.21:saturation=0.63,scale=1920:1080,setsar=1[bg];'
       '[fg]scale=816:1080:flags=lanczos,setsar=1[face];[bg][face]overlay=(W-w)/2:0,format=yuv420p,fps=60,settb=AVTB[game];'
       '[demo][game]concat=n=2:v=1:a=0,settb=1/60,setpts=N[v];[2:a]aresample=48000,adelay=6336000S:all=1,atrim=end_sample=7065600[a]')
target=root/'TouchLab-1.33-Blender.mp4'
ff('-r','30','-f','concat','-safe','0','-i','0.txt','-r','30','-f','concat','-safe','0','-i','1.txt','-i',str(game),'-f','ffmetadata','-i','index.ffmeta','-filter_complex',graph,'-map','[v]','-map','[a]','-map_chapters','3','-r','60','-c:v','libx264','-threads','10','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-movflags','+faststart',str(target))
res=json.loads(sp.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration','-show_chapters','-of','json',str(target)]))
print(res['streams'],flush=True)
assert int(res['streams'][0]['nb_read_frames'])==8832 and len(res['chapters'])==23
Path('ui-check.json').write_text(json.dumps(dict(cases=logs,output=res),ensure_ascii=False,indent=1),encoding='utf8')
