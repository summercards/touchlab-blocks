"""Four uncut passes of the same lift, with release/friction/grip controls."""
from pathlib import Path
import os,json,subprocess as sp
os.chdir(Path(__file__).resolve().parent)
base=Path('pickup_frames')
options=[('clean','01    掌心包握','合手 100%    ·    摩擦系数 0.68'),
         ('weak','02    减小合手幅度','合手 55%    ·    摩擦系数 0.68'),
         ('slick','03    降低摩擦','合手 100%    ·    摩擦系数 0.01'),
         ('release','04    抬起后松手','合手 100% → 0%    ·    摩擦系数 0.68')]
checks={}
args=['ffmpeg','-v','error','-xerror','-y']
parts=[]
for i,(key,title,note) in enumerate(options):
    f=base/key
    check=json.loads((f/'capture.json').read_text(encoding='utf8'))
    assert check['frames']==list(range(1,182)) and check['take']==key
    assert len(check['mesh_hashes'])==181
    if i:assert check['projection']==checks['clean']['projection']
    checks[key]=check
    args+=['-framerate','30','-start_number','1','-i',str(f/'%03d.png')]
    text="drawtext=expansion=none:fontfile='C\\:/Windows/Fonts/msyh.ttc':"
    parts.append(f'[{i}:v]crop=1240:794,scale=790:506,setsar=1,pad=796:582:2:70:0x131b26,'+
        text+f"text='{title}':x=22:y=17:fontsize=30:fontcolor=0x9AEFD4,"+
        text+f"text='{note}':x=w-tw-22:y=24:fontsize=21:fontcolor=0xdae3ed[v{i}]")
assert checks['clean']['mesh_hashes'][:133]==checks['release']['mesh_hashes'][:133]
assert len(set(v['mesh_hashes'][-1] for v in checks.values()))==4
parts.append('[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[video]')
out='Pickup-Controls.mp4'
sp.run(args+['-filter_complex',';'.join(parts),'-map','[video]','-an','-pix_fmt','yuv420p',
             '-frames:v','181','-c:v','libx264','-crf','15','-preset','veryfast','-movflags','+faststart',out],check=True)
info=json.loads(sp.check_output(['ffprobe','-loglevel','error','-count_frames','-show_entries',
    'stream=codec_name,width,height,nb_read_frames,duration','-of','json',out]))['streams'][0]
print(info)
assert int(info['nb_read_frames'])==181
p=Path('pickup-video-checks.json')
report=json.loads(p.read_text(encoding='utf8'))
report[out]=dict(stream=info,controls=[o[0] for o in options],identical_pre_release=True)
p.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')

