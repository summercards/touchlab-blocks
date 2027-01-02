"""Contact trace and Blender workbench synchronized using the same simulation frame."""
import numpy as np
from PIL import Image,ImageFont,ImageDraw
from pathlib import Path
import os,csv,tempfile,subprocess as sp,functools,json
os.chdir(Path(__file__).resolve().parent)
cache=Path(os.environ.get('TL_MOUNT_CACHE') or (Path(tempfile.gettempdir())/'touchlab-mount-127'))/'mount_frames'
data=list(csv.DictReader(open('contact127-01-22.csv',encoding='utf-8-sig')))
@functools.lru_cache(None)
def font(size,bold=False):return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
def make(idx):
    folder=cache/f'{idx-1:02d}'
    rows=[r for r in data if int(r['case'])==idx]
    assert len(rows)==106 and json.loads((folder/'capture.json').read_text())['matched']
    keys=['normal_N','neg_band_shape_mm','pos_band_shape_mm']
    colors=['#FFD68C','#53E2D6','#F396C8']
    series=np.array([[float(r[k]) for r in rows] for k in keys])
    args=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x532','-r','12','-i','-']
    for tag in ('clean','debug'):
        args+=['-framerate','12','-start_number','1','-i',str(folder/(tag+'%03d.png'))]
    graph=';'.join(f'[{j}:v]crop=592:796:474:12,scale=540:726:flags=lanczos,setsar=1[w{j}]' for j in [1,2])
    graph+=';[w1][w2]hstack[top];[top][0:v]vstack,fps=36[final]'
    args+=['-filter_complex',graph,'-map','[final]','-an','-pix_fmt','yuv420p','-threads','6','-c:v','libx264','-crf','15','-preset','veryfast',str(cache/f'trace{idx}.mp4')]
    pipe=sp.Popen(args,stdin=sp.PIPE)
    for n in range(106):
        im=Image.new('RGB',(1080,532),'#111C2B')
        d=ImageDraw.Draw(im)
        def text(x,y,label,size,col='#EDF4FA',bold=False,anchor='lm'):
            d.text((x,y),label,fill=col,font=font(size,bold),anchor=anchor)
        text(34,54,'01   轻触滑动' if idx==21 else '02   握压滑动',38,bold=True)
        text(1040,56,f'原速 × 0.4      {n/30:.2f} s',27,'#BED0DD',anchor='rm')
        for j,name in enumerate(('手部法向力','上端形变','下端形变')):
            y=114+114*j
            x=np.linspace(270,1038,106)
            v=y+85-series[j]*(82/(7 if j==0 else 2.5))
            text(36,y+23,name,25)
            text(36,y+64,('%.2f '%series[j,n])+('N' if not j else 'mm'),33,colors[j],True)
            for k in (0,1,2):
                d.line((270,y+3+k*41,1038,y+3+k*41),fill='#263749',width=2)
            d.line(list(zip(x,v)),fill='#435568',width=3)
            if n:d.line(list(zip(x[:n+1],v[:n+1])),fill=colors[j],width=5)
            d.line((x[n],y,x[n],y+85),fill='white',width=1)
            d.ellipse((x[n]-8,v[n]-8,x[n]+8,v[n]+8),fill=colors[j])
        text(36,488,'两端测区距中心 118–138 mm，已扣除测区整体平移',26,'#B3C7DD')
        pipe.stdin.write(im.tobytes())
    pipe.stdin.close()
    assert pipe.wait()==0
for i in (21,22):make(i)
lst=cache/'trace-list.txt'
lst.write_text('file trace21.mp4\nfile trace22.mp4\n')
sp.run(['ffmpeg','-loglevel','error','-y','-f','concat','-safe','0','-i',str(lst),'-c','copy','-movflags','+faststart','Banana-Wave.mp4'],check=True)
