from pathlib import Path
import json
import subprocess
import shutil

root = Path(__file__).resolve().parent
release = root.parents[2]/'Releases'/'TouchLab-Clay-1.20'
ffmpeg = shutil.which('ffmpeg') or 'C:/ffmpeg/bin/ffmpeg.exe'
data = json.loads((root/'readings.json').read_text())
title = r"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Text,Microsoft YaHei,42,&H00F4F2EF,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
events = [title]


def timestamp(frame):
    centiseconds = int(frame*100/30)
    return '0:00:%02d.%02d'%divmod(centiseconds,100)


def label(start, end, left, top, message, size=42, color='F4F2EF', align=5):
    style = r'{\an%d\pos(%d,%d)\fs%d\1c&H%s&}'%(align,left,top,size,color)
    events.append(f'Dialogue: 0,{timestamp(start)},{timestamp(end)},Text,,0,0,0,,{style}{message}\n')


mint = 'BCDFA7'
gold = '77B8F3'
silver = 'C2BDB8'
label(0,360,72,48,'TOUCHLAB     /     TISSUE  1.20',27,silver,4)
label(0,360,1848,48,'0.5 ×     /     30 FPS',27,silver,6)
for start, names, headings, topic in [(0,('soft','rigid'),('软柱    0.5 kg','硬柱    0.5 kg'),'01    同质量  ·  不同材质'),
                                      (180,('light','heavy'),('软柱    0.1 kg','软柱    2 kg'),'02    同材质  ·  不同质量')]:
    label(start,start+180,960,48,topic,32)
    for name, heading, center, color in zip(names,headings,(480,1440),(mint,gold)):
        label(start,start+180,center,124,heading,51,color)
        for index,row in enumerate(data[name]):
            current = start+index
            text = "压陷  %.2f mm     /     下垂  %.2f mm"%(row['dent'],row['sag'])
            label(current,current+1,center,956,text,38)
    for index,row in enumerate(data[names[0]]):
        current = start+index
        phase = '合手' if index<30 else '贴住' if index<47 else '加力' if index<82 else '握紧' if index<103 else '卸力' if index<141 else '保持' if index<157 else '张手'
        label(current,current+1,310,1030,phase+'     手指握力   %d%%'%round(100*row['force']),34,silver)
        width = round(1330*row['force'])
        if width:
            label(current,current+1,505,1025,r'{\p1}m 0 0 l %d 0 %d 10 0 10{\p0}'%(width,width),32,mint,7)
(root/'labels.ass').write_text(''.join(events),encoding='utf8')
args=[ffmpeg,'-hide_banner','-v','error','-y']
for name in ('soft','rigid','light','heavy'):
    args.extend(['-framerate','30','-start_number','1','-i',f'frames/{name}/%03d.png'])
filters = ('[0:v][1:v]hstack=inputs=2[one];[2:v][3:v]hstack=inputs=2[two];'
           '[one][two]concat=n=2:v=1:a=0,pad=1920:1080:0:180:color=0x12161a,'
           'drawbox=959:180:2:720:0x384047:t=fill,drawbox=505:1025:1330:10:0x39444b:t=fill,'
           'ass=labels.ass,format=yuv420p[out]')
subprocess.run([*args,'-filter_complex',filters,'-map','[out]','-an','-c:v','libx264','-threads','6',
                '-preset','fast','-crf','16','-movflags','+faststart',str(release/'Grip.mp4')],cwd=root,check=True)
subprocess.run([ffmpeg,'-v','error','-y','-ss','3','-i',str(release/'Grip.mp4'),'-frames:v','1',
                '-vf','scale=1200:-2',str(release/'Preview.png')],check=True)
