"""Encode the original 24 fps viewport sequence, with seekable chapters and no overlay."""
from pathlib import Path
import json,hashlib,subprocess as sp,struct,zipfile
import numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parents[1]; rev=root/'review';seq=rev/'reel_full'; video=root/'TouchLab_Gray.mp4';work=rev/'reel_encoded.mp4'
shots=[(1,192,'香蕉 · 抓握与起伏搬运',102),(193,336,'硬面 · 食指沿峰谷往返',231),(337,480,'软垫 · 按滑与回弹',361),(481,556,'水面 · 单指绕圈',518),(557,635,'水面 · 双指划水',599),(636,720,'水面 · 展指横扫',673)]
report=json.loads((rev/'reel_checked.json').read_text('utf8'))
assert report['sha']==hashlib.sha256((root/'TouchLab_Gray.blend').read_bytes()).hexdigest() and report['plugin']==hashlib.sha256((root/'touchlab_gray.py').read_bytes()).hexdigest()
assert not report['intersections'] and report['triangles_tested'] and report['frames']==720
assert not video.exists() and not work.exists()
unique=set()
for i in range(1,721):
    p=seq/('%04d.png'%i);data=p.read_bytes();assert data.startswith(b'\x89PNG') and struct.unpack('>II',data[16:24])==(1920,1080) and data[-8:-4]==b'IEND',p
    unique.add(hashlib.sha256(data).digest())
print('720 frames present;',len(unique),'unique source frames',flush=True);assert len(unique)>660
meta=rev/'reel_chapters.txt';meta.write_text(';FFMETADATA1\ntitle=TouchLab  /  灰模接触演示\n'+''.join('[CHAPTER]\nTIMEBASE=1/24\nSTART=%d\nEND=%d\ntitle=%s\n'%(a-1,b,label) for a,b,label,f in shots),encoding='utf8')
sp.run(['ffmpeg','-v','error','-xerror','-n','-framerate','24','-start_number','1','-i',str(seq/'%04d.png'),'-f','ffmetadata','-i',str(meta),'-map','0:v:0','-map_metadata','1','-map_chapters','1','-vf','hue=s=0,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-fps_mode','passthrough','-c:v','libx264','-preset','medium','-threads','8','-crf','15','-profile:v','high','-level','4.1','-g','48','-force_key_frames',','.join(str((a-1)/24.) for a,b,name,f in shots),'-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart','-an',str(work)],check=True)
probe=json.loads(sp.check_output(['ffprobe','-v','error','-print_format','json','-show_chapters','-show_format','-show_streams',str(work)]));v=next(s for s in probe['streams'] if s['codec_type']=='video')
assert (v['width'],v['height'],v['codec_name'],v['pix_fmt'],v['avg_frame_rate'],int(v['nb_frames']))==(1920,1080,'h264','yuv420p','24/1',720)
assert abs(float(probe['format']['duration'])-30.)<.001 and len(probe['chapters'])==6
# Decode the complete deliverable. Compare selected frames with the live source and prepare a contact sheet.
process=sp.Popen(['ffmpeg','-v','error','-xerror','-i',str(work),'-map','0:v:0','-vf','scale=640:360:flags=lanczos,format=gray','-f','rawvideo','-'],stdout=sp.PIPE)
frames={};frozen=[];errors=[];prev=None;run=0
for f in range(1,721):
    raw=process.stdout.read(640*360);assert len(raw)==640*360,f
    frame=np.frombuffer(raw,np.uint8).reshape(360,640);assert frame.std()>5, f
    if prev is not None and np.array_equal(frame,prev):run+=1
    else:run=0
    if run>=6:frozen.append(f)
    prev=frame
    if f in [t[-1] for t in shots]+[1,45,67,136,155,192,193,247,277,317,336,337,386,449,470,480,481,556,557,635,636,720]:
        frames[f]=Image.fromarray(frame).convert('RGB');original=Image.open(seq/('%04d.png'%f)).convert('L').resize((640,360),Image.Resampling.LANCZOS);errors.append(round(float(np.abs(frame.astype(float)-np.array(original)).mean()),3))
assert not process.stdout.read(1) and process.wait()==0 and not frozen
print('checked decode','duration',probe['format']['duration'],'chapters',len(probe['chapters']),'max sampled luma error',max(errors),'file size',work.stat().st_size,flush=True)
assert max(errors)<6.
out=Image.new('RGB',(1286,360*3+2*6),(25,25,25));font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',22)
for i,(a,b,label,f) in enumerate(shots):
    x,y=i%2*646,i//2*366;out.paste(frames[f],(x,y));draw=ImageDraw.Draw(out);draw.text((x+17,y+14),label,fill='white',font=font,stroke_width=1,stroke_fill=(50,50,50))
out.save(rev/'reel_preview.jpg',quality=95)
with video.open('xb') as h:h.write(work.read_bytes())
assert video.read_bytes()==work.read_bytes()
summary={'sha256':hashlib.sha256(video.read_bytes()).hexdigest(),'unique_source_frames':len(unique),'max_sampled_mean_luma_error':max(errors),'full_decode':True,'duration':v['duration'],'codec':v['codec_name'],'frames':v['nb_frames'],'fps':v['avg_frame_rate'],'chapters':probe['chapters']}
(rev/'reel_video_check.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),'utf8')
print('DELIVERED',video,video.stat().st_size,summary['sha256'])
