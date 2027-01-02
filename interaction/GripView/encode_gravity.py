"""Encode six independent viewport takes and a lossless concatenation of the MP4 streams."""
from pathlib import Path
import hashlib
import json
import os
import struct
import subprocess as sp

os.chdir(Path(__file__).resolve().parent)
frames = list(range(1, 122))
fps = 30
base = Path('gravity_frames')
report = {}
resolution = None


def run(*args, stdin=None):
    sp.run(['ffmpeg', '-v', 'error', '-xerror', '-y', *args], input=stdin, check=True)


def probe(name, count):
    data = json.loads(sp.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,width,height,avg_frame_rate,nb_read_frames,duration',
        '-of', 'json', name]))['streams'][0]
    assert data['codec_name'] == 'h264' and int(data['nb_read_frames']) == count, data
    assert abs(float(data['duration']) - count/fps) < .002, data
    print(name, data, flush=True)
    return data


names = []
for i in range(1, 7):
    folder = base / f'{i:02d}'
    capture = json.loads((folder / 'capture.json').read_text(encoding='utf8'))
    if capture['frames'] != frames:
        raise RuntimeError(f'Incomplete capture {folder}')
    first = {}
    duplicates = []
    for frame in frames:
        path = folder / f'{frame:03d}.png'
        png = path.read_bytes()
        assert png[:8] == b'\x89PNG\r\n\x1a\n' and len(png)>8192, path
        size = struct.unpack('>II', png[16:24])
        resolution = resolution or size
        assert size == resolution, path
        digest = hashlib.sha256(png).digest()
        if digest in first:
            duplicates.append([frame, first[digest]])
        else:
            first[digest] = frame
    if duplicates:
        print('CHECK DUPLICATES', capture['scene'], duplicates, flush=True)
    fn = f'Gravity-{i:02d}.mp4'
    run('-framerate', str(fps), '-start_number', '1', '-i', str(folder/'%03d.png'),
        '-frames:v', str(len(frames)), '-an', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
        '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-preset', 'veryfast',
        '-crf', '14', '-movflags', '+faststart', fn)
    report[fn] = dict(scene=capture['scene'], png_count=len(frames), unique_png=len(first),
                      duplicates=duplicates, stream=probe(fn, len(frames)))
    names.append(fn)

playlist = ''.join(f"file '../{name}'\nduration {len(frames)/fps:.6f}\n" for name in names)
(base / 'concat.txt').write_text(playlist, encoding='ascii')
run('-f', 'concat', '-safe', '0', '-i', str(base/'concat.txt'), '-map', '0:v:0',
    '-c', 'copy', '-movflags', '+faststart', 'Gravity.mp4')
report['Gravity.mp4'] = probe('Gravity.mp4', len(names)*len(frames))
Path('video-checks.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
