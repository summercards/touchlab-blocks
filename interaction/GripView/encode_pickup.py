"""Validate both captures and encode matched pairs from the original PNGs."""
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import os
import struct
import subprocess as sp

os.chdir(Path(__file__).resolve().parent)
frames = list(range(1, 182))
fps = 30
base = Path('pickup_frames')
videos = {'clean': 'Pickup.mp4', 'debug': 'Pickup-Forces.mp4'}
report = {}
captures = {}
images = {}
resolution = None

for take, name in videos.items():
    folder = base / take
    capture = json.loads((folder / 'capture.json').read_text(encoding='utf8'))
    if (capture['take'] != take or capture['frames'] != frames or
            len(capture['mesh_hashes']) != len(frames)):
        raise RuntimeError(f'Incomplete capture {folder}')
    captures[take] = capture
    images[take] = []
    first = {}
    duplicates = []
    for frame in frames:
        path = folder / f'{frame:03d}.png'
        png = path.read_bytes()
        assert png[:8] == b'\x89PNG\r\n\x1a\n' and len(png) > 8192, path
        size = struct.unpack('>II', png[16:24])
        resolution = resolution or size
        assert size == resolution, path
        digest = hashlib.sha256(png).digest()
        images[take].append(digest)
        if digest in first:
            duplicates.append([frame, first[digest]])
        else:
            first[digest] = frame
    if duplicates:
        print('Identical frames', take, duplicates, flush=True)
    report[name] = dict(scene=capture['scene'], png_count=len(frames),
                        unique_png=len(first), duplicates=duplicates)

for key in ('scene', 'camera', 'projection', 'plugin', 'mesh_hashes'):
    if captures['clean'][key] != captures['debug'][key]:
        raise RuntimeError(f'Take mismatch in {key}')
if len(set(captures['clean']['mesh_hashes'])) < 10:
    raise RuntimeError('Insufficient geometry changes')
if any(a == b for a, b in zip(images['clean'], images['debug'])):
    raise RuntimeError('Missing diagnostic overlay')
report['matched_geometry_frames'] = len(frames)
report['fixed_camera'] = captures['clean']['camera']


def encode(name, takes):
    args = ['ffmpeg', '-v', 'error', '-xerror', '-y']
    for take in takes:
        args += ['-framerate', str(fps), '-start_number', '1',
                 '-i', str(base / take / '%03d.png')]
    pad = 'pad=ceil(iw/2)*2:ceil(ih/2)*2'
    if len(takes) == 2:
        args += ['-filter_complex', f'[0:v][1:v]hstack=inputs=2:shortest=1,{pad}[pair]',
                 '-map', '[pair]']
    else:
        args += ['-vf', pad]
    args += ['-frames:v', str(len(frames)), '-an', '-pix_fmt', 'yuv420p',
             '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '14',
             '-movflags', '+faststart', name]
    sp.run(args, check=True)
    data = json.loads(sp.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,width,height,avg_frame_rate,nb_read_frames,duration',
        '-of', 'json', name]))['streams'][0]
    assert data['codec_name'] == 'h264' and int(data['nb_read_frames']) == len(frames), data
    assert abs(float(data['duration']) - len(frames)/fps) < .002, data
    assert Fraction(data['avg_frame_rate']) == fps
    w, h = resolution
    assert data['width'] == (w * len(takes) + 1) // 2 * 2
    assert data['height'] == (h + 1) // 2 * 2
    report.setdefault(name, {})['stream'] = data
    print(name, data, flush=True)


for take, name in videos.items():
    encode(name, [take])
encode('Pickup-Compare.mp4', ['clean', 'debug'])
Path('pickup-video-checks.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                            encoding='utf8')
