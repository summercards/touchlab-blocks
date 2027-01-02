"""Measure world X and Y cuts on the loaded, evaluated surface in section JSON.

Use 2 mm chords to reduce sensitivity to individual triangle edges. For each
side, compare adjacent outward chords at centres 6 to 23 mm from the deepest
point. Width uses first outward crossings of 90% and 10% of the centre
depression relative to statically settled skin. Distances are projected.
The same metric is used for each version, independent of camera orientation.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median, quantiles
from math import atan2, degrees, isfinite
import json


def cut(profile, side):
    xs, z, dz = (profile[k] for k in ('s_mm','height_mm','delta_mm'))
    assert len(xs) == len(dz) == len(z) and all(map(isfinite, xs+z+dz))
    centre = xs.index(0.)
    r = [abs(x) for x in xs[centre::side]]
    h, u = z[centre::side], dz[centre::side]
    step = r[1]
    n = round(2/step)
    assert n >= 1 and abs(n*step - 2) < 1e-7
    assert all(abs(x-i*step)<1e-7 for i,x in enumerate(r)) and r[-1]>=25.
    angles = [degrees(atan2(b-a, 2.)) for a,b in zip(h,h[n:])]
    turns = [abs(angles[i]-angles[i-n]) for i in range(n,len(angles))
             if 6 <= r[i] <= 23]
    slopes = [a for i,a in enumerate(angles) if 6<=r[i]+1<=24]
    def location(fraction):
        target = u[0]*fraction
        for j, (a,b) in enumerate(zip(u,u[1:])):
            if a < target <= b:
                return r[j] + (target-a)*step/(b-a)
        return None
    low, high = location(.9), location(.1)
    width = high-low if low is not None and high is not None else None
    return turns, max(slopes), min(slopes), width


def summary(row):
    cuts=[cut(row['profile_'+axis],sign) for axis in ('x','y') for sign in (-1,1)]
    turns=[a for c in cuts for a in c[0]]
    width=[c[3] for c in cuts if c[3] is not None]
    return {
        'dent_mm':row['depth_mm'], 'rim_mm':row['highest_mm'],
        'turn95_deg':quantiles(turns,n=100,method='inclusive')[94],
        'turn_max_deg':max(turns), 'ascent_max_deg':max(c[1] for c in cuts),
        'descent_max_deg':max(0.,-min(c[2] for c in cuts)),
        'edge_width_mm':median(width) if len(width)==4 else None,
        'ridge_radius_mm':median(p['r_mm'] for p in row['angular_peak_world_30deg']),
        'lift_ml':row['above_ml'],
    }


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('files',type=Path,nargs='+')
    parser.add_argument('--frame',default='51')
    args=parser.parse_args()
    for path in args.files:
        raw=json.loads(path.read_text(encoding='utf-8-sig'))
        row=raw['frames'][args.frame]
        data=summary(row)
        print(path.name,'F'+args.frame,' '.join(f'{k}={v:.3f}' if v is not None else f'{k}=NA' for k,v in data.items()))
