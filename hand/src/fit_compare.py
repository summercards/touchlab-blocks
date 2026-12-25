"""Compare two pairs of real Blender viewport captures at frame 66, without retouching."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
folder=Path(__file__).resolve().parents[1]/'review'
def load(name):
    return Image.open(folder/name).convert('RGB')
front0=load('Before_Seat_01.png');front1=load('fit-final-close.png')
back0=load('Before_Seat_02.png');back1=load('fit-viewport.png')
assert back1.size==back0.size==front0.size==(2114,1225) and front1.size==(1139,780)
# Same orthographic rotation, two window widths and zoom levels. Align the
# unmodified peel outline above/below the hand by one rigid translation.
k=front1.width/front0.width*328.33331299/198.
left,top=252,155
W,H=630,518
bbox=(left,top,left+W,top+H)
box0=tuple((n+offset)/k for n,offset in zip(bbox,(214.568,126,214.568,126)))
front0=front0.resize((W,H),Image.Resampling.LANCZOS,box=box0);front1=front1.crop(bbox)
# The second pair is taken from the actual desktop, with identical framing.
backbox=(911,375,1383.5,763.5)
back0,back1=[x.resize((W,H),Image.Resampling.LANCZOS,box=backbox) for x in [back0,back1]]
gap,header=8,76
out=Image.new('RGB',(W*2+gap,header+H*2+gap),(22,29,34));draw=ImageDraw.Draw(out)
font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',33)
for i,(cap,a,b) in enumerate((('修正前',front0,back0),('修正后',front1,back1))):
    x=i*(W+gap)
    draw.text((x+W/2,header/2-2),cap,anchor='mm',font=font,fill=(242,246,248))
    out.paste(a,(x,header));out.paste(b,(x,header+H+gap))
target=folder/'fit-comparison.png'
with target.open('xb') as f:out.save(f,format='PNG',optimize=True)
print(target,out.size,target.stat().st_size)
