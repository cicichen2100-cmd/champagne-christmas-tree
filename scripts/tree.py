"""Two moving points trace one champagne-gold spiral over a photograph."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps

FPS, FRAMES = 30, 360
SECOND_GROWTH = 7.80
RISE_START, RISE_END = .19, 3.54
S = 310                     # internal samples per tree diameter
SIZE = (int(1.64*S),int(1.82*S))
CX, CY = SIZE[0]//2, round(1.445*S)
HEIGHT = 1.095
APEX = HEIGHT+.050
TAU = 2*math.pi


def ease(x):
    t = np.clip(x,0,1)
    return t*t*(3-2*t)


def strand(u, depth, side):
    """Split along the near lip, then weave around opposite sides of a cone.

    Every half turn swaps both the direction and the foreground strand. The
    foreshortening of the cup determines the separation between the two tips.
    """
    lead = np.minimum(u,.5)*math.pi
    g = np.maximum(0.,u-.5)
    taper = np.maximum(0.,1-g/3.5)
    angle = math.pi*g
    radius = .494*(taper+g*np.exp(-12*g)/3.5)**1.045
    x = side*radius*np.cos(angle)*np.sin(lead) - .128*np.cos(lead)**2
    z = np.cos(lead)-side*np.sin(angle)
    # Slow the vertical motion across the front. Turn up more sharply at
    # either edge, so each band curls out of sight around the cone.
    climb = g + .067*np.sin(2*angle)
    center_y = np.interp(climb, (0,1,2,3,3.5), (0,-.407,-.713,-.951,-HEIGHT))
    y = (center_y + (.073-.118*np.exp(-2.75*g))*x
         + depth*(.56*np.cos(lead)+.236*side*np.sin(angle)*taper**.72))
    return x,y,z


def visible_arc(u, z, side):
    """One lasting stroke. The pen on the far side leaves no ink."""
    # Only the right-going arc persists at the cup. Swap pens at each turn.
    front = ease((z+.86)/.79)
    if side < 0:
        return front*ease((u-.37)/.19)
    return front


def timeline(t):
    clock = t if t < SECOND_GROWTH else t-SECOND_GROWTH
    run = min(1.,max(0.,(clock-RISE_START)/(RISE_END-RISE_START)))
    head = 4*run*(.87+.13*run)
    star = float(ease((clock-RISE_END+.31)/.46))
    flash = math.exp(-((clock-RISE_END-.27)/.19)**2)
    fade = 1-float(ease((clock-SECOND_GROWTH+.20)/.20))
    return head,star,flash,fade


def blur(field, sigma):
    # Small monochrome float fields keep bloom local, even on large photos.
    img = Image.fromarray(np.minimum(field*92,255).astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(sigma*S)),np.float32)/92


def deposit(field, x, y, weights):
    """Bilinear splatting keeps subpixel flecks from blinking when they move."""
    x = np.clip(CX+S*x,0,SIZE[0]-1.001)
    y = np.clip(CY+S*y,0,SIZE[1]-1.001)
    i,j = x.astype(np.int32),y.astype(np.int32)
    a,b = x-i,y-j
    np.add.at(field,(j,i),weights*(1-a)*(1-b))
    np.add.at(field,(j,i+1),weights*a*(1-b))
    np.add.at(field,(j+1,i),weights*(1-a)*b)
    np.add.at(field,(j+1,i+1),weights*a*b)


def glint(field,x,y,r,power,star=False):
    if power <= .001:
        return
    px,py = CX+x*S,CY+y*S
    reach = int(1.5*r*S)+1
    l,t = max(0,int(px)-reach),max(0,int(py)-reach)
    b,d = min(SIZE[0],int(px)+reach+1),min(SIZE[1],int(py)+reach+1)
    if l>=b or t>=d:
        return
    yy,xx = np.ogrid[t:d,l:b]
    u,v = np.abs((xx-px)/(r*S)),np.abs((yy-py)/(r*S*1.10))
    dist = u*u+v*v
    spark = np.exp(-dist*17)*2.1 + np.exp(-dist*3.7)*.47
    if star:
        spark += 3.1*np.maximum(0,1-(u**.53+v**.53))**.72
        spark += np.exp(-dist*2.3-185*u*v)*1.9
    else:
        spark += np.exp(-dist*2.7-85*u*v)*1.2
    field[t:d,l:b] += spark*power


class Tree:
    def __init__(self, depth, seed):
        rng = np.random.default_rng(seed)
        self.depth = depth
        # Sample the projected curve densely. Integrating by arc length avoids
        # overexposing the tight turns near the top.
        self.lines = []
        for side in (-1,1):
            u = np.linspace(0,4,3200)
            x,y,z = strand(u,depth,side)
            length = S*np.hypot(np.gradient(x),np.gradient(y))
            front = visible_arc(u,z,side)
            self.lines.append((side,u,x,y,length,front))

        # Separate dust clinging to the ribbon from suspended flecks in the cone.
        n = 16000
        u = rng.uniform(0,4,n)
        side = rng.choice([-1,1],n)
        x,y,z = strand(u,depth,side)
        near = ease((z+.25)/.65)
        # Redistribute rear flecks into the tree volume. A thin strip of
        # particles on the reverse diagonal would look like a second stroke.
        width = (.024+.059*(1-near))*(1-.58*u/4)
        x += rng.normal(size=n)*width
        y += rng.normal(size=n)*width*.78
        brightness = rng.lognormal(-.54,.85,n)*(.24+.52*near)*ease((u-.2)/.63)
        m = 22500
        f = rng.uniform(.015,.998,m)
        theta = rng.uniform(0,TAU,m)
        distance = .545*(1-f)**.94*rng.random(m)**.28
        x2 = np.sin(theta)*distance
        y2 = -f*HEIGHT + depth*np.cos(theta)*distance*.86
        x = np.r_[x,x2]
        y = np.r_[y,y2]
        brightness = np.r_[brightness,rng.lognormal(-1.13,.88,m)*(.49+1.04*f)]
        # A few flecks float beyond the edge of the cone.
        m = 1050
        h = rng.uniform(0,1,m)
        x = np.r_[x,rng.choice([-1,1],m)*(.56*(1-h)+rng.normal(0,.04,m))]
        y = np.r_[y,-h*HEIGHT+rng.normal(0,.038,m)]
        brightness = np.r_[brightness,rng.lognormal(-.52,1.2,m)]
        u = np.r_[u,.5+f*3.5,.5+h*3.5]
        phase = rng.uniform(0,TAU,len(u))
        w = rng.uniform(1.1,4.2,len(u))
        self.dust = (u,x,y,brightness,phase,w)
        self.twinkles = []
        for i in range(27):
            u = .47+i/27*3.21 + rng.uniform(-.045,.045)
            x,y,z = strand(u,depth,1 if i%2 else -1)
            self.twinkles.append((u,x+rng.uniform(-.064,.064),y+rng.uniform(-.055,.055),
                                  rng.uniform(.015,.035),rng.random()*TAU,rng.uniform(2.5,5.6)))
        for i in range(21):
            f = rng.uniform(.06,.76)
            self.twinkles.append((.5+f*3.5,rng.uniform(-.40,.40)*(1-f),-HEIGHT*f,
                                  rng.uniform(.014,.032),rng.random()*TAU,rng.uniform(2.7,6.3)))

    def light(self,t):
        head,star,flash,fade = timeline(t)
        field = np.zeros(SIZE[::-1],np.float32)
        if head <= 0 or fade <= 0:
            return field
        glows = np.zeros_like(field)
        for side,u,x,y,length,front in self.lines:
            # The front half of each turn stays. The other pen only carries
            # a short tail, which vanishes completely after passing the crown.
            age = head-u
            trail = ease(age/.028)
            flux = 3.15*front*(.91+.12*np.sin(4.7*u-3.5*t+side*.65))
            flux *= (.60+.40*ease((u-.05)/.82))*ease(u/.115)
            tip = (4.6-2.4*front)*(1-ease(age/.18))*(1-star)
            deposit(field,x,y,length*trail*(flux+tip))
            if head < 4:
                hx,hy,_ = strand(head,self.depth,side)
                glint(glows,hx,hy,.032,1.35*min(1,head*13)*(1-star))
        energy = blur(field,.0037)*1.18 + blur(field,.012)*.80
        field.fill(0)
        u,x,y,flux,phase,omega = self.dust
        reveal = ease((head-u)/.44)
        wind = phase+omega*t
        shimmer = .21+.79*(.5+.5*np.sin(phase+2.15*omega*t))**3
        drift = .0025+.006*(1-u*.25)
        deposit(field,x+drift*np.cos(wind),y+.72*drift*np.sin(wind),
                flux*shimmer*reveal*(1+.22*flash))
        energy += field*.67 + blur(field,.0032)*.67 + blur(field,.017)*.89
        for u,x,y,r,a,w in self.twinkles:
            if head>u:
                pulse = (.5+.5*math.sin(a+t*w))**3
                glint(glows,x,y,r*(.68+.38*pulse),(.27+1.35*pulse)*min(1,(head-u)*3))
        pulse = .5+.5*math.sin(5.3*t+.5)
        glint(glows,0,-APEX,(.082+.015*pulse+.024*flash)*(.38+.62*star),
              star*(1.01+.36*pulse+.94*flash),True)
        energy += glows+blur(glows,.014)*.73
        return fade*(energy + blur(energy,.036)*.48 + blur(energy,.072)*.23)


def layout(size, target):
    w,h = size
    cx,cy,width,height,source = target
    if height>0:
        depth = float(np.clip(.5*height/width,.065,.30))
        diameter = width
    else:
        depth = .105
        diameter = width*.83
    # Keep the tree on its anchor, trimming the tree size instead of the image.
    clearance = 1.335 if height>0 else 1.39
    diameter = min(diameter,.65*w,.52*h,cy/clearance,min(cx,w-cx)/.60)
    if diameter < .025*min(w,h):
        raise ValueError('Not enough room above the subject for a visible tree.')
    if height<=0:
        cy -= min(.055*diameter,.015*h)
    return cx,cy,diameter,depth


def render_frames(photo, target, seed):
    cx,cy,diameter,depth = layout(photo.size,target)
    tree = Tree(depth,seed)
    scale = diameter/S
    x,y = round(cx-CX*scale),round(cy-CY*scale)
    rw,rh = [max(1,round(a*scale)) for a in SIZE]
    original = np.asarray(photo.crop((x,y,x+rw,y+rh)),np.float32)/255
    lightness = original.mean(axis=2,keepdims=True)
    # Use a fine amber edge for visibility on pale walls and bright tabletops.
    pale = ease((lightness-.53)/.38)
    tint = np.array([1.34,1.02,.60],np.float32)
    for i in range(FRAMES):
        glow = tree.light(i/FPS)
        g = np.asarray(Image.fromarray(glow).resize((rw,rh),Image.Resampling.LANCZOS))
        g = np.maximum(g,0)[:,:,None]
        ink = 1-np.exp(-g*tint)
        lit = original+(1-original)*ink
        lit -= pale*(1-np.exp(-g*1.8))*np.array([.028,.178,.394],np.float32)*np.exp(-.36*g)
        patch = Image.fromarray(np.clip(lit*255+.5,0,255).astype(np.uint8))
        frame = photo.copy()
        frame.paste(patch,(x,y))
        yield frame


def ffmpeg():
    path = shutil.which('ffmpeg')
    if path:
        return path
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def numbers(s, count):
    val = tuple(map(float,s.split(',')))
    if len(val)!=count or not all(0<n<=1 for n in val) or max(val[:2])>=1:
        raise argparse.ArgumentTypeError('Use normalized coordinates in the upright image.')
    return val


def run(args):
    from locate import locate
    with Image.open(args.photo) as im:
        photo = ImageOps.exif_transpose(im).convert('RGB')
    w,h = photo.size
    mask = None
    if args.mask:
        with Image.open(args.mask) as layer:
            mask = ImageOps.exif_transpose(layer).copy()
    # Locate on the current, upright input. Map all four measurements together
    # when resizing for the encoder, including any rounding to even dimensions.
    x,y,width,height,source = locate(photo,cup=args.cup,top=args.top,mask=mask)
    factor = min(1080/min(w,h),1920/max(w,h))
    output_size = tuple(2*max(1,round(side*factor/2)) for side in photo.size)
    sx,sy = output_size[0]/w,output_size[1]/h
    target = (x*sx,y*sy,width*sx,height*sy,source)
    photo = photo.resize(output_size,Image.Resampling.LANCZOS)
    cx,cy,d,depth = layout(photo.size,target)
    folder = args.out.resolve()
    work = folder/'work'
    work.mkdir(parents=True,exist_ok=True)
    path = folder/'Champagne-Tree.mp4'
    temp = work/'partial.mp4'
    preview = work/'review.jpg'
    w,h = photo.size
    command = [ffmpeg(),'-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24',
               '-s',f'{w}x{h}','-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264',
               '-pix_fmt','yuv420p','-preset','veryfast','-crf','14','-movflags','+faststart',str(temp)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        try:
            for i,frame in enumerate(render_frames(photo,target,args.seed)):
                if i==119:
                    frame.save(preview,quality=95,subsampling=0)
                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError('H.264 encoding failed')
    temp.replace(path)
    return dict(status='success',path=str(path),preview=str(preview),size=[w,h],
                source=target[4],center=[round(cx/w,4),round(cy/h,4)],
                tree_width=round(d/w,4),fps=FPS,frames=FRAMES,seconds=FRAMES/FPS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo',type=Path)
    hint = parser.add_mutually_exclusive_group()
    hint.add_argument('--cup',type=lambda s:numbers(s,4),help='optional cue to choose a particular cup in a group')
    hint.add_argument('--mask',type=Path,help='full-size alpha cutout or white-on-black mask of a non-cup subject')
    hint.add_argument('--top',type=lambda s:numbers(s,3),help='non-cup subject top center x,y,width in 0..1')
    parser.add_argument('--seed',type=int,default=24)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args),ensure_ascii=False))
    except (ValueError,OSError,RuntimeError,ImportError) as exc:
        print(json.dumps({'status':'failed','error':str(exc)},ensure_ascii=False))
        return 2
    return 0


if __name__=='__main__':
    sys.exit(main())
