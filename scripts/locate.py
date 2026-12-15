"""Find a horizontal rim, or a subject's top edge, in an upright RGB photograph."""

import numpy as np
from PIL import Image, ImageFilter


def _edges(image):
    gray = image.convert("L").filter(ImageFilter.GaussianBlur(.8))
    gy, gx = np.gradient(np.asarray(gray, dtype=np.float32))
    # Saturate strong edges so a few blown-out reflections cannot win.
    norm = np.hypot(gx, gy) + 3.5
    return gx / norm, gy / norm


def _sample(field, x, y, outside=0):
    h, w = field.shape[:2]
    i, j = np.rint(x).astype(int), np.rint(y).astype(int)
    good = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    return np.where(good, field[j.clip(0, h-1), i.clip(0, w-1)], outside)


def _rim(edges, boxes):
    """Look for edges perpendicular to the outline, distributed over all four arcs."""
    if len(boxes) > 3000:
        return np.concatenate([_rim(edges, boxes[i:i+3000]) for i in range(0, len(boxes), 3000)])
    x, y, w, h = boxes.T[:, :, None]
    a = np.arange(40, dtype=np.float32) * (np.pi / 20)
    c, s = np.cos(a), np.sin(a)
    u, v = x + w*c/2, y + h*s/2
    nx, ny = h*c, w*s
    match = (_sample(edges[0], u, v)*nx + _sample(edges[1], u, v)*ny) / np.hypot(nx, ny)
    match = match.reshape(len(boxes), 4, 10)
    arcs = .6*abs(match).mean(axis=2) + .4*abs(match.mean(axis=2))
    return .7*arcs.mean(axis=1) + .3*arcs.min(axis=1)


def _sides(gx, x, y, width):
    # Test matching vertical or tapered walls below the two ends of a rim.
    gx = np.maximum.reduce([abs(gx), abs(np.roll(gx, 1, 1)), abs(np.roll(gx, -1, 1))])
    d = np.linspace(.2, .92, 14, dtype=np.float32)
    dx = width * (.5 - np.arange(-.05, .31, .05, dtype=np.float32)[:, None] * d)

    def side(sign):
        return _sample(gx, x + sign*dx, y + width*d).mean(axis=-1).max(axis=1)

    return np.sqrt(side(-1) * side(1))


def _diameters(edges, hint=None):
    """Pair nearly vertical edges, optionally confined to the requested cup."""
    gx, gy = edges
    m = min(gx.shape)
    lo, hi = .10*m, .72*m
    g = abs(gx)
    peaks = (g >= np.roll(g, 1, 1)) & (g > np.roll(g, -1, 1)) & (g > abs(gy)) & (g > .4)
    if hint is not None:
        cx, cy, width, _ = hint
        lo, hi = .7*width, 1.5*width
        peaks[:, abs(np.arange(g.shape[1])-cx) > width] = False
    pairs = []
    for y in range(1, len(g), 2):
        if hint is not None and abs(y-cy) > .23*width:
            continue
        ix = np.flatnonzero(peaks[y])
        if len(ix) > 18:
            ix = np.sort(ix[g[y, ix].argsort()[-18:]])
        left, right = np.triu_indices(len(ix), 1)
        for x1, x2 in zip(ix[left], ix[right]):
            x = (x1+x2)/2
            if lo <= x2-x1 <= hi and (hint is None or abs(x-cx) <= .23*width):
                pairs.append((x, y, x2-x1))
    return np.asarray(pairs, dtype=np.float32)


def _auto(image, edges):
    gx, gy = edges
    pairs = _diameters(edges)
    if not len(pairs):
        return None
    x, y, w = pairs.T[:, :, None, None]
    sides = _sides(gx, x, y, w)
    keep = sides > .34
    if not keep.any():
        return None
    x, y, w = (r[keep, 0, 0, None] for r in (x, y, w))
    ratios = np.arange(.16, .82, .08, dtype=np.float32)
    boxes = np.stack(np.broadcast_arrays(x, y, w, w*ratios), axis=-1).reshape(-1, 4)
    rim = _rim(edges, boxes)
    # Prefer filled cups. A visible coloured surface is a better cue than clear glass.
    rgb = np.asarray(image, dtype=np.float32)
    chroma = np.ptp(rgb, axis=2)
    colour = chroma / (chroma + 32)
    x, y, w, h = boxes.T[:, :, None]
    a = np.arange(16, dtype=np.float32) * (np.pi/8)
    fill = _sample(colour, x + .30*w*np.cos(a), y + .30*h*np.sin(a)).mean(axis=1)
    # Reject fragments of a textured surface, or the foot of a glass.
    strength = np.hypot(gx, gy)
    above = _sample(strength, x + .55*w*np.cos(a),
                    y - .48*h - .17*w + .13*w*np.sin(a), outside=.55).mean(axis=1)
    # A single strong edge (a keyboard, for example) cannot stand in for a
    # complete rim. Limit the weight of the walls and score the entire opening.
    walls = np.repeat(sides[keep], len(ratios))
    score = rim**1.45 * np.minimum(walls,.72)**.72 * (.56+fill) / (1+1.3*above)
    score *= (boxes[:, 2]*boxes[:, 3])**.105
    score[(rim <= .40) | (above >= .53) | (y[:, 0] < .06*image.height)] = 0
    # A lid can have a perfect ellipse but its "walls" are textured tabletop.
    # Use a soft preference so printed mugs and transparent cups still qualify.
    possible = (score.reshape(-1, len(ratios)).max(axis=1) > 0)
    if not possible.any():
        return None
    u, v, d = pairs[keep][possible].T[:, :, None, None]
    texture = _sample(strength, u + d*np.linspace(-.26, .26, 9),
                      v + d*np.linspace(.48, .90, 8)[:, None], outside=.45).mean(axis=(1, 2))
    score.reshape(-1, len(ratios))[possible] *= np.exp(-2.35*np.clip(texture, .16, .50))[:, None]
    best = score.argmax()
    return boxes[best] if score[best] > 0 else None


def _align(edges, box):
    """Keep the estimate if no clearly supported rim is nearby."""
    box = np.asarray(box, dtype=np.float32)
    best = box
    shift = np.indices((5, 5, 5, 5), dtype=np.float32).reshape(4, -1).T - 2
    for step in (.045, .016, .006):
        boxes = best + step*box[2]*shift*[.8, .8, 1.4, 1.4]
        # Preserve shallow ellipses even when their height is only a few pixels.
        boxes = boxes[(boxes[:, 3] >= .5*box[3]) & (boxes[:, 3] <= 1.6*box[3])]
        score = _rim(edges, boxes)
        score -= np.linalg.norm((boxes - box)/box[2], axis=1) * .20
        i = score.argmax()
        if score[i] > .22:
            best = boxes[i]
    return best


def _snap(edges, box):
    """Recover an underestimated outer lip even when local fitting finds the liquid."""
    local = _align(edges, box)
    pairs = _diameters(edges, box)
    if not len(pairs):
        return local
    cx, cy, width, height = box

    def fit(options, threshold=0):
        # Prefer the outer edge when several concentric rings have similar support.
        area = options[:, 2]*options[:, 3] / (width*height)
        rim = _rim(edges, options)
        rim[rim < threshold] = 0
        return rim * area**.12

    x, y, w = pairs.T[:, :, None]
    h = height * np.arange(.6, 1.66, .06, dtype=np.float32)
    boxes = np.stack(np.broadcast_arrays(x, y, w, h), axis=-1).reshape(-1, 4)
    score = fit(boxes) - .10*np.linalg.norm((boxes-box)/width, axis=1)
    trials = np.array([_align(edges, b) for b in boxes[score.argsort()[-4:]]])
    # Check the bounds again after refinement and retain the local fit on near ties.
    x, y, w, h = trials.T
    near = ((abs(x-cx) <= .25*width) & (abs(y-cy) <= .25*width)
            & (.65*width <= w) & (w <= 1.55*width)
            & (.5*height <= h) & (h <= 1.7*height))
    pool = np.vstack([local, trials[near]])
    score = fit(pool, threshold=.5)
    score[0] += .03
    return pool[score.argmax()]


def _cup_choice(edges, detected, hint):
    """Use an optional hint to select a real second cup, never as the origin."""
    primary = _snap(edges, detected) if detected is not None else None
    if hint is None or hint[2] < 3 or hint[3] < 1:
        return primary, 'cup-auto'
    if primary is not None:
        # A rough cue anywhere on the same opening gives no better evidence
        # than the full ellipse fitted to the current photo.
        displacement = np.linalg.norm((primary[:2]-hint[:2])/max(primary[2],hint[2]))
        if displacement < .55:
            return primary, 'cup-auto'
    local = _align(edges,hint)
    walls = _sides(edges[0],*(np.array([[[v]]]) for v in local[:3]))[0]
    fit = _rim(edges,local[None])[0]
    if fit >= .51 and walls >= .39:
        return local,'cup-selected'
    return primary,'cup-auto'


def _mask_anchor(mask, size):
    """Measure the top of the selected subject from a full-canvas silhouette."""
    if mask is None:
        return None
    w,h = size
    # Some platforms export a smaller full-frame cutout. A crop has no
    # trustworthy mapping to the source photo without its original offset.
    if abs(mask.width*h - mask.height*w) > max(w, h):
        return None
    alpha = None
    if 'A' in mask.getbands() or 'transparency' in mask.info:
        alpha = mask.convert('RGBA').getchannel('A')
        if alpha.getextrema() == (255, 255):
            mask, alpha = mask.convert('RGB'), None
    if alpha is None and mask.mode in ('1','L','I','I;16'):
        alpha = mask.convert('L')
    elif alpha is None and mask.mode in ('P', 'RGB'):
        rgb = np.asarray(mask.convert('RGB'))
        if np.ptp(rgb, axis=2).max() > 2:
            return None
        alpha = mask.convert('L')
    if alpha is None:
        return None
    alpha = alpha.copy()
    alpha.thumbnail((512,512),Image.Resampling.BOX)
    a = np.asarray(alpha.filter(ImageFilter.MedianFilter(3))) >= 128
    if not .001 < a.mean() < .98:
        return None
    th,tw = a.shape
    # A few stray pixels or a detached hair should not move the whole tree.
    counts = a.sum(axis=1)
    rows = np.flatnonzero(counts >= max(2,.07*counts.max()))
    if not len(rows):
        return None
    spans = np.split(rows,np.flatnonzero(np.diff(rows)>max(2,.02*th))+1)
    body = max(spans,key=lambda r:counts[r].sum())
    top = body[0]
    band = a[top:top+max(3,round(len(body)*.24))]
    cols = np.flatnonzero(band.sum(axis=0) >= .10*len(band))
    if len(cols)<2:
        return None
    support = np.split(cols,np.flatnonzero(np.diff(cols)>max(2,.06*tw))+1)
    main = max(support,key=lambda c:band[:,c].sum())
    return ((main[0]+main[-1]+1)*w/(2*tw), top*h/th,
            (main[-1]-main[0]+1)*w/tw,0.,'subject-mask')


def _subject(image):
    """Estimate the upper edge of a prominent object against its surroundings."""
    rgb = np.asarray(image.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32)
    h, w = rgb.shape[:2]
    margin = max(1, w//20)
    left = np.median(rgb[:, :margin], axis=1, keepdims=True)
    right = np.median(rgb[:, -margin:], axis=1, keepdims=True)
    background = left + (right-left)*np.linspace(0, 1, w, dtype=np.float32)[:, None]
    dist = np.linalg.norm(rgb - background, axis=2)
    mask = dist > max(28, .55*np.percentile(dist, 95))
    active = mask.sum(axis=1) > w*.08
    # Skip busy backgrounds and fragments cut off by the top of the frame.
    runs = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    for y, end in sorted(runs, key=lambda r: r[1]-r[0], reverse=True):
        if y < .08*h or end-y < .05*h:
            continue
        xs = np.flatnonzero(mask[y:min(y+max(1, h//15), end)].mean(axis=0) > .3)
        if len(xs):
            groups = np.split(xs, np.flatnonzero(np.diff(xs) > .04*w) + 1)
            band = max(groups, key=len)
            if len(band) > .08*w:
                return (band[0]+band[-1]+1)/2, y, band[-1]-band[0]+1, 0
    return None


def locate(image, cup=None, top=None, mask=None):
    """Accept normalized hints and return (cx, cy, width, height, source) in pixels."""
    w, h = image.size
    if mask is not None:
        anchor = _mask_anchor(mask, image.size)
        if anchor is None:
            raise ValueError('Invalid full-frame subject mask. Use --top from the current photo.')
        return anchor
    if top is not None:
        x, y, width = map(float, top)
        return x*w, y*h, width*w, 0., "top"
    thumb = image.copy()
    thumb.thumbnail((512, 512), Image.Resampling.LANCZOS)
    tw, th = thumb.size
    edges = _edges(thumb) if min(tw, th) >= 8 else None
    box = None
    if edges:
        hint = np.asarray(cup)*[tw,th,tw,th] if cup is not None else None
        # Every call searches the whole photo, even if a host replays stale values.
        box,source = _cup_choice(edges,_auto(thumb,edges),hint)
    if box is None:
        box, source = _subject(thumb), "subject"
    if box is None:
        raise ValueError('No reliable subject. Locate the current subject with --mask or --top.')
    return (*map(float, np.asarray(box)*[w/tw, h/th, w/tw, h/th]), source)
