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
    above = _sample(np.hypot(gx, gy), x + .55*w*np.cos(a),
                    y - .48*h - .17*w + .13*w*np.sin(a), outside=.55).mean(axis=1)
    score = rim * np.repeat(sides[keep], len(ratios)) * (.5 + fill) / (1 + 1.5*above)
    # Break near ties in favour of a larger, better resolved opening.
    score *= (boxes[:, 2]*boxes[:, 3])**.08
    score[(rim <= .40) | (above >= .46) | (y[:, 0] < .08*image.height)] = 0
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
    return w/2, h/2, .3*min(w, h), 0


def locate(image, cup=None, top=None):
    """Accept normalized hints and return (cx, cy, width, height, source) in pixels."""
    w, h = image.size
    if top is not None:
        x, y, width = map(float, top)
        return x*w, y*h, width*w, 0., "top"
    thumb = image.copy()
    thumb.thumbnail((512, 512), Image.Resampling.LANCZOS)
    tw, th = thumb.size
    edges = _edges(thumb) if min(tw, th) >= 8 else None
    if cup is not None:
        box = np.asarray(cup) * [tw, th, tw, th]
        source = "cup-hint"
    else:
        box = _auto(thumb, edges) if edges else None
        source = "cup-auto"
    if box is None:
        box, source = _subject(thumb), "subject"
    elif edges and box[2] >= 3 and box[3] >= 1:
        box = _snap(edges, box)
    return (*map(float, np.asarray(box)*[w/tw, h/th, w/tw, h/th]), source)
