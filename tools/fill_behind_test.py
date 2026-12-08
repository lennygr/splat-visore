"""Prova (fuori dall'app) del riempimento dietro gli oggetti della v13.

Scena sintetica: parete inclinata a ~3 m, scatola a 1 m, cilindro a 2 m tra le due.
Si costruiscono gli splat come in DepthSplats.swift (logica attuale e nuova), poi si
proiettano da camere spostate di ±maxTravel in x e in y e si contano i pixel vuoti.
Le funzioni hanno gli stessi nomi e parametri della versione Swift.

LaMa qui non c'è: il colore non entra nella misura (contano copertura e profondità);
il piano dei ritagli viene comunque calcolato e riportato.

Uso:  python tools/fill_behind_test.py [maxTravel]
"""
import sys
import numpy as np

W, H = 640, 480
F = 0.8 * W                     # focale in pixel della griglia (come il default di DepthSplats)
CX, CY = W / 2, H / 2

# ---------------------------------------------------------------- scena (OpenCV: x destra, y giù, z avanti)
WALL = (3.0, 0.36, 0.20)        # z = 3 + 0.36 X + 0.20 Y
BOX = ((-0.35, 0.02), (-0.10, 0.35), (1.0, 1.3))
CYL = (0.0, 2.0, 0.15, (-0.6, 0.6))   # asse x, asse z, raggio, estensione in y


def raycast(ox, oy, oz, dx, dy, dz, skip_box=False, skip_cyl=False):
    """Prima intersezione (t, id) per raggi vettoriali; id 0 parete, 1 scatola, 2 cilindro."""
    n = dx.shape
    best = np.full(n, np.inf)
    ident = np.full(n, -1)
    # parete: z - a X - b Y = c
    c, a, b = WALL
    den = dz - a * dx - b * dy
    t = (c + a * ox + b * oy - oz) / den
    ok = (t > 0)
    best = np.where(ok, t, best); ident = np.where(ok, 0, ident)
    if not skip_box:
        tmin = np.full(n, -np.inf); tmax = np.full(n, np.inf)
        for o, d, (lo, hi) in ((ox, dx, BOX[0]), (oy, dy, BOX[1]), (oz, dz, BOX[2])):
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo - o) / d; t2 = (hi - o) / d
            t1 = np.where(np.isnan(t1), -np.inf, t1); t2 = np.where(np.isnan(t2), np.inf, t2)
            tmin = np.maximum(tmin, np.minimum(t1, t2)); tmax = np.minimum(tmax, np.maximum(t1, t2))
        hit = (tmax >= tmin) & (tmin > 0) & (tmin < best)
        best = np.where(hit, tmin, best); ident = np.where(hit, 1, ident)
    if not skip_cyl:
        axx, axz, r, (ylo, yhi) = CYL
        px, pz = ox - axx, oz - axz
        A = dx * dx + dz * dz; B = 2 * (px * dx + pz * dz); C = px * px + pz * pz - r * r
        disc = B * B - 4 * A * C
        with np.errstate(invalid="ignore"):
            t = (-B - np.sqrt(disc)) / (2 * A)
        y = oy + t * dy
        hit = (disc > 0) & (t > 0) & (y >= ylo) & (y <= yhi) & (t < best)
        best = np.where(hit, t, best); ident = np.where(hit, 2, ident)
    return best, ident


def pixel_rays():
    ys, xs = np.mgrid[0:H, 0:W]
    dx = (xs + 0.5 - CX) / F
    dy = (ys + 0.5 - CY) / F
    return dx, dy, np.ones_like(dx)


def render_depth(cam=(0.0, 0.0, 0.0), **skip):
    dx, dy, dz = pixel_rays()
    t, ident = raycast(cam[0], cam[1], cam[2], dx, dy, dz, **skip)
    return t * dz, ident          # dz = 1: t è la profondità


# ---------------------------------------------------------------- logica comune
def snap_edges(z):
    out = z.copy()
    pad = np.pad(z, 1, mode="edge")
    stack = np.stack([pad[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    zmin, zmax = stack.min(0), stack.max(0)
    edge = zmax - zmin > 0.1 * zmin
    out[edge] = np.where((z - zmin) < (zmax - z), zmin, zmax)[edge]
    out[0, :] = z[0, :]; out[-1, :] = z[-1, :]; out[:, 0] = z[:, 0]; out[:, -1] = z[:, -1]
    return out


def edge_seeds(z, allowed):
    """Pixel vicini (p) con un vicino 4-connesso più lontano dell'8%: il più lontano."""
    zf = np.zeros_like(z)
    seed = np.full(z.shape, -1)
    idx = np.arange(H * W).reshape(H, W)
    for sy, sx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        q = np.roll(np.roll(z, -sy, 0), -sx, 1)
        qi = np.roll(np.roll(idx, -sy, 0), -sx, 1)
        better = (q > z * 1.08) & (q > zf)
        zf = np.where(better, q, zf)
        seed = np.where(better, qi, seed)
    interior = np.zeros_like(allowed)
    interior[1:-1, 1:-1] = True
    ok = (zf > 0) & (z > 0) & allowed & interior
    return ok, zf, seed


# ---------------------------------------------------------------- logica attuale (v12)
def occluded_ring_v12(z, radius):
    ok, zf, seed = edge_seeds(z, np.ones_like(z, bool))
    mask = ok.copy(); depth = np.where(ok, zf, 0.0); seedi = np.where(ok, seed, 0)
    dist = np.where(ok, 0, -1)
    zz = z.ravel(); m = mask.ravel(); dep = depth.ravel(); di = dist.ravel(); si = seedi.ravel()
    queue = list(np.flatnonzero(m))
    head = 0
    while head < len(queue):
        p = queue[head]; head += 1
        d = di[p]
        if d >= radius:
            continue
        x, y = p % W, p // W
        for q, okn in ((p - 1, x > 0), (p + 1, x < W - 1), (p - W, y > 0), (p + W, y < H - 1)):
            if okn and di[q] < 0 and zz[q] > 0 and zz[q] * 1.08 < dep[p]:
                m[q] = True; dep[q] = dep[p]; si[q] = si[p]; di[q] = d + 1
                queue.append(q)
    return m.reshape(H, W), dep.reshape(H, W)


# ---------------------------------------------------------------- logica nuova (v13)
def ring_radius(zn, zf, focal, max_travel, long_side):
    r = 1.2 * focal * max_travel * (1 / zn - 1 / zf)
    return np.clip(np.round(r), 8, int(0.35 * long_side)).astype(int)


def occluded_ring(z, allowed, focal, max_travel):
    """BFS in ordine di distanza: un pixel va al bordo più vicino, ma ogni seme avanza solo
    entro il proprio raggio; dove un seme si ferma, i fronti dei semi con raggio maggiore proseguono."""
    ok, zf, seed = edge_seeds(z, allowed)
    rad = ring_radius(np.where(ok, z, 1), np.where(ok, zf, 2), focal, max_travel, max(W, H))
    remaining = np.where(ok, rad, -1).ravel()
    far = np.where(ok, zf, 0.0).ravel()
    zz = z.ravel(); al = allowed.ravel()
    queue = list(np.flatnonzero(ok))
    head = 0
    while head < len(queue):
        p = queue[head]; head += 1
        r = remaining[p]
        if r <= 0:
            continue
        x, y = p % W, p // W
        for q, okn in ((p - 1, x > 0), (p + 1, x < W - 1), (p - W, y > 0), (p + W, y < H - 1)):
            if okn and al[q] and remaining[q] < 0 and zz[q] > 0 and zz[q] * 1.08 < far[p]:
                remaining[q] = r - 1; far[q] = far[p]
                queue.append(q)
    mask = (remaining >= 0).reshape(H, W)
    return mask, far.reshape(H, W), seed[ok], zf[ok]


def push_pull(value, weight):
    """Interpolazione a piramide: riempie dove weight = 0 con la media pesata dei livelli più grossi."""
    if min(value.shape) <= 1:
        w = weight.sum()
        return np.full_like(value, (value * weight).sum() / w if w > 0 else 0.0)
    h, w = value.shape
    h2, w2 = (h + 1) // 2, (w + 1) // 2
    vp = np.zeros((h2 * 2, w2 * 2)); wp = np.zeros((h2 * 2, w2 * 2))
    vp[:h, :w] = value * weight; wp[:h, :w] = weight
    sw = wp.reshape(h2, 2, w2, 2).sum((1, 3))
    sv = vp.reshape(h2, 2, w2, 2).sum((1, 3))
    coarse_v = np.where(sw > 0, sv / np.maximum(sw, 1e-9), 0.0)
    coarse = push_pull(coarse_v, np.minimum(sw, 1.0))
    # ingrandimento bilineare (centri dei pixel allineati)
    ys = np.clip((np.arange(h) + 0.5) / 2 - 0.5, 0, h2 - 1)
    xs = np.clip((np.arange(w) + 0.5) / 2 - 0.5, 0, w2 - 1)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h2 - 1); x1 = np.minimum(x0 + 1, w2 - 1)
    ty = (ys - y0)[:, None]; tx = (xs - x0)[None, :]
    up = (coarse[y0][:, x0] * (1 - tx) + coarse[y0][:, x1] * tx) * (1 - ty) + \
         (coarse[y1][:, x0] * (1 - tx) + coarse[y1][:, x1] * tx) * ty
    return weight * value + (1 - weight) * up


def context(z, sources, group_mask, zmin, reach):
    """Pixel di sfondo collegati ai semi (lato lontano) entro `reach` pixel, senza attraversare
    altri salti di profondità né la zona da riempire del gruppo: sono i soli valori noti."""
    zz = z.ravel(); gm = group_mask.ravel()
    dist = np.full(H * W, -1)
    queue = [q for q in sources if zz[q] >= 0.9 * zmin and not gm[q]]
    for q in queue:
        dist[q] = 0
    head = 0
    while head < len(queue):
        p = queue[head]; head += 1
        if dist[p] >= reach:
            continue
        x, y = p % W, p // W
        for q, okn in ((p - 1, x > 0), (p + 1, x < W - 1), (p - W, y > 0), (p + W, y < H - 1)):
            if okn and dist[q] < 0 and not gm[q] and zz[q] >= 0.9 * zmin \
                    and max(zz[q], zz[p]) < 1.08 * min(zz[q], zz[p]):
                dist[q] = dist[p] + 1
                queue.append(q)
    return (dist >= 0).reshape(H, W)


def group_of(far):
    return np.floor(np.log(np.maximum(far, 1e-6)) / np.log(1.25)).astype(int)


def background_depth(z, mask, far, seeds, seed_far):
    """Disparità dello sfondo interpolata (push-pull) dai soli pixel di sfondo vicini, a gruppi di profondità."""
    out = np.zeros_like(z)
    if not mask.any():
        return out
    reach = max(8, int(0.02 * max(W, H)))
    logs = group_of(far[mask])
    bins = np.full(z.shape, -10**6); bins[mask] = logs
    seed_bins = group_of(seed_far)
    for b in np.unique(logs):
        group = mask & (bins == b)
        zmin = far[group].min()
        known = context(z, seeds[seed_bins == b], group, zmin, reach)
        if not known.any():
            known = (~mask) & (z >= 0.9 * zmin)
        disp = push_pull(np.where(known, 1 / np.maximum(z, 1e-6), 0.0), known.astype(float))
        out[group] = 1 / np.maximum(disp[group], 1e-6)
    return np.maximum(out, 1.08 * z) * mask


def components(mask):
    """Componenti 8-connesse: lista di riquadri (x0, y0, x1, y1) esclusi."""
    lab = -np.ones(mask.shape, int); boxes = []
    for p in np.flatnonzero(mask.ravel()):
        y, x = divmod(p, W)
        if lab[y, x] >= 0:
            continue
        k = len(boxes); stack = [(y, x)]; lab[y, x] = k
        bx = [x, y, x + 1, y + 1]
        while stack:
            cy, cx = stack.pop()
            bx = [min(bx[0], cx), min(bx[1], cy), max(bx[2], cx + 1), max(bx[3], cy + 1)]
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and lab[ny, nx] < 0:
                        lab[ny, nx] = k; stack.append((ny, nx))
        boxes.append(bx)
    return boxes


def crop_for(b):
    side = max(b[2] - b[0], b[3] - b[1])
    s = side + max(side // 2, 128)
    if s > min(W, H):   # più grande del lato corto: riquadro con margine, ritagliato all'immagine
        m = max(side // 4, 64)
        return [max(0, b[0] - m), max(0, b[1] - m), min(W, b[2] + m), min(H, b[3] + m)]
    cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
    x0 = min(max(0, cx - s // 2), W - s); y0 = min(max(0, cy - s // 2), H - s)
    return [x0, y0, x0 + s, y0 + s]


def plan_crops(mask, max_crops=16):
    """Come Inpainter.planCrops: inserimento con unione dei riquadri di contesto sovrapposti;
    oltre max_crops il più piccolo va in quello che cresce meno."""
    def overlaps(a, c):
        return a[0] < c[2] and c[0] < a[2] and a[1] < c[3] and c[1] < a[3]

    def union(a, c):
        return [min(a[0], c[0]), min(a[1], c[1]), max(a[2], c[2]), max(a[3], c[3])]

    def area(a):
        return (a[2] - a[0]) * (a[3] - a[1])

    def insert(box, lst):
        merged = True
        while merged:
            merged = False
            crop = crop_for(box)
            for i, o in enumerate(lst):
                if overlaps(crop_for(o), crop):
                    box = union(box, lst.pop(i)); merged = True; break
        lst.append(box)

    lst = []
    for b in components(mask):
        insert(b, lst)
    while len(lst) > max_crops:
        small = lst.pop(int(np.argmin([area(b) for b in lst])))
        j = int(np.argmin([area(union(b, small)) - area(b) for b in lst]))
        insert(union(lst.pop(j), small), lst)
    return [crop_for(b) for b in lst]


def dilate(mask, n):
    m = mask.copy()
    for _ in range(n):
        p = np.pad(m, 1)
        m = m | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return m


def fill_layer(z, allowed, focal, max_travel):
    mask, far, seeds, seed_far = occluded_ring(z, allowed, focal, max_travel)
    depth = background_depth(z, mask, far, seeds, seed_far)
    crops = plan_crops(dilate(mask, 3)) if mask.any() else []
    return mask, depth, crops, seeds


def build_splats_v13(z, focal, max_travel, max_layers=2):
    layers = []
    allowed = np.ones_like(z, bool)
    comp = z.copy()
    for _ in range(max_layers):
        mask, depth, crops, seeds = fill_layer(comp, allowed, focal, max_travel)
        if not mask.any():
            break
        layers.append((mask, depth, crops))
        comp = np.where(mask, depth, comp)
        allowed = mask
    return layers


# ---------------------------------------------------------------- splat e copertura
def splats_from(z, mask=None, step=1, scale=1.0):
    ys, xs = np.mgrid[0:H:step, 0:W:step]
    zz = z[ys, xs]
    if mask is not None:
        keep = mask[ys, xs]; ys, xs, zz = ys[keep], xs[keep], zz[keep]
    else:
        ys, xs, zz = ys.ravel(), xs.ravel(), zz.ravel()
    pixel = zz / F
    X = (xs + 0.5 - CX) * pixel; Y = (ys + 0.5 - CY) * pixel
    sigma = 0.7 * pixel * scale
    return np.stack([X, Y, zz, sigma], 1)


def coverage(splats, cam):
    """Pixel coperti: entro 1,16 σ dal centro di uno splat (alfa ≥ 0,5 con opacità 0,98)."""
    X, Y, Z, S = splats.T
    Zc = Z - cam[2]
    u = F * (X - cam[0]) / Zc + CX; v = F * (Y - cam[1]) / Zc + CY
    rad = 1.16 * F * S / Zc
    covered = np.zeros((H, W), bool)
    R = int(np.ceil(rad.max()))
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            px = np.floor(u).astype(int) + dx; py = np.floor(v).astype(int) + dy
            d2 = (px + 0.5 - u) ** 2 + (py + 0.5 - v) ** 2
            ok = (d2 <= rad * rad) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
            covered[py[ok], px[ok]] = True
    return covered


def in_frustum(cam):
    """Pixel della camera spostata che vedono un punto inquadrato dalla foto originale."""
    dx, dy, dz = pixel_rays()
    t, _ = raycast(cam[0], cam[1], cam[2], dx, dy, dz)
    X, Y, Z = cam[0] + t * dx, cam[1] + t * dy, cam[2] + t * dz
    u = F * X / Z + CX; v = F * Y / Z + CY
    return (u >= 0) & (u < W) & (v >= 0) & (v < H)


def empty_percent(splats, travel):
    out = []
    for cam in ((travel, 0, 0), (-travel, 0, 0), (0, travel, 0), (0, -travel, 0)):
        valid = in_frustum(cam)
        cov = coverage(splats, cam)
        out.append(100 * (valid & ~cov).sum() / valid.sum())
    return out


# ---------------------------------------------------------------- main
def main():
    travel = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    z_true, ident = render_depth()
    z = snap_edges(z_true)
    visible = splats_from(z)
    print(f"Scena {W}x{H}, f = {F:.0f} px, maxTravel = {travel} m, splat visibili: {len(visible)}")

    # v12
    m12, d12 = occluded_ring_v12(z, max(8, int(0.04 * max(W, H))))
    s12 = np.concatenate([visible, splats_from(d12, m12)])
    e12 = empty_percent(s12, travel)

    # v13
    layers = build_splats_v13(z, F, travel)
    hidden_count = sum(int(m.sum()) for m, _, _ in layers)
    step, scale = (1, 1.0) if hidden_count <= 0.6 * len(visible) else (2, 2.0)
    parts = [visible] + [splats_from(d, m, step, scale) for m, d, _ in layers]
    s13 = np.concatenate(parts)
    e13 = empty_percent(s13, travel)

    # profondità della parete dietro la scatola (strato 1) e dietro il cilindro coperto (strato 2)
    z_nobox, id_nobox = render_depth(skip_box=True)
    z_nothing, _ = render_depth(skip_box=True, skip_cyl=True)
    m1, d1, _ = layers[0]
    wall_behind_box = (ident == 1) & (id_nobox == 0) & m1
    deepest = d1.copy()
    for m, d, _ in layers[1:]:
        deepest = np.where(m, d, deepest)
    err1 = np.abs(deepest - z_nobox)[wall_behind_box] / z_nobox[wall_behind_box]
    err1_only = np.abs(d1 - z_nobox)[wall_behind_box] / z_nobox[wall_behind_box]
    err12 = np.abs(d12 - z_nobox)[(ident == 1) & (id_nobox == 0) & m12] / z_nobox[(ident == 1) & (id_nobox == 0) & m12]
    cyl_behind_box = (ident == 1) & (id_nobox == 2) & m1
    errc = np.abs(d1 - z_nobox)[cyl_behind_box] / z_nobox[cyl_behind_box]

    print("\n== v12 (anello fisso, sfondo costante) ==")
    print(f"  splat nascosti: {int(m12.sum())}")
    print("  pixel vuoti %  (+x, -x, +y, -y): " + ", ".join(f"{e:.2f}" for e in e12) + f"  | media {np.mean(e12):.2f}")
    print(f"  errore profondità parete dietro la scatola: media {100 * err12.mean():.1f}%  (pixel coperti {err12.size})")

    print("\n== v13 (raggio dal salto, profondità interpolata, 2 strati) ==")
    for k, (m, d, crops) in enumerate(layers, 1):
        print(f"  strato {k}: {int(m.sum())} pixel, ritagli LaMa: {len(crops)} {[[int(v) for v in c] for c in crops]}")
    print(f"  splat nascosti: {sum(len(p) for p in parts[1:])} (passo {step}), tetto 60% = {int(0.6 * len(visible))}")
    print("  pixel vuoti %  (+x, -x, +y, -y): " + ", ".join(f"{e:.2f}" for e in e13) + f"  | media {np.mean(e13):.2f}")
    print(f"  errore profondità parete dietro la scatola (strato più profondo): media {100 * err1.mean():.2f}%, "
          f"95° perc. {100 * np.percentile(err1, 95):.2f}%  (pixel {err1.size})")
    print(f"  ... solo strato 1: media {100 * err1_only.mean():.2f}%, "
          f"pixel col cilindro prolungato: {100 * (err1_only > 0.2).mean():.1f}%")
    if errc.size:
        print(f"  errore profondità cilindro dietro la scatola: media {100 * errc.mean():.2f}%  (pixel {errc.size})")
    if len(layers) > 1:
        m2, d2, _ = layers[1]
        wall2 = m2 & (ident == 1) & (id_nobox == 2)
        if wall2.any():
            e2 = np.abs(d2 - z_nothing)[wall2] / z_nothing[wall2]
            print(f"  strato 2, parete dietro il cilindro coperto: media {100 * e2.mean():.2f}%  (pixel {e2.size})")
    ok = max(e13) < 1 and err1.mean() < 0.05
    print("\nACCETTAZIONE:", "OK" if ok else "NON SUPERATA")


if __name__ == "__main__":
    main()
