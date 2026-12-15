"""Prova (fuori dall'app) della v16: paesaggio, strato lontano, dischi sul piano tangente.

Scena: pendio continuo da 0 a 150 m (collina a sinistra con pendenza fino a ~24°, ondulazioni),
due catene di montagne a 2–4 km e 5–10 km, cielo con nuvole. UNA foto 320×240, FOV 65°,
camera a 1,6 m dal suolo, orizzontale.
Profondità "alla Depth Anything" come tools/world_test.py (1/2,5 della risoluzione, scala/offset ±20%,
rumore 3%); il cielo ha disparità ~0.

v16 (DepthSplats in Swift, stessi nomi):
  - metricDepth con Ambiente Paesaggio: 2–2000 m; strato vicino fino a FAR_THRESHOLD (200 m;
    Esterno: 150 m);
  - farMask: cielo (disparità normalizzata < SKY_DISPARITY, connesso al bordo alto) + oltre la soglia;
  - depthEdges: salto = passo di disparità > SKIN_JUMP (relativo) e > JUMP_RATIO × il più piccolo dei
    passi a due pixel di distanza (su un piano la disparità è lineare: i passi restano uguali);
  - snapEdges solo vicino ai salti; skinMask solo sui salti (pixel con salto su entrambi i lati);
  - surfaceNormals: disparità lisciata 7×7 senza attraversare salti, normali dalle tangenti;
  - dischi sul piano tangente, allungati di 1/cos(θ) lungo la pendenza (massimo 4×);
  - strato lontano: dischi a FAR_DEPTH (300 m) sul raggio del pixel, disegnati con la sola
    rotazione della testa; estensione a celle di EXT_STEP (1°) fino allo zenit e ±40° oltre i lati
    (push-pull dei colori lontani, sotto l'orizzonte sfumatura verso la nebbia in EXT_FOG_DEG), a
    EXT_RADIUS (450 m);
  - nebbia: nessuna sugli splat della foto né sullo strato lontano; fondo = colore di nebbia.
Accettazione:
  a) da ±1 m, guardando il pendio di sbieco (yaw 30–60°), pixel vuoti sul pendio visto dalla foto < 1%;
  b) spostandosi di 2 m, spostamento di montagne e cielo = 0 px;
  c) nessun pixel nero e nessun pixel scoperto entro ±(FOV/2 + 40°) e fino allo zenit;
  d) PSNR dal punto di scatto ≥ 30 dB.
Uso: python tools/landscape_test.py
"""
import os
import sys
import time
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import world_test as wt  # noqa: E402

# ---------------------------------------------------------------- parametri (uguali in Swift)
DISC_RADIUS = wt.DISC_RADIUS     # 0,6
SNAP_RADIUS = wt.SNAP_RADIUS     # 2
SNAP_JUMP = wt.SNAP_JUMP         # 0,10
SKIN_JUMP = wt.SKIN_JUMP         # 0,06
JUMP_RATIO = 3.0                 # salto: passo > 3 × il più piccolo dei passi a due pixel
NORMAL_RADIUS = 3                # lisciatura della disparità per le normali (7×7)
MAX_STRETCH = 4.0                # allungamento massimo lungo la pendenza
TANGENT_MIN_ANGLE = 60.0         # gradi: sotto, il disco resta rivolto alla camera (world_test: tutto tangente 29,93 dB, da 60° 30,28 dB)
LANDSCAPE_RANGE = (2.0, 2000.0)
OUTDOOR_RANGE = (1.5, 50.0)
FAR_THRESHOLD = {'landscape': 200.0, 'outdoor': 150.0}
SKY_DISPARITY = 0.01             # disparità normalizzata (0–1) "quasi nulla"
FAR_DEPTH = 300.0                # m, piano dello strato lontano (pixel della foto)
EXT_RADIUS = 450.0               # m, sfera delle celle di estensione (dietro i pixel lontani)
EXT_STEP = 1.0                   # gradi, cella dell'estensione
EXT_SIDE = 40.0                  # gradi oltre i lati della foto
EXT_FOG_DEG = 10.0               # sotto l'orizzonte: nebbia piena a −10°
FOG_D_V15 = {'outdoor': 40.0}

W, H = 320, 240
HFOV = 65.0
F = W / 2 / np.tan(np.radians(HFOV / 2))
CAM_H = 1.6


# ---------------------------------------------------------------- scena vera
def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def terrain_y(x, z):
    hill = 0.45 * 2.0 * softplus((-x - 3.0) / 2.0)
    return 0.012 * np.maximum(-z, 0) + hill + 0.5 * np.sin(0.13 * x + 0.5) * np.cos(0.09 * z)


CAM = np.array([0.0, terrain_y(np.array(0.0), np.array(0.0)) + CAM_H, 0.0])


def ridge(phi, which):
    if which == 0:
        D = 2500 + 800 * np.sin(3 * phi + 1)
        E = np.radians(2.5 + 1.5 * np.sin(5 * phi) + 0.8 * np.sin(13 * phi + 2))
    else:
        D = 7000 + 2000 * np.sin(2 * phi)
        E = np.radians(4.0 + 2.0 * np.sin(4 * phi + 0.5) + 1.0 * np.sin(9 * phi))
    return D, E


def hit_terrain(o, d, n=500):
    """Primo t con o + t·d sotto il terreno (entro 150 m in avanti e 150 m di lato), altrimenti inf."""
    out = np.full(len(d), np.inf)
    ts = 0.2 * (400 / 0.2) ** (np.arange(n + 1) / n)
    for s in range(0, len(d), 8000):
        dd = d[s:s + 8000]
        p = o + ts[None, :, None] * dd[:, None, :]
        inside = (-p[..., 2] <= 150) & (np.abs(p[..., 0]) <= 150)
        below = (p[..., 1] < terrain_y(p[..., 0], p[..., 2])) & inside
        has = below.any(1)
        k = np.argmax(below, 1)
        lo = np.where(k > 0, ts[np.maximum(k - 1, 0)], 0.0)
        hi = ts[k]
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            q = o + mid[:, None] * dd
            b = q[:, 1] < terrain_y(q[:, 0], q[:, 2])
            hi = np.where(b, mid, hi); lo = np.where(b, lo, mid)
        out[s:s + 8000] = np.where(has, hi, np.inf)
    return out


def shade(o, d):
    """Colore, distanza lungo il raggio e classe (0 terreno, 1 montagna, 2 cielo) per raggi unitari."""
    t = hit_terrain(o, d)
    phi = np.arctan2(d[:, 0], -d[:, 2])
    e = np.arcsin(np.clip(d[:, 1], -1, 1))
    hor = np.maximum(np.hypot(d[:, 0], d[:, 2]), 1e-6)
    col = np.zeros((len(d), 3)); dist = np.full(len(d), 1e5); cls = np.full(len(d), 2)
    # cielo
    up = np.clip(e / 0.6, 0, 1)[:, None]
    sky = (1 - up) * np.array([0.78, 0.86, 0.95]) + up * np.array([0.33, 0.52, 0.85])
    cloud = np.clip(np.sin(6 * phi) * np.sin(9 * e + 1) + 0.3 * np.sin(17 * phi + 3 * e), 0, None)
    sky = sky + 0.15 * cloud[:, None]
    col[:] = np.clip(sky, 0, 1)
    # montagne (la più lontana prima, poi la più vicina sopra)
    for which in (1, 0):
        D, E = ridge(phi, which)
        m = e < E
        rock = np.array([0.42, 0.47, 0.58]) if which == 0 else np.array([0.55, 0.6, 0.72])
        tex = 0.06 * np.sin(35 * phi) * np.sin(50 * e) + 0.04 * np.sin(80 * phi + 20 * e)
        c = rock[None] + tex[:, None]
        snow = e > E - np.radians(1.0)
        c[snow] = 0.9 + 0.5 * tex[snow, None]
        col[m] = np.clip(c[m], 0, 1); dist[m] = (D / hor)[m]; cls[m] = 1
    # terreno
    g = np.isfinite(t)
    p = o + np.where(g, t, 0)[:, None] * d
    x, z = p[:, 0], p[:, 2]
    base = np.array([0.36, 0.46, 0.22])
    patch = 0.5 + 0.5 * np.sin(0.2 * x) * np.sin(0.25 * z)
    c = base[None] * (1 - 0.35 * patch[:, None]) + np.array([0.5, 0.42, 0.3])[None] * 0.35 * patch[:, None]
    c = c + 0.06 * (np.sin(1.3 * x) * np.sin(1.1 * z))[:, None] + 0.04 * np.sin(0.7 * x + 0.9 * z)[:, None]
    col[g] = np.clip(c[g], 0, 1); dist[g] = t[g]; cls[g] = 0
    return col, dist, cls


def rays(w, h, f, R, sub=1):
    ys, xs = np.mgrid[0:h * sub, 0:w * sub]
    u = (xs + 0.5) / sub; v = (ys + 0.5) / sub
    d = np.stack([(u - w / 2) / f, -(v - h / 2) / f, -np.ones_like(u, float)], -1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d @ R.T


def render_truth(pos, R, w, h, f, sub=2):
    d = rays(w, h, f, R, sub)
    col, dist, cls = shade(pos, d)
    col = col.reshape(h, sub, w, sub, 3).mean((1, 3))
    dc = d.reshape(h * sub, w * sub, 3)[sub // 2::sub, sub // 2::sub].reshape(-1, 3)
    _, dist_c, cls_c = shade(pos, dc)
    zc = dist_c * -(dc @ R)[:, 2]                    # profondità lungo l'asse della camera
    return col, zc.reshape(h, w), cls_c.reshape(h, w)


def yaw_pitch(yaw, pitch):
    """Mondo <- camera: yaw positivo = a sinistra, pitch positivo = in su."""
    return wt.rot_y(np.radians(yaw)) @ wt.rot_x(np.radians(pitch))


# ---------------------------------------------------------------- v16: profondità
def metric_depth(disp, low, rng_):
    lo, hi = np.percentile(low, [2, 98])
    t = np.clip((disp - lo) / (hi - lo), 0, 1)
    near, far = rng_
    return 1 / (1 / far + t * (1 / near - 1 / far)), t


def far_mask(z, t, threshold):
    """Cielo (disparità normalizzata < SKY_DISPARITY, connesso al bordo alto) + oltre la soglia."""
    cand = t < SKY_DISPARITY
    lab, _ = ndimage.label(cand)
    top = np.unique(lab[0][lab[0] > 0])
    sky = np.isin(lab, top)
    return sky | (z > threshold), sky


AUTO_SKY = 0.05          # Auto: cielo ≥ 5% dell'immagine ...
AUTO_HORIZON = 0.05      # ... e ciò che confina col cielo è lontano (disparità normalizzata mediana < 0,05)
                         #     -> Paesaggio; solo cielo -> Esterno; senza cielo -> Interno


def auto_scene(disp, low):
    """Ambiente "Auto" dalla frazione di cielo e dalla profondità di ciò che confina col cielo."""
    _, t = metric_depth(disp, low, LANDSCAPE_RANGE)
    _, sky = far_mask(np.ones_like(t), t, np.inf)
    sky_frac = sky.mean()
    border = ndimage.binary_dilation(sky) & ~sky
    horizon = float(np.median(t[border])) if border.any() else 1.0
    if sky_frac >= AUTO_SKY and horizon < AUTO_HORIZON:
        kind = 'landscape'
    elif sky_frac >= AUTO_SKY:
        kind = 'outdoor'
    else:
        kind = 'indoor'
    return kind, sky_frac, horizon


def depth_edges(z):
    """Salti tra pixel vicini (orizzontali ex[h, w−1], verticali ey[h−1, w]) sulla disparità:
    passo relativo > SKIN_JUMP e > JUMP_RATIO × il più piccolo dei passi a due pixel di distanza.
    Pixel non validi (z ≤ 0): nessun salto."""
    d = np.where(z > 0, 1 / np.maximum(z, 1e-9), 0)
    out = []
    for axis in (1, 0):
        a = np.take(d, range(0, d.shape[axis] - 1), axis)
        b = np.take(d, range(1, d.shape[axis]), axis)
        valid = (a > 0) & (b > 0)
        s = np.where(valid, b - a, 0)
        rel = np.abs(s) / np.maximum(np.maximum(a, b), 1e-12)
        sa = np.abs(s)
        pad = [(0, 0), (0, 0)]; pad[axis] = (2, 2)
        sp = np.pad(sa, pad, mode='constant', constant_values=0)
        n = sa.shape[axis]
        before = np.take(sp, range(0, n), axis)
        after = np.take(sp, range(4, n + 4), axis)
        e = valid & (rel > SKIN_JUMP) & (sa > JUMP_RATIO * np.minimum(before, after))
        out.append(e)
    return out[0], out[1]


def edge_pixels(ex, ey, shape):
    m = np.zeros(shape, bool)
    m[:, :-1] |= ex; m[:, 1:] |= ex; m[:-1] |= ey; m[1:] |= ey
    return m


def snap_edges_v16(z, ex, ey, radius=SNAP_RADIUS):
    """Solo entro `radius` da un salto: il pixel va al lato (min o max) più vicino della finestra."""
    near = ndimage.binary_dilation(edge_pixels(ex, ey, z.shape), iterations=radius,
                                   structure=np.ones((3, 3), bool))
    big = np.where(z > 0, z, np.inf)
    zmin = ndimage.minimum_filter(big, size=2 * radius + 1, mode='nearest')
    zmax = ndimage.maximum_filter(np.where(z > 0, z, 0), size=2 * radius + 1, mode='nearest')
    jump = (zmax - zmin > SNAP_JUMP * zmin) & near & (z > 0)
    return np.where(jump, np.where(z - zmin < zmax - z, zmin, zmax), z)


def skin_mask_v16(ex, ey, shape):
    """Pelle solo sui salti: pixel con un salto su entrambi i lati (orizzontale o verticale)."""
    h, w = shape
    sx = np.zeros(shape, bool); sy = np.zeros(shape, bool)
    sx[:, 1:-1] = ex[:, :-1] & ex[:, 1:]
    sy[1:-1] = ey[:-1] & ey[1:]
    return sx | sy


def smooth_disparity(z, ex, ey, r=NORMAL_RADIUS):
    """Media separabile (2r+1) della disparità senza attraversare salti (su un piano resta esatta)."""
    d = np.where(z > 0, 1 / np.maximum(z, 1e-9), 0)
    valid = (z > 0).astype(float)
    for axis, e in ((1, ex), (0, ey)):
        pad = [(0, 0), (0, 0)]; pad[axis] = (1, 0)
        cum = np.cumsum(np.pad(e.astype(int), pad), axis)       # salti prima di ogni pixel
        num = np.zeros_like(d); den = np.zeros_like(d)
        n = d.shape[axis]
        for k in range(-r, r + 1):
            idx = np.clip(np.arange(n) + k, 0, n - 1)
            inb = (np.arange(n) + k >= 0) & (np.arange(n) + k < n)
            shp = [1, 1]; shp[axis] = n
            inb = inb.reshape(shp)
            dk = np.take(d, idx, axis); vk = np.take(valid, idx, axis); ck = np.take(cum, idx, axis)
            ok = inb & (ck == cum) & (vk > 0)
            num += np.where(ok, dk, 0); den += ok
        d = np.where(den > 0, num / np.maximum(den, 1), d)
    return d


def surface_normals(z, ex, ey, f):
    """Normali (camera) dalla disparità lisciata; tangenti dai vicini senza salto. Senza vicini: −raggio."""
    ds = smooth_disparity(z, ex, ey)
    zs = np.where(ds > 0, 1 / np.maximum(ds, 1e-12), 0)
    p = wt.unproject(zs, f)
    h, w = z.shape

    def tangent(axis, e):
        fwd = np.zeros_like(p); bwd = np.zeros_like(p)
        okf = np.zeros((h, w), bool); okb = np.zeros((h, w), bool)
        if axis == 1:
            fwd[:, :-1] = p[:, 1:] - p[:, :-1]; okf[:, :-1] = ~e & (z[:, 1:] > 0)
            bwd[:, 1:] = p[:, 1:] - p[:, :-1]; okb[:, 1:] = ~e & (z[:, :-1] > 0)
        else:
            fwd[:-1] = p[1:] - p[:-1]; okf[:-1] = ~e & (z[1:] > 0)
            bwd[1:] = p[1:] - p[:-1]; okb[1:] = ~e & (z[:-1] > 0)
        t = np.where((okf & okb)[..., None], 0.5 * (fwd + bwd), np.where(okf[..., None], fwd, bwd))
        return t, okf | okb
    tx, ox = tangent(1, ex)
    ty, oy = tangent(0, ey)
    n = np.cross(tx, ty)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    ray = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-12)
    good = (ox & oy & (ln[..., 0] > 1e-12))[..., None]
    n = np.where(good, n / np.maximum(ln, 1e-12), -ray)
    return n


def tangent_discs(pos, normals, r):
    """Covarianze dei dischi sul piano tangente: lungo la pendenza r/cos(θ) (≤ 4×), di traverso r,
    spessore 0,3 r. Stesso schema del pavimento della v15."""
    ray = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    n = normals
    cos = np.abs((ray * n).sum(1))
    along = ray - (ray * n).sum(1)[:, None] * n
    la = np.linalg.norm(along, axis=1, keepdims=True)
    fallback = la[:, 0] < 1e-4
    along = np.where(fallback[:, None], np.array([1.0, 0, 0]), along / np.maximum(la, 1e-9))
    side = np.cross(n, along)
    facing = fallback | (cos > np.cos(np.radians(TANGENT_MIN_ANGLE)))
    if TANGENT_MIN_ANGLE > 0:
        # sotto la soglia: disco rivolto alla camera (assi x, y della camera, spessore lungo z)
        n = np.where(facing[:, None], np.array([0, 0, 1.0]), n)
        along = np.where(facing[:, None], np.array([1.0, 0, 0]), along)
        side = np.cross(n, along)
    stretch = np.where(facing, 1.0, np.minimum(1 / np.maximum(cos, 1e-3), MAX_STRETCH))
    ra = r * stretch; rs = r; rn = 0.3 * r
    return (ra ** 2)[:, None, None] * np.einsum('ni,nj->nij', along, along) + \
           (rs ** 2)[:, None, None] * np.einsum('ni,nj->nij', side, side) + \
           (rn ** 2)[:, None, None] * np.einsum('ni,nj->nij', n, n)


def build_near_v16(rgb, z, f, near):
    ex, ey = depth_edges(z)
    z = snap_edges_v16(z, ex, ey)
    z = np.where(near, z, 0)
    ex, ey = depth_edges(z)
    skin = skin_mask_v16(ex, ey, z.shape) & near
    normals = surface_normals(z, ex, ey, f)
    keep = near & ~skin & (z > 0)
    p = wt.unproject(np.where(z > 0, z, 1), f)
    pos = p[keep]; r = DISC_RADIUS * z[keep] / f
    cov = tangent_discs(pos, normals[keep], r)
    return dict(pos=pos, col=rgb[keep], cov=cov, fp=z[keep] / f), int(skin.sum()), z


def build_far(rgb, far, f, fog):
    """Strato lontano: pixel lontani della foto sul piano a FAR_DEPTH, più l'estensione a celle."""
    h, w = far.shape
    ys, xs = np.nonzero(far)
    pos = np.stack([(xs + 0.5 - w / 2) / f * FAR_DEPTH, -(ys + 0.5 - h / 2) / f * FAR_DEPTH,
                    -np.full(len(xs), FAR_DEPTH)], 1)
    r = DISC_RADIUS * FAR_DEPTH / f
    cov = np.zeros((len(xs), 3, 3)); cov[:, 0, 0] = r ** 2; cov[:, 1, 1] = r ** 2; cov[:, 2, 2] = (0.3 * r) ** 2
    col = rgb[ys, xs]
    ext = extension_cells(rgb, far, f, fog)
    return dict(pos=np.r_[pos, ext['pos']], col=np.r_[col, ext['col']], cov=np.r_[cov, ext['cov']]), ext


def direction(yaw, pitch):
    """Direzione (camera) per yaw (positivo = a sinistra) e pitch in radianti."""
    return np.stack([-np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)], -1)


def extension_cells(rgb, far, f, fog):
    """Celle di EXT_STEP gradi su yaw ∈ ±(FOV/2 + 40°), pitch dal fondo della foto allo zenit.
    Colore = push-pull dei pixel lontani della foto; sotto l'orizzonte (dove non ci sono pixel
    lontani) sfumatura verso la nebbia fino a −EXT_FOG_DEG. Le celle tutte dentro la foto e tutte
    lontane si saltano (le coprono già i pixel)."""
    h, w = far.shape
    step = np.radians(EXT_STEP)
    half_h = np.arctan(w / 2 / f)
    yaw_max = half_h + np.radians(EXT_SIDE)
    pitch_min = -np.arctan(h / 2 / f)                      # fondo della foto (al centro)
    ny = int(np.ceil(2 * yaw_max / step)); npi = int(np.ceil((np.pi / 2 - pitch_min) / step))
    yaw_c = -yaw_max + (np.arange(ny) + 0.5) * 2 * yaw_max / ny
    pit_c = pitch_min + (np.arange(npi) + 0.5) * (np.pi / 2 - pitch_min) / npi
    dy_ = 2 * yaw_max / ny; dp_ = (np.pi / 2 - pitch_min) / npi
    # pixel della foto -> cella
    ys, xs = np.mgrid[0:h, 0:w]
    d = np.stack([(xs + 0.5 - w / 2) / f, -(ys + 0.5 - h / 2) / f, -np.ones((h, w))], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    yaw = np.arctan2(-d[..., 0], -d[..., 2]); pit = np.arcsin(d[..., 1])
    iy = np.clip(((yaw + yaw_max) / dy_).astype(int), 0, ny - 1)
    ip = np.clip(((pit - pitch_min) / dp_).astype(int), 0, npi - 1)
    inside_rows = (pit >= pitch_min)
    cell = (ip * ny + iy)[inside_rows]
    total = np.bincount(cell, minlength=ny * npi)
    farc = np.bincount(cell, weights=far[inside_rows].astype(float), minlength=ny * npi)
    csum = np.stack([np.bincount(cell, weights=(rgb[..., c] * far)[inside_rows], minlength=ny * npi)
                     for c in range(3)], -1)
    known = farc > 0
    value = np.where(known[:, None], csum / np.maximum(farc, 1)[:, None], 0).reshape(npi, ny, 3)
    weight = known.astype(float).reshape(npi, ny)
    filled = np.stack([wt.push_pull(value[..., c], weight) for c in range(3)], -1)
    P, Y = np.meshgrid(pit_c, yaw_c, indexing='ij')
    t = np.clip(-np.degrees(P) / EXT_FOG_DEG, 0, 1)[..., None]
    below = (P < 0) & ~known.reshape(npi, ny)
    filled = np.where(below[..., None], (1 - t) * filled + t * np.asarray(fog), filled)
    # celle tutte dentro la foto (4 angoli) e tutte lontane: saltate
    corners_in = np.ones((npi, ny), bool)
    for sy in (-0.5, 0.5):
        for sx in (-0.5, 0.5):
            dc = direction(Y + sx * dy_, P + sy * dp_)
            zc = -dc[..., 2]
            u = f * dc[..., 0] / np.maximum(zc, 1e-9) + w / 2; v = -f * dc[..., 1] / np.maximum(zc, 1e-9) + h / 2
            corners_in &= (zc > 0) & (u >= 0) & (u <= w) & (v >= 0) & (v <= h)
    skip = corners_in & (total.reshape(npi, ny) > 0) & (farc.reshape(npi, ny) == total.reshape(npi, ny))
    keep = ~skip
    Yk, Pk = Y[keep], P[keep]
    dirs = direction(Yk, Pk)
    pos = dirs * EXT_RADIUS
    e_yaw = np.stack([-np.cos(Yk), np.zeros_like(Yk), np.sin(Yk)], -1)
    e_pit = np.stack([np.sin(Yk) * np.sin(Pk), np.cos(Pk), np.cos(Yk) * np.sin(Pk)], -1)
    ry = DISC_RADIUS * EXT_RADIUS * dy_ * np.maximum(np.cos(Pk), np.sin(dp_ / 2)) / 1.0
    rp = DISC_RADIUS * EXT_RADIUS * dp_ * np.ones_like(Pk)
    rn = 0.3 * rp
    cov = (ry ** 2)[:, None, None] * np.einsum('ni,nj->nij', e_yaw, e_yaw) + \
          (rp ** 2)[:, None, None] * np.einsum('ni,nj->nij', e_pit, e_pit) + \
          (rn ** 2)[:, None, None] * np.einsum('ni,nj->nij', dirs, dirs)
    return dict(pos=pos, col=np.clip(filled[keep], 0, 1), cov=cov, yaw_max=yaw_max, pitch_min=pitch_min,
                count=int(keep.sum()))


# ---------------------------------------------------------------- v15 (per confronto)
def build_v15(rgb, z, f):
    z = wt.snap_edges(z)
    p = wt.unproject(z, f)
    floor = wt.floor_plane(p, np.ones_like(z, bool), rng=np.random.default_rng(3))
    cloud = wt.build_cloud(rgb, z, f, floor)
    return cloud, z


# ---------------------------------------------------------------- rendering
def render_layers(near, far, R_wc, pos, w, h, f, fog, max_r=8):
    """Strato lontano con la sola rotazione, poi lo strato vicino sopra. Restituisce immagine,
    copertura del solo strato vicino e copertura totale."""
    R_cw = R_wc.T
    trans_far = np.ones(h * w)
    if far is not None and len(far['pos']):
        bg_img, tf = wt.render_ewa(far, R_cw, np.zeros(3), w, h, f, bg=fog, max_r=max_r)
        trans_far = tf.ravel()
        bg = bg_img.reshape(-1, 3)
    else:
        bg = np.broadcast_to(np.asarray(fog, float), (h * w, 3))
    img, tn = _render(near, R_cw, pos, w, h, f, bg, max_r)
    return img, 1 - tn, 1 - tn.ravel().reshape(h, w) * trans_far.reshape(h, w)


def _render(cloud, R_cw, pos, w, h, f, bg, max_r):
    try:
        return wt.render_ewa(cloud, R_cw, pos, w, h, f, bg=bg, max_r=max_r)
    except (IndexError, ValueError):           # nessuno splat nella vista
        out = np.broadcast_to(np.asarray(bg, float), (h * w, 3)).reshape(h, w, 3)
        return out.copy(), np.ones((h, w))


def photo_visible(points_world, z_photo, f):
    """Punti (mondo) visti dalla foto: dentro l'immagine e non nascosti (profondità entro il 2%)."""
    pc = points_world - CAM
    zc = -pc[:, 2]
    ok = zc > 0.05
    u = f * pc[:, 0] / np.maximum(zc, 1e-9) + W / 2; v = -f * pc[:, 1] / np.maximum(zc, 1e-9) + H / 2
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = np.clip(u.astype(int), 0, W - 1); vi = np.clip(v.astype(int), 0, H - 1)
    ok &= np.abs(z_photo[vi, ui] - zc) < 0.02 * zc
    return ok


def surface_pixels(z, f, R, pos, w, h, sub=6):
    """Pixel della vista coperti dalla superficie continua della foto ricostruita (profondità z della
    foto interpolata dentro ogni cella 2×2 senza salti, `sub`×`sub` campioni per pixel)."""
    ex, ey = depth_edges(z)
    hh, ww = z.shape
    ok = (z[:-1, :-1] > 0) & (z[1:, :-1] > 0) & (z[:-1, 1:] > 0) & (z[1:, 1:] > 0)
    ok &= ~ex[:-1] & ~ex[1:] & ~ey[:, :-1] & ~ey[:, 1:]
    cy, cx = np.nonzero(ok)
    d = 1 / np.maximum(z, 1e-9)
    hit = np.zeros(h * w, bool)
    R_cw = R.T
    for a in (np.arange(sub) + 0.5) / sub:
        for b in (np.arange(sub) + 0.5) / sub:
            dd = (d[cy, cx] * (1 - a) * (1 - b) + d[cy, cx + 1] * a * (1 - b) +
                  d[cy + 1, cx] * (1 - a) * b + d[cy + 1, cx + 1] * a * b)
            zz = 1 / dd
            u = cx + 0.5 + a; v = cy + 0.5 + b
            p = np.stack([(u - ww / 2) / f * zz, -(v - hh / 2) / f * zz, -zz], 1) + CAM
            pc = (p - pos) @ R_cw.T
            zc = -pc[:, 2]
            g = zc > 0.05
            uu = f * pc[g, 0] / zc[g] + w / 2; vv = -f * pc[g, 1] / zc[g] + h / 2
            inside = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            hit[vv[inside].astype(int) * w + uu[inside].astype(int)] = True
    return hit


def slope_gaps(near, far, z, fog, label):
    """a) da ±1 m, yaw 30–60° verso la collina, pitch −8°: pixel vuoti (copertura dello strato vicino
    < 50%) dove la superficie ricostruita della foto copre la vista e il raggio vero colpisce il pendio."""
    results = []
    for dx in (-1.0, 1.0):
        for yaw in (30.0, 45.0, 60.0):
            pos = CAM + np.array([dx, 0, 0])
            R = yaw_pitch(yaw, -8.0)
            d = rays(W, H, F, R)
            _, _, cls = shade(pos, d)
            surf = surface_pixels(z, F, R, pos, W, H) & (cls == 0)
            _, cov_near, _ = render_layers(near, far, R, pos, W, H, F, fog)
            gaps = (cov_near.ravel() < 0.5) & surf
            results.append((dx, yaw, surf.sum(), gaps.sum() / max(surf.sum(), 1)))
    worst = max(r[3] for r in results)
    mean = np.mean([r[3] for r in results])
    print(f"  a) {label}: pixel vuoti sul pendio: medio {100 * mean:.2f}%, "
          f"peggiore {100 * worst:.2f}% (" + ", ".join(f"{r[0]:+.0f} m {r[1]:.0f}°: {100 * r[3]:.2f}% di {r[2]}"
                                                      for r in results) + ")")
    return worst


def no_black(near, far, ext, fog, label):
    """c) viste da 90° che coprono yaw ±(FOV/2 + 40°) e pitch fino allo zenit (posizione +1 m)."""
    fw, fh = 160, 120
    ff = fw / 2 / np.tan(np.radians(45))
    black = uncovered = total = 0
    pos = CAM + np.array([1.0, 0, 0])
    for yaw in (-55.0, -20.0, 20.0, 55.0):
        for pitch in (-10.0, 30.0, 70.0):
            R = yaw_pitch(yaw, pitch)
            d = rays(fw, fh, ff, R)
            dyaw = np.arctan2(-d[:, 0], -d[:, 2]); dpit = np.arcsin(np.clip(d[:, 1], -1, 1))
            sel = (np.abs(dyaw) <= ext['yaw_max']) & (dpit >= ext['pitch_min'])
            img, _, cov = render_layers(near, far, R, pos, fw, fh, ff, fog, max_r=6)
            lum = img.reshape(-1, 3).mean(1)
            black += ((lum < 0.04) & sel).sum()
            uncovered += ((cov.ravel() < 0.5) & sel).sum()
            total += sel.sum()
    print(f"  c) {label}: direzioni controllate {total}, pixel neri {black}, pixel scoperti (fondo) "
          f"{uncovered} ({100 * uncovered / max(total, 1):.2f}%)")
    return black, uncovered / max(total, 1)


# ---------------------------------------------------------------- prova
def run():
    t0 = time.time()
    R0 = np.eye(3)
    rgb, z_true, cls = render_truth(CAM, R0, W, H, F, sub=2)
    print(f"Scena: terreno {100 * (cls == 0).mean():.1f}%, montagne {100 * (cls == 1).mean():.1f}%, "
          f"cielo {100 * (cls == 2).mean():.1f}% ({time.time() - t0:.0f} s)")
    rng = np.random.default_rng(5)
    low, (a_d, b_d) = wt.fake_depth_anything(z_true, rng)
    disp = wt.guided_disparity(low, rgb)
    fog = wt.fog_color(rgb)
    report = {}
    kind, sf, dist = auto_scene(disp, low)
    print(f"Auto: {kind} (cielo {100 * sf:.1f}%, orizzonte {dist:.3f})")
    rng_room = np.random.default_rng(7)
    rgb_r, z_r, _, _ = wt.render_truth(wt.CAM_POS, wt.R_WC, wt.W, wt.H, wt.F, sub=1)
    low_r, _ = wt.fake_depth_anything(z_r, rng_room)
    kind_r, sf_r, dist_r = auto_scene(wt.guided_disparity(low_r, rgb_r), low_r)
    print(f"Auto sulla stanza di world_test: {kind_r} (cielo {100 * sf_r:.1f}%, orizzonte {dist_r:.3f})")

    # ---- v15 (Esterno 1,5–50 m, dischi rivolti alla camera, pelle per angolo)
    z15, _ = metric_depth(disp, low, OUTDOOR_RANGE)
    c15, z15s = build_v15(rgb, z15, F)
    img15, _ = wt.render_ewa(c15, R0, CAM * 0, W, H, F, bg=fog)
    print(f"v15 (Esterno): splat {c15['keep'].sum()}, scartati a pelle {c15['skin'].sum()} "
          f"({100 * c15['skin'].mean():.1f}%), PSNR dal punto di scatto {wt.psnr(img15, rgb):.2f} dB")
    c15w = dict(c15); c15w['pos'] = c15['pos'] + CAM
    slope_gaps(c15w, None, z15s, fog, "v15 Esterno")
    zm = z15s[cls == 1].mean()
    print(f"  b) v15: montagne a {zm:.0f} m in media: spostandosi di 2 m si spostano di ~{F * 2 / zm:.1f} px")
    # nebbia della v15 sui mondi (Esterno, D = 40 m) su tutti gli splat: immagine "spenta"
    zc = -c15['pos'][:, 2]
    k = 1 - np.exp(-zc / FOG_D_V15['outdoor'])
    cf = dict(c15); cf['col'] = (((1 - k)[:, None] * c15['col'] ** 2.2 + k[:, None] * np.asarray(fog) ** 2.2)) ** (1 / 2.2)
    imgf, _ = wt.render_ewa(cf, R0, CAM * 0, W, H, F, bg=fog)
    std0 = img15.std(); stdf = imgf.std()
    print(f"  v15 Mondo Esterno con nebbia a distanza su tutti gli splat (D 40 m): nebbia media {100 * k.mean():.0f}%, "
          f"contrasto (deviazione standard) {stdf / std0 * 100:.0f}% dell'originale, PSNR {wt.psnr(imgf, rgb):.2f} dB")

    for scene, rng_ in (('landscape', LANDSCAPE_RANGE), ('outdoor', OUTDOOR_RANGE)):
        label = 'v16 Paesaggio' if scene == 'landscape' else 'v16 Esterno'
        t1 = time.time()
        z, tn = metric_depth(disp, low, rng_)
        farm, sky = far_mask(z, tn, FAR_THRESHOLD[scene])
        near_c, skins, zn = build_near_v16(rgb, z, F, ~farm)
        near_c['pos'] = near_c['pos'] + CAM
        far_c, ext = build_far(rgb, farm, F, fog)
        truth_far = cls >= 1
        print(f"{label}: vicini {len(near_c['pos'])}, scartati a pelle {skins} ({100 * skins / (W * H):.2f}%), "
              f"lontani {farm.sum()} + estensione {ext['count']} celle; cielo trovato {sky.sum()}; "
              f"montagne e cielo veri nello strato lontano {100 * farm[truth_far].mean():.1f}%, "
              f"terreno nello strato lontano {100 * farm[cls == 0].mean():.2f}%, "
              f"profondità massima dello strato vicino {zn[zn > 0].max():.0f} m")
        img, _, _ = render_layers(near_c, far_c, R0, CAM, W, H, F, fog)
        p = wt.psnr(img, rgb)
        print(f"  d) PSNR dal punto di scatto {p:.2f} dB (soglia 30)")
        gaps = slope_gaps(near_c, far_c, zn, fog, label)
        # b) strato lontano: disegnato con la sola rotazione -> stessa proiezione da qualunque posizione
        R = yaw_pitch(10, 5)
        proj = []
        for pos in (CAM, CAM + np.array([2.0, 0, 0]), CAM + np.array([0, 0, -2.0])):
            pc = far_c['pos'] @ R      # sola rotazione: la posizione della testa non entra
            proj.append(np.stack([F * pc[:, 0] / -pc[:, 2], -F * pc[:, 1] / -pc[:, 2]], 1))
        shift = max(np.abs(proj[1] - proj[0]).max(), np.abs(proj[2] - proj[0]).max())
        print(f"  b) spostandosi di 2 m: spostamento dello strato lontano {shift:.3f} px "
              f"(montagne e cielo nello strato lontano: {100 * farm[truth_far].mean():.1f}%)")
        black, unc = no_black(near_c, far_c, ext, fog, label)
        print(f"  tempo {time.time() - t1:.0f} s")
        report[scene] = dict(gaps=gaps, shift=shift, far_frac=farm[truth_far].mean(), black=black,
                             uncovered=unc, psnr=p)
    print(f"Tempo totale {time.time() - t0:.0f} s")
    return report


if __name__ == "__main__":
    r = run()['landscape']
    ok = r['gaps'] < 0.01 and r['shift'] == 0 and r['far_frac'] > 0.99 and r['black'] == 0 \
        and r['uncovered'] < 0.001 and r['psnr'] >= 30
    print("Paesaggio:", "OK" if ok else "NON OK")
    sys.exit(0 if ok else 1)
