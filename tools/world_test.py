"""Prova (fuori dall'app) della v15: qualità della scena da foto (Parte A) e "Crea mondo" (Parte B).

Scena: stanza 5 × 4 × 2,7 m con trame diverse su pavimento, pareti e soffitto, un tavolo e una sedia.
Si parte da UNA sola foto (camera a 1,5 m, inclinata di 8° verso il basso).

Profondità "alla Depth Anything": disparità vera a 1/2,5 della risoluzione, trasformata con scala e
offset (±20%) e rumore del 3%, poi riportata sulla griglia della foto.

Parte A (DepthSplats in Swift, stessi nomi):
  - guidedDisparity: ingrandimento della disparità guidato dal colore (joint bilateral, 3×3 vicini
    a bassa risoluzione, sigma spaziale 0,8 px bassi, sigma colore 0,08);
  - snapEdges con raggio 2: i pixel "volanti" vanno al lato più vicino (salto > 10%);
  - skinMask: normale stimata dai vicini continui; scartati gli splat con angolo normale/raggio > 75°
    o con salto relativo > 6% su entrambi i lati (rampa). Il pavimento (RANSAC) non è pelle:
    i suoi dischi si stendono lungo il pavimento (al massimo 4 volte);
  - un disco per pixel, raggio DISC_RADIUS × impronta del pixel.
Parte B (WorldBuilder in Swift, stessi nomi):
  - pavimento con RANSAC (normale entro 35° dall'alto), zona = celle da 0,25 m + margine 0,5 m;
  - punti di vista ogni 0,75 m all'altezza della camera, 3 viste (−35°, 0°, +35°), FOV 60°;
  - per ogni vista: proiezione con z-buffer, buchi = componenti scoperte, CHIUSO se ≥ 70% del
    contorno confina con pixel noti (il bordo dell'immagine conta come non noto) e nessun pixel
    (oltre l'1%) cade fuori dalla foto originale; solo i chiusi vengono riempiti;
  - colore: inpainter (oracolo = scena vera, oppure push-pull), guadagno e offset per canale
    sull'anello noto; profondità: "Depth Anything" della vista sulla fascia centrale (3/4 dell'altezza),
    allineata in disparità (robustAffine della v14), poi offset per buco sull'anello;
    residuo > 8% o < 200 punti -> vista scartata;
  - sollevamento: solo pixel riempiti, dietro la superficie vista dalla foto, voxel anti-doppioni.
Accettazione: PSNR dal punto di scatto ≥ 30 dB; nessuno splat a pelle; da 50 posizioni casuali
nella zona pixel vuoti nei buchi chiusi < 1%; errore di profondità delle zone generate < 5%;
nessuno splat generato fuori dalla foto.

Uso:  python tools/world_test.py            (oracolo e push-pull)
Risoluzioni ridotte per numpy: foto 400×300 (app: fino a 2048), viste 128×128 (app: 512×512).
"""
import sys
import time
import numpy as np
from scipy import ndimage

RNG = np.random.default_rng(1)

# ---------------------------------------------------------------- parametri (uguali in Swift)
DISC_RADIUS = 0.6         # raggio (sigma) del disco / impronta del pixel
SNAP_RADIUS = 2           # pixel "volanti" entro 2 px da un salto
SNAP_JUMP = 0.10          # salto di profondità (relativo)
SKIN_ANGLE = 75.0         # gradi tra normale e raggio
SKIN_JUMP = 0.06          # salto relativo su entrambi i lati = rampa
FLOOR_MAX_TILT = 35.0     # gradi tra normale del pavimento e l'alto
FLOOR_STRETCH = 4.0       # allungamento massimo dei dischi del pavimento
CELL = 0.25               # griglia di occupazione (m)
MARGIN = 0.5              # margine della zona (m)
MAX_RADIUS_OUT = 15.0     # raggio massimo della zona all'aperto (m)
VIEW_STEP = 0.75          # passo dei punti di vista (m)
YAWS = (-35.0, 0.0, 35.0)
VIEW_FOV = 60.0
MAX_VIEWS = 60
CLOSED_RATIO = 0.70
OUTSIDE_TOLERANCE = 0.01
MAX_RESIDUAL = 0.08
MIN_KNOWN = 200
MIN_RING = 40
MIN_HOLE = 0.0005           # buchi più piccoli (frazione della vista): fessure, non buchi

# ---------------------------------------------------------------- scena vera
W, H = 400, 300
HFOV = 65.0
F = W / 2 / np.tan(np.radians(HFOV / 2))
VW = 128                  # viste virtuali VW×VW
VF = VW / 2 / np.tan(np.radians(VIEW_FOV / 2))

ROOM = (np.array([-2.5, 0.0, -3.6]), np.array([2.5, 2.7, 0.4]))
# materiali: 0 pavimento, 1-4 pareti, 5 soffitto, 6 piano del tavolo, 7 gambe, 8 sedia
SOLIDS = [
    ((-0.70, 0.72, -2.30), (0.40, 0.76, -1.50), 6),        # piano del tavolo
    ((-0.66, 0.0, -2.26), (-0.60, 0.72, -2.20), 7),
    ((0.30, 0.0, -2.26), (0.36, 0.72, -2.20), 7),
    ((-0.66, 0.0, -1.60), (-0.60, 0.72, -1.54), 7),
    ((0.30, 0.0, -1.60), (0.36, 0.72, -1.54), 7),
    ((0.75, 0.42, -1.45), (1.20, 0.47, -1.00), 8),         # seduta
    ((0.75, 0.47, -1.45), (1.20, 0.95, -1.41), 8),         # schienale
    ((0.76, 0.0, -1.44), (0.80, 0.42, -1.40), 7),
    ((1.15, 0.0, -1.44), (1.19, 0.42, -1.40), 7),
    ((0.76, 0.0, -1.05), (0.80, 0.42, -1.01), 7),
    ((1.15, 0.0, -1.05), (1.19, 0.42, -1.01), 7),
]
CAM_POS = np.array([0.3, 1.5, 0.1])
CAM_PITCH = np.radians(-8.0)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# mondo vero <- camera della foto (assi del progetto: x destra, y su, avanti = −z)
R_WC = rot_x(CAM_PITCH)


def raycast(o, d):
    """Prima superficie lungo i raggi: t, materiale, normale."""
    n = d.shape[0]
    o = np.broadcast_to(o, d.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo, hi = ROOM
        tx = np.where(d > 0, (hi - o) / d, (lo - o) / d)
        tx = np.where(np.isfinite(tx), tx, np.inf)
        axis = np.argmin(tx, 1)
        t = tx[np.arange(n), axis]
        normal = np.zeros((n, 3))
        normal[np.arange(n), axis] = -np.sign(d[np.arange(n), axis])
        mat = np.where(axis == 1, np.where(d[:, 1] < 0, 0, 5),
                       np.where(axis == 0, np.where(d[:, 0] < 0, 1, 2), np.where(d[:, 2] < 0, 3, 4)))
        for lo_s, hi_s, m in SOLIDS:
            lo_s = np.array(lo_s); hi_s = np.array(hi_s)
            t1 = (lo_s - o) / d; t2 = (hi_s - o) / d
            t1 = np.where(np.isnan(t1), -np.inf, t1); t2 = np.where(np.isnan(t2), np.inf, t2)
            tn = np.minimum(t1, t2); tf = np.maximum(t1, t2)
            near_axis = np.argmax(tn, 1)
            tnear = tn[np.arange(n), near_axis]; tfar = tf.min(1)
            hit = (tnear <= tfar) & (tnear > 1e-6) & (tnear < t)
            t = np.where(hit, tnear, t)
            mat = np.where(hit, m, mat)
            nn = np.zeros((n, 3)); nn[np.arange(n), near_axis] = -np.sign(d[np.arange(n), near_axis])
            normal = np.where(hit[:, None], nn, normal)
    return t, mat, normal


MAT_COLOR = np.array([[0.55, 0.38, 0.22], [0.75, 0.72, 0.62], [0.55, 0.65, 0.75], [0.80, 0.70, 0.55],
                      [0.70, 0.75, 0.65], [0.92, 0.92, 0.90], [0.45, 0.28, 0.15], [0.15, 0.15, 0.15],
                      [0.75, 0.15, 0.12]])


def texture(mat, p, normal):
    ax = np.argmax(np.abs(normal), 1)
    u = np.where(ax == 0, p[:, 2], p[:, 0])
    v = np.where(ax == 1, p[:, 2], p[:, 1])
    base = MAT_COLOR[mat]
    s = np.ones(len(mat))
    tau = 2 * np.pi
    s = np.where(mat == 0, 0.8 + 0.15 * np.sin(tau * v / 0.18) + 0.08 * np.sin(tau * u / 0.07 + 2 * np.sin(tau * v / 0.5)), s)
    s = np.where(mat == 1, 0.85 + 0.15 * np.sign(np.sin(tau * u / 0.30)) * 0.6 + 0.05 * np.sin(tau * v / 0.05), s)
    s = np.where(mat == 2, 0.8 + 0.2 * np.sin(tau * u / 0.25) * np.sin(tau * v / 0.25), s)
    s = np.where(mat == 3, 0.8 + 0.12 * np.sin(tau * (u + v) / 0.12) + 0.08 * np.sin(tau * u / 0.6), s)
    s = np.where(mat == 4, 0.85 + 0.15 * np.sin(tau * v / 0.10), s)
    s = np.where(mat == 5, 0.95 + 0.05 * np.sin(tau * u / 0.9), s)
    s = np.where(mat == 6, 0.8 + 0.2 * np.sin(tau * u / 0.04 + 3 * np.sin(tau * v / 0.3)), s)
    s = np.where(mat == 8, 0.75 + 0.25 * np.sign(np.sin(tau * u / 0.08) * np.sin(tau * v / 0.08)) * 0.7, s)
    tint = np.stack([s, s * (0.97 + 0.03 * np.sin(u * 3)), s], 1)
    return np.clip(base * tint, 0, 1)


def camera_rays(w, h, f, R, sub=1):
    """Raggi (mondo) dei pixel di una camera w×h con focale f e rotazione R (mondo <- camera)."""
    ys, xs = np.mgrid[0:h * sub, 0:w * sub]
    x = (xs + 0.5) / sub - w / 2
    y = (ys + 0.5) / sub - h / 2
    d = np.stack([x / f, -y / f, -np.ones_like(x, float)], -1).reshape(-1, 3)
    return d @ R.T


def render_truth(pos, R, w, h, f, sub=1):
    """Colore e profondità (lungo l'asse della camera) della scena vera."""
    d = camera_rays(w, h, f, R, sub)
    t, mat, nrm = raycast(pos, d)
    p = pos + d * t[:, None]
    col = texture(mat, p, nrm)
    z = t.copy()  # d ha componente −1 lungo l'asse della camera: t = profondità
    if sub > 1:
        col = col.reshape(h, sub, w, sub, 3).mean((1, 3)).reshape(-1, 3)
        z = z.reshape(h, sub, w, sub)[:, sub // 2, :, sub // 2].reshape(-1)
        nrm = nrm.reshape(h, sub, w, sub, 3)[:, sub // 2, :, sub // 2].reshape(-1, 3)
        mat = mat.reshape(h, sub, w, sub)[:, sub // 2, :, sub // 2].reshape(-1)
    return col.reshape(h, w, 3), z.reshape(h, w), nrm.reshape(h, w, 3), mat.reshape(h, w)


# ---------------------------------------------------------------- utilità
def push_pull(value, weight):
    """Interpolazione a piramide (come DepthSplats.pushPull)."""
    h, w = value.shape[:2]
    if h <= 1 or w <= 1:
        sw = weight.sum()
        m = (value * weight[..., None] if value.ndim == 3 else value * weight).sum((0, 1)) / max(sw, 1e-9)
        return np.broadcast_to(m, value.shape).copy()
    h2, w2 = (h + 1) // 2, (w + 1) // 2
    pv = np.zeros((h2 * 2, w2 * 2) + value.shape[2:]); pw = np.zeros((h2 * 2, w2 * 2))
    pv[:h, :w] = value * (weight[..., None] if value.ndim == 3 else weight); pw[:h, :w] = weight
    cv = pv.reshape(h2, 2, w2, 2, *value.shape[2:]).sum((1, 3))
    cw = pw.reshape(h2, 2, w2, 2).sum((1, 3))
    cv = cv / np.maximum(cw, 1e-9)[(...,) + (None,) * (value.ndim - 2)]
    coarse = push_pull(cv, np.minimum(cw, 1))
    fy = np.clip((np.arange(h) + 0.5) / 2 - 0.5, 0, h2 - 1); fx = np.clip((np.arange(w) + 0.5) / 2 - 0.5, 0, w2 - 1)
    y0 = fy.astype(int); x0 = fx.astype(int); y1 = np.minimum(y0 + 1, h2 - 1); x1 = np.minimum(x0 + 1, w2 - 1)
    ty = (fy - y0)[:, None]; tx = (fx - x0)[None, :]
    if value.ndim == 3:
        ty = ty[..., None]; tx = tx[..., None]
    up = (coarse[y0][:, x0] * (1 - tx) + coarse[y0][:, x1] * tx) * (1 - ty) + \
         (coarse[y1][:, x0] * (1 - tx) + coarse[y1][:, x1] * tx) * ty
    wt = weight[..., None] if value.ndim == 3 else weight
    return np.where(wt >= 1, value, wt * value + (1 - wt) * up)


def robust_affine(x, y, fixed_scale=None):
    """y ≈ s·x + o, 3 giri di scarto (2,5 × 1,4826 × MAD), residuo relativo mediano (v14)."""
    if len(x) < 2:
        return 0.0, 0.0, 0, 1.0
    keep = np.ones(len(x), bool); s, o = 1.0, 0.0
    for _ in range(3):
        if keep.sum() < 2:
            break
        mx, my = x[keep].mean(), y[keep].mean()
        if fixed_scale is not None:
            s = fixed_scale
        else:
            dx = x[keep] - mx
            sxx = (dx * dx).sum()
            s = (dx * (y[keep] - my)).sum() / sxx if sxx > 1e-12 else 0.0
        o = my - s * mx
        r = np.abs(s * x + o - y)
        mad = np.median(r[keep]) + 1e-9
        keep = r < 2.5 * 1.4826 * mad + 1e-6
    rel = np.abs(s * x[keep] + o - y[keep]) / np.maximum(np.abs(y[keep]), 1e-6)
    return s, o, int(keep.sum()), float(np.median(rel)) if len(rel) else 1.0


def psnr(a, b):
    return 10 * np.log10(1.0 / np.mean((a - b) ** 2))


# ---------------------------------------------------------------- Parte A
def fake_depth_anything(z_true, scale_rng, low=2.5):
    """Disparità relativa a bassa risoluzione: scala/offset ±20%, rumore 3%."""
    h, w = z_true.shape
    lh, lw = int(h / low), int(w / low)
    ys = ((np.arange(lh) + 0.5) * h / lh).astype(int); xs = ((np.arange(lw) + 0.5) * w / lw).astype(int)
    disp = 1 / z_true[ys][:, xs]
    a = scale_rng.uniform(0.8, 1.2); b = scale_rng.uniform(-0.2, 0.2) * np.median(disp)
    noisy = (a * disp + b) * (1 + 0.03 * scale_rng.standard_normal(disp.shape))
    return np.maximum(noisy, 1e-3), (a, b)


def downsample_colors(rgb, lw, lh):
    h, w = rgb.shape[:2]
    out = np.zeros((lh, lw, 3))
    for j in range(lh):
        y0, y1 = j * h // lh, max(j * h // lh + 1, (j + 1) * h // lh)
        for i in range(lw):
            x0, x1 = i * w // lw, max(i * w // lw + 1, (i + 1) * w // lw)
            out[j, i] = rgb[y0:y1, x0:x1].mean((0, 1))
    return out


def guided_disparity(low, rgb, guided=True):
    """Ingrandimento della disparità guidato dal colore (joint bilateral sui 3×3 vicini bassi)."""
    lh, lw = low.shape
    h, w = rgb.shape[:2]
    low_rgb = downsample_colors(rgb, lw, lh)
    fy = np.clip((np.arange(h) + 0.5) * lh / h - 0.5, 0, lh - 1)
    fx = np.clip((np.arange(w) + 0.5) * lw / w - 0.5, 0, lw - 1)
    if not guided:  # bilineare (v14)
        y0 = fy.astype(int); x0 = fx.astype(int); y1 = np.minimum(y0 + 1, lh - 1); x1 = np.minimum(x0 + 1, lw - 1)
        ty = (fy - y0)[:, None]; tx = (fx - x0)[None, :]
        return (low[y0][:, x0] * (1 - tx) + low[y0][:, x1] * tx) * (1 - ty) + (low[y1][:, x0] * (1 - tx) + low[y1][:, x1] * tx) * ty
    cy = np.rint(fy).astype(int); cx = np.rint(fx).astype(int)
    num = np.zeros((h, w)); den = np.zeros((h, w))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy = np.clip(cy + dy, 0, lh - 1); xx = np.clip(cx + dx, 0, lw - 1)
            ds = (fy[:, None] - yy[:, None]) ** 2 + (fx[None, :] - xx[None, :]) ** 2
            dc = ((rgb - low_rgb[yy][:, xx]) ** 2).sum(-1)
            wgt = np.exp(-ds / (2 * 0.8 ** 2) - dc / (2 * 0.08 ** 2)) + 1e-12
            num += wgt * low[yy][:, xx]; den += wgt
    return num / den


def snap_edges(z, radius=SNAP_RADIUS, jump=SNAP_JUMP):
    """Pixel con salto > jump nella finestra (2r+1)²: al lato (min o max) più vicino."""
    pad = np.pad(z, radius, mode="edge")
    zmin = ndimage.minimum_filter(pad, size=2 * radius + 1)[radius:-radius, radius:-radius]
    zmax = ndimage.maximum_filter(pad, size=2 * radius + 1)[radius:-radius, radius:-radius]
    edge = zmax - zmin > jump * zmin
    return np.where(edge, np.where(z - zmin < zmax - z, zmin, zmax), z)


def unproject(z, f):
    h, w = z.shape
    ys, xs = np.mgrid[0:h, 0:w]
    return np.stack([(xs + 0.5 - w / 2) / f * z, -(ys + 0.5 - h / 2) / f * z, -z], -1)


def floor_plane(points, valid, up=np.array([0, 1, 0.0]), iterations=400, rng=None):
    """RANSAC sul pavimento: normale entro 35° dall'alto, sotto la camera (0,3–3 m),
    distanza < 2% della profondità + 1 cm. Restituisce (normale, d, inlier) con n·p + d = 0, n verso l'alto."""
    rng = rng or np.random.default_rng(0)
    h, w = valid.shape
    lower = np.zeros_like(valid); lower[h // 3:] = True
    cand = np.flatnonzero((valid & lower).ravel())
    pts = points.reshape(-1, 3)
    if len(cand) < 100:
        return None
    sample = pts[rng.choice(cand, min(20000, len(cand)), replace=False)]
    tol_s = 0.01 + 0.02 * np.abs(sample[:, 2])
    best, best_count = None, 0
    cos_tilt = np.cos(np.radians(FLOOR_MAX_TILT))
    for _ in range(iterations):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n /= ln
        if n @ up < 0:
            n = -n
        if n @ up < cos_tilt:
            continue
        d = -n @ a
        if not (0.3 <= d <= 3.0):  # camera (origine) sopra il piano di d metri
            continue
        count = (np.abs(sample @ n + d) < tol_s).sum()
        if count > best_count:
            best, best_count = (n, d), count
    if best is None or best_count < 0.03 * len(sample):
        return None
    n, d = best
    for _ in range(2):  # raffinamento ai minimi quadrati sugli inlier
        inl = sample[np.abs(sample @ n + d) < tol_s]
        c = inl.mean(0)
        _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
        n = vt[2] * (1 if vt[2] @ up > 0 else -1)
        d = -n @ c
    tol = 0.01 + 0.02 * np.abs(pts[:, 2])
    inlier = (np.abs(pts @ n + d) < tol).reshape(h, w) & valid
    return n, d, inlier


F_OF = [None]
DIAG = []


def edge_aware_smooth(z, r, jump=SNAP_JUMP):
    """Media (2r+1) separabile dei soli vicini continui (salto < 10%): normali meno rumorose."""
    out = z
    for axis in (1, 0):
        num = np.zeros_like(out); den = np.zeros_like(out)
        for k in range(-r, r + 1):
            nb = np.roll(out, k, axis)
            valid = np.abs(nb - out) < jump * out
            if k > 0:
                sl = [slice(None)] * 2; sl[axis] = slice(0, k); valid[tuple(sl)] = False
            elif k < 0:
                sl = [slice(None)] * 2; sl[axis] = slice(k, None); valid[tuple(sl)] = False
            num += np.where(valid, nb, 0); den += valid
        out = num / np.maximum(den, 1)
    return out


def skin_mask(z, p, floor_inlier):
    """Splat "a pelle": normale (dai vicini continui) quasi parallela al raggio (> 75°),
    oppure salto relativo > 6% su entrambi i lati (rampa). Il pavimento non è pelle."""
    h, w = z.shape
    def tangent(axis, p, z):
        fwd = np.roll(p, -1, axis) - p
        bwd = p - np.roll(p, 1, axis)
        zf = np.abs(np.roll(z, -1, axis) - z) / z
        zb = np.abs(z - np.roll(z, 1, axis)) / z
        # bordo dell'immagine: solo il vicino che esiste
        last = [slice(None)] * 2; last[axis] = -1
        first = [slice(None)] * 2; first[axis] = 0
        zf[tuple(last)] = np.inf; zb[tuple(first)] = np.inf
        use_f = zf <= zb
        t = np.where(use_f[..., None], fwd, bwd)
        return t, np.minimum(zf, zb)
    zs = edge_aware_smooth(z, 3)
    ps = unproject(zs, F_OF[0])
    tx, jx = tangent(1, ps, zs)
    ty, jy = tangent(0, ps, zs)
    _, jx = tangent(1, p, z)
    _, jy = tangent(0, p, z)
    n = np.cross(tx, ty)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    ray = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-12)
    cos = np.abs((n * ray).sum(-1))
    skin = (cos < np.cos(np.radians(SKIN_ANGLE))) | (jx > SKIN_JUMP) | (jy > SKIN_JUMP)
    return skin & ~floor_inlier, np.degrees(np.arccos(np.clip(cos, 0, 1)))


def build_cloud(rgb, z, f, floor, disc=DISC_RADIUS, remove_skins=True):
    """Splat della foto (coordinate della camera): posizioni, colori, covarianze, impronte."""
    h, w = z.shape
    p = unproject(z, f)
    inlier = floor[2] if floor is not None else np.zeros((h, w), bool)
    F_OF[0] = f
    skin, angle = skin_mask(z, p, inlier)
    keep = ~skin if remove_skins else np.ones((h, w), bool)
    pos = p[keep]; col = rgb[keep]; zz = z[keep]
    fp = zz / f
    r = disc * fp
    cov = np.zeros((len(pos), 3, 3))
    cov[:, 0, 0] = r ** 2; cov[:, 1, 1] = r ** 2; cov[:, 2, 2] = (0.3 * r) ** 2
    if floor is not None:
        fl = inlier[keep]
        n = floor[0]
        ray = pos[fl] / np.linalg.norm(pos[fl], axis=1, keepdims=True)
        along = ray - (ray @ n)[:, None] * n
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
        side = np.cross(n, along)
        cos = np.abs(ray @ n)
        stretch = np.minimum(1 / np.maximum(cos, 1e-3), FLOOR_STRETCH)
        ra = r[fl] * stretch; rs = r[fl]; rn = 0.3 * r[fl]
        cov[fl] = (ra ** 2)[:, None, None] * np.einsum('ni,nj->nij', along, along) + \
                  (rs ** 2)[:, None, None] * np.einsum('ni,nj->nij', side, side) + \
                  (rn ** 2)[:, None, None] * np.einsum('i,j->ij', n, n)[None]
    return dict(pos=pos, col=col, cov=cov, fp=fp, gen=np.zeros(len(pos), bool),
                skin=skin, angle=angle, keep=keep)


def build_cloud_v16(rgb, z, f, floor, disc=DISC_RADIUS):
    """v16 (tools/landscape_test.py): aggancio e pelle solo sui salti di disparità, dischi sul piano
    tangente (normale dalla disparità lisciata senza attraversare salti), allungati di 1/cos(θ) ≤ 4×;
    il pavimento RANSAC usa la sua normale."""
    import landscape_test as lt
    h, w = z.shape
    ex, ey = lt.depth_edges(z)
    z = lt.snap_edges_v16(z, ex, ey)
    ex, ey = lt.depth_edges(z)
    skin = lt.skin_mask_v16(ex, ey, z.shape)
    normals = lt.surface_normals(z, ex, ey, f)
    inlier = floor[2] if floor is not None else np.zeros((h, w), bool)
    if floor is not None:
        normals[inlier] = floor[0]
    keep = ~skin
    p = unproject(z, f)
    pos = p[keep]; zz = z[keep]; fp = zz / f
    cov = lt.tangent_discs(pos, normals[keep], disc * fp)
    ray = p / np.linalg.norm(p, axis=-1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip(np.abs((normals * ray).sum(-1)), 0, 1)))
    return dict(pos=pos, col=rgb[keep], cov=cov, fp=fp, gen=np.zeros(len(pos), bool),
                skin=skin, angle=angle, keep=keep), z


def render_ewa(cloud, R_cw, t_cw, w, h, f, bg, max_r=4):
    """Rendering come MetalSplatter: covarianza proiettata + 0,3 px², alfa 0,98·exp(−½d²), cut 3σ,
    ordinamento per profondità, composizione in lineare (sRGB -> lineare con gamma 2,2)."""
    pc = (cloud['pos'] - t_cw) @ R_cw.T     # camera <- mondo
    zc = -pc[:, 2]
    ok = zc > 0.05
    pc = pc[ok]; zc = zc[ok]; cov = cloud['cov'][ok]; col = cloud['col'][ok] ** 2.2
    u = f * pc[:, 0] / zc + w / 2; v = -f * pc[:, 1] / zc + h / 2
    J = np.zeros((len(pc), 2, 3))
    J[:, 0, 0] = f / zc; J[:, 0, 2] = f * pc[:, 0] / zc ** 2
    J[:, 1, 1] = -f / zc; J[:, 1, 2] = -f * pc[:, 1] / zc ** 2
    T = J @ R_cw
    c2 = T @ cov @ T.transpose(0, 2, 1)
    c2[:, 0, 0] += 0.3; c2[:, 1, 1] += 0.3
    det = c2[:, 0, 0] * c2[:, 1, 1] - c2[:, 0, 1] ** 2
    inv = np.stack([c2[:, 1, 1], -c2[:, 0, 1], c2[:, 0, 0]], 1) / det[:, None]
    lam = 0.5 * (c2[:, 0, 0] + c2[:, 1, 1]) + np.sqrt(np.maximum(0.25 * (c2[:, 0, 0] - c2[:, 1, 1]) ** 2 + c2[:, 0, 1] ** 2, 0))
    rad = np.minimum(np.ceil(3 * np.sqrt(lam)), max_r).astype(int)
    pix_l, dep_l, a_l, c_l = [], [], [], []
    ui = np.floor(u).astype(int); vi = np.floor(v).astype(int)
    for dy in range(-max_r, max_r + 1):
        for dx in range(-max_r, max_r + 1):
            sel = (rad >= max(abs(dx), abs(dy)))
            px = ui[sel] + dx; py = vi[sel] + dy
            inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            idx = np.flatnonzero(sel)[inside]; px = px[inside]; py = py[inside]
            ex = px + 0.5 - u[idx]; ey = py + 0.5 - v[idx]
            q = inv[idx, 0] * ex * ex + 2 * inv[idx, 1] * ex * ey + inv[idx, 2] * ey * ey
            # MetalSplatter: limite a kBoundsRadius = 3 sigma
            a = np.where(q <= 9, 0.98 * np.exp(-0.5 * q), 0)
            good = a > 1 / 255
            pix_l.append(py[good] * w + px[good]); dep_l.append(zc[idx][good]); a_l.append(a[good]); c_l.append(col[idx][good])
    pix = np.concatenate(pix_l); dep = np.concatenate(dep_l); al = np.concatenate(a_l); cc = np.concatenate(c_l)
    order = np.lexsort((dep, pix))
    pix, al, cc = pix[order], al[order], cc[order]
    la = np.log(np.maximum(1 - al, 1e-6))
    cs = np.cumsum(la)
    start = np.r_[0, np.flatnonzero(np.diff(pix)) + 1]
    group_start_cs = np.repeat(cs[start] - la[start], np.diff(np.r_[start, len(pix)]))
    T_excl = np.exp(cs - la - group_start_cs)
    out = np.zeros((w * h, 3)); trans = np.ones(w * h)
    np.add.at(out, pix, (T_excl * al)[:, None] * cc)
    last = np.r_[start[1:] - 1, len(pix) - 1]
    trans[pix[last]] = np.exp(cs[last] - group_start_cs[last])
    out += trans[:, None] * (np.asarray(bg) ** 2.2)
    return (out ** (1 / 2.2)).reshape(h, w, 3), trans.reshape(h, w)


# ---------------------------------------------------------------- Parte B
def fog_color(rgb):
    """Colore di nebbia: media dei colori della foto, schiarita a metà verso il bianco."""
    return 0.5 * rgb.reshape(-1, 3).mean(0) + 0.5

def walk_zone(cloud_world, floor_inlier_world, outdoor=False):
    """Celle (i, k) da 0,25 m del pavimento visibile + margine 0,5 m (mondo livellato, camera all'origine)."""
    p = cloud_world[floor_inlier_world]
    cells = set(zip(np.floor(p[:, 0] / CELL).astype(int), np.floor(p[:, 2] / CELL).astype(int)))
    m = int(round(MARGIN / CELL))
    zone = set()
    for (i, k) in cells:
        for di in range(-m, m + 1):
            for dk in range(-m, m + 1):
                if di * di + dk * dk <= m * m:
                    zone.add((i + di, k + dk))
    if outdoor:
        zone = {c for c in zone if np.hypot((c[0] + 0.5) * CELL, (c[1] + 0.5) * CELL) <= MAX_RADIUS_OUT}
    return zone


def in_zone(zone, x, z):
    return (int(np.floor(x / CELL)), int(np.floor(z / CELL))) in zone


def viewpoints(zone, cloud_world, cam_height, forward_yaw, step=VIEW_STEP):
    """Punti di vista sulla griglia (passo `step`), dal punto di scatto verso l'esterno, senza ostacoli."""
    if not zone:
        return []
    xs = [c[0] for c in zone]; zs = [c[1] for c in zone]
    gx = np.arange(np.floor(min(xs) * CELL / step), np.ceil((max(xs) + 1) * CELL / step) + 1) * step
    gz = np.arange(np.floor(min(zs) * CELL / step), np.ceil((max(zs) + 1) * CELL / step) + 1) * step
    pts = cloud_world
    height = pts[:, 1] + cam_height     # altezza sul pavimento
    obstacle = pts[(height > 0.15) & (height < cam_height + 0.3)]
    out = []
    for x in gx:
        for z in gz:
            if not in_zone(zone, x, z) or np.hypot(x, z) < 0.3:
                continue
            if len(obstacle) and (np.hypot(obstacle[:, 0] - x, obstacle[:, 2] - z) < 0.35).any():
                continue
            out.append((np.hypot(x, z), x, z))
    out.sort()
    views = []
    for _, x, z in out:
        for yaw in YAWS:
            views.append((np.array([x, 0.0, z]), forward_yaw + np.radians(yaw)))
    return views[:MAX_VIEWS]


def project_points(cloud, R_cw, t_cw, w, f, max_r=12):
    """Proiezione in avanti con z-buffer: dischi di raggio 0,75 × impronta (in pixel della vista).
    Restituisce colore, profondità (0 = scoperto), indice dello splat."""
    pc = (cloud['pos'] - t_cw) @ R_cw.T
    zc = -pc[:, 2]
    ok = np.flatnonzero(zc > 0.05)
    pc = pc[ok]; zc = zc[ok]
    u = f * pc[:, 0] / zc + w / 2; v = -f * pc[:, 1] / zc + w / 2
    rad = 0.75 * cloud['fp'][ok] * f / zc
    vis = (u > -max_r) & (u < w + max_r) & (v > -max_r) & (v < w + max_r)
    ok = ok[vis]; zc = zc[vis]; u = u[vis]; v = v[vis]; rad = np.minimum(rad[vis], max_r)
    ui = np.floor(u).astype(int); vi = np.floor(v).astype(int)
    R = int(np.ceil(rad.max())) if len(rad) else 0
    pix_l, dep_l, id_l = [], [], []
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            px = ui + dx; py = vi + dy
            d2 = (px + 0.5 - u) ** 2 + (py + 0.5 - v) ** 2
            sel = (d2 <= np.maximum(rad, 0.5) ** 2) & (px >= 0) & (px < w) & (py >= 0) & (py < w)
            pix_l.append(py[sel] * w + px[sel]); dep_l.append(zc[sel]); id_l.append(ok[sel])
    pix = np.concatenate(pix_l); dep = np.concatenate(dep_l); ids = np.concatenate(id_l)
    if len(pix) == 0:
        return np.zeros((w, w, 3)), np.zeros((w, w)), np.full((w, w), -1)
    order = np.lexsort((dep, pix))
    pix, dep, ids = pix[order], dep[order], ids[order]
    first = np.r_[True, pix[1:] != pix[:-1]]
    depth = np.zeros(w * w); idx = np.full(w * w, -1)
    depth[pix[first]] = dep[first]; idx[pix[first]] = ids[first]
    color = np.zeros((w * w, 3))
    color[idx >= 0] = cloud['col'][idx[idx >= 0]]
    color, depth = close_pinholes(color.reshape(w, w, 3), depth.reshape(w, w))
    return color, depth, idx.reshape(w, w)


def close_pinholes(color, depth, iterations=2):
    """Chiude le fessure: un pixel scoperto con almeno 5 vicini (su 8) coperti prende il vicino più vicino."""
    for _ in range(iterations):
        cov = depth > 0
        count = sum(np.roll(np.roll(cov, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
        target = ~cov & (count >= 5)
        if not target.any():
            break
        best = np.full(depth.shape, np.inf); bc = np.zeros_like(color)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not (dy or dx):
                    continue
                nd = np.roll(np.roll(depth, dy, 0), dx, 1); nc = np.roll(np.roll(color, dy, 0), dx, 1)
                better = (nd > 0) & (nd < best)
                best = np.where(better, nd, best); bc = np.where(better[..., None], nc, bc)
        depth = np.where(target, best, depth); color = np.where(target[..., None], bc, color)
    return color, depth


def view_pose(position, yaw):
    """Camera della vista nel mondo livellato: (R_cw, t) con R_cw = camera <- mondo."""
    R_wc = rot_y(yaw)
    return R_wc.T, position


def classify_holes(depth, R_cw, t_cw, to_photo, w, f):
    """Buchi = componenti 4-connesse scoperte. CHIUSO se ≥ 70% del contorno tocca pixel noti
    (il bordo dell'immagine conta come non noto) e i pixel del buco, con la profondità push-pull
    dell'intorno, cadono nella foto originale (tolleranza 1%)."""
    covered = depth > 0
    labels, count = ndimage.label(~covered)
    if count == 0:
        return labels, np.zeros(1, bool)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    tiny = sizes < MIN_HOLE * w * w
    tiny[0] = False
    labels = np.where(tiny[labels], 0, labels)
    covered = covered | (labels == 0)   # le fessure minuscole contano come coperte
    disp = np.where(covered, 1 / np.maximum(depth, 1e-6), 0)
    disp_full = push_pull(disp, covered.astype(float))
    zfill = 1 / np.maximum(disp_full, 1e-6)
    known = np.zeros(count + 1); border = np.zeros(count + 1)
    for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
        lab = labels
        nb_cov = np.roll(covered, shift, axis)
        edge = np.zeros_like(covered)
        if axis == 0:
            edge[0 if shift == 1 else -1, :] = True
        else:
            edge[:, 0 if shift == 1 else -1] = True
        hole = lab > 0
        np.add.at(known, lab[hole & ~edge & nb_cov], 1)
        np.add.at(border, lab[hole & edge], 1)
    ratio = known / np.maximum(known + border, 1)
    # fuori dalla foto?
    ys, xs = np.mgrid[0:w, 0:w]
    pc = np.stack([(xs + 0.5 - w / 2) / f * zfill, -(ys + 0.5 - w / 2) / f * zfill, -zfill], -1)
    pw = pc @ R_cw + t_cw                         # mondo
    inside = to_photo(pw.reshape(-1, 3)).reshape(w, w)
    outside = np.zeros(count + 1); sizes = np.zeros(count + 1)
    np.add.at(outside, labels[labels > 0], (~inside)[labels > 0])
    np.add.at(sizes, labels[labels > 0], 1)
    closed = (ratio >= CLOSED_RATIO) & (outside <= OUTSIDE_TOLERANCE * np.maximum(sizes, 1))
    closed[0] = False
    return labels, closed


def voxel_key(p, fp):
    base = 0.002
    level = np.maximum(0, np.ceil(np.log2(np.maximum(fp, base) / base))).astype(int)
    size = base * (2.0 ** level)
    return level, np.floor(p / size[:, None]).astype(np.int64)


class VoxelSet:
    """Voxel anti-doppioni a più livelli (SceneFusion): una cella occupata a un livello più
    grosso blocca anche i punti più fini che ci cadono dentro."""
    def __init__(self):
        self.cells = set()

    def insert(self, p, fp, check_only=False):
        level, key = voxel_key(p, fp)
        ok = np.ones(len(p), bool)
        for i in range(len(p)):
            L = level[i]
            for up in range(L, 20):
                k = (up,) + tuple(np.floor(p[i] / (0.002 * 2.0 ** up)).astype(np.int64))
                if k in self.cells:
                    ok[i] = False
                    break
            if ok[i] and not check_only:
                self.cells.add((L,) + tuple(key[i]))
        return ok

    def insert_all(self, p, fp):
        level, key = voxel_key(p, fp)
        for L, k in zip(level, map(tuple, key)):
            self.cells.add((L,) + k)


def create_world(cloud, z_full, f_photo, floor, inpainter, rng, true_pose):
    """Parte B. cloud nel mondo livellato (camera della foto all'origine). Restituisce statistiche."""
    n, d, inlier = floor
    level = true_pose['level']              # mondo livellato <- camera della foto
    cam_height = d
    photo_fwd = level @ np.array([0, 0, -1.0])
    forward_yaw = np.arctan2(-photo_fwd[0], -photo_fwd[2])
    zone = walk_zone(cloud['pos'], cloud['floor'])
    views = viewpoints(zone, cloud['pos'], cam_height, forward_yaw)

    # profondità massima della foto in finestre di raggio 0…8 px
    zmax_r = [z_full] + [ndimage.maximum_filter(z_full, size=2 * r + 1) for r in range(1, 9)]

    def to_photo(pw):
        pc = pw @ level                          # camera della foto <- mondo (level è ortogonale)
        zc = -pc[:, 2]
        u = f_photo * pc[:, 0] / np.maximum(zc, 1e-6) + W / 2
        v = -f_photo * pc[:, 1] / np.maximum(zc, 1e-6) + H / 2
        return (zc > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)

    voxels = VoxelSet()
    voxels.insert_all(cloud['pos'], cloud['fp'])
    stats = dict(views=len(views), discarded=0, closed=0, filled=0, fog=[], zone=len(zone) * CELL * CELL)
    for vi_, (pos, yaw) in enumerate(views):
        R_cw, t_cw = view_pose(pos, yaw)
        color, depth, _ = project_points(cloud, R_cw, t_cw, VW, VF)
        labels, closed = classify_holes(depth, R_cw, t_cw, to_photo, VW, VF)
        hole = closed[labels]
        open_px = (labels > 0) & ~hole
        stats['fog'].append(open_px.mean())
        stats['closed'] += hole.sum()
        if not hole.any():
            continue
        # colori
        truth_R = true_pose['R_world_level'] @ R_cw.T            # mondo vero <- camera della vista
        truth_t = true_pose['t'](pos)
        oracle_col, oracle_z, _, _ = render_truth(truth_t, truth_R, VW, VW, VF)
        known = depth > 0
        model_mask = ndimage.binary_dilation(hole, iterations=3)
        if inpainter == 'oracle':
            raw = oracle_col
        else:
            raw = push_pull(np.where(known[..., None], color, 0), known.astype(float))
        filled = np.where(model_mask[..., None], raw, color)
        # guadagno e offset per canale sull'anello noto
        ring = model_mask & ~hole & known
        if ring.sum() >= 20:
            for ch in range(3):
                s, o, _, _ = robust_affine(raw[..., ch][ring], color[..., ch][ring])
                if s > 0:
                    filled[..., ch] = np.where(hole, np.clip(s * raw[..., ch] + o, 0, 1), filled[..., ch])
        # profondità: "Depth Anything" della vista (scena vera vista da lì, distorta) su due fasce
        # alte 3/4 della vista (in alto e in basso; nell'app 512×384, l'ingresso di Depth Anything),
        # ognuna allineata a parte; nella sovrapposizione vale la fascia in cui il pixel è più centrale.
        disp_true = 1 / np.maximum(oracle_z, 1e-6)
        zfill = np.zeros((VW, VW))
        bh = VW * 3 // 4
        any_band = False
        for b0 in (0, VW - bh):
            a = rng.uniform(0.8, 1.2); b = rng.uniform(-0.2, 0.2) * np.median(disp_true)
            est = (a * disp_true + b) * (1 + 0.03 * rng.standard_normal(disp_true.shape))
            band = np.zeros((VW, VW), bool)
            # righe di competenza: metà superiore per la fascia alta, inferiore per la bassa
            if b0 == 0:
                band[:VW // 2] = True
            else:
                band[VW // 2:] = True
            fit_band = np.zeros((VW, VW), bool); fit_band[b0:b0 + bh] = True
            sel = known & fit_band & ~model_mask
            s, o, used, res = robust_affine(est[sel], 1 / depth[sel])
            if used < MIN_KNOWN or res > MAX_RESIDUAL or s <= 0:
                continue
            any_band = True
            ring_wide = ndimage.binary_dilation(hole, iterations=4) & ~hole & known & fit_band
            hl, ncomp = ndimage.label(hole & band)
            for comp in range(1, ncomp + 1):
                m = hl == comp
                r = ring_wide & ndimage.binary_dilation(m, iterations=4)
                so = o
                if r.sum() >= MIN_RING:
                    s2, o2, used2, res2 = robust_affine(est[r], 1 / depth[r], fixed_scale=s)
                    if used2 >= MIN_RING and res2 <= MAX_RESIDUAL:
                        so = o2
                disp = s * est[m] + so
                zfill[m] = np.where(disp > 1e-6, 1 / np.maximum(disp, 1e-6), 0)
        if not any_band:
            stats['discarded'] += 1
            continue
        lift = hole & (zfill > 0)
        stats['filled'] += lift.sum()
        ys, xs = np.nonzero(lift)
        zl = zfill[ys, xs]
        pc = np.stack([(xs + 0.5 - VW / 2) / VF * zl, -(ys + 0.5 - VW / 2) / VF * zl, -zl], -1)
        pw = pc @ R_cw + t_cw
        # dentro la foto e dietro le superfici viste dalla foto sotto il disco (raggio = sigma)
        pcam = pw @ level
        zc = -pcam[:, 2]
        u = (F * pcam[:, 0] / np.maximum(zc, 1e-6) + W / 2); v = (-F * pcam[:, 1] / np.maximum(zc, 1e-6) + H / 2)
        inside = (zc > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ui = np.clip(u.astype(int), 0, W - 1); vi = np.clip(v.astype(int), 0, H - 1)
        sigma_px = DISC_RADIUS * (zl / VF) * F / np.maximum(zc, 1e-6)
        rad = np.clip(np.ceil(sigma_px), 1, len(zmax_r) - 1).astype(int)
        zmax_here = np.array([zmax_r[r_][vi_k, ui_k] for r_, vi_k, ui_k in zip(rad, vi, ui)]) if len(rad) else np.zeros(0)
        # fino al 5% davanti: spinto indietro lungo il raggio della foto (1% dietro), così dalla foto
        # resta nascosto; oltre, scartato
        behind = inside & (zc >= 0.95 * zmax_here)
        push = np.where(behind, np.maximum(1.0, 1.01 * zmax_here / np.maximum(zc, 1e-6)), 1.0)
        pw = (pcam * push[:, None]) @ level.T
        zc = zc * push
        fp = zl / VF
        vox = voxels.insert(pw, fp, check_only=True)
        keep = behind & vox
        voxels.insert(pw[keep], fp[keep])
        stats.setdefault('diag', np.zeros(4))
        stats['diag'] += [hole.sum() - lift.sum(), (~inside).sum(), (inside & ~behind).sum(), (behind & ~vox).sum()]
        new_cov = np.zeros((keep.sum(), 3, 3))
        r = DISC_RADIUS * fp[keep]
        # disco rivolto alla vista che l'ha generato
        local = np.zeros((keep.sum(), 3, 3))
        local[:, 0, 0] = r ** 2; local[:, 1, 1] = r ** 2; local[:, 2, 2] = (0.3 * r) ** 2
        Rw = R_cw.T
        new_cov = Rw[None] @ local @ Rw.T[None]
        cloud['pos'] = np.concatenate([cloud['pos'], pw[keep]])
        cloud['col'] = np.concatenate([cloud['col'], filled[ys, xs][keep]])
        cloud['cov'] = np.concatenate([cloud['cov'], new_cov])
        cloud['fp'] = np.concatenate([cloud['fp'], fp[keep]])
        cloud['gen'] = np.concatenate([cloud['gen'], np.ones(keep.sum(), bool)])
        cloud['floor'] = np.concatenate([cloud['floor'], np.zeros(keep.sum(), bool)])
    return zone, views, stats, to_photo


def run(inpainter, show_v14=False):
    t0 = time.time()
    rng = np.random.default_rng(7)
    rgb, z_true, n_true, mat_true = render_truth(CAM_POS, R_WC, W, H, F, sub=3)
    low, (a_d, b_d) = fake_depth_anything(z_true, rng)
    report = {}
    fog = fog_color(rgb)

    def part_a(guided, snap_r, skins, v16=False):
        disp = guided_disparity(low, rgb, guided)
        z = 1 / np.maximum(disp, 1e-4)
        if v16:
            import landscape_test as lt
            ex, ey = lt.depth_edges(z)
            z = lt.snap_edges_v16(z, ex, ey)
        else:
            z = snap_edges(z, radius=snap_r)
        p = unproject(z, F)
        floor = floor_plane(p, np.ones_like(z, bool), rng=np.random.default_rng(3))
        if v16:
            cloud, z = build_cloud_v16(rgb, z, F, floor)
        else:
            cloud = build_cloud(rgb, z, F, floor, remove_skins=skins)
        return z, floor, cloud

    if show_v14:
        z14, floor14, c14 = part_a(False, 1, False)
        c14v = dict(c14)
        r = 0.7 * c14['fp']
        cov = np.zeros((len(r), 3, 3)); cov[:, 0, 0] = r ** 2; cov[:, 1, 1] = r ** 2; cov[:, 2, 2] = (0.3 * r) ** 2
        c14v['cov'] = cov
        img, _ = render_ewa(c14v, np.eye(3), np.zeros(3), W, H, F, bg=fog)
        sk = (c14['skin'] & c14['keep']).sum()
        print(f"v14 (bilineare, aggancio 3×3, nessuno scarto, raggio 0,7): PSNR {psnr(img, rgb):.2f} dB, "
              f"splat a pelle {sk} su {c14['keep'].sum()} ({100 * sk / c14['keep'].sum():.1f}%)")

    if show_v14:
        z15, floor15, c15 = part_a(True, SNAP_RADIUS, True)
        img, _ = render_ewa(c15, np.eye(3), np.zeros(3), W, H, F, bg=fog)
        print(f"v15 (pelle per angolo e salto, dischi rivolti alla camera): splat {c15['keep'].sum()}, "
              f"scartati {c15['skin'].sum()} ({100 * c15['skin'].mean():.1f}%), PSNR dal punto di scatto {psnr(img, rgb):.2f} dB")
    z, floor, cloud = part_a(True, SNAP_RADIUS, True, v16=True)
    assert floor is not None, "pavimento non trovato"
    n, d, inlier = floor
    tilt = np.degrees(np.arccos(n @ (R_WC.T @ np.array([0, 1, 0.0]))))
    print(f"Pavimento: altezza camera {d:.3f} m (vera {CAM_POS[1]:.2f}), errore normale {tilt:.2f}°, "
          f"inlier {inlier.mean() * 100:.1f}%")
    # v16: gli splat quasi paralleli al raggio restano, ma stesi sul piano tangente (non rivolti alla camera)
    remaining = np.zeros(1, bool)
    grazing = (cloud['angle'] > SKIN_ANGLE) & ~inlier & cloud['keep']
    print(f"Parte A (v16): splat {cloud['keep'].sum()} su {W * H}, scartati sui salti {cloud['skin'].sum()} "
          f"({100 * cloud['skin'].mean():.1f}%), a pelle rivolti alla camera 0, quasi paralleli al raggio "
          f"stesi sul piano tangente {grazing.sum()}")
    report['skins_left'] = int(remaining.sum())

    for k in (0.5, 0.6, 0.65, 0.7):
        c = dict(cloud)
        c['cov'] = cloud['cov'] * (k / DISC_RADIUS) ** 2
        img, _ = render_ewa(c, np.eye(3), np.zeros(3), W, H, F, bg=fog)
        print(f"  raggio {k:.2f} × impronta: PSNR dal punto di scatto {psnr(img, rgb):.2f} dB (prima di Crea mondo)")

    # livellamento: mondo <- camera, con la normale del pavimento su +y
    up = np.array([0, 1.0, 0])
    axis = np.cross(n, up); s_ = np.linalg.norm(axis); c_ = n @ up
    if s_ < 1e-9:
        level = np.eye(3)
    else:
        k_ = axis / s_
        K = np.array([[0, -k_[2], k_[1]], [k_[2], 0, -k_[0]], [-k_[1], k_[0], 0]])
        level = np.eye(3) + s_ * K + (1 - c_) * K @ K
    world = dict(pos=cloud['pos'] @ level.T, col=cloud['col'], fp=cloud['fp'], gen=cloud['gen'].copy(),
                 cov=level[None] @ cloud['cov'] @ level.T[None], floor=inlier[cloud['keep']])
    world0 = {k: v.copy() for k, v in world.items()}
    true_pose = dict(level=level, R_world_level=R_WC @ level.T, t=lambda p: CAM_POS + R_WC @ (level.T @ p))

    t1 = time.time()
    zone, views, stats, to_photo = create_world(world, z, F, floor, inpainter, rng, true_pose)
    print(f"Crea mondo ({inpainter}): zona {stats['zone']:.1f} m², viste {stats['views']} "
          f"({stats['discarded']} scartate), buchi chiusi {stats['closed']} px, riempiti {stats['filled']} px "
          f"({100 * stats['filled'] / max(stats['closed'], 1):.0f}%), nebbia {100 * np.mean(stats['fog']):.1f}% "
          f"delle direzioni, splat generati {world['gen'].sum()}, {time.time() - t1:.0f} s")

    # 1) PSNR dal punto di scatto (mondo livellato -> camera della foto)
    img, _ = render_ewa(world, level.T, np.zeros(3), W, H, F, bg=fog)
    report['psnr'] = psnr(img, rgb)
    print("  diag: fuori fascia %d, fuori foto %d, davanti alla foto %d, doppioni %d" % tuple(stats['diag']))
    print(f"  PSNR dal punto di scatto: {report['psnr']:.2f} dB (soglia 30)")

    # 2) 50 posizioni casuali nella zona: pixel vuoti nei buchi chiusi
    cells = list(zone)
    hole_before, hole_after = [], []
    prng = np.random.default_rng(11)
    tried = 0
    obstacle_h = world0['pos'][:, 1] + d
    obstacle = world0['pos'][(obstacle_h > 0.15) & (obstacle_h < d + 0.3)]
    forward_yaw = np.arctan2(-(level @ [0, 0, -1.0])[0], -(level @ [0, 0, -1.0])[2])
    while len(hole_after) < 50 and tried < 5000:
        tried += 1
        c = cells[prng.integers(len(cells))]
        x = (c[0] + prng.random()) * CELL; zz = (c[1] + prng.random()) * CELL
        if (np.hypot(obstacle[:, 0] - x, obstacle[:, 2] - zz) < 0.35).any():
            continue
        yaw = forward_yaw + np.radians(prng.uniform(-35, 35))
        R_cw, t_cw = view_pose(np.array([x, 0, zz]), yaw)
        for cl, acc in ((world0, hole_before), (world, hole_after)):
            _, dep, _ = project_points(cl, R_cw, t_cw, VW, VF)
            lab, closed = classify_holes(dep, R_cw, t_cw, to_photo, VW, VF)
            acc.append(closed[lab].mean())
            if cl is world:
                sizes = np.bincount(lab.ravel())
                for c_ in np.flatnonzero(closed):
                    DIAG.append((sizes[c_], tried))
    report['closed_holes'] = float(np.mean(hole_after))
    print(f"  50 posizioni nella zona: pixel nei buchi chiusi {100 * np.mean(hole_before):.2f}% prima -> "
          f"{100 * np.mean(hole_after):.2f}% dopo (p90 {100 * np.percentile(hole_after, 90):.2f}%, soglia 1%)")

    # 3) profondità delle zone generate: lungo il raggio della foto, superficie vera distorta più vicina
    gen = world['gen']
    pg = world['pos'][gen] @ level            # camera della foto
    zg = -pg[:, 2]
    dirs = pg / zg[:, None]                    # z = −1
    dw = dirs @ R_WC.T
    best = np.full(len(zg), np.inf)
    o = np.broadcast_to(CAM_POS, dw.shape).copy(); tt = np.zeros(len(zg))
    for layer in range(4):
        t, _, _ = raycast(o, dw)
        tt = tt + t
        z_layer = 1 / (a_d / tt + b_d)         # stessa distorsione della foto
        best = np.minimum(best, np.abs(zg - z_layer) / z_layer)
        o = o + dw * (t[:, None] + 1e-3); tt = tt + 1e-3
    report['depth_err'] = float(np.mean(best)) if len(best) else 0.0
    print(f"  errore di profondità delle zone generate: medio {100 * report['depth_err']:.2f}%, "
          f"mediano {100 * np.median(best):.2f}% (soglia 5%)")

    # 4) nessuna invenzione fuori dalla foto
    out = (~to_photo(world['pos'][gen])).sum()
    report['outside'] = int(out)
    print(f"  splat generati fuori dalla foto: {out} su {gen.sum()}")
    print(f"  tempo totale {time.time() - t0:.0f} s")
    return report


if __name__ == "__main__":
    ok = True
    r = run('oracle', show_v14=True)
    ok &= r['psnr'] >= 30 and r['skins_left'] == 0 and r['closed_holes'] < 0.01 and r['depth_err'] < 0.05 and r['outside'] == 0
    print("Oracolo:", "OK" if ok else "NON OK")
    r2 = run('pushpull')
    print("Push-pull: PSNR %.2f dB, buchi chiusi %.2f%%, errore profondità %.2f%%" % (
        r2['psnr'], 100 * r2['closed_holes'], 100 * r2['depth_err']))
    sys.exit(0 if ok else 1)
