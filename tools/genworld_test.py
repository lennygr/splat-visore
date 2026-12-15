"""Prova (fuori dall'app) della v17: "Genera mondo" (WorldGenerator in Swift, stessi nomi e parametri).

Da UNA foto (60–65°) un mondo a 360°: prima il panorama, poi il 3D (idea di PanoDreamer, reimplementata):
  0. foto 3D come la v16 (profondità, strato vicino, strato lontano), mondo livellato dal pavimento;
  1. panorama colore equirettangolare (app 3072×1536, qui 768×384: stessi px/° dei tasselli):
     tasselli prospettici (app 512×512, qui 128×128) con FOV 60° nell'ordine di `tile_plan`
     (orizzonte ±30°…±150° alternando, poi 180°; anello a +45° e zenit; anello a −45° e nadir);
     ogni tassello: riproiezione del panorama, maschera = ignoti allargati di 3 px, inpainter
     (oracolo = scena vera, oppure push-pull; nell'app Moebius con pasteBack e seme = seme + indice),
     guadagno e offset per canale sull'anello noto, poi riproiezione nel panorama dei soli ignoti
     più la fascia della maschera (raccordo), con peso decrescente dal centro del tassello;
     con meno del 40% di noto si inserisce prima un tassello a metà strada (passo spezzato);
  2. panorama profondità: "Depth Anything" (verità distorta: scala/offset ±20%, rumore 3%) sugli stessi
     tasselli in due fasce (alta e bassa, 3/4 dell'altezza), allineato in disparità ai pixel già noti
     (foto, poi tasselli precedenti) con robust_affine della v14; fusione sfumata in disparità; alla
     chiusura del giro (180°) offset diversi a sinistra e a destra, raccordati lungo il tassello;
     cielo e oltre farThreshold -> strato lontano (360°); Interno: profondità entro il range (6 m);
  3. splat: la regione della foto tiene i suoi splat; il resto del panorama diventa splat dal centro
     (dischi tangenti della v16, una colonna ogni round(1/cos(pitch)) per non infittire ai poli),
     strato lontano a 450 m; tutti "generati";
  4. camminata: WorldBuilder sulla scena a 360° (zona dal pavimento entro 1,5 m, passo 0,75 m,
     6 viste ogni 60°, solo buchi chiusi; sollevamento dietro la superficie del panorama).
Accettazione: a) copertura dopo la fase 1 ≥ 99,5%; b) cuciture ≤ 1,2× (oracolo); c) errore mediano di
profondità dei generati < 8%, salto alla chiusura < 5%; d) PSNR dal punto di scatto ≥ 30 dB;
e) dal centro 0 direzioni nere; f) camminata: pixel vuoti nei buchi chiusi < 1% su 50 posizioni.

Uso:  python tools/genworld_test.py
"""
import sys
import time
import numpy as np
from scipy import ndimage

import world_test as wt
import landscape_test as lt

# ---------------------------------------------------------------- parametri (uguali in Swift)
PANO_W, PANO_H = 768, 384        # app: 3072×1536 (8,5 px/°); qui 2,13 px/° come i tasselli da 128
TILE = 128                       # app: 512
TILE_FOV = 60.0
MIN_TILE_KNOWN = 0.40            # noto minimo nel tassello, altrimenti passo spezzato
MAX_SPLIT = 3
MASK_GROW = 3                    # maschera allargata (px del tassello)
CENTER_FLOOR = 0.1               # peso al bordo del tassello (1 al centro)
FAR_CELL = 2                     # strato lontano generato: una cella ogni 2×2 pixel del panorama
FAR_RADIUS = lt.EXT_RADIUS       # 450 m
WALK_YAWS = (0.0, 60.0, 120.0, 180.0, 240.0, 300.0)
ROAM = {'look': 0.0, 'steps': 1.5, 'walk': None}   # "Quanto in giro": raggio della zona (m)
ROAM_CAP = {'indoor': None, 'outdoor': 10.0, 'landscape': 5.0}
CLOSE_GAP = 15.0                 # gradi: i tasselli di un anello non scrivono oltre |yaw| 165°,
                                 # così l'ultimo (180°) chiude il giro vedendo entrambi i lati
MOEBIUS_SECONDS = 10.0           # stima per chiamata se non c'è ancora una misura

DISC = wt.DISC_RADIUS
TF = TILE / 2 / np.tan(np.radians(TILE_FOV / 2))
W, H = 400, 300
HFOV = 65.0
F = W / 2 / np.tan(np.radians(HFOV / 2))


# ---------------------------------------------------------------- scene vere
def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def boxes_hit(o, d, boxes, t, mat, normal):
    n = len(d)
    with np.errstate(divide="ignore", invalid="ignore"):
        for lo_s, hi_s, m in boxes:
            lo_s = np.array(lo_s, float); hi_s = np.array(hi_s, float)
            t1 = (lo_s - o) / d; t2 = (hi_s - o) / d
            t1 = np.where(np.isnan(t1), -np.inf, t1); t2 = np.where(np.isnan(t2), np.inf, t2)
            tn = np.minimum(t1, t2); tf = np.maximum(t1, t2)
            ax = np.argmax(tn, 1)
            tnear = tn[np.arange(n), ax]; tfar = tf.min(1)
            hit = (tnear <= tfar) & (tnear > 1e-6) & (tnear < t)
            t = np.where(hit, tnear, t)
            mat = np.where(hit, m, mat)
            nn = np.zeros((n, 3)); nn[np.arange(n), ax] = -np.sign(d[np.arange(n), ax])
            normal = np.where(hit[:, None], nn, normal)
    return t, mat, normal


class Room:
    """Stanza 5×4×2,7 m, pareti a trame diverse, un tavolo (davanti) e un armadio (alle spalle)."""
    name = 'indoor'
    lo = np.array([-2.5, 0.0, -2.0]); hi = np.array([2.5, 2.7, 2.0])
    solids = [((-0.9, 0.72, -1.45), (0.3, 0.76, -0.75), 6),
              ((-0.86, 0.0, -1.41), (-0.80, 0.72, -1.35), 7), ((0.20, 0.0, -1.41), (0.26, 0.72, -1.35), 7),
              ((-0.86, 0.0, -0.85), (-0.80, 0.72, -0.79), 7), ((0.20, 0.0, -0.85), (0.26, 0.72, -0.79), 7),
              ((1.85, 0.0, 0.5), (2.5, 1.9, 1.6), 8)]                     # armadio
    cam = np.array([0.3, 1.5, 0.3])
    pitch, roll = -8.0, 2.0

    def trace(self, o, d):
        n = len(d)
        o = np.broadcast_to(o, d.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(d > 0, (self.hi - o) / d, (self.lo - o) / d)
            tx = np.where(np.isfinite(tx), tx, np.inf)
            ax = np.argmin(tx, 1)
            t = tx[np.arange(n), ax]
            normal = np.zeros((n, 3)); normal[np.arange(n), ax] = -np.sign(d[np.arange(n), ax])
            mat = np.where(ax == 1, np.where(d[:, 1] < 0, 0, 5),
                           np.where(ax == 0, np.where(d[:, 0] < 0, 1, 2), np.where(d[:, 2] < 0, 3, 4)))
        t, mat, normal = boxes_hit(o, d, self.solids, t, mat, normal)
        p = o + d * t[:, None]
        return t, wt.texture(mat, p, normal), np.zeros(n, int)


class Outdoor:
    """Prato e strada, edifici a 20–60 m tutt'attorno, cielo con nuvole."""
    name = 'outdoor'
    cam = np.array([0.0, 1.6, 0.0])
    pitch, roll = 3.0, 0.0

    def __init__(self):
        rng = np.random.default_rng(4)
        self.blds = []
        for k in range(11):
            a = np.radians(k * 360 / 11 + rng.uniform(-8, 8))
            dist = rng.uniform(20, 60); wdt = rng.uniform(8, 18); hgt = rng.uniform(6, 24)
            c = np.array([-np.sin(a) * dist, 0, -np.cos(a) * dist])
            self.blds.append(((c[0] - wdt / 2, 0.0, c[2] - wdt / 2), (c[0] + wdt / 2, hgt, c[2] + wdt / 2), 10 + k % 3))

    def trace(self, o, d):
        n = len(d)
        o = np.broadcast_to(o, d.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            tg = np.where(d[:, 1] < -1e-9, -o[:, 1] / d[:, 1], np.inf)
        mat = np.where(np.isfinite(tg), 0, -1)
        normal = np.tile([0, 1.0, 0], (n, 1))
        t, mat, normal = boxes_hit(o, d, self.blds, tg, mat, normal)
        p = o + d * np.where(np.isfinite(t), t, 0)[:, None]
        col = np.zeros((n, 3))
        tau = 2 * np.pi
        g = mat == 0
        road = np.abs(p[:, 0] - 0.4 * p[:, 2] - 3) < 3
        s = 0.8 + 0.12 * np.sin(tau * p[:, 0] / 3.1) * np.sin(tau * p[:, 2] / 4.3) + 0.06 * np.sin(tau * (p[:, 0] + p[:, 2]) / 1.7)
        col[g] = np.where(road[g, None], np.array([0.42, 0.42, 0.45]) * s[g, None],
                          np.array([0.35, 0.55, 0.25]) * s[g, None])
        b = mat >= 10
        ax = np.argmax(np.abs(normal), 1)
        u = np.where(ax == 0, p[:, 2], p[:, 0])
        win = (np.sin(tau * u / 3.0) > 0.3) & (np.sin(tau * p[:, 1] / 3.0) > 0.2)
        base = np.array([[0.75, 0.65, 0.55], [0.6, 0.62, 0.68], [0.82, 0.78, 0.7]])[np.clip(mat - 10, 0, 2)]
        col[b] = np.where(win[b, None], np.array([0.25, 0.3, 0.38]), base[b])
        sky = mat < 0
        el = np.arcsin(np.clip(d[:, 1] / np.linalg.norm(d, axis=1), -1, 1))
        az = np.arctan2(d[:, 0], -d[:, 2])
        cloud = np.clip(np.sin(3 * az + 2 * np.sin(5 * el)) * np.sin(4 * el + 1.3 * np.cos(2 * az)), 0, 1) ** 2
        k = np.clip(el / (np.pi / 2), 0, 1)[:, None]
        skyc = (1 - k) * np.array([0.78, 0.85, 0.93]) + k * np.array([0.32, 0.52, 0.85])
        col[sky] = (skyc + cloud[:, None] * (np.array([0.95, 0.95, 0.97]) - skyc))[sky]
        cls = np.where(sky, 1, 0)
        return t, np.clip(col, 0, 1), cls


def render_scene(scene, R, w, h, f, sub=2):
    """Colore (media sub×sub) e profondità planare (campione centrale) di una camera (mondo vero <- camera R)."""
    d = wt.camera_rays(w, h, f, R, sub)
    t, col, cls = scene.trace(scene.cam, d)
    col = col.reshape(h, sub, w, sub, 3).mean((1, 3))
    z = t.reshape(h, sub, w, sub)[:, sub // 2, :, sub // 2]
    cls = cls.reshape(h, sub, w, sub)[:, sub // 2, :, sub // 2]
    return col, z, cls


# ---------------------------------------------------------------- panorama
def pano_direction(x, y):
    """Pixel (x, y) del panorama -> direzione (mondo livellato). x cresce verso destra (yaw scende)."""
    yaw = (0.5 - (x + 0.5) / PANO_W) * 2 * np.pi
    pitch = (0.5 - (y + 0.5) / PANO_H) * np.pi
    return lt.direction(yaw, pitch)


def pano_coords(d):
    """Direzione -> coordinate continue (x, y) del panorama."""
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    yaw = np.arctan2(-d[..., 0], -d[..., 2])
    pitch = np.arcsin(np.clip(d[..., 1], -1, 1))
    return (0.5 - yaw / (2 * np.pi)) * PANO_W - 0.5, (0.5 - pitch / np.pi) * PANO_H - 0.5


PYS, PXS = np.mgrid[0:PANO_H, 0:PANO_W]
PANO_DIRS = pano_direction(PXS, PYS)


def sample_pano(img, valid, x, y):
    """Bilineare con giro in x; solo i vicini validi (pesi rinormalizzati). Restituisce valore e
    'tutti e 4 i vicini validi'."""
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    tx = x - x0; ty = y - y0
    acc = 0; wsum = 0; allv = np.ones(x.shape, bool)
    for dy, wy in ((0, 1 - ty), (1, ty)):
        for dx, wx in ((0, 1 - tx), (1, tx)):
            xx = (x0 + dx) % PANO_W; yy = np.clip(y0 + dy, 0, PANO_H - 1)
            v = valid[yy, xx]
            wgt = wx * wy * v
            val = img[yy, xx]
            acc = acc + (wgt[..., None] * val if val.ndim > wgt.ndim else wgt * val)
            wsum = wsum + wgt
            allv &= v | (wx * wy < 1e-6)
    out = acc / np.maximum(wsum, 1e-9)[..., None] if np.ndim(acc) > np.ndim(wsum) else acc / np.maximum(wsum, 1e-9)
    return out, allv


def tile_plan():
    """Ordine dei tasselli (yaw, pitch in gradi): orizzonte ±30…±150 alternando destra e sinistra,
    poi 180 (chiude il giro); anello a +45° ogni 45° e zenit; anello a −45° e nadir."""
    plan = []
    for k in range(1, 6):
        plan += [(-30.0 * k, 0.0), (30.0 * k, 0.0)]
    plan.append((180.0, 0.0))
    for pitch in (45.0, -45.0):
        for yaw in (0, -45, 45, -90, 90, -135, 135, 180):
            plan.append((float(yaw), pitch))
        plan.append((0.0, 90.0 if pitch > 0 else -90.0))
    return plan


def is_closing(yaw):
    return abs(abs(yaw) - 180) < 1e-6


def is_pole(pitch):
    return abs(pitch) > 89


PANO_YAW = (0.5 - (PXS + 0.5) / PANO_W) * 360.0


def write_limit(yaw, pitch):
    """Pixel del panorama che il tassello può scrivere: oltre |yaw| 165° solo il tassello di chiusura (180°)
    e i poli; così il giro si chiude con un tassello che vede entrambi i lati."""
    if is_closing(yaw) or is_pole(pitch):
        return None
    return np.abs(PANO_YAW) <= 180 - CLOSE_GAP


def tile_rotation(yaw, pitch):
    """Mondo livellato <- tassello (yaw positivo = a sinistra)."""
    return wt.rot_y(np.radians(yaw)) @ wt.rot_x(np.radians(pitch))


def tile_rays(R, n=TILE, f=TF):
    """Raggi (non normalizzati, componente −1 lungo l'asse) dei pixel del tassello, nel mondo livellato."""
    return wt.camera_rays(n, n, f, R).reshape(n, n, 3)


def tile_axis_angle(a, b):
    da = lt.direction(np.radians(a[0]), np.radians(a[1])); db = lt.direction(np.radians(b[0]), np.radians(b[1]))
    return np.degrees(np.arccos(np.clip(da @ db, -1, 1)))


def midpoint(a, b):
    da = lt.direction(np.radians(a[0]), np.radians(a[1])); db = lt.direction(np.radians(b[0]), np.radians(b[1]))
    m = da + db
    m /= np.linalg.norm(m)
    return float(np.degrees(np.arctan2(-m[0], -m[2]))), float(np.degrees(np.arcsin(np.clip(m[1], -1, 1))))


def mask_ramp(model_mask):
    """Dentro la maschera allargata: distanza dal bordo esterno / (MASK_GROW + 1), al massimo 1."""
    dist = ndimage.distance_transform_cdt(model_mask, metric='chessboard')
    return np.clip(dist / (MASK_GROW + 1), 0, 1)


def center_weight(n=TILE):
    ys, xs = np.mgrid[0:n, 0:n]
    r = np.maximum(np.abs(xs + 0.5 - n / 2), np.abs(ys + 0.5 - n / 2)) / (n / 2)
    return 1 - (1 - CENTER_FLOOR) * r ** 2


CENTER_W = center_weight()


def tile_footprint(R):
    """Pixel del panorama dentro il tassello: indici piatti e coordinate (u, v) nel tassello."""
    dl = PANO_DIRS.reshape(-1, 3) @ R          # tassello <- mondo (R ortogonale)
    zc = -dl[:, 2]
    ok = zc > 1e-3
    u = np.full(len(zc), -1.0); v = np.full(len(zc), -1.0)
    u[ok] = TF * dl[ok, 0] / zc[ok] + TILE / 2; v[ok] = -TF * dl[ok, 1] / zc[ok] + TILE / 2
    ok &= (u >= 0) & (u < TILE) & (v >= 0) & (v < TILE)
    idx = np.flatnonzero(ok)
    return idx, u[idx], v[idx]


def bilinear(img, u, v):
    n = img.shape[0]
    fx = np.clip(u - 0.5, 0, n - 1); fy = np.clip(v - 0.5, 0, n - 1)
    x0 = np.floor(fx).astype(int); y0 = np.floor(fy).astype(int)
    x1 = np.minimum(x0 + 1, n - 1); y1 = np.minimum(y0 + 1, n - 1)
    tx = fx - x0; ty = fy - y0
    if img.ndim == 3:
        tx = tx[:, None]; ty = ty[:, None]
    return (img[y0, x0] * (1 - tx) + img[y0, x1] * tx) * (1 - ty) + (img[y1, x0] * (1 - tx) + img[y1, x1] * tx) * ty


# ---------------------------------------------------------------- fase 0: foto -> panorama
def photo_to_pano(rgb, z, far, f, R_level):
    """Foto (camera) nel panorama: colore (media dei pixel della foto che cadono nel pixel del panorama),
    profondità radiale (0 = lontano), maschera dell'inquadratura."""
    h, w = z.shape
    dc = PANO_DIRS.reshape(-1, 3) @ R_level      # camera <- mondo
    zc = -dc[:, 2]
    ok = zc > 1e-3
    u = np.where(ok, f * dc[:, 0] / np.maximum(zc, 1e-9) + w / 2, -1)
    v = np.where(ok, -f * dc[:, 1] / np.maximum(zc, 1e-9) + h / 2, -1)
    frame = ok & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    frame = frame.reshape(PANO_H, PANO_W)
    # colore: media sui pixel della foto (ogni pixel della foto va nel suo pixel del panorama)
    ys, xs = np.mgrid[0:h, 0:w]
    d = np.stack([(xs + 0.5 - w / 2) / f, -(ys + 0.5 - h / 2) / f, -np.ones((h, w))], -1) @ R_level.T
    px, py = pano_coords(d)
    pi = np.clip(np.rint(py).astype(int), 0, PANO_H - 1) * PANO_W + np.rint(px).astype(int) % PANO_W
    cnt = np.bincount(pi.ravel(), minlength=PANO_H * PANO_W)
    col = np.stack([np.bincount(pi.ravel(), weights=rgb[..., c].ravel(), minlength=PANO_H * PANO_W) for c in range(3)], -1)
    col = (col / np.maximum(cnt, 1)[:, None]).reshape(PANO_H, PANO_W, 3)
    # profondità: pixel della foto più vicino al centro del pixel del panorama (niente medie sui salti)
    ui = np.clip(u.astype(int), 0, w - 1); vi = np.clip(v.astype(int), 0, h - 1)
    zp = z[vi, ui]; fp = far[vi, ui]
    norm = np.linalg.norm(dc, axis=1)
    r = np.where(frame.ravel() & ~fp & (zp > 0), zp * norm / np.maximum(zc, 1e-9), 0)
    holes = frame & (cnt.reshape(PANO_H, PANO_W) == 0)
    if holes.any():                                # pixel dell'inquadratura senza campioni: il più vicino
        col[holes] = rgb[vi.reshape(PANO_H, PANO_W)[holes], ui.reshape(PANO_H, PANO_W)[holes]]
    return col, r.reshape(PANO_H, PANO_W), (fp.reshape(PANO_H, PANO_W) & frame), frame


# ---------------------------------------------------------------- fase 1: panorama colore
class Pano:
    def __init__(self, color, frame):
        self.color = color.copy()                         # colore normalizzato
        self.weight = np.where(frame, np.inf, 0.0)        # inf = foto (mai toccata)
        self.frame = frame
        self.owner = np.where(frame, -1, -2)              # -1 foto, -2 ignoto, k = primo tassello

    @property
    def known(self):
        return self.weight > 0


def pano_in_tile(pano_val, valid, R):
    d = tile_rays(R).reshape(-1, 3)
    x, y = pano_coords(d)
    val, allv = sample_pano(pano_val, valid, x, y)
    shp = (TILE, TILE) + pano_val.shape[2:]
    return val.reshape(shp), allv.reshape(TILE, TILE)


def correct_colors(raw, color, hole, model_mask, known):
    """Guadagno e offset per canale sull'anello noto (come WorldBuilder.correctColors)."""
    out = raw.copy()
    ring = model_mask & ~hole & known
    if ring.sum() >= 20:
        for ch in range(3):
            s, o, _, _ = wt.robust_affine(raw[..., ch][ring], color[..., ch][ring])
            if s > 0:
                out[..., ch] = np.clip(s * raw[..., ch] + o, 0, 1)
    return out


def write_tile(pano_val, pano_w, R, tile_val, model_mask, unknown_before, protect, k=None, owner=None, limit=None):
    """Riproiezione nel panorama: ignoti (peso del centro) + fascia della maschera su pixel già
    riempiti da tasselli (peso del centro × rampa). `protect`: mai toccati (foto)."""
    idx, u, v = tile_footprint(R)
    ui = np.clip(u.astype(int), 0, TILE - 1); vi = np.clip(v.astype(int), 0, TILE - 1)
    ramp = mask_ramp(model_mask)
    flat_unknown = unknown_before.ravel()[idx]
    flat_protect = protect.ravel()[idx]
    band = model_mask[vi, ui] & ~flat_unknown
    wc = CENTER_W[vi, ui]
    inside = model_mask[vi, ui]
    wgt = np.where(flat_unknown & inside, wc, np.where(band, wc * ramp[vi, ui], 0))
    sel = (wgt > 0) & ~flat_protect
    if limit is not None:
        sel &= limit.ravel()[idx]
    idx, wgt = idx[sel], wgt[sel]
    val = bilinear(tile_val, u[sel], v[sel])
    pv = pano_val.reshape(-1, *pano_val.shape[2:]); pw = pano_w.reshape(-1)
    old = pw[idx]
    if pv.ndim == 2:
        pv[idx] = (pv[idx] * old[:, None] + val * wgt[:, None]) / (old + wgt)[:, None]
    else:
        pv[idx] = (pv[idx] * old + val * wgt) / (old + wgt)
    pw[idx] = old + wgt
    if owner is not None:
        o = owner.reshape(-1)
        o[idx[flat_unknown[sel]]] = k
    return len(idx)


def push_pull_wrap(value, weight):
    """Push-pull sul panorama con giro in x (copia a sinistra e a destra)."""
    pad = PANO_W // 4
    v = np.concatenate([value[:, -pad:], value, value[:, :pad]], 1)
    wgt = np.concatenate([weight[:, -pad:], weight, weight[:, :pad]], 1)
    if value.ndim == 3:
        out = np.stack([wt.push_pull(v[..., c], wgt) for c in range(3)], -1)
    else:
        out = wt.push_pull(v, wgt)
    return out[:, pad:-pad]


def fill_color_tiles(pano, inpaint, report, photo_dir=(0.0, 0.0)):
    """Fase 1. inpaint(R, tile_color, known_in_tile, model_mask) -> colori del modello nel tassello."""
    plan = tile_plan()
    done = [photo_dir]                   # la foto conta come già fatta (per spezzare il passo)
    calls = 0
    splits = 0
    order = []

    def run_tile(yaw, pitch, depth):
        nonlocal calls, splits
        R = tile_rotation(yaw, pitch)
        color, known = pano_in_tile(pano.color, pano.known, R)
        frac = known.mean()
        if frac < MIN_TILE_KNOWN and depth < MAX_SPLIT:
            near = min(done, key=lambda t: tile_axis_angle(t, (yaw, pitch)))
            m = midpoint(near, (yaw, pitch))
            splits += 1
            run_tile(m[0], m[1], depth + 1)
            color, known = pano_in_tile(pano.color, pano.known, R)
            frac = known.mean()
        hole = ~known
        if hole.any():
            model_mask = ndimage.binary_dilation(hole, iterations=MASK_GROW)
            raw = inpaint(R, color, known, model_mask)
            calls += 1
            filled = correct_colors(raw, color, hole, model_mask, known)
            filled = np.where(model_mask[..., None], filled, color)       # pasteBack
            unknown_before = ~pano.known
            write_tile(pano.color, pano.weight, R, filled, model_mask, unknown_before, pano.frame,
                       k=len(order), owner=pano.owner, limit=write_limit(yaw, pitch))
        order.append((yaw, pitch, frac))
        done.append((yaw, pitch))

    for yaw, pitch in plan:
        run_tile(yaw, pitch, 0)
    report['tiles'] = len(order); report['color_calls'] = calls; report['splits'] = splits
    report['coverage'] = float(pano.known.mean())
    report['min_known'] = min(o[2] for o in order)
    left = ~pano.known
    if left.any():
        w0 = np.where(pano.known, 1.0, 0.0)
        pano.color = np.where(left[..., None], push_pull_wrap(np.where(pano.known[..., None], pano.color, 0), w0),
                              pano.color)
    return order


# ---------------------------------------------------------------- fase 2: panorama profondità
def fill_depth_tiles(pano_color, r_photo, far_photo, frame, order, est_fn, scene_kind, report, sky_disparity=0.0):
    """Fase 2: disparità radiale del panorama. est_fn(R, band rows) -> stima "Depth Anything"
    (disparità relativa) del tassello. Restituisce raggio (0 = lontano) e maschera del lontano."""
    disp = np.where(r_photo > 0, 1 / np.maximum(r_photo, 1e-9), 0.0)
    weight = np.where(frame & (r_photo > 0), np.inf, 0.0)
    far_w = np.where(far_photo, np.inf, 0.0)          # voti per "lontano"
    rng_near, rng_far = (0.7, 6.0) if scene_kind == 'indoor' else (1.5, 50.0)
    threshold = lt.FAR_THRESHOLD.get(scene_kind)
    fits = []; closing_jump = []
    bh = TILE * 3 // 4
    for k, (yaw, pitch, _) in enumerate(order):
        R = tile_rotation(yaw, pitch)
        rays = tile_rays(R)
        norm = np.linalg.norm(rays, axis=-1)            # radiale = planare × norm
        known_any = (weight > 0) | (far_w > 0)
        dk, kn = pano_in_tile(disp, weight > 0, R)
        fk, kf = pano_in_tile((far_w > weight).astype(float), far_w > 0, R)
        known_near = kn & (dk > 0)
        known_far = kf & (fk > 0.5) & ~known_near
        known_t = pano_in_tile(known_any.astype(float), known_any, R)[1]
        hole = ~known_t
        if not hole.any():
            continue
        model_mask = ndimage.binary_dilation(hole, iterations=MASK_GROW)
        out = np.zeros((TILE, TILE)); out_far = np.zeros((TILE, TILE), bool); good = np.zeros((TILE, TILE), bool)
        planar_known = dk * norm                            # 1/z planare = norm / r
        closing = is_closing(yaw)
        for b0 in (0, TILE - bh):
            est = est_fn(R, b0, bh)                         # disparità relativa della fascia (bh × TILE)
            rows = slice(0, TILE // 2) if b0 == 0 else slice(TILE // 2, TILE)
            fit_band = np.zeros((TILE, TILE), bool); fit_band[b0:b0 + bh] = True
            full_est = np.full((TILE, TILE), np.nan); full_est[b0:b0 + bh] = est
            sel = known_near & fit_band & ~model_mask
            s, o, used, res = wt.robust_affine(full_est[sel], planar_known[sel]) if sel.sum() >= 2 else (0, 0, 0, 1)
            comp = np.zeros((TILE, TILE), bool); comp[rows] = True
            target = comp & model_mask
            # cielo come il lontano già noto nel tassello: stima di Depth Anything vicina alla sua
            # (non dipende dall'aggancio, che sul cielo estrapola)
            like_far = np.zeros_like(target)
            kf_band = known_far & fit_band
            if kf_band.sum() >= wt.MIN_KNOWN:
                ef = full_est[kf_band]
                ref = np.median(ef); sig = 1.4826 * np.median(np.abs(ef - ref)) + 1e-6
                like_far = target & (full_est <= ref + 3 * sig)
            if used >= wt.MIN_KNOWN and res <= wt.MAX_RESIDUAL and s > 0:
                fits.append(res)
                off = np.full((TILE, TILE), o)
                if closing:
                    # chiusura del giro: offset a sinistra e a destra (scala comune), raccordati lungo x
                    xs = np.arange(TILE)[None, :].repeat(TILE, 0)
                    left = sel & (xs < TILE // 3); right = sel & (xs >= 2 * TILE // 3)
                    oo = []
                    for side in (left, right):
                        if side.sum() >= wt.MIN_RING:
                            s2, o2, u2, r2 = wt.robust_affine(full_est[side], planar_known[side], fixed_scale=s)
                            oo.append(o2 if u2 >= wt.MIN_RING and r2 <= wt.MAX_RESIDUAL else o)
                        else:
                            oo.append(o)
                    t = np.clip((xs - TILE / 6) / (TILE * 2 / 3), 0, 1)
                    off = (1 - t) * oo[0] + t * oo[1]
                    report['closing_offsets'] = (o, oo[0], oo[1])
                d = s * full_est + off                       # disparità planare
                dr = d / norm                                # disparità radiale
                is_far = np.zeros_like(target)
                if threshold is not None:
                    # come la v16: cielo (disparità della foto a t = SKY_DISPARITY) o oltre la soglia
                    is_far = target & ((dr < max(1 / threshold, sky_disparity)) | like_far)
                near_t = target & ~is_far & np.isfinite(dr)
                dr = np.clip(dr, 1 / rng_far if scene_kind == 'indoor' else 1e-6, None)   # Interno: stanza chiusa
                out[near_t] = dr[near_t]; good |= near_t; out_far |= is_far
            elif threshold is not None:
                # nessun aggancio (es. zenit tutto cielo): solo il lontano come quello già noto
                out_far |= like_far
        # scrittura: vicino e lontano (voti), stessi pesi della fase 1
        unknown_before = ~((weight > 0) | (far_w > 0))
        protect = frame
        tmp_w = np.zeros_like(weight); tmp_v = np.zeros_like(disp)
        limit = write_limit(yaw, pitch)
        write_tile(tmp_v, tmp_w, R, out, model_mask & good, unknown_before, protect, limit=limit)
        tmp_fw = np.zeros_like(weight); tmp_fv = np.zeros_like(disp)
        write_tile(tmp_fv, tmp_fw, R, np.ones((TILE, TILE)), model_mask & out_far, unknown_before, protect,
                   limit=limit)
        sel = tmp_w > 0
        disp[sel] = (disp[sel] * weight[sel] + tmp_v[sel] * tmp_w[sel]) / (weight[sel] + tmp_w[sel])
        weight[sel] += tmp_w[sel]
        far_w += tmp_fw
    near_left = ~((weight > 0) | (far_w > 0))
    report['depth_coverage'] = 1 - near_left.mean()
    report['depth_fit_residual'] = float(np.median(fits)) if fits else 1.0
    if near_left.any():
        pp = push_pull_wrap(np.where(weight > 0, disp, 0), (weight > 0).astype(float))
        disp = np.where(near_left, pp, disp)
        weight = np.where(near_left, 1.0, weight)
    is_far = (far_w > np.where(np.isinf(weight), np.inf, weight)) | far_photo
    is_far &= ~(frame & ~far_photo)
    r = np.where(is_far | (disp <= 0), 0.0, 1 / np.maximum(disp, 1e-9))
    return r, is_far


# ---------------------------------------------------------------- fase 3: splat
def pano_normals(r):
    """Normali dal panorama: tangenti dai vicini senza salto (disparità lisciata come la v16)."""
    ex, ey = lt.depth_edges(r)
    ds = lt.smooth_disparity(r, ex, ey)
    rs = np.where(ds > 0, 1 / np.maximum(ds, 1e-12), 0)
    P = PANO_DIRS * rs[..., None]
    fwd_x = np.roll(P, -1, 1) - P; bwd_x = P - np.roll(P, 1, 1)
    okf_x = np.zeros(r.shape, bool); okb_x = np.zeros(r.shape, bool)
    okf_x[:, :-1] = ~ex & (r[:, 1:] > 0); okb_x[:, 1:] = ~ex & (r[:, :-1] > 0)
    okf_x[:, -1] = r[:, 0] > 0; okb_x[:, 0] = r[:, -1] > 0
    fwd_y = np.zeros_like(P); bwd_y = np.zeros_like(P)
    fwd_y[:-1] = P[1:] - P[:-1]; bwd_y[1:] = P[1:] - P[:-1]
    okf_y = np.zeros(r.shape, bool); okb_y = np.zeros(r.shape, bool)
    okf_y[:-1] = ~ey & (r[1:] > 0); okb_y[1:] = ~ey & (r[:-1] > 0)
    tx = np.where((okf_x & okb_x)[..., None], 0.5 * (fwd_x + bwd_x), np.where(okf_x[..., None], fwd_x, bwd_x))
    ty = np.where((okf_y & okb_y)[..., None], 0.5 * (fwd_y + bwd_y), np.where(okf_y[..., None], fwd_y, bwd_y))
    n = np.cross(tx, ty)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    good = ((okf_x | okb_x) & (okf_y | okb_y) & (ln[..., 0] > 1e-12))[..., None]
    n = np.where(good, n / np.maximum(ln, 1e-12), -PANO_DIRS)
    return n, ex, ey


def tangent_discs_pano(pos, normals, r):
    """Come lt.tangent_discs, ma il disco "rivolto alla camera" è perpendicolare al raggio dal centro
    (nel panorama ogni pixel ha il suo asse)."""
    ray = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    cos = np.abs((ray * normals).sum(1))
    facing = cos > np.cos(np.radians(lt.TANGENT_MIN_ANGLE))
    n = np.where(facing[:, None], ray, normals)
    along = ray - (ray * n).sum(1)[:, None] * n
    la = np.linalg.norm(along, axis=1, keepdims=True)
    helper = np.where(np.abs(n[:, 1:2]) < 0.9, np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    alt = np.cross(n, helper); alt /= np.linalg.norm(alt, axis=1, keepdims=True)
    along = np.where(la > 1e-4, along / np.maximum(la, 1e-9), alt)
    side = np.cross(n, along)
    stretch = np.where(facing, 1.0, np.minimum(1 / np.maximum(cos, 1e-3), lt.MAX_STRETCH))
    ra = r * stretch; rn = 0.3 * r
    return (ra ** 2)[:, None, None] * np.einsum('ni,nj->nij', along, along) + \
           (r ** 2)[:, None, None] * np.einsum('ni,nj->nij', side, side) + \
           (rn ** 2)[:, None, None] * np.einsum('ni,nj->nij', n, n)


def pano_splats(pano_color, r, is_far, frame, fog):
    """Splat generati dal centro (fuori dall'inquadratura della foto) e strato lontano generato.
    I pixel "volanti" vanno al lato più vicino (snap_edges della v16) ma restano: dal centro niente
    fessure (nella foto 3D le pelli scartate le coprono gli strati nascosti, qui non ci sono)."""
    rn = np.where(is_far, 0, r)
    ex, ey = lt.depth_edges(rn)
    rn = lt.snap_edges_v16(rn, ex, ey)
    r = np.where(is_far, r, rn)
    n, ex, ey = pano_normals(rn)
    skin = lt.skin_mask_v16(ex, ey, r.shape)
    pitch = (0.5 - (PYS + 0.5) / PANO_H) * np.pi
    k = np.maximum(1, np.rint(1 / np.maximum(np.cos(pitch), 1e-3))).astype(int)
    keep_col = (PXS % k) == 0
    near = keep_col & ~frame & ~is_far & (r > 0)
    pos = PANO_DIRS[near] * r[near][:, None]
    ang = np.pi / PANO_H
    rad = DISC * r[near] * ang * np.maximum(1, (k * np.cos(pitch))[near])
    cov = tangent_discs_pano(pos, n[near], rad)
    near_c = dict(pos=pos, col=pano_color[near], cov=cov, fp=rad / DISC, gen=np.ones(len(pos), bool),
                  floor=np.zeros(len(pos), bool))
    # lontano: celle FAR_CELL×FAR_CELL (una colonna ogni k celle)
    kc = np.maximum(1, np.rint(1 / np.maximum(np.cos(pitch), 1e-3) )).astype(int)
    cell = ((PYS % FAR_CELL) == 0) & ((PXS % (FAR_CELL * kc)) == 0)
    farm = cell & ~frame & is_far
    fdir = PANO_DIRS[farm]
    yaw = np.arctan2(-fdir[:, 0], -fdir[:, 2]); P = np.arcsin(np.clip(fdir[:, 1], -1, 1))
    e_yaw = np.stack([-np.cos(yaw), np.zeros_like(yaw), np.sin(yaw)], -1)
    e_pit = np.stack([np.sin(yaw) * np.sin(P), np.cos(P), np.cos(yaw) * np.sin(P)], -1)
    rp = DISC * FAR_RADIUS * ang * FAR_CELL
    ry = rp * np.maximum(1, (kc * np.cos(pitch))[farm])
    covf = (ry ** 2)[:, None, None] * np.einsum('ni,nj->nij', e_yaw, e_yaw) + \
           rp ** 2 * np.einsum('ni,nj->nij', e_pit, e_pit) + (0.3 * rp) ** 2 * np.einsum('ni,nj->nij', fdir, fdir)
    # colore del lontano: media della cella
    colf = pano_color[farm]
    far_c = dict(pos=fdir * FAR_RADIUS, col=colf, cov=covf)
    return near_c, far_c, int(skin[~frame].sum()), r


# ---------------------------------------------------------------- fase 0 (foto 3D)
def photo_stage(scene, rng):
    R_true = wt.rot_x(np.radians(scene.pitch)) @ rot_z(np.radians(scene.roll))
    rgb, z_true, cls = render_scene(scene, R_true, W, H, F, sub=3)
    disp_true = np.where(np.isfinite(z_true), 1 / np.maximum(z_true, 1e-9), 0)
    lh, lw = int(H / 2.5), int(W / 2.5)
    ys = ((np.arange(lh) + 0.5) * H / lh).astype(int); xs = ((np.arange(lw) + 0.5) * W / lw).astype(int)
    a = rng.uniform(0.8, 1.2); b = rng.uniform(-0.2, 0.2) * np.median(disp_true[disp_true > 0])
    low = (a * disp_true[ys][:, xs] + b) * (1 + 0.03 * rng.standard_normal((lh, lw)))
    disp = wt.guided_disparity(low, rgb)
    z = 1 / np.maximum(disp, 1e-4)
    far = np.zeros((H, W), bool)
    lo_, hi_ = np.percentile(low, [2, 98])
    sky_disp = lo_ + lt.SKY_DISPARITY * (hi_ - lo_)     # disparità (metrica) del "cielo" della foto
    if scene.name != 'indoor':
        t = np.clip((disp - lo_) / (hi_ - lo_), 0, 1)
        far, _ = lt.far_mask(z, t, lt.FAR_THRESHOLD[scene.name])
        far |= disp <= 1e-4
    ex, ey = lt.depth_edges(np.where(far, 0, z))
    z = lt.snap_edges_v16(np.where(far, 0, z), ex, ey)
    ex, ey = lt.depth_edges(z)
    p = wt.unproject(np.where(z > 0, z, 1), F)
    floor = wt.floor_plane(p, z > 0, rng=np.random.default_rng(3))
    assert floor is not None, "pavimento non trovato"
    n, d, inlier = floor
    skin = lt.skin_mask_v16(ex, ey, z.shape)
    normals = lt.surface_normals(z, ex, ey, F)
    normals[inlier] = n
    keep = ~skin & (z > 0)
    fp = z[keep] / F
    cov = lt.tangent_discs(p[keep], normals[keep], DISC * fp)
    # livellamento (normale del pavimento su +y) e yaw: avanti della foto a yaw 0
    up = np.array([0, 1.0, 0])
    axis = np.cross(n, up); s_ = np.linalg.norm(axis); c_ = n @ up
    if s_ < 1e-9:
        L = np.eye(3)
    else:
        k_ = axis / s_
        K = np.array([[0, -k_[2], k_[1]], [k_[2], 0, -k_[0]], [-k_[1], k_[0], 0]])
        L = np.eye(3) + s_ * K + (1 - c_) * K @ K
    fw = L @ np.array([0, 0, -1.0])
    L = wt.rot_y(-np.arctan2(-fw[0], -fw[2])) @ L
    cloud = dict(pos=p[keep] @ L.T, col=rgb[keep], cov=L[None] @ cov @ L.T[None], fp=fp,
                 gen=np.zeros(keep.sum(), bool), floor=inlier[keep])
    # strato lontano della foto (pixel a 300 m, senza estensione: ora c'è il panorama)
    fy, fx = np.nonzero(far)
    fpos = np.stack([(fx + 0.5 - W / 2) / F, -(fy + 0.5 - H / 2) / F, -np.ones(len(fx))], 1) * lt.FAR_DEPTH
    rr = DISC * lt.FAR_DEPTH / F
    fcov = np.zeros((len(fx), 3, 3)); fcov[:, 0, 0] = rr ** 2; fcov[:, 1, 1] = rr ** 2; fcov[:, 2, 2] = (0.3 * rr) ** 2
    far_c = dict(pos=fpos @ L.T, col=rgb[fy, fx], cov=L[None] @ fcov @ L.T[None])
    M = R_true @ L.T                                   # mondo vero <- mondo livellato
    return dict(rgb=rgb, z=z, far=far, L=L, M=M, cloud=cloud, far_c=far_c, floor_h=d,
                ab=(a, b), z_true=z_true, cls=cls, sky_disp=sky_disp)


# ---------------------------------------------------------------- inpainter e "Depth Anything" dei tasselli
def make_inpainter(scene, M, kind):
    def oracle(R, color, known, model_mask):
        col, _, _ = render_scene(scene, M @ R, TILE, TILE, TF, sub=2)
        return col

    def pushpull(R, color, known, model_mask):
        return np.stack([wt.push_pull(np.where(known, color[..., c], 0), known.astype(float)) for c in range(3)], -1)
    return oracle if kind == 'oracle' else pushpull


def make_depth_estimator(scene, M, rng):
    def est(R, b0, bh):
        _, z, _ = render_scene(scene, M @ R, TILE, TILE, TF, sub=1)
        d = np.where(np.isfinite(z), 1 / np.maximum(z, 1e-9), 0)[b0:b0 + bh]
        valid = d[d > 0]
        a = rng.uniform(0.8, 1.2); b = rng.uniform(-0.2, 0.2) * (np.median(valid) if len(valid) else 0.01)
        return (a * d + b) * (1 + 0.03 * rng.standard_normal(d.shape))
    return est


def true_pano(scene, M, sub=2):
    """Panorama vero (colore e raggio) dal punto di scatto."""
    out_c = np.zeros((PANO_H, PANO_W, 3)); out_r = np.zeros((PANO_H, PANO_W))
    for j in range(sub):
        for i in range(sub):
            x = PXS + (i + 0.5) / sub - 0.5; y = PYS + (j + 0.5) / sub - 0.5
            d = pano_direction(x, y).reshape(-1, 3) @ M.T
            t, c, _ = scene.trace(scene.cam, d)
            out_c += c.reshape(PANO_H, PANO_W, 3) / sub ** 2
            if i == sub // 2 and j == sub // 2:
                out_r = t.reshape(PANO_H, PANO_W)
    d = PANO_DIRS.reshape(-1, 3) @ M.T
    out_r = scene.trace(scene.cam, d)[0].reshape(PANO_H, PANO_W)
    return out_c, out_r


# ---------------------------------------------------------------- misure
def seam_ratio(color, owner, truth):
    """Energia del gradiente sui bordi tra tasselli diversi rispetto all'interno, normalizzata con
    la stessa misura sul panorama vero (così non conta quanto è "mossa" la scena in quei punti)."""
    def grad2(img):
        gx = np.roll(img, -1, 1) - img; gy = np.zeros_like(img); gy[:-1] = img[1:] - img[:-1]
        return (gx ** 2 + gy ** 2).sum(-1)
    gen = owner >= 0
    border = np.zeros_like(gen)
    for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
        nb = np.roll(owner, sh, ax)
        border |= gen & (nb >= 0) & (nb != owner)
    border = ndimage.binary_dilation(border) & gen
    interior = gen & ~border
    e_est, e_true = grad2(color), grad2(truth)
    raw = e_est[border].mean() / max(e_est[interior].mean(), 1e-12)
    norm = (e_est[border].mean() / max(e_true[border].mean(), 1e-12)) / \
           max(e_est[interior].mean() / max(e_true[interior].mean(), 1e-12), 1e-12)
    return raw, norm, int(border.sum())


def render_world(near, far, R_wc, pos, w, h, f, fog, max_r=6):
    return lt.render_layers(near, far, R_wc, pos, w, h, f, fog, max_r=max_r)


def merge(*clouds):
    keys = ('pos', 'col', 'cov')
    out = {k: np.concatenate([c[k] for c in clouds]) for k in keys}
    if all('fp' in c for c in clouds):
        out['fp'] = np.concatenate([c['fp'] for c in clouds])
        out['gen'] = np.concatenate([c['gen'] for c in clouds])
        out['floor'] = np.concatenate([c['floor'] for c in clouds])
    return out


# ---------------------------------------------------------------- fase 4: camminata
FAR_DEPTH_MARK = 1e4                # profondità "segnaposto" dei pixel coperti dallo strato lontano


def far_directions(is_far, R_cw, w=None, f=None):
    """Pixel della vista la cui direzione (sola rotazione) cade sullo strato lontano del panorama."""
    w = w or wt.VW; f = f or wt.VF
    px, py = pano_coords(wt.camera_rays(w, w, f, R_cw.T))
    return is_far[np.clip(np.rint(py).astype(int), 0, PANO_H - 1), np.rint(px).astype(int) % PANO_W].reshape(w, w)


def project_with_far(world, is_far, R_cw, t_cw):
    """Proiezione degli splat; i pixel scoperti che guardano lo strato lontano contano come coperti."""
    color, depth, idx = wt.project_points(world, R_cw, t_cw, wt.VW, wt.VF)
    fd = far_directions(is_far, R_cw) & (depth == 0)
    return color, np.where(fd, FAR_DEPTH_MARK, depth), fd


def walk_world(world, r_pano, is_far, floor_h, roam_radius, inpaint_view, rng):
    """WorldBuilder sulla scena a 360°: zona dal pavimento (entro roam_radius), 6 viste per punto,
    solo buchi chiusi; sollevamento dietro la superficie del panorama vista dal centro."""
    VW, VF = wt.VW, wt.VF
    p = world['pos']
    rr = np.linalg.norm(p, axis=1)
    floor_pts = np.abs(p[:, 1] + floor_h) < 0.01 + 0.02 * rr
    zone = wt.walk_zone(p, floor_pts)
    if roam_radius is not None:
        zone = {c for c in zone if np.hypot((c[0] + 0.5) * wt.CELL, (c[1] + 0.5) * wt.CELL) <= roam_radius}
    height = p[:, 1] + floor_h
    obstacle = p[(height > 0.15) & (height < floor_h + 0.3)]
    pts = []
    if zone:
        xs = [c[0] for c in zone]; zs = [c[1] for c in zone]
        step = wt.VIEW_STEP
        for x in np.arange(np.floor(min(xs) * wt.CELL / step), np.ceil((max(xs) + 1) * wt.CELL / step) + 1) * step:
            for z in np.arange(np.floor(min(zs) * wt.CELL / step), np.ceil((max(zs) + 1) * wt.CELL / step) + 1) * step:
                if not wt.in_zone(zone, x, z) or np.hypot(x, z) < 0.3:
                    continue
                if len(obstacle) and (np.hypot(obstacle[:, 0] - x, obstacle[:, 2] - z) < 0.35).any():
                    continue
                pts.append((np.hypot(x, z), x, z))
    pts.sort()
    views = [(np.array([x, 0.0, z]), np.radians(yaw)) for _, x, z in pts for yaw in WALK_YAWS][:wt.MAX_VIEWS]
    rmax_r = [r_pano] + [ndimage.maximum_filter(np.where(r_pano > 0, r_pano, 1e9), size=2 * k + 1, mode='wrap')
                         for k in range(1, 9)]
    voxels = wt.VoxelSet()
    voxels.insert_all(world['pos'], world['fp'])
    inside_all = lambda pw: np.ones(len(pw), bool)
    stats = dict(views=len(views), calls=0, closed=0, filled=0, zone=len(zone) * wt.CELL ** 2)
    for pos, yaw in views:
        R_cw, t_cw = wt.view_pose(pos, yaw)
        color, depth, far_px = project_with_far(world, is_far, R_cw, t_cw)
        labels, closed = wt.classify_holes(depth, R_cw, t_cw, inside_all, VW, VF)
        hole = closed[labels]
        if not hole.any():
            continue
        stats['closed'] += hole.sum(); stats['calls'] += 1
        known = depth > 0
        model_mask = ndimage.binary_dilation(hole, iterations=3)
        raw, z_view = inpaint_view(R_cw.T, pos, color, known)
        filled = correct_colors(raw, color, hole, model_mask, known)
        filled = np.where(hole[..., None], filled, color)
        # profondità: due fasce come la v15
        disp_true = 1 / np.maximum(z_view, 1e-6)
        zfill = np.zeros((VW, VW)); bh = VW * 3 // 4
        for b0 in (0, VW - bh):
            a = rng.uniform(0.8, 1.2); b = rng.uniform(-0.2, 0.2) * np.median(disp_true)
            est = (a * disp_true + b) * (1 + 0.03 * rng.standard_normal(disp_true.shape))
            band = np.zeros((VW, VW), bool)
            band[:VW // 2] = b0 == 0; band[VW // 2:] = b0 != 0
            fit_band = np.zeros((VW, VW), bool); fit_band[b0:b0 + bh] = True
            sel = known & fit_band & ~model_mask & ~far_px
            s, o, used, res = wt.robust_affine(est[sel], 1 / depth[sel])
            if used < wt.MIN_KNOWN or res > wt.MAX_RESIDUAL or s <= 0:
                continue
            m = hole & band
            dd = s * est[m] + o
            zfill[m] = np.where(dd > 1e-6, 1 / np.maximum(dd, 1e-6), 0)
        lift = hole & (zfill > 0)
        stats['filled'] += lift.sum()
        ys, xs = np.nonzero(lift)
        zl = zfill[ys, xs]
        pc = np.stack([(xs + 0.5 - VW / 2) / VF * zl, -(ys + 0.5 - VW / 2) / VF * zl, -zl], -1)
        pw = pc @ R_cw + t_cw
        rc = np.linalg.norm(pw, axis=1)
        px, py = pano_coords(pw)
        ui = np.rint(px).astype(int) % PANO_W; vi = np.clip(np.rint(py).astype(int), 0, PANO_H - 1)
        sigma = DISC * (zl / VF) * (PANO_H / np.pi) / np.maximum(rc, 1e-6)
        rad = np.clip(np.ceil(sigma), 1, 8).astype(int)
        zmax = np.array([rmax_r[k][y, x] for k, y, x in zip(rad, vi, ui)]) if len(rad) else np.zeros(0)
        behind = rc >= 0.95 * zmax
        push = np.where(behind, np.maximum(1.0, 1.01 * zmax / np.maximum(rc, 1e-6)), 1.0)
        pw = pw * push[:, None]
        fp = zl / VF
        vox = voxels.insert(pw, fp, check_only=True)
        keep = behind & vox
        voxels.insert(pw[keep], fp[keep])
        r_ = DISC * fp[keep]
        local = np.zeros((keep.sum(), 3, 3)); local[:, 0, 0] = r_ ** 2; local[:, 1, 1] = r_ ** 2; local[:, 2, 2] = (0.3 * r_) ** 2
        Rw = R_cw.T
        for k_, v_ in (('pos', pw[keep]), ('col', filled[ys, xs][keep]), ('cov', Rw[None] @ local @ Rw.T[None]),
                       ('fp', fp[keep]), ('gen', np.ones(keep.sum(), bool)), ('floor', np.zeros(keep.sum(), bool))):
            world[k_] = np.concatenate([world[k_], v_])
    return zone, views, stats


# ---------------------------------------------------------------- prova
def run(scene, inpainter, walk=True):
    t0 = time.time()
    rng = np.random.default_rng(7)
    report = {}
    ph = photo_stage(scene, rng)
    L, M = ph['L'], ph['M']
    fog = wt.fog_color(ph['rgb'])
    col0, r_photo, far_photo, frame = photo_to_pano(ph['rgb'], ph['z'], ph['far'], F, L)
    truth_c, truth_r = true_pano(scene, M)
    pano = Pano(col0, frame)
    inpaint = make_inpainter(scene, M, inpainter)
    fw0 = L @ np.array([0, 0, -1.0])
    order = fill_color_tiles(pano, inpaint, report,
                             photo_dir=(0.0, float(np.degrees(np.arcsin(np.clip(fw0[1], -1, 1))))))
    report['seam_raw'], report['seam'], nb = seam_ratio(pano.color, pano.owner, truth_c)
    print(f"[{scene.name}, {inpainter}] fase 1: {report['tiles']} tasselli ({report['splits']} passi spezzati), "
          f"chiamate all'inpainter {report['color_calls']}, noto minimo nei tasselli {100 * report['min_known']:.0f}%, "
          f"copertura {100 * report['coverage']:.3f}% (soglia 99,5%); cuciture: grezze {report['seam_raw']:.2f}×, "
          f"rispetto al vero {report['seam']:.2f}× (soglia 1,2) su {nb} px di bordo; "
          f"PSNR del panorama generato {wt.psnr(pano.color[~frame], truth_c[~frame]):.1f} dB")
    est = make_depth_estimator(scene, M, np.random.default_rng(9))
    r, is_far = fill_depth_tiles(pano.color, r_photo, far_photo, frame, order, est, scene.name, report,
                                 sky_disparity=ph['sky_disp'])
    # c) profondità dei generati: verità con la stessa distorsione della foto (affine in disparità,
    # stimata sulla foto), errore relativo mediano
    sel = frame & (r_photo > 0) & np.isfinite(truth_r)
    A = np.stack([1 / truth_r[sel], np.ones(sel.sum())], 1)
    (alpha, beta), *_ = np.linalg.lstsq(A, 1 / r_photo[sel], rcond=None)
    gen = ~frame & (r > 0) & np.isfinite(truth_r)
    ref = 1 / np.maximum(alpha / truth_r[gen] + beta, 1e-9)
    err = np.abs(r[gen] - ref) / ref
    report['depth_err'] = float(np.median(err))
    photo_err = np.median(np.abs(r_photo[sel] - truth_r[sel]) / truth_r[sel])
    true_far = ~np.isfinite(truth_r) | (truth_r > lt.FAR_THRESHOLD.get(scene.name, np.inf))
    # salto alla chiusura del giro: confine della zona del tassello a 180°, orizzonte ±25°
    k180 = [i for i, o in enumerate(order) if is_closing(o[0]) and o[1] == 0]
    jumps = []
    if k180:
        own = pano.owner == k180[0]
        rows = np.abs((0.5 - (np.arange(PANO_H) + 0.5) / PANO_H) * 180) < 25
        for y in np.flatnonzero(rows):
            for x in np.flatnonzero(own[y]):
                for xn in ((x - 1) % PANO_W, (x + 1) % PANO_W):
                    if pano.owner[y, xn] >= 0 and not own[y, xn] and r[y, x] > 0 and r[y, xn] > 0 \
                            and np.isfinite(truth_r[y, x]) and np.isfinite(truth_r[y, xn]):
                        je = abs(1 / r[y, x] - 1 / r[y, xn]) / (1 / r[y, xn])
                        jt = abs(1 / truth_r[y, x] - 1 / truth_r[y, xn]) / (1 / truth_r[y, xn])
                        jumps.append(max(0.0, je - jt))
    report['closing_jump'] = float(np.median(jumps)) if jumps else 0.0
    print(f"  fase 2: copertura della profondità dai tasselli {100 * report['depth_coverage']:.2f}%, residuo mediano "
          f"degli agganci {100 * report['depth_fit_residual']:.1f}%; errore mediano dei generati "
          f"{100 * report['depth_err']:.2f}% (soglia 8%; foto {100 * photo_err:.1f}% rispetto al vero), "
          f"lontano: trovato {100 * is_far[~frame & true_far].mean() if (~frame & true_far).any() else 100:.1f}% del cielo/lontano vero, "
          f"(solo cielo {100 * is_far[~frame & ~np.isfinite(truth_r)].mean() if (~frame & ~np.isfinite(truth_r)).any() else 100:.1f}%), "
          f"vicino scambiato per lontano {100 * is_far[~frame & ~true_far].mean():.2f}%; salto alla chiusura del giro "
          f"{100 * report['closing_jump']:.2f}% (soglia 5%, {len(jumps)} coppie)")
    near_g, far_g, skins, r = pano_splats(pano.color, r, is_far, frame, fog)
    world = merge(ph['cloud'], near_g)
    far_all = merge(ph['far_c'], far_g)
    print(f"  fase 3: splat della foto {len(ph['cloud']['pos'])}, generati {len(near_g['pos'])} "
          f"(sui salti, tenuti {skins}), lontano foto {len(ph['far_c']['pos'])} + generato {len(far_g['pos'])}")
    # d) PSNR dal punto di scatto
    img, _, _ = render_world(world, far_all, L, np.zeros(3), W, H, F, fog)
    report['psnr'] = wt.psnr(img, ph['rgb'])
    img0, _, _ = render_world(ph['cloud'], ph['far_c'], L, np.zeros(3), W, H, F, fog)
    print(f"  d) PSNR dal punto di scatto {report['psnr']:.2f} dB (foto 3D da sola {wt.psnr(img0, ph['rgb']):.2f} dB)")
    # e) dal centro: nessuna direzione nera (né scoperta)
    fw_, fh_ = 120, 120
    ff = fw_ / 2 / np.tan(np.radians(45))
    black = unc = tot = 0
    for pitch in (-60.0, 0.0, 60.0):
        for yaw in range(0, 360, 60):
            R = tile_rotation(yaw, pitch)
            imgv, _, cov = render_world(world, far_all, R, np.zeros(3), fw_, fh_, ff, fog)
            lum = imgv.reshape(-1, 3).mean(1)
            black += (lum < 0.04).sum(); unc += (cov.ravel() < 0.5).sum(); tot += lum.size
    for pitch in (-90.0, 90.0):
        R = tile_rotation(0, pitch)
        imgv, _, cov = render_world(world, far_all, R, np.zeros(3), fw_, fh_, ff, fog)
        black += (imgv.reshape(-1, 3).mean(1) < 0.04).sum(); unc += (cov.ravel() < 0.5).sum(); tot += cov.size
    report['black'] = int(black); report['uncovered'] = unc / tot
    # bordo della foto: pixel scoperti in viste che lo attraversano
    gap = gap_in = gtot = 0
    fv = 160 / 2 / np.tan(np.radians(30))
    for yaw, pitch in ((35.0, -8.0), (-35.0, -8.0), (0.0, 28.0), (0.0, -40.0)):
        R = tile_rotation(yaw, pitch)
        _, _, cov = render_world(world, far_all, R, np.zeros(3), 160, 160, fv, fog)
        px, py = pano_coords(wt.camera_rays(160, 160, fv, R))
        in_frame = frame[np.clip(np.rint(py).astype(int), 0, PANO_H - 1), np.rint(px).astype(int) % PANO_W]
        g_ = cov.ravel() < 0.5
        gap += g_.sum(); gap_in += (g_ & in_frame).sum(); gtot += cov.size
    print(f"  e) dal centro: {tot} direzioni, nere {black}, scoperte {100 * report['uncovered']:.3f}%; "
          f"viste a cavallo del bordo della foto: scoperte {gap} su {gtot} ({gap_in} dentro la foto: pelli "
          f"scartate della foto 3D, coperte dalla camminata)")
    report['border_gaps'] = int(gap)
    if walk:
        # f) camminata "Qualche passo"
        VW, VF = wt.VW, wt.VF
        def inpaint_view(R_wc, pos, color, known):
            Rt = M @ R_wc
            col, zz, _ = render_scene(type('S', (), dict(cam=scene.cam + M @ pos, trace=scene.trace))(),
                                      Rt, VW, VW, VF, sub=1)
            zz = np.where(np.isfinite(zz), zz, 1e4)
            if inpainter == 'oracle':
                return col, zz
            return np.stack([wt.push_pull(np.where(known, color[..., c], 0), known.astype(float)) for c in range(3)], -1), zz
        world0 = {k: v.copy() for k, v in world.items()}
        t1 = time.time()
        zone, views, st = walk_world(world, r, is_far, ph['floor_h'], ROAM['steps'], inpaint_view,
                                     np.random.default_rng(13))
        report['walk_calls'] = st['calls']
        cells = list(zone)
        before, after = [], []
        prng = np.random.default_rng(11)
        p0 = world0['pos']
        hgt = p0[:, 1] + ph['floor_h']
        obstacle = p0[(hgt > 0.15) & (hgt < ph['floor_h'] + 0.3)]
        tried = 0
        inside_all = lambda pw: np.ones(len(pw), bool)
        while len(after) < 50 and tried < 5000 and cells:
            tried += 1
            c = cells[prng.integers(len(cells))]
            x = (c[0] + prng.random()) * wt.CELL; zz = (c[1] + prng.random()) * wt.CELL
            if len(obstacle) and (np.hypot(obstacle[:, 0] - x, obstacle[:, 2] - zz) < 0.35).any():
                continue
            R_cw, t_cw = wt.view_pose(np.array([x, 0, zz]), prng.uniform(0, 2 * np.pi))
            for cl, acc in ((world0, before), (world, after)):
                _, dep, _ = project_with_far(cl, is_far, R_cw, t_cw)
                lab, closed = wt.classify_holes(dep, R_cw, t_cw, inside_all, VW, VF)
                acc.append(closed[lab].mean())
        report['closed_holes'] = float(np.mean(after)) if after else 0.0
        print(f"  f) camminata (Qualche passo): zona {st['zone']:.1f} m², viste {st['views']}, con buchi chiusi "
              f"{st['calls']}, riempiti {st['filled']} px su {st['closed']}; 50 posizioni: pixel nei buchi chiusi "
              f"{100 * np.mean(before):.2f}% prima -> {100 * report['closed_holes']:.2f}% dopo "
              f"(p90 {100 * np.percentile(after, 90):.2f}%, soglia 1%), {time.time() - t1:.0f} s")
    calls = report['color_calls'] + report.get('walk_calls', 0)
    report['calls'] = calls
    print(f"  chiamate a Moebius: panorama {report['color_calls']} + camminata {report.get('walk_calls', 0)} = {calls}; "
          f"stima {calls * MOEBIUS_SECONDS / 60:.1f} min a {MOEBIUS_SECONDS:.0f} s per chiamata; prova {time.time() - t0:.0f} s")
    return report


def accept(r):
    return (r['coverage'] >= 0.995 and r['seam'] <= 1.2 and r['depth_err'] < 0.08 and r['closing_jump'] < 0.05
            and r['psnr'] >= 30 and r['black'] == 0 and r.get('closed_holes', 0) < 0.01)


if __name__ == "__main__":
    ok = True
    for sc in (Room(), Outdoor()):
        r = run(sc, 'oracle')
        good = accept(r)
        print(f"{sc.name} (oracolo):", "OK" if good else "NON OK")
        ok &= good
        rp = run(sc, 'pushpull', walk=False)
        print(f"{sc.name} (push-pull): copertura {100 * rp['coverage']:.2f}%, cuciture {rp['seam']:.2f}×, "
              f"profondità {100 * rp['depth_err']:.2f}%, PSNR foto {rp['psnr']:.2f} dB, nere {rp['black']}")
    sys.exit(0 if ok else 1)
