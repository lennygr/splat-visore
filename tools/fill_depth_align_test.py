"""Prova (fuori dall'app) della "profondità stimata" del riempimento (v14).

Scena di tools/fill_behind_test.py (parete inclinata a ~3 m, scatola a 1 m, cilindro a 2 m)
più un oggetto NASCOSTO del tutto dietro la scatola (una "sedia": scatolina a 2,2–2,4 m).
Con Moebius l'oggetto può comparire nel riempimento; la profondità liscia (push-pull) lo appiattisce
sulla parete, quella stimata (Depth Anything sull'immagine composta) no.

Depth Anything è simulato: disparità vera della scena composta (scatola tolta), sfocata di 2 px,
trasformata con scala e offset ignoti, distorsione a bassa frequenza del 4%, rumore dell'1% e
il 10% di punti anomali. Poi, per ogni zona (componente connessa della maschera):
  - minimi quadrati in disparità sui pixel di sfondo noti attorno alla zona, scartando i punti
    anomali (3 giri, soglia 2,5 × MAD);
  - se i punti sono pochi o il residuo è alto, push-pull per quella zona;
  - vincolo ≥ 1,08 × primo piano;
  - sfumatura di 5 pixel dal bordo della zona verso il push-pull.
Stessa logica (nomi e parametri) di DepthSplats.alignedFillDepth in Swift.

Uso:  python tools/fill_depth_align_test.py [maxTravel]
"""
import sys
import numpy as np

import fill_behind_test as fb
from fill_behind_test import W, H, F

# oggetto nascosto: scatola a 2,2–2,4 m, del tutto dietro la scatola vicina (vista dalla foto)
HIDDEN = ((-0.42, -0.22), (-0.02, 0.28), (2.2, 2.4))

BLEND = 5          # pixel di sfumatura verso il push-pull
MIN_POINTS = 40    # punti di sfondo minimi per zona
SPREAD = 0.25     # escursione minima (p90−p10 / mediana) per stimare anche la scala locale
MAX_RESIDUAL = 0.08  # residuo relativo mediano massimo (disparità)


def raycast_with_hidden(ox, oy, oz, dx, dy, dz, skip_box=False, skip_cyl=False, skip_hidden=False):
    t, ident = fb.raycast(ox, oy, oz, dx, dy, dz, skip_box=skip_box, skip_cyl=skip_cyl)
    if skip_hidden:
        return t, ident
    n = dx.shape
    tmin = np.full(n, -np.inf); tmax = np.full(n, np.inf)
    for o, d, (lo, hi) in ((ox, dx, HIDDEN[0]), (oy, dy, HIDDEN[1]), (oz, dz, HIDDEN[2])):
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / d; t2 = (hi - o) / d
        t1 = np.where(np.isnan(t1), -np.inf, t1); t2 = np.where(np.isnan(t2), np.inf, t2)
        tmin = np.maximum(tmin, np.minimum(t1, t2)); tmax = np.minimum(tmax, np.maximum(t1, t2))
    hit = (tmax >= tmin) & (tmin > 0) & (tmin < t)
    return np.where(hit, tmin, t), np.where(hit, 3, ident)


def render(**skip):
    dx, dy, dz = fb.pixel_rays()
    t, ident = raycast_with_hidden(0.0, 0.0, 0.0, dx, dy, dz, **skip)
    return t * dz, ident


def blur(a, r):
    """Sfocatura a scatola separabile (r pixel), bordi replicati."""
    out = a.copy()
    for axis in (0, 1):
        pad = np.pad(out, [(r, r) if k == axis else (0, 0) for k in range(2)], mode="edge")
        c = np.cumsum(pad, axis=axis, dtype=float)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)
        n = out.shape[axis]
        out = (np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis) - np.take(c, np.arange(n), axis=axis)) / (2 * r + 1)
    return out


def simulated_depth_anything(z_composite, rng):
    """Disparità relativa come la darebbe Depth Anything sull'immagine composta."""
    disp = blur(1 / z_composite, 2)
    ys, xs = np.mgrid[0:H, 0:W]
    distortion = 1 + 0.04 * np.sin(2 * np.pi * xs / W) * np.cos(np.pi * ys / H)
    rel = 3.7 * disp * distortion - 0.4
    rel *= 1 + 0.01 * rng.standard_normal(rel.shape)
    outliers = rng.random(rel.shape) < 0.10
    rel[outliers] += rng.uniform(-0.8, 0.8, outliers.sum())
    return rel


def label_components(mask):
    """Componenti 4-connesse della maschera: etichette (−1 fuori) e numero."""
    lab = -np.ones(mask.shape, int); n = 0
    flat = mask.ravel(); lf = lab.ravel()
    for start in np.flatnonzero(flat):
        if lf[start] >= 0:
            continue
        stack = [start]; lf[start] = n
        while stack:
            p = stack.pop(); x, y = p % W, p // W
            for q, ok in ((p - 1, x > 0), (p + 1, x < W - 1), (p - W, y > 0), (p + W, y < H - 1)):
                if ok and flat[q] and lf[q] < 0:
                    lf[q] = n; stack.append(q)
        n += 1
    return lab, n


def distance_inside(mask, limit):
    """Distanza (passi 4-connessi) di ogni pixel della maschera dal pixel fuori più vicino, fino a limit."""
    dist = np.where(mask, limit, 0)
    cur = ~mask
    for k in range(1, limit):
        p = np.pad(cur, 1)
        grow = (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & ~cur
        dist[grow] = k
        cur = cur | grow
    return dist


def robust_affine(x, y, fixed_scale=None):
    """y ≈ s·x + o, minimi quadrati con scarto dei punti anomali (3 giri, 2,5 × MAD).
    Con fixed_scale si stima solo l'offset."""
    keep = np.ones(x.size, bool)
    s, o = 1.0, 0.0
    for _ in range(3):
        if keep.sum() < 2:
            break
        xs, ys = x[keep], y[keep]
        mx, my = xs.mean(), ys.mean()
        vx = ((xs - mx) ** 2).sum()
        if fixed_scale is not None:
            s = fixed_scale
        else:
            s = ((xs - mx) * (ys - my)).sum() / vx if vx > 1e-12 else 0.0
        o = my - s * mx
        r = np.abs(s * x + o - y)
        mad = np.median(r[keep]) + 1e-9
        keep = r < 2.5 * 1.4826 * mad + 1e-6
    rel = np.abs(s * x + o - y)[keep] / np.maximum(np.abs(y[keep]), 1e-6)
    return s, o, int(keep.sum()), float(np.median(rel)) if rel.size else 1.0


def aligned_fill_depth(z, mask, far, smooth, estimate):
    """z: profondità (metri) dell'immagine a cui si aggiunge lo strato; mask: zona; far: profondità del
    lato lontano; smooth: push-pull (v13); estimate: Depth Anything sull'immagine composta.
    Restituisce la profondità dello strato e la diagnostica per zona."""
    out = smooth.copy()
    lab, n = label_components(mask)
    reach = max(8, int(0.02 * max(W, H)))
    inside = distance_inside(mask, BLEND + 2)
    # scala globale: tutta l'immagine fuori dalla zona (escursione ampia, fit ben condizionato)
    known = ~mask & (z > 0)
    s_global, _, _, _ = robust_affine(estimate[known], 1 / z[known])
    report = []
    for k in range(n):
        zone = lab == k
        zmin = far[zone].min()
        band = fb.dilate(zone, reach) & ~mask & (z >= 0.9 * zmin) & (z > 0)
        x = estimate[band]; y = 1 / z[band]
        if x.size < MIN_POINTS:
            report.append((int(zone.sum()), int(x.size), None, "pochi punti"))
            continue
        # sfondo attorno alla zona quasi alla stessa distanza: la scala locale non si può stimare,
        # si tiene quella globale e si stima solo l'offset
        p10, p90 = np.percentile(y, [10, 90])
        narrow = (p90 - p10) < SPREAD * np.median(y)
        s, o, used, resid = robust_affine(x, y, s_global if narrow and s_global > 0 else None)
        if used < MIN_POINTS or resid > MAX_RESIDUAL or s <= 0:
            report.append((int(zone.sum()), used, resid, "residuo alto"))
            continue
        disp = s * estimate[zone] + o
        est = np.where(disp > 1e-6, 1 / np.maximum(disp, 1e-6), smooth[zone])
        est = np.maximum(est, 1.08 * z[zone])
        t = np.clip((inside[zone] - 1) / BLEND, 0.0, 1.0)   # bordo = push-pull, poi BLEND pixel di sfumatura
        # sfumatura in disparità: dal push-pull sul bordo alla stima all'interno
        blend = 1 / ((1 - t) / smooth[zone] + t / est)
        out[zone] = blend
        report.append((int(zone.sum()), used, resid, "stimata"))
    return np.maximum(out, 1.08 * z) * mask, report


def boundary_steps(depth, mask, z, far):
    """Salto relativo tra un pixel della zona e il vicino di sfondo noto fuori dalla zona."""
    steps = []
    for sy, sx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        q_z = np.roll(np.roll(z, sy, 0), sx, 1)
        q_in = np.roll(np.roll(mask, sy, 0), sx, 1)
        pair = mask & ~q_in & (q_z >= 0.9 * far)
        pair[0, :] = pair[-1, :] = False; pair[:, 0] = pair[:, -1] = False
        steps.append(np.abs(depth[pair] - q_z[pair]) / q_z[pair])
    return np.concatenate(steps)


def main():
    travel = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    rng = np.random.default_rng(0)
    z_true, ident = render()
    if (ident == 3).any():
        raise SystemExit("l'oggetto nascosto si vede nella foto: spostalo")
    z = fb.snap_edges(z_true)

    mask, far, seeds, seed_far = fb.occluded_ring(z, np.ones_like(z, bool), F, travel)
    smooth = fb.background_depth(z, mask, far, seeds, seed_far)

    z_comp, id_comp = render(skip_box=True)       # verità dietro la scatola (con l'oggetto nascosto)
    # immagine composta: fuori dalla zona la foto, dentro il riempimento (ideale: la scena vera)
    z_for_da = np.where(mask, z_comp, z_true)
    estimate = simulated_depth_anything(z_for_da, rng)
    aligned, report = aligned_fill_depth(z, mask, far, smooth, estimate)

    obj = mask & (id_comp == 3)
    print(f"Scena {W}x{H}, maxTravel = {travel} m, zona: {int(mask.sum())} pixel, oggetto nascosto nella zona: {int(obj.sum())} pixel")
    for k, (n, used, resid, how) in enumerate(report):
        r = f"{100 * resid:.2f}%" if resid is not None else "-"
        print(f"  zona {k}: {n} pixel, punti di sfondo usati {used}, residuo mediano {r} -> {how}")

    e_smooth = np.abs(smooth - z_comp)[obj] / z_comp[obj]
    e_est = np.abs(aligned - z_comp)[obj] / z_comp[obj]
    wall = mask & (id_comp == 0)
    w_smooth = np.abs(smooth - z_comp)[wall] / z_comp[wall]
    w_est = np.abs(aligned - z_comp)[wall] / z_comp[wall]
    st_smooth = boundary_steps(smooth, mask, z, far)
    st_est = boundary_steps(aligned, mask, z, far)
    print(f"\n  oggetto nascosto, errore di profondità: liscia {100 * e_smooth.mean():.1f}%, stimata {100 * e_est.mean():.2f}% "
          f"(95° perc. {100 * np.percentile(e_est, 95):.2f}%)")
    # gradino dentro la sfumatura: differenza tra le mediane di anelli successivi (stessa zona dell'oggetto)
    inside = distance_inside(mask, BLEND + 3)
    near_obj = fb.dilate(obj, BLEND + 3) & mask
    rings = [np.median(aligned[near_obj & (inside == k)] / smooth[near_obj & (inside == k)])
             for k in range(1, BLEND + 3) if (near_obj & (inside == k)).any()]
    ring_step = max(abs(b - a) for a, b in zip(rings, rings[1:])) if len(rings) > 1 else 0.0
    print(f"  oggetto, errore mediano: stimata {100 * np.median(e_est):.2f}%; gradino massimo tra anelli della sfumatura "
          f"vicino all'oggetto: {100 * ring_step:.2f}% (su {BLEND} anelli)")
    print(f"  parete nella zona: liscia {100 * w_smooth.mean():.2f}%, stimata {100 * w_est.mean():.2f}%")
    print(f"  gradino sul bordo della zona (verso lo sfondo noto): liscia max {100 * st_smooth.max():.2f}% "
          f"(99° {100 * np.percentile(st_smooth, 99):.2f}%), stimata max {100 * st_est.max():.2f}% "
          f"(99° {100 * np.percentile(st_est, 99):.2f}%)  [{st_est.size} coppie]")

    # caso degenere: stima pessima (rumore puro) -> la zona deve tornare al push-pull
    junk = rng.standard_normal(z.shape)
    fallback, rep2 = aligned_fill_depth(z, mask, far, smooth, junk)
    same = np.allclose(fallback[mask], np.maximum(smooth, 1.08 * z)[mask])
    print(f"  stima inutilizzabile: {[r[3] for r in rep2]} -> push-pull {'OK' if same else 'NO'}")

    ok = e_est.mean() < 0.05 and st_est.max() < 0.02 and same
    print("\nACCETTAZIONE:", "OK" if ok else "NON SUPERATA")


if __name__ == "__main__":
    main()
