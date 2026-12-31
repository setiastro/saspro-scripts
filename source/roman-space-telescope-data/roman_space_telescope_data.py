# Roman Space Telescope Data - a SetiAstro Suite Pro script
# Copyright (C) 2026 Franklin Marek - www.setiastro.com
# Licensed under the GNU General Public License v3.0
"""
Search MAST (STScI) for Nancy Grace Roman Space Telescope WFI images, download
only the image files, and open them in SASpro.

  * Search by object name, by coordinates ("55.636 -47.305" or
    "03:42:32 -47:18:18"), or by program ID.
  * Sky-cell images (Level 3, _coadd.asdf) are the recommended start: each is
    a 5000 x 5000 image at 0.055"/px on a fixed patch of sky, so every image of
    one sky cell, in any filter, shares one pixel grid. Single-detector images
    (Level 2, _cal.asdf) are the calibrated frames of one detector each.
  * Optionally averages the visits of each filter in a sky cell (no
    registration needed) and saves each average next to the downloads as a
    32-bit FITS with an exact WCS, e.g. 056m46x57y30_f158_10visits.fit.
    Every average is on ONE brightness scale (pixel = MJy/sr / 4096 + 0.001),
    so the sky cells of one filter go into a mosaic as they are and the
    filters keep their true ratios. The sky levels of the visits (and of the
    detectors inside each visit) are matched before averaging, so no straight
    lines are left where a visit or a detector ends.
  * Previews, catalogs and segmentation maps are never downloaded.
  * Public data: no MAST login is needed. Commissioning data are included.

Needs the astroquery, requests and asdf packages, which SASpro ships with.
Install it from Scripts > Script Repositories (setiastro/saspro-scripts), which
also brings its updates.
"""
from __future__ import annotations

import os
import shutil
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PyQt6.QtCore import QSettings, Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QDialog, QDoubleSpinBox,
    QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMessageBox, QProgressBar, QPushButton, QRadioButton,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout,
)

SCRIPT_NAME = "Roman Space Telescope Data"
SCRIPT_GROUP = "Data Download"
SCRIPT_ID = "setiastro.roman_space_telescope_data"
SCRIPT_VERSION = "1.0"
SCRIPT_AUTHOR = "Franklin Marek"

FILTERS = ("F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213")
SEARCH_LIMIT = 5000
SETTINGS = "scripts/roman_data/"
BIG_DOWNLOAD_GB = 5.0
OPEN_ASK_ABOVE = 6

_LIVE: set = set()      # running threads stay referenced until they finish


# ---------------------------------------------------------------------------
# MAST search (worker thread)
# ---------------------------------------------------------------------------
def _quiet_stdout():
    """astroquery prints progress; a windowed app may have no stdout."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")


def _parse_coords(text: str):
    """SkyCoord for 'ra dec' in degrees or sexagesimal, else None (a name)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    parts = text.replace(",", " ").split()
    if len(parts) == 2:
        try:
            return SkyCoord(float(parts[0]), float(parts[1]), unit="deg")
        except ValueError:
            pass
    if any(c.isdigit() for c in text) and (":" in text or "h" in text.lower()):
        try:
            return SkyCoord(text, unit=(u.hourangle, u.deg))
        except Exception:
            return None
    return None


def _resolve(target: str):
    """(SkyCoord, how) for a name or coordinates. Names use MAST's resolver."""
    c = _parse_coords(target)
    if c is not None:
        return c, "coordinates"
    from astroquery.mast import utils as mast_utils
    return mast_utils.resolve_object(target), "name"


def _cell(v) -> str:
    try:
        if np.ma.is_masked(v):
            return ""
    except Exception:
        pass
    s = str(v)
    return "" if s in ("--", "None", "nan") else s


def _num(v) -> float:
    try:
        if np.ma.is_masked(v):
            return float("nan")
        return float(v)
    except Exception:
        return float("nan")


def search_mast(target: str, radius_arcmin: float, program: str, level: int,
                filters: list[str]):
    """Returns (rows, centre SkyCoord or None, note). Each row is a dict for one
    dataset with the one image file to download (filename, uri, size)."""
    _quiet_stdout()
    import astropy.units as u
    from astroquery.mast import MastMissions

    m = MastMissions(mission="roman")
    crit = {"dataset_category": "skycell" if level == 3 else "detector"}
    if level == 2:
        crit["exposure_type"] = "WFI_IMAGE"
    if program:
        crit["program"] = int(program)
    if filters and len(filters) < len(FILTERS):
        crit["optical_element"] = list(filters)
    cols = ["fileSetName", "product_type", "optical_element", "exposure_time",
            "skycell_name", "program", "program_title", "exposure_start_time",
            "visit_start_time",
            "exposure_grouping", "detector", "access", "ra", "dec"]

    centre, notes = None, []
    if target:
        centre, how = _resolve(target)
        if how == "name":
            notes.append(f"{target} = RA {centre.ra.deg:.4f}, Dec {centre.dec.deg:+.4f}")
        t = m.query_region(centre, radius=radius_arcmin * u.arcmin, limit=SEARCH_LIMIT,
                           select_cols=list(cols), **crit)
    else:
        t = m.query_criteria(limit=SEARCH_LIMIT, select_cols=list(cols), **crit)
    if t is None or len(t) == 0:
        return [], centre, "; ".join(notes)
    if len(t) >= SEARCH_LIMIT:
        notes.append(f"only the first {SEARCH_LIMIT} matches are listed: narrow the search "
                     "(smaller radius, a program ID or fewer filters)")

    rows = []
    for r in t:
        name = _cell(r["fileSetName"])
        if not name:
            continue
        cellname = _cell(r["skycell_name"]) if "skycell_name" in t.colnames else ""
        if level == 3:
            group = cellname or (name.split("_")[3] if name.count("_") >= 4 else name)
        else:
            group = name.rsplit("_", 2)[0]
        rows.append({
            "dataset": name,
            "filter": _cell(r["optical_element"]).upper(),
            "exptime": _num(r["exposure_time"]),
            "date": (_cell(r["exposure_start_time"]) or _cell(r["visit_start_time"]))[:16]
                    .replace("T", " "),
            "program": _cell(r["program"]),
            "title": _cell(r["program_title"]),
            "skycell": cellname,
            "detector": _cell(r["detector"]) if "detector" in t.colnames else "",
            "access": _cell(r["access"]) or "PUBLIC",
            "group": group,
            "ra": _num(r["ra"]), "dec": _num(r["dec"]),
        })

    # The one image file of each dataset, with its size (batched requests).
    want = "_coadd" if level == 3 else "_cal"
    prods = m.get_product_list([r["dataset"] for r in rows])
    files = {}
    for p in prods:
        if str(p["file_suffix"]) == want:
            files[str(p["dataset"])] = (str(p["filename"]), str(p["uri"]), int(p["size"]))
    kept = []
    for r in rows:
        f = files.get(r["dataset"])
        if f is None:
            continue
        r["filename"], r["uri"], r["size"] = f
        kept.append(r)
    if len(kept) < len(rows):
        notes.append(f"{len(rows) - len(kept)} dataset(s) have no {want} file yet")
    return kept, centre, "; ".join(notes)


class _SearchThread(QThread):
    done = pyqtSignal(object, object, str)
    failed = pyqtSignal(str)

    def __init__(self, *args):
        super().__init__(None)
        self.args = args

    def run(self):
        try:
            rows, centre, note = search_mast(*self.args)
            self.done.emit(rows, centre, note)
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Download + optional visit combine (worker thread)
# ---------------------------------------------------------------------------
def _download_base() -> str:
    """The URL astroquery's MastMissions.download_file builds for Roman."""
    try:
        from astroquery.mast import conf
        server = str(conf.server).rstrip("/")
    except Exception:
        server = "https://mast.stsci.edu"
    return server + "/search/roman/api/v0.1/retrieve_product?product_name="


def _get(node, key, default=None):
    try:
        if key in node:
            return node[key]
    except Exception:
        pass
    return getattr(node, key, default)


def skycell_wcs_cards(wcsinfo) -> dict:
    """FITS TAN cards for a Roman sky-cell image, from its meta.wcsinfo. A sky
    cell is a plain gnomonic grid with no distortion, so these describe it
    exactly (checked on program 1089: the files' own footprint corners to
    0.0 px, Gaia stars to 0.2 px). x_ref / y_ref are 0-based, hence the + 1.
    Empty unless it is the north-up, axis-aligned TAN layout that was checked."""
    try:
        if str(_get(wcsinfo, "projection", "") or "").strip().upper() != "TAN":
            return {}
        if abs(float(_get(wcsinfo, "orientation_ref", 0.0) or 0.0)) > 1e-9:
            return {}
        rot = np.asarray(_get(wcsinfo, "rotation_matrix"), dtype=float).reshape(2, 2)
        if rot[0, 1] != 0.0 or rot[1, 0] != 0.0:
            return {}
        cd = rot * float(_get(wcsinfo, "pixel_scale_ref"))
        cards = {
            "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CUNIT1": "deg", "CUNIT2": "deg",
            "CRVAL1": float(_get(wcsinfo, "ra_ref")), "CRVAL2": float(_get(wcsinfo, "dec_ref")),
            "CRPIX1": float(_get(wcsinfo, "x_ref")) + 1.0,
            "CRPIX2": float(_get(wcsinfo, "y_ref")) + 1.0,
            "CD1_1": float(cd[0, 0]), "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": float(cd[1, 1]),
            "RADESYS": "ICRS",
        }
    except Exception:
        return {}
    nums = [v for v in cards.values() if isinstance(v, float)]
    return cards if all(np.isfinite(nums)) and cd[0, 0] != 0.0 and cd[1, 1] != 0.0 else {}


def save_fits(img, meta, path: Path) -> None:
    """Write a 32-bit float mono FITS with the metadata's header, through a
    .part file so a failed write never leaves a broken file under the name."""
    from astropy.io import fits
    hdr = fits.Header()
    src = meta.get("fits_header") if isinstance(meta, dict) else None
    if src is not None:
        for card in src.cards:
            k = card.keyword
            if k in ("SIMPLE", "BITPIX", "EXTEND", "BSCALE", "BZERO") or k.startswith("NAXIS"):
                continue
            try:
                hdr.append(card)
            except Exception:
                pass
    part = path.with_name(path.name + ".part")
    try:
        fits.PrimaryHDU(data=np.ascontiguousarray(img, dtype=np.float32),
                        header=hdr).writeto(part, overwrite=True)
        os.replace(part, path)
    finally:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass


# One brightness scale for every average this script saves:
#     pixel = (MJy/sr + SCALE_PEDESTAL) / SCALE_WHITE
# the same for every sky cell, filter and download, so the panels of a mosaic
# and the filters of a colour image stay on one scale. Until 2026-12-29 each
# average was scaled by its own darkest and brightest pixel: two sky cells of
# one filter then differed by up to 2.4x (the brightest star in each set the
# scale), and Mosaic Master asked about mixed linear and stretched panels and
# left seams.
# Roman's sky is near 0.1-2 MJy/sr and the noise takes pixels below zero, so a
# small pedestal keeps real pixels above 0.0, which stays "no data". The
# brightest pixels a coadd keeps are on the rim of a saturated star (the core
# itself is empty): 1000-3800 MJy/sr in program 1089, up to 6100 in the 66 s
# frames of program 1006. Above the white point they are set to 1.0.
SCALE_WHITE = 4096.0        # MJy/sr that spans pixel values 0 to 1
SCALE_PEDESTAL = 4.096      # MJy/sr: 0 MJy/sr is pixel value 0.001
SCALE_FLOOR = 1e-6          # a real pixel is never 0.0


def scale_for_saspro(img, data, unit: str) -> list[str]:
    """Bring `img` (float32, changed in place) into SASpro's 0-1 range with
    0.0 = no data outside `data`. Returns the HISTORY lines for the scale."""
    if unit.replace(" ", "").lower() == "mjy/sr":
        img += np.float32(SCALE_PEDESTAL)
        img /= np.float32(SCALE_WHITE)
        vals = img[data]
        n_hi = int(np.count_nonzero(vals > 1.0))
        n_lo = int(np.count_nonzero(vals < SCALE_FLOOR))
        del vals
        np.clip(img, np.float32(SCALE_FLOOR), np.float32(1.0), out=img)
        img[~data] = 0.0
        hist = [f"Scaled to 0-1 for SASpro: {unit} = pixel * {SCALE_WHITE:.9g} - {SCALE_PEDESTAL:.9g} "
                "(0 = no data)",
                "The same scale in every file this script saves (one scale for all "
                "sky cells and filters)"]
        if n_hi or n_lo:
            hist.append(f"{n_hi} pixel(s) above the white point set to 1, "
                        f"{n_lo} below the floor set to {SCALE_FLOOR:g}")
        return hist
    # Not MJy/sr (no known Roman sky-cell product): this image's own range.
    lo = float(img[data].min()) if data.any() else 0.0
    shift = -lo if lo < 0.0 else 0.0
    if shift:
        img[data] += np.float32(shift)
    hi = float(img.max())
    div = hi if hi > 1.0 else 1.0
    if div != 1.0:
        img /= np.float32(div)
    return [f"Scaled to 0-1 for SASpro: {unit} = pixel * {div:.9g} - {shift:.9g} (0 = no data)",
            "This image's own range: not comparable with other files without a rescale"]


# ---- sky matching between the visits ----------------------------------------
# Every detector exposure in a visit image has its own sky level, and a visit
# can cover only part of a sky cell. Measured in program 1089, F213: visit
# 06046 covers 59 % of one cell and its detectors sit 0.02 to 0.09 MJy/sr above
# the other visits, on a sky of 1.13. A plain average shows that as straight
# lines where a detector or a visit ends. The files say which exposures made
# each pixel (`context`), so every patch of pixels made by the same exposures
# gets one sky offset, solved from the places where visits overlap: there the
# true sky is the same in all of them and drops out.
MATCH_BLOCK = 20            # px, side of the blocks the visits are compared in
MATCH_MIN_BLOCKS = 12       # a patch needs this many blocks to get its own offset
MATCH_SMOOTH = 8.0          # blocks: scale of the slow change left inside a patch
MATCH_SIGNAL = 0.02         # a bright block may differ by this share of its signal


def _cut_blocks(a):
    B = MATCH_BLOCK
    H, W = a.shape[0] // B, a.shape[1] // B
    return a[:H * B, :W * B].reshape(H, B, W, B).transpose(0, 2, 1, 3).reshape(H * W, B * B)


def _patch_map(ctx, shape):
    """Label image (uint16) of the pixels made by the same detector exposures.
    Patches too small to measure take the label of the nearest measurable one."""
    if ctx is None:
        return np.zeros(shape, np.uint16)
    import cv2
    c = np.asarray(ctx)
    if c.ndim == 2:
        c = c[None]
    if c.shape[1:] != tuple(shape):
        return np.zeros(shape, np.uint16)
    key = c[0].astype(np.uint64)                   # one number per combination
    for plane in c[1:]:
        key = key * np.uint64(0x9E3779B97F4A7C15) + plane.astype(np.uint64)
    # candidates from every 4th pixel, then only those that fill whole blocks
    # (scattered pixels and thin slivers do not)
    cand, n = np.unique(key[2::4, 2::4], return_counts=True)
    cand = cand[n >= MATCH_MIN_BLOCKS * (MATCH_BLOCK // 4) ** 2 // 2]
    if cand.size == 0 or cand.size > 60000:
        return np.zeros(shape, np.uint16)

    def label(table):
        at = np.minimum(np.searchsorted(table, key), table.size - 1)
        return np.where(table[at] == key, at, -1).astype(np.int32)

    lab = label(cand)
    bl = _cut_blocks(lab)
    mode = np.median(bl, axis=1).astype(np.int64)
    whole = (mode >= 0) & ((bl == mode[:, None]).mean(axis=1) >= 0.9)
    good = np.flatnonzero(np.bincount(mode[whole], minlength=cand.size) >= MATCH_MIN_BLOCKS)
    if good.size == 0:
        return np.zeros(shape, np.uint16)
    if good.size < cand.size:
        lut = np.full(cand.size + 1, -1, np.int32)  # the last entry serves label -1
        lut[good] = np.arange(good.size)
        lab = lut[lab]
    gap = lab < 0
    if gap.any():
        _, near = cv2.distanceTransformWithLabels(gap.astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        table = np.zeros(int(near.max()) + 1, np.int32)
        table[near[~gap]] = lab[~gap]
        lab = np.where(gap, table[near], lab)
    return lab.astype(np.uint16)


def _visit_flux(res, sig_s, lab, keep, sig):
    """How much brighter each visit records the same source, from the way its
    residual follows the signal inside single patches. 0 when a visit has too
    little signal to tell, and never more than 5 %."""
    out = np.zeros(res.shape[0])
    for i in range(res.shape[0]):
        k = np.flatnonzero(keep[i] & (sig_s > 5.0 * sig))
        if k.size < 200:
            continue
        inv = np.unique(lab[i, k], return_inverse=True)[1].ravel()
        n = np.bincount(inv)
        x = sig_s[k] - (np.bincount(inv, sig_s[k]) / n)[inv]
        y = res[i, k] - (np.bincount(inv, res[i, k]) / n)[inv]
        w = 1.0 / (sig * sig + (MATCH_SIGNAL * sig_s[k]) ** 2)
        for _ in range(4):
            xx = float((w * x * x).sum())
            if not xx > 1e4:                        # slope known to 1 % or better only
                break
            a = float((w * x * y).sum()) / xx
            e = np.abs(y - a * x) * np.sqrt(w)
            w = np.where(e < 4.0 * 1.4826 * max(float(np.median(e)), 1e-9), w, 0.0)
            out[i] = a
    return np.clip(out, -0.05, 0.05)


def _solve_visit_skies(val, wt, lab, npatch):
    """Offsets per patch. val, wt, lab: (visits, blocks); val is NaN and lab -1
    where a visit has no usable block. Returns (offsets, residuals, how much each
    block says about the sky: 1 on empty sky, near 0 on a bright galaxy)."""
    ok = lab >= 0
    V = val.shape[0]
    L = np.maximum(lab, 0)
    multi = ok.sum(axis=0) >= 2
    raw = v0 = np.where(ok, val, 0.0)
    flux = np.zeros(V)
    sky = float(np.median(val[ok]))
    spread = 1.4826 * float(np.median(np.abs(val[ok] - sky)))
    cnt = np.bincount(lab[ok], minlength=npatch).astype(float)
    off = np.zeros(npatch)
    keep = ok.copy()
    sig = 1.0
    seen = np.zeros(npatch, bool)
    for _ in range(8):
        w = np.where(keep, wt, 0.0)
        sw = w.sum(axis=0)
        has = sw > 0
        S = np.where(has, (w * (v0 - off[L])).sum(axis=0) / np.where(has, sw, 1.0), 0.0)
        res = np.where(ok, v0 - off[L] - S, 0.0)
        faint = keep & multi & (S < sky + spread)
        if int(faint.sum()) < 50:
            faint = keep & multi
        sig = max(1.4826 * float(np.median(np.abs(res[faint]))), 1e-9) if faint.any() else 1e-9
        var = sig * sig + (MATCH_SIGNAL * np.maximum(S - sky, 0.0)) ** 2
        pair = multi & (keep.sum(axis=0) >= 2)
        A = np.zeros((npatch, npatch))
        b = np.zeros(npatch)
        for i in range(V):
            ki = keep[i] & pair
            wi = w[i] / var
            np.add.at(A, (L[i, ki], L[i, ki]), wi[ki])
            np.add.at(b, L[i, ki], (wi * v0[i])[ki])
            for j in range(V):
                kj = ki & keep[j]
                q = (wi * w[j] / np.where(has, sw, 1.0))[kj]
                np.add.at(A, (L[i, kj], L[j, kj]), -q)
                np.add.at(b, L[i, kj], -q * v0[j, kj])
        seen = np.diag(A) > 0
        if not seen.any():
            return np.zeros(npatch), np.zeros_like(v0), np.ones(val.shape[1])
        scale = float(np.diag(A)[seen].mean())
        A += np.outer(cnt, cnt) * scale / cnt.sum() ** 2       # the mean sky level stays
        A[np.diag_indices(npatch)] += 1e-7 * scale
        off = np.linalg.solve(A, b)
        off[~seen] = 0.0
        # A visit can record sources a percent or two brighter than the others
        # (06046: 1.9 % in two cells). Left in, that reads as sky under a galaxy.
        # It is only taken out of this comparison: the pixels keep their flux.
        S = np.where(has, (w * (v0 - off[L])).sum(axis=0) / np.where(has, sw, 1.0), 0.0)
        sig_s = np.maximum(S - sky, 0.0)
        flux = _visit_flux(np.where(ok, raw - off[L] - S, 0.0), sig_s, lab, keep & pair, sig)
        v0 = np.where(ok, raw - flux[:, None] * sig_s, 0.0)
        res = np.where(ok, v0 - off[L] - S, 0.0)
        keep = ok & (np.abs(res) < 4.0 * np.sqrt(var))
    # a patch no other visit overlaps: the middle offset of its own visit
    for i in range(V):
        mine = np.unique(lab[i][ok[i]])
        lost = mine[~seen[mine]]
        if lost.size and seen[mine].any():
            off[lost] = np.median(off[mine[seen[mine]]])
    w = np.where(keep, wt, 0.0)
    sw = w.sum(axis=0)
    S = np.where(sw > 0, (w * (v0 - off[L])).sum(axis=0) / np.where(sw > 0, sw, 1.0), 0.0)
    res = np.where(keep & multi, v0 - off[L] - S, np.nan)
    # Visits also differ by a percent or so in flux, which on a galaxy is far
    # more than the sky difference: bright blocks hardly count for the sky.
    return off, res, sig * sig / (sig * sig + (MATCH_SIGNAL * np.maximum(S - sky, 0.0)) ** 2)


class _Stopped(Exception):
    """The user pressed Cancel during an average."""


def match_visit_skies(paths, read, note=lambda text: None):
    """One sky correction image per visit: a callable k -> float32 image to
    subtract, and a line for the history. None when there is nothing to match."""
    if len(paths) < 2:
        return None, ""
    import cv2
    vals, wts, labs, maps = [], [], [], []
    base, shape = 0, None
    for i, p in enumerate(paths, 1):
        note(f"comparing the visits' skies, {i} of {len(paths)}")
        d, w, ok, ctx, _ = read(p, True)
        if shape is None:
            shape = d.shape
        elif d.shape != shape:
            return None, ""                         # the average itself reports it
        m = _patch_map(ctx, shape)
        del ctx
        mb = _cut_blocks(m)
        mode = np.median(mb, axis=1).astype(np.int64)
        use = ((mb == mode[:, None]).mean(axis=1) >= 0.9) & (_cut_blocks(ok).mean(axis=1) >= 0.98)
        v = np.full(use.size, np.nan)
        db, okb = _cut_blocks(d)[use], _cut_blocks(ok)[use]
        mean = (db * okb).sum(axis=1) / np.maximum(okb.sum(axis=1), 1)
        v[use] = np.median(np.where(okb, db, mean[:, None]), axis=1)   # empty pixels: no pull
        q = np.zeros(use.size)
        q[use] = np.median(_cut_blocks(w)[use], axis=1)
        l = np.full(use.size, -1, np.int64)
        l[use] = mode[use] + base
        vals.append(v)
        wts.append(q)
        labs.append(l)
        maps.append((m, base))
        base += int(m.max()) + 1
    val, wt, lab = np.array(vals), np.array(wts), np.array(labs)
    if not ((lab >= 0).sum(axis=0) >= 2).sum() >= 100:
        return None, ""                             # the visits hardly overlap
    off, res, trust = _solve_visit_skies(val, wt, lab, base)
    H, W = shape[0] // MATCH_BLOCK, shape[1] // MATCH_BLOCK

    def correction(k):
        m, b0 = maps[k]
        out = off[b0:b0 + int(m.max()) + 1].astype(np.float32)[m]
        # what is left changes slowly inside a detector: smoothed over blocks,
        # never outside the range that was measured
        r = res[k].reshape(H, W)
        have = np.isfinite(r) * trust.reshape(H, W)
        num = cv2.GaussianBlur(np.nan_to_num(r) * have, (0, 0), MATCH_SMOOTH, borderType=cv2.BORDER_CONSTANT)
        den = cv2.GaussianBlur(have, (0, 0), MATCH_SMOOTH, borderType=cv2.BORDER_CONSTANT)
        slow = (num / (den + 0.02)).astype(np.float32)      # fades to 0 where nothing was measured
        full = cv2.resize(slow, (W * MATCH_BLOCK, H * MATCH_BLOCK), interpolation=cv2.INTER_LINEAR)
        out[:full.shape[0], :full.shape[1]] += full
        return out

    used = off[np.unique(lab[lab >= 0])]
    line = (f"Sky levels of the visits matched before averaging: {used.size} detector patches, "
            f"offsets {used.min():+.4f} to {used.max():+.4f}")
    return correction, line


def combine_visits(paths: list[str], note=lambda text: None):
    """Inverse-variance weighted mean of sky-cell images that share one pixel
    grid (the visits of one filter in one sky cell). Returns (image in [0, 1]
    with 0.0 = no data and on the script's one brightness scale
    (scale_for_saspro), metadata with a FITS header and, for sky cells, an
    exact TAN WCS). The visits' sky levels are matched first
    (match_visit_skies); their flux is not changed. note(text) is called
    before each visit and may raise _Stopped."""
    import asdf
    from astropy.io import fits

    def read(p, want_context=False):
        with asdf.open(p, lazy_load=True, memmap=False) as af:
            r = af.tree["roman"]
            d = np.asarray(_get(r, "data"), dtype=np.float32)
            w = _get(r, "weight")
            w = (np.asarray(w, dtype=np.float32) if w is not None
                 else np.isfinite(d).astype(np.float32))
            ctx = _get(r, "context") if want_context else None
            ctx = np.array(ctx) if ctx is not None else None
            meta = _get(r, "meta", {})
            ci = _get(meta, "coadd_info", {})
            wi = _get(meta, "wcsinfo", None)
            info = (_num(_get(ci, "exposure_time", 0.0)) or 0.0, dict(wi) if wi is not None else {})
        ok = np.isfinite(d) & (w > 0)
        return np.where(ok, d, np.float32(0)), np.where(ok, w, np.float32(0)), ok, ctx, info

    try:
        sky_of, sky_line = match_visit_skies(paths, read, note)
    except _Stopped:
        raise
    except Exception as e:                          # the average is still worth having
        sky_of, sky_line = None, f"Sky levels of the visits NOT matched ({type(e).__name__}: {e})"

    acc = wsum = None
    texp, n = 0.0, 0
    wcsinfo = None
    for k, p in enumerate(paths):
        note(f"averaging, {k + 1} of {len(paths)}")
        d, w, ok, _, info = read(p)
        texp += info[0]
        if wcsinfo is None:
            wcsinfo = info[1]
        if sky_of is not None:
            d = np.where(ok, d - sky_of(k), np.float32(0))
        if acc is None:
            acc, wsum = d * w, w
        elif d.shape != acc.shape:
            raise ValueError(f"{Path(p).name} is {d.shape}, the others {acc.shape}: "
                             "not the same sky cell grid")
        else:
            acc += d * w
            wsum += w
        n += 1
    img = np.zeros_like(acc)
    np.divide(acc, wsum, out=img, where=wsum > 0)

    hdr = fits.Header()
    try:
        from setiastro.saspro.imageops.asdf_io import read_asdf
        hdr = read_asdf(paths[0])[1]
    except Exception:
        pass
    unit = str(hdr.get("BUNIT", "") or "file units")

    # SASpro's [0, 1] range, keeping 0.0 = no data where no visit landed.
    scale_hist = scale_for_saspro(img, wsum > 0, unit)
    tan = {} if "CTYPE1" in hdr else skycell_wcs_cards(wcsinfo or {})
    if tan:                            # without gwcs the reader attaches no WCS
        hist = [str(h) for h in hdr.get("HISTORY", []) if not str(h).startswith("No WCS attached")]
        hdr.remove("HISTORY", ignore_missing=True, remove_all=True)
        for h in hist:
            hdr["HISTORY"] = h
        for k, v in tan.items():
            hdr[k] = v
        hdr["HISTORY"] = "WCS: the sky cell's exact TAN grid, from the file's meta.wcsinfo"
    hdr["EXPTIME"] = (round(texp, 3), "[s] summed over the combined visits")
    hdr["NCOMBINE"] = (n, "visit images combined")
    hdr["HISTORY"] = (f"Inverse-variance weighted mean of {n} Roman sky-cell visit images "
                      "(Roman Space Telescope Data script)")
    if sky_line:
        hdr["HISTORY"] = sky_line
    for h in scale_hist:
        hdr["HISTORY"] = h
    for p in paths:
        hdr["HISTORY"] = Path(p).name
    meta = {"original_header": hdr, "fits_header": hdr, "bit_depth": "32-bit floating point",
            "is_mono": True, "original_format": "fits"}
    try:
        from setiastro.saspro.legacy.image_manager import attach_wcs_to_metadata
        meta = attach_wcs_to_metadata(meta, hdr)
    except Exception:
        pass
    return img, meta


class _DownloadThread(QThread):
    progress = pyqtSignal(int, str)            # 0..1000 of all bytes, status text
    combined = pyqtSignal(object, object, str, str)  # image, metadata, view name, saved FITS ("" = not saved)
    finished_all = pyqtSignal(list, list, bool)  # paths, errors, cancelled

    def __init__(self, items: list[dict], folder: str, combine: bool):
        super().__init__(None)
        self.items, self.folder, self.combine = items, folder, combine
        self._stop = threading.Event()

    def cancel(self):
        self._stop.set()

    def run(self):
        paths, errors = [], []
        try:
            self._download(paths, errors)
            if self.combine and paths and not self._stop.is_set():
                self._combine(paths, errors)
        except Exception as e:
            errors.append(f"{type(e).__name__}: {e}")
        self.finished_all.emit(paths, errors, self._stop.is_set())

    def _download(self, paths, errors):
        import requests
        base = _download_base()
        total = float(sum(it["size"] for it in self.items) or 1)
        done, n = 0, len(self.items)
        sess = requests.Session()
        for i, it in enumerate(self.items, 1):
            if self._stop.is_set():
                return
            dst = Path(self.folder) / it["filename"]
            if dst.is_file() and dst.stat().st_size == it["size"]:
                done += it["size"]
                paths.append(str(dst))
                self.progress.emit(int(1000 * done / total), f"{i}/{n}  {dst.name}: already downloaded")
                continue
            part = dst.with_name(dst.name + ".part")
            state = "done"
            try:
                with sess.get(base + quote(it["uri"], safe=""), stream=True, timeout=(20, 120)) as r:
                    r.raise_for_status()
                    expect = int(r.headers.get("content-length") or it["size"] or 0)
                    got, t0, tlast = 0, time.monotonic(), 0.0
                    with open(part, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            if self._stop.is_set():
                                break
                            f.write(chunk)
                            got += len(chunk)
                            now = time.monotonic()
                            if now - tlast > 0.25:
                                tlast = now
                                rate = got / 1e6 / max(1e-3, now - t0)
                                self.progress.emit(
                                    int(1000 * (done + got) / total),
                                    f"{i}/{n}  {dst.name}: {got / 1e6:.0f} of {expect / 1e6:.0f} MB, "
                                    f"{rate:.1f} MB/s")
                if self._stop.is_set():
                    part.unlink(missing_ok=True)
                    return
                if expect and got != expect:
                    raise IOError(f"received {got} of {expect} bytes")
                os.replace(part, dst)
                paths.append(str(dst))
            except Exception as e:
                errors.append(f"{dst.name}: {e}")
                state = "FAILED"
                try:
                    part.unlink(missing_ok=True)
                except OSError:
                    pass
            done += it["size"]
            self.progress.emit(int(1000 * done / total), f"{i}/{n}  {dst.name}: {state}")

    def _combine(self, paths, errors):
        by_name = {it["filename"]: it for it in self.items}
        groups: dict = {}
        for p in paths:
            it = by_name.get(Path(p).name)
            if it and it.get("skycell"):
                groups.setdefault((it["skycell"], it["filter"]), []).append(p)
        todo = [(k, v) for k, v in sorted(groups.items()) if len(v) >= 2]
        for j, ((cell, filt), ps) in enumerate(todo, 1):
            if self._stop.is_set():
                return
            head = f"Combining {len(ps)} {filt} visits of sky cell {cell} ({j}/{len(todo)})"

            def note(text, _head=head):
                if self._stop.is_set():
                    raise _Stopped()
                self.progress.emit(1000, f"{_head}: {text}")

            name = f"{cell}_{filt.lower()}_{len(ps)}visits"
            try:
                img, meta = combine_visits(ps, note)
            except _Stopped:
                return
            except Exception as e:
                errors.append(f"combine {cell} {filt}: {e}")
                continue
            saved = ""
            out = Path(self.folder) / (name + ".fit")
            self.progress.emit(1000, f"Saving {out.name} ({j}/{len(todo)})")
            try:
                save_fits(img, meta, out)
                saved = str(out)
            except Exception as e:
                errors.append(f"save {out.name}: {e}")
            self.combined.emit(img, meta, name, saved)


def _start(thread: QThread):
    _LIVE.add(thread)
    thread.finished.connect(lambda t=thread: _LIVE.discard(t))
    thread.start()


def _mb(n: float) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------
class RomanDataDialog(QDialog):
    COLS = ("Image", "Filter", "Exposure", "Observed (UTC)", "Program", "Size")

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("Roman Space Telescope Data")
        self.resize(1000, 720)
        self._search_thread = None
        self._dl_thread = None
        self._saved_avgs: list[str] = []
        self._rows: list[dict] = []
        self._build()
        self._load_settings()
        self._update_summary()

    # ---- layout ----
    def _build(self):
        lay = QVBoxLayout(self)

        intro = QLabel(
            "Public Nancy Grace Roman Space Telescope images from MAST (STScI). No login is "
            "needed; commissioning data are included. Only the image files are downloaded.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        box = QGroupBox("Search")
        g = QGridLayout(box)
        self.ed_target = QLineEdit()
        self.ed_target.setPlaceholderText("Object name, or RA Dec  (e.g.  NGC 1433   55.636 -47.305   03:42:32 -47:18:18)")
        self.sp_radius = QDoubleSpinBox()
        self.sp_radius.setRange(0.1, 60.0)
        self.sp_radius.setDecimals(1)
        self.sp_radius.setSuffix(" arcmin")
        self.sp_radius.setValue(3.0)
        self.ed_program = QLineEdit()
        self.ed_program.setPlaceholderText("optional, e.g. 1089")
        self.ed_program.setMaximumWidth(140)
        g.addWidget(QLabel("Target:"), 0, 0)
        g.addWidget(self.ed_target, 0, 1, 1, 3)
        g.addWidget(QLabel("Radius:"), 0, 4)
        g.addWidget(self.sp_radius, 0, 5)
        g.addWidget(QLabel("Program ID:"), 1, 0)
        g.addWidget(self.ed_program, 1, 1)

        self.rb_l3 = QRadioButton("Sky-cell images (Level 3, recommended)")
        self.rb_l2 = QRadioButton("Single-detector images (Level 2)")
        self.rb_l3.setChecked(True)
        self.rb_l3.setToolTip("_coadd.asdf: 5000 x 5000 px at 0.055\"/px on a fixed patch of sky. Every "
                              "image of one sky cell, in any filter, shares one pixel grid.")
        self.rb_l2.setToolTip("_cal.asdf: the calibrated frame of one detector from one exposure.")
        bg = QButtonGroup(self)
        bg.addButton(self.rb_l3)
        bg.addButton(self.rb_l2)
        g.addWidget(self.rb_l3, 1, 2)
        g.addWidget(self.rb_l2, 1, 3)

        frow = QHBoxLayout()
        frow.addWidget(QLabel("Filters:"))
        self.cb_filters = {}
        for f in FILTERS:
            cb = QCheckBox(f)
            cb.setChecked(True)
            self.cb_filters[f] = cb
            frow.addWidget(cb)
        frow.addStretch(1)
        g.addLayout(frow, 2, 0, 1, 5)
        self.bt_search = QPushButton("Search")
        self.bt_search.setDefault(True)
        self.bt_search.clicked.connect(self._search)
        g.addWidget(self.bt_search, 2, 5)
        lay.addWidget(box)

        self.lb_note = QLabel("")
        self.lb_note.setWordWrap(True)
        lay.addWidget(self.lb_note)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(len(self.COLS))
        self.tree.setHeaderLabels(list(self.COLS))
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setUniformRowHeights(True)
        hdr = self.tree.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, len(self.COLS)):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.itemChanged.connect(lambda *_: self._update_summary())
        lay.addWidget(self.tree, 1)

        srow = QHBoxLayout()
        b_all = QPushButton("Tick All")
        b_none = QPushButton("Clear Ticks")
        b_sel = QPushButton("Tick Highlighted")
        b_all.clicked.connect(lambda: self._tick_all(True))
        b_none.clicked.connect(lambda: self._tick_all(False))
        b_sel.clicked.connect(self._tick_highlighted)
        for b in (b_all, b_none, b_sel):
            srow.addWidget(b)
        srow.addStretch(1)
        self.lb_summary = QLabel("")
        srow.addWidget(self.lb_summary)
        lay.addLayout(srow)

        drow = QHBoxLayout()
        drow.addWidget(QLabel("Download to:"))
        self.ed_folder = QLineEdit()
        b_browse = QPushButton("Browse...")
        b_browse.clicked.connect(self._browse)
        drow.addWidget(self.ed_folder, 1)
        drow.addWidget(b_browse)
        lay.addLayout(drow)

        orow = QHBoxLayout()
        self.cb_open = QCheckBox("Open the images in SASpro when downloaded")
        self.cb_open.setChecked(True)
        self.cb_combine = QCheckBox("Also average the visits of each filter in a sky cell, saved as FITS")
        self.cb_combine.setToolTip(
            "Visits of one sky cell share one pixel grid, so no registration is needed. "
            "Inverse-variance weighted; areas no visit covered stay empty (0).\n"
            "Every average is on one brightness scale (pixel = MJy/sr / 4096 + 0.001), "
            "so the sky cells of a filter can go straight into Mosaic Master.\n"
            "Each average is saved in the download folder as a 32-bit FITS with its WCS, "
            "named like 056m46x57y30_f158_10visits.fit, and opened. Files already "
            "downloaded are not fetched again.")
        orow.addWidget(self.cb_open)
        orow.addWidget(self.cb_combine)
        orow.addStretch(1)
        lay.addLayout(orow)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.lb_status = QLabel("")
        lay.addWidget(self.progress)
        lay.addWidget(self.lb_status)

        brow = QHBoxLayout()
        brow.addStretch(1)
        self.bt_download = QPushButton("Download")
        self.bt_cancel = QPushButton("Cancel Download")
        self.bt_close = QPushButton("Close")
        self.bt_cancel.setEnabled(False)
        self.bt_download.clicked.connect(self._download)
        self.bt_cancel.clicked.connect(self._cancel)
        self.bt_close.clicked.connect(self.close)
        for b in (self.bt_download, self.bt_cancel, self.bt_close):
            brow.addWidget(b)
        lay.addLayout(brow)

    # ---- settings ----
    def _load_settings(self):
        s = QSettings()
        self.ed_target.setText(str(s.value(SETTINGS + "target", "", type=str)))
        self.sp_radius.setValue(float(s.value(SETTINGS + "radius", 3.0, type=float)))
        self.ed_program.setText(str(s.value(SETTINGS + "program", "", type=str)))
        (self.rb_l2 if int(s.value(SETTINGS + "level", 3, type=int)) == 2 else self.rb_l3).setChecked(True)
        chosen = str(s.value(SETTINGS + "filters", ",".join(FILTERS), type=str)).split(",")
        for f, cb in self.cb_filters.items():
            cb.setChecked(f in chosen)
        folder = str(s.value(SETTINGS + "folder", "", type=str))
        self.ed_folder.setText(folder or str(Path.home() / "Downloads" / "Roman"))
        self.cb_open.setChecked(bool(s.value(SETTINGS + "open", True, type=bool)))
        self.cb_combine.setChecked(bool(s.value(SETTINGS + "combine", False, type=bool)))

    def _save_settings(self):
        s = QSettings()
        s.setValue(SETTINGS + "target", self.ed_target.text().strip())
        s.setValue(SETTINGS + "radius", float(self.sp_radius.value()))
        s.setValue(SETTINGS + "program", self.ed_program.text().strip())
        s.setValue(SETTINGS + "level", 2 if self.rb_l2.isChecked() else 3)
        s.setValue(SETTINGS + "filters", ",".join(f for f, cb in self.cb_filters.items() if cb.isChecked()))
        s.setValue(SETTINGS + "folder", self.ed_folder.text().strip())
        s.setValue(SETTINGS + "open", self.cb_open.isChecked())
        s.setValue(SETTINGS + "combine", self.cb_combine.isChecked())

    # ---- search ----
    def _search(self):
        if self._search_thread is not None:
            return
        target = self.ed_target.text().strip()
        program = self.ed_program.text().strip()
        if program and not program.isdigit():
            QMessageBox.warning(self, "Roman Data", "The program ID is a number, such as 1089.")
            return
        if not target and not program:
            QMessageBox.information(self, "Roman Data", "Enter a target, a program ID, or both.")
            return
        filters = [f for f, cb in self.cb_filters.items() if cb.isChecked()]
        if not filters:
            QMessageBox.information(self, "Roman Data", "Tick at least one filter.")
            return
        self._save_settings()
        level = 2 if self.rb_l2.isChecked() else 3
        self.bt_search.setEnabled(False)
        self.lb_note.setText("Searching MAST...")
        self.tree.clear()
        self._rows = []
        self._update_summary()
        t = _SearchThread(target, float(self.sp_radius.value()), program, level, filters)
        t.done.connect(self._on_search_done)
        t.failed.connect(self._on_search_failed)
        t.finished.connect(self._on_search_finished)
        self._search_thread = t
        _start(t)

    def _on_search_finished(self):
        self._search_thread = None
        self.bt_search.setEnabled(True)

    def _on_search_failed(self, msg: str):
        self.lb_note.setText(f"Search failed: {msg}")

    def _on_search_done(self, rows, centre, note):
        self._rows = rows
        level = 2 if self.rb_l2.isChecked() else 3
        if not rows:
            self.lb_note.setText("No Roman images found. " + (note + ". " if note else "")
                                 + "Try a larger radius, other filters, or the other image level.")
            return
        groups: dict = {}
        for r in rows:
            groups.setdefault(r["group"], []).append(r)

        def sep(rs):
            if centre is None:
                return float("nan")
            ra = np.nanmedian([r["ra"] for r in rs])
            dec = np.nanmedian([r["dec"] for r in rs])
            if not (np.isfinite(ra) and np.isfinite(dec)):
                return float("nan")
            from astropy.coordinates import SkyCoord
            return float(SkyCoord(ra, dec, unit="deg").separation(centre).arcmin)

        order = []
        for g, rs in groups.items():
            d = sep(rs)
            order.append((d if np.isfinite(d) else 1e9, -len({r["filter"] for r in rs}), g))
        order.sort()

        self.tree.blockSignals(True)
        self.tree.clear()
        for d, _nf, g in order:
            rs = sorted(groups[g], key=lambda r: (FILTERS.index(r["filter"]) if r["filter"] in FILTERS else 99,
                                                  r["date"], r["dataset"]))
            nfilt = len({r["filter"] for r in rs})
            label = (f"Sky cell {g}" if level == 3 else f"Exposure {g}")
            if d < 1e8:
                label += f"   ({d:.1f}' from the target)"
            top = QTreeWidgetItem([label, f"{nfilt} filter{'s' if nfilt != 1 else ''}",
                                   f"{len(rs)} image{'s' if len(rs) != 1 else ''}", "",
                                   ", ".join(sorted({r['program'] for r in rs})),
                                   _mb(sum(r["size"] for r in rs))])
            top.setFlags(top.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
            top.setCheckState(0, Qt.CheckState.Unchecked)
            titles = sorted({r["title"] for r in rs if r["title"]})
            if titles:
                top.setToolTip(0, "\n".join(titles))
            for r in rs:
                name = r["dataset"] if level == 3 else f"{r['detector'] or r['dataset']}   {r['dataset']}"
                ch = QTreeWidgetItem([name, r["filter"],
                                      f"{r['exptime']:.0f} s" if np.isfinite(r["exptime"]) else "",
                                      r["date"], r["program"], _mb(r["size"])])
                ch.setData(0, Qt.ItemDataRole.UserRole, r)
                if r["access"].upper() == "PUBLIC":
                    ch.setFlags(ch.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    ch.setCheckState(0, Qt.CheckState.Unchecked)
                else:
                    ch.setFlags(ch.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                    ch.setToolTip(0, f"Not public yet ({r['access']})")
                top.addChild(ch)
            self.tree.addTopLevelItem(top)
        self.tree.blockSignals(False)
        if self.tree.topLevelItemCount() == 1:
            self.tree.topLevelItem(0).setExpanded(True)
        what = "sky cells" if level == 3 else "exposures"
        msg = f"{len(rows)} images in {len(groups)} {what}. Tick what to download (a {what[:-1]} ticks all its images)."
        if note:
            msg += f"  Note: {note}."
        self.lb_note.setText(msg)
        self._update_summary()

    # ---- ticks ----
    def _children(self):
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for j in range(top.childCount()):
                yield top.child(j)

    def _ticked(self) -> list[dict]:
        return [ch.data(0, Qt.ItemDataRole.UserRole) for ch in self._children()
                if (ch.flags() & Qt.ItemFlag.ItemIsUserCheckable)
                and ch.checkState(0) == Qt.CheckState.Checked]

    def _tick_all(self, on: bool):
        st = Qt.CheckState.Checked if on else Qt.CheckState.Unchecked
        for i in range(self.tree.topLevelItemCount()):
            self.tree.topLevelItem(i).setCheckState(0, st)

    def _tick_highlighted(self):
        for it in self.tree.selectedItems():
            if it.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                it.setCheckState(0, Qt.CheckState.Checked)

    def _update_summary(self):
        sel = self._ticked()
        self.lb_summary.setText(f"Ticked: {len(sel)} file{'s' if len(sel) != 1 else ''}, "
                                f"{_mb(sum(r['size'] for r in sel))}")
        busy = self._dl_thread is not None
        self.bt_download.setEnabled(bool(sel) and not busy)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Download Roman images to", self.ed_folder.text())
        if d:
            self.ed_folder.setText(d)

    # ---- download ----
    def _download(self):
        items = self._ticked()
        if not items or self._dl_thread is not None:
            return
        folder = self.ed_folder.text().strip()
        if not folder:
            QMessageBox.warning(self, "Roman Data", "Choose a download folder.")
            return
        try:
            Path(folder).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, "Roman Data", f"Cannot use that folder:\n{e}")
            return
        need = sum(it["size"] for it in items
                   if not ((Path(folder) / it["filename"]).is_file()
                           and (Path(folder) / it["filename"]).stat().st_size == it["size"]))
        avg_bytes = 0
        if self.cb_combine.isChecked():        # each saved average: 5000 x 5000 float32
            groups: dict = {}
            for it in items:
                if it.get("skycell"):
                    key = (it["skycell"], it["filter"])
                    groups[key] = groups.get(key, 0) + 1
            avg_bytes = 100_000_000 * sum(1 for v in groups.values() if v >= 2)
        free = shutil.disk_usage(folder).free
        if need + avg_bytes > free * 0.98:
            QMessageBox.warning(self, "Roman Data",
                                f"This needs {_mb(need + avg_bytes)} but the drive has {_mb(free)} free.")
            return
        if need > BIG_DOWNLOAD_GB * 1e9:
            ans = QMessageBox.question(
                self, "Roman Data",
                f"Download {_mb(need)} ({len(items)} files)?\n\nSTScI asks that Roman data not be "
                "downloaded in bulk: take the sky cells and filters you will process.")
            if ans != QMessageBox.StandardButton.Yes:
                return
        self._save_settings()
        t = _DownloadThread(items, folder, self.cb_combine.isChecked())
        t.progress.connect(self._on_progress)
        t.combined.connect(self._on_combined)
        t.finished_all.connect(self._on_download_done)
        t.finished.connect(self._on_download_finished)
        self._dl_thread = t
        self._open_after = self.cb_open.isChecked()
        self._saved_avgs = []
        self.bt_cancel.setEnabled(True)
        self.progress.setValue(0)
        self._update_summary()
        _start(t)

    def _cancel(self):
        if self._dl_thread is not None:
            self._dl_thread.cancel()
            self.lb_status.setText("Cancelling...")

    def _on_progress(self, v: int, text: str):
        self.progress.setValue(v)
        self.lb_status.setText(text)

    def _docman(self):
        mw = self.ctx.main_window() if self.ctx is not None else None
        return getattr(mw, "docman", None) or getattr(mw, "doc_manager", None)

    def _on_combined(self, img, meta, name, saved=""):
        dm = self._docman()
        if saved:
            self._saved_avgs.append(saved)
            if dm is not None:
                try:
                    dm.open_path(saved)   # as File > Open: the view belongs to the saved file
                    return
                except Exception as e:
                    self.ctx.log(f"Roman Data: could not open {Path(saved).name}: {e}")
        try:
            opening = getattr(dm, "opening_new_data", None)
            if dm is None or opening is None:
                self.ctx.open_new_document(img, metadata=meta, name=name)
            else:
                # New data, like a file opened: still linear, so SASpro shows it
                # display-stretched instead of near-black.
                with opening():
                    dm.open_array(np.asarray(img, dtype=np.float32), metadata=meta, title=name)
        except Exception as e:
            self.ctx.log(f"Roman Data: could not open the combined {name}: {e}")

    def _on_download_done(self, paths, errors, cancelled):
        lines = []
        if cancelled:
            lines.append(f"Cancelled after {len(paths)} file(s).")
        else:
            lines.append(f"Downloaded {len(paths)} file(s) to {self.ed_folder.text().strip()}.")
        if self._saved_avgs:
            lines.append(f"Saved {len(self._saved_avgs)} averaged image(s) as FITS in "
                         f"{Path(self._saved_avgs[0]).parent} "
                         f"({', '.join(Path(p).name for p in self._saved_avgs[:2])}"
                         f"{' ...' if len(self._saved_avgs) > 2 else ''}).")
            for p in self._saved_avgs:
                self.ctx.log(f"Roman Data: saved {p}")
        if errors:
            lines.append(f"{len(errors)} problem(s): " + "; ".join(errors[:3])
                         + (" ..." if len(errors) > 3 else ""))
            for e in errors:
                self.ctx.log(f"Roman Data: {e}")
        self.lb_status.setText("  ".join(lines))
        if cancelled or not paths or not self._open_after:
            return
        if len(paths) > OPEN_ASK_ABOVE:
            ans = QMessageBox.question(
                self, "Roman Data",
                f"Open all {len(paths)} images? Each sky-cell image takes about 100 MB of memory.")
            if ans != QMessageBox.StandardButton.Yes:
                return
        dm = self._docman()
        if dm is None:
            return
        for p in paths:
            try:
                dm.open_path(p)
            except Exception as e:
                self.ctx.log(f"Roman Data: could not open {Path(p).name}: {e}")

    def _on_download_finished(self):
        self._dl_thread = None
        self.bt_cancel.setEnabled(False)
        self._update_summary()

    def closeEvent(self, ev):
        if self._dl_thread is not None:
            self._dl_thread.cancel()
        try:
            self._save_settings()
        except Exception:
            pass
        super().closeEvent(ev)


def run(ctx):
    dlg = RomanDataDialog(ctx, ctx.main_window())
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
