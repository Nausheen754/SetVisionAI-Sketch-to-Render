"""Make the 3D room agree with the sketch the user drew.

The room built from a render (room_from_image.py) is only a guess: depth maps are relative, so the room can come out too
big, props too small or in the wrong place, and when you press "Make a sketch from this layout" the new drawing does not
look like the original.

Here the guess is corrected by analysis-by-synthesis, with no extra models:

  1. draw the layout's own line drawing from the render's camera (the same rasteriser that makes sketches),
  2. compare it with the user's sketch: every layout line should lie on a sketch line, and every sketch line should have a
     layout line close to it (a two-way chamfer distance),
  3. nudge the room size, the field of view, and each prop's position and size, one number at a time, keeping every change
     that makes the two drawings agree better.

The result is a Layout whose drawing from the render's camera is close to what the user drew, plus a score and an overlay
image (sketch in orange, model in blue) so the match can be checked by eye.

Honest limits: one sketch cannot say what is hidden, and the camera is assumed level at eye height, so this corrects what
the camera sees; it does not invent the rest of the room.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .camera import Camera, rasterize
from .geometry3d import build_meshes
from .layout import Layout

CAM_Y = 0.35     # same convention as room_from_image: the camera stands this far in from the south wall
CAM_H = 1.45


# ---------------------------------------------------------------- the sketch as a line map
def ink_mask(sketch: Image.Image, width: int) -> np.ndarray:
    """Bool map of the pen lines at `width` px wide. Works for dark-on-light and white-on-black drawings."""
    g = np.array(sketch.convert("L"))
    h0, w0 = g.shape
    # ignore a thin frame around the picture (screenshots and scans often have a border)
    m = max(2, int(0.012 * min(h0, w0)))
    g = g[m:-m, m:-m]
    h0, w0 = g.shape
    thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = g <= thr                                               # Otsu gives 0 for a pure black-and-white drawing
    ink = dark if dark.mean() < 0.5 else ~dark                    # lines are the minority
    h = max(16, int(round(width * h0 / w0)))
    f = cv2.resize(ink.astype(np.float32), (width, h), interpolation=cv2.INTER_AREA)
    return f > 0.18


def _dt(mask: np.ndarray) -> np.ndarray:
    """Distance (px) from every pixel to the nearest line pixel."""
    if not mask.any():
        return np.full(mask.shape, float(max(mask.shape)), np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)


# ---------------------------------------------------------------- the parameters of a layout, camera-relative
@dataclass
class _Spec:
    base: Layout
    L0: float                       # west wall distance from the camera at the start
    names: list
    v: np.ndarray                   # the parameter vector
    lo: np.ndarray
    hi: np.ndarray
    step: np.ndarray                # first step size per parameter (metres or degrees)
    obj_idx: list                   # per object: dict(param name -> index) ; wall items fix their depth
    op_idx: list


def _scale_for(base: Layout):
    return base


def _make_spec(lay: Layout, fov: float) -> _Spec:
    cam = lay.cameras[0] if lay.cameras else {}
    cx = float(cam.get("pos", [lay.width / 2])[0]) if cam else lay.width / 2
    L0 = cx
    names, v, lo, hi, st = [], [], [], [], []

    def add(n, val, a, b, s):
        names.append(n); v.append(float(np.clip(val, a, b))); lo.append(a); hi.append(b); st.append(s)

    add("fov", fov, 45.0, 90.0, 10.0)
    add("L", L0, 1.2, 6.0, 0.8)
    add("R", lay.width - L0, 1.2, 6.0, 0.8)
    add("D", lay.depth, 2.5, 10.0, 0.9)
    add("H", lay.height, 2.3, 3.4, 0.25)
    obj_idx = []
    for i, o in enumerate(lay.objects):
        idx = {}
        thin = o.d <= 0.2 and o.z > 0.2 or o.d <= 0.12                     # hangs on a wall
        s = max(0.25, 0.5 * max(o.w, o.h))
        idx["X"] = len(v); add(f"o{i}X", o.x - L0, -8.0, 8.0, s)
        idx["Y"] = len(v); add(f"o{i}Y", o.y, 0.3, 11.0, s)
        idx["w"] = len(v); add(f"o{i}w", o.w, max(0.1, 0.4 * o.w), min(6.0, 2.6 * o.w + 0.2), 0.3 * o.w + 0.05)
        idx["h"] = len(v); add(f"o{i}h", o.h, max(0.08, 0.4 * o.h), min(3.2, 2.2 * o.h + 0.2), 0.3 * o.h + 0.05)
        if not thin:
            idx["d"] = len(v); add(f"o{i}d", o.d, max(0.1, 0.5 * o.d), min(4.0, 2.4 * o.d + 0.2), 0.3 * o.d + 0.05)
        if o.z > 0.05:
            idx["z"] = len(v); add(f"o{i}z", o.z, 0.0, 3.0, 0.2)
        obj_idx.append(idx)
    op_idx = []
    for i, op in enumerate(lay.openings):
        idx = {}
        rel = op.offset - L0 if op.wall in ("north", "south") else op.offset
        idx["off"] = len(v); add(f"p{i}off", rel, -8.0, 11.0, 0.5)
        idx["wid"] = len(v); add(f"p{i}wid", op.width, 0.5, 3.0, 0.3)
        op_idx.append(idx)
    return _Spec(lay, L0, names, np.array(v), np.array(lo), np.array(hi), np.array(st), obj_idx, op_idx)


def _build(sp: _Spec, v: np.ndarray) -> tuple[Layout, Camera]:
    g = dict(zip(sp.names, v))
    lay = copy.deepcopy(sp.base)
    L, R, D, H = g["L"], g["R"], g["D"], g["H"]
    lay.width, lay.depth, lay.height = L + R, D, H
    for o, idx in zip(lay.objects, sp.obj_idx):
        o.x = L + v[idx["X"]]
        o.y = v[idx["Y"]]
        o.w, o.h = v[idx["w"]], v[idx["h"]]
        if "d" in idx:
            o.d = v[idx["d"]]
        if "z" in idx:
            o.z = v[idx["z"]]
    for op, idx in zip(lay.openings, sp.op_idx):
        off = v[idx["off"]] + (L if op.wall in ("north", "south") else 0.0)
        op.width = v[idx["wid"]]
        length = lay.wall_length(op.wall)
        op.offset = float(np.clip(off, 0.05, max(0.05, length - op.width - 0.05)))
    lens = 18.0 / math.tan(math.radians(g["fov"]) / 2.0)
    cam = Camera(name="from_render", pos=(L, CAM_Y, CAM_H), target=(L, CAM_Y + 5.0, CAM_H), lens_mm=lens)
    lay.cameras = [dict(name="from_render", pos=[round(L, 3), CAM_Y, CAM_H], target=[round(L, 3), CAM_Y + 5.0, CAM_H],
                        lens_mm=round(lens, 1))]
    return lay, cam


# ---------------------------------------------------------------- how well do the two drawings agree
def layout_lines(lay: Layout, cam: Camera, size) -> np.ndarray:
    lay = copy.copy(lay)
    lay.details = False                                              # fewer lines: the user's sketch is the big shapes
    view = rasterize(build_meshes(lay, ceiling=True), cam, size)
    return view.lines(2)[:, :, 0] > 0


class _Scorer:
    def __init__(self, ink: np.ndarray):
        self.ink = ink
        self.size = (ink.shape[1], ink.shape[0])
        self.dt_ink = _dt(ink)
        self.t = 0.08 * self.size[0]                                  # distances beyond this count the same (a miss is a miss)
        self.n_ink = max(int(ink.sum()), 1)
        self.prior = 0.0

    def cost(self, lines: np.ndarray) -> float:
        if not lines.any():
            return 2.0
        prec = float(np.minimum(self.dt_ink[lines], self.t).mean()) / self.t       # layout lines on sketch lines
        dt_l = _dt(lines)
        cov = float(np.minimum(dt_l[self.ink], self.t).mean()) / self.t            # sketch lines covered by layout lines
        return prec + 1.15 * cov + self.prior

    def agreement(self, lines: np.ndarray, tol: float | None = None) -> tuple[float, float]:
        """(share of the sketch's lines that have a model line nearby, share of the model's lines that sit on the sketch)."""
        tol = tol or 0.035 * self.size[0]
        if not lines.any():
            return 0.0, 0.0
        cov = float((_dt(lines)[self.ink] <= tol).mean())
        prec = float((self.dt_ink[lines] <= tol).mean())
        return cov, prec


def overlay(ink: np.ndarray, lines: np.ndarray, out_width: int = 560) -> Image.Image:
    """White page: the sketch in orange, the model's lines in blue (where they agree the colours meet)."""
    h, w = ink.shape
    page = np.full((h, w, 3), 252, np.uint8)
    page[cv2.dilate(ink.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (236, 124, 36)
    page[lines & ~ink] = (40, 90, 200)
    page[lines & ink] = (30, 30, 30)
    return Image.fromarray(page).resize((out_width, int(out_width * h / w)), Image.NEAREST)


# ---------------------------------------------------------------- the fit
def fit_layout_to_sketch(lay: Layout, sketch: Image.Image, fov: float = 65.0, work_width: int = 192, rounds: int = 6,
                         max_evals: int = 1400, prune: bool = True) -> tuple[Layout, dict]:
    """Nudge `lay` until its drawing from the render's camera matches `sketch`.
    -> (new Layout, report dict with before/after scores and an overlay image)."""
    lay.validate()
    ink = ink_mask(sketch, work_width)
    sc = _Scorer(ink)
    sp = _make_spec(lay, fov)
    v = sp.v.copy()
    evals = 0

    def score(vec):
        nonlocal evals
        evals += 1
        try:
            l2, cam = _build(sp, vec)
            return sc.cost(layout_lines(l2, cam, sc.size))
        except Exception:  # noqa: BLE001  (a degenerate candidate is simply a bad one)
            return 9.0

    best = score(v)
    start_cost = best
    l0, c0 = _build(sp, v)
    cov0, prec0 = sc.agreement(layout_lines(l0, c0, sc.size))

    # coarse search over the five global numbers first: the room is where a bad guess does the most damage and plain
    # one-at-a-time nudging gets stuck in a wrong-sized room
    names = sp.names
    for fv in (50.0, 65.0, 80.0):
        for Lv in (1.6, 2.6, 3.8):
            for Rv in (1.6, 2.6, 3.8):
                for Dv in (3.2, 4.6, 6.4, 8.5):
                    if evals >= max_evals // 3:
                        break
                    cand = v.copy()
                    cand[names.index("fov")], cand[names.index("L")] = fv, Lv
                    cand[names.index("R")], cand[names.index("D")] = Rv, Dv
                    c = score(cand)
                    if c < best - 1e-4:
                        best, v = c, cand

    for r in range(rounds):
        shrink = 0.65 ** r
        improved = False
        for k in range(len(v)):
            if evals >= max_evals:
                break
            for sgn in (1.0, -1.0):
                cand = v.copy()
                cand[k] = float(np.clip(v[k] + sgn * sp.step[k] * shrink, sp.lo[k], sp.hi[k]))
                if cand[k] == v[k]:
                    continue
                c = score(cand)
                if c < best - 1e-4:
                    best, v, improved = c, cand, True
                    break
        if not improved and r >= 2:
            break

    out, cam = _build(sp, v)

    # props that make the drawing worse (things the render invented) are dropped
    dropped = []
    if prune and out.objects:
        for i in range(len(out.objects) - 1, -1, -1):
            trial = copy.deepcopy(out)
            gone = trial.objects.pop(i)
            _, camt = _build(sp, v)
            c = sc.cost(layout_lines(trial, camt, sc.size))
            if c < best - 0.004:
                out, best = trial, c
                dropped.append(gone.name)
    cam = Camera(name="from_render", pos=tuple(out.cameras[0]["pos"]), target=tuple(out.cameras[0]["target"]),
                 lens_mm=out.cameras[0]["lens_mm"])
    lines = layout_lines(out, cam, sc.size)
    cov1, prec1 = sc.agreement(lines)
    out.validate()
    return out, dict(cost_before=start_cost, cost_after=best, coverage_before=cov0, coverage_after=cov1,
                     precision_before=prec0, precision_after=prec1, dropped=dropped[::-1], evals=evals,
                     fov=float(dict(zip(sp.names, v))["fov"]), overlay=overlay(ink, lines))
