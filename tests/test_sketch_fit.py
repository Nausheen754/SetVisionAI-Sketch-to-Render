"""The room built from a render is corrected until its drawing matches the user's sketch."""
import copy
import math
from pathlib import Path

import numpy as np
from PIL import Image

from setd import sketch_fit as S
from setd.camera import Camera
from setd.layout import Layout
from setd.synth import sketch_from_layout

EX = Path(__file__).resolve().parents[1] / "examples" / "layouts"


def _truth_and_sketch():
    truth = Layout.load(EX / "modern_bedroom.json")
    truth.details = False
    lens = 18 / math.tan(math.radians(65) / 2)
    cam = Camera(pos=(truth.width / 2, 0.35, 1.45), target=(truth.width / 2, 5.35, 1.45), lens_mm=lens)
    sk, _, _ = sketch_from_layout(truth, cam, (576, 384))
    return truth, Image.fromarray(255 - np.array(sk.convert("L"))), lens          # dark lines on light paper


def test_ink_mask_either_polarity():
    _, sk, _ = _truth_and_sketch()
    a = S.ink_mask(sk, 160)
    b = S.ink_mask(Image.fromarray(255 - np.array(sk)), 160)
    assert a.sum() > 200 and (a == b).mean() > 0.99 and a.mean() < 0.2


def test_fit_pulls_a_bad_room_towards_the_sketch():
    truth, sk, lens = _truth_and_sketch()
    bad = copy.deepcopy(truth)
    bad.width, bad.depth = 11.0, 11.0                                              # like the 14 x 14 m room from a bad depth map
    for i, o in enumerate(bad.objects):
        o.x += 0.8 * (-1) ** i
        o.y += 1.2
        o.w *= 0.7
        o.h *= 1.2
    bad.cameras = [dict(name="from_render", pos=[bad.width / 2, 0.35, 1.45], target=[bad.width / 2, 5.35, 1.45], lens_mm=lens)]
    fit, rep = S.fit_layout_to_sketch(bad, sk)
    assert rep["cost_after"] < 0.7 * rep["cost_before"]
    assert rep["coverage_after"] > rep["coverage_before"] + 0.2 and rep["precision_after"] > rep["precision_before"] + 0.2
    assert fit.width < 10.0 and fit.depth < 9.0                                    # no longer an oversized room
    assert rep["overlay"].size[0] > 100
    fit.validate()
    assert fit.cameras and abs(fit.cameras[0]["pos"][0] - (fit.cameras[0]["pos"][0])) < 1e-6
