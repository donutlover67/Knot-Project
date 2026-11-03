import numpy as np

from knotbot.core.types import CameraModel
from knotbot.topology.diagram import planar_diagram


def test_camera_roundtrip():
    cam = CameraModel.overhead(0.9, 640, 480, 45.0)
    pts = np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.01], [-0.3, 0.25, 0.02]])
    uv, z = cam.project(pts)
    assert np.allclose(uv[0], [cam.cx, cam.cy])
    assert uv[1, 0] > cam.cx and uv[1, 1] > cam.cy  # +x -> right, -y -> down
    back = cam.unproject(uv, z)
    assert np.allclose(back, pts, atol=1e-9)


def test_planar_diagram_single_crossing():
    # A loop: goes right, up, left and back down across the first strand (over it).
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0.5, 1, 0.5], [0.5, -1, 0.5]], float)
    d = planar_diagram(pts)
    assert len(d.crossings) == 1
    c = d.crossings[0]
    assert np.allclose(c.point, [0.5, 0.0])
    assert c.over_s > c.under_s
    assert np.isclose(c.under_s, 0.5)
    assert c.height_gap > 0.4
    assert len(d.passes()) == 2


def test_no_crossings_straight():
    pts = np.stack([np.linspace(0, 1, 10), np.zeros(10), np.zeros(10)], 1)
    assert planar_diagram(pts).crossings == []
