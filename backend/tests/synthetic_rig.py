"""
Synthetic converging-rig scene with known geometry, rendered through a real calibration.

A textured plane (tilted like the professor's wall) carries a Gaussian bump and a groove (crack-like)
of known depth. Both cameras are rendered by ray casting, with different exposure and vignetting,
so tests can compare reconstructed depth against exact ground truth.
"""
import json
from pathlib import Path

import cv2
import numpy as np

CAL_PATH = Path(__file__).resolve().parent / "assets" / "calibration_cal_crack.app.json"

def load_calibration_dict(scale: float = 0.5):
    cal = json.loads(CAL_PATH.read_text())
    S = np.diag([scale, scale, 1.0])
    K0, K1 = S @ np.array(cal["K1"]), S @ np.array(cal["K2"])
    return cal, K0, K1, np.array(cal["R"]), np.array(cal["T"]), int(cal["image_width"] * scale), int(cal["image_height"] * scale)

def _fractal(h, w, seed=0):
    rng = np.random.default_rng(seed); out = np.zeros((h, w), np.float32)
    for size, amp in ((3, 0.5), (10, 0.7), (30, 0.6), (100, 0.4)):
        n = rng.standard_normal((h // size + 2, w // size + 2)).astype(np.float32)
        out += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return out

def relief(s, t, bump_mm=6.0, groove_mm=4.0):
    bump = bump_mm * np.exp(-((s - 25) ** 2 + (t + 10) ** 2) / (2 * 7.0 ** 2))
    groove = -groove_mm * np.exp(-((t - 8) ** 2) / (2 * 1.6 ** 2)) * (np.abs(s) < 45)
    return bump + groove

def render_pair(scale=0.5, normal=(0.43, -0.16, 0.89), dist=156.0, seed=3, bump_mm=6.0, groove_mm=4.0, noise=1.5):
    cal, K0, K1, R, t, w, h = load_calibration_dict(scale)
    n = np.array(normal, float); n /= np.linalg.norm(n)
    e1 = np.cross(n, [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    tex_res = 0.2  # mm per texture pixel
    tex = 128 + 28 * _fractal(1400, 1400, seed)
    def tex_lookup(s, t_):
        x = (s / tex_res + 700).astype(np.float32); y = (t_ / tex_res + 700).astype(np.float32)
        return cv2.remap(tex, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    def cast(K, Rc, tc):
        # camera-c pixel rays expressed in the camera-0 frame
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        rays_c = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T
        Rt = Rc.T; r = rays_c @ Rt.T; O = -Rt @ tc
        lam = (dist - n @ O) / (r @ n)
        for _ in range(8):                                     # fixed point: surface = plane + relief * n
            Xp = O + lam[..., None] * r
            s, t_ = Xp @ e1, Xp @ e2
            lam = (dist + relief(s, t_, bump_mm, groove_mm) - n @ O) / (r @ n)
        Xp = O + lam[..., None] * r
        return Xp, tex_lookup(Xp @ e1, Xp @ e2)
    X0, I0 = cast(K0, np.eye(3), np.zeros(3))
    X1, I1 = cast(K1, R, t)
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:h, 0:w]
    vign = 1.0 - 0.55 * (((xx - w * 0.6) / w) ** 2 + ((yy - h * 0.5) / h) ** 2)
    I1 = np.clip(0.6 * I1 * vign + rng.normal(0, noise, I1.shape), 0, 255)       # darker, vignetted, noisy
    I0 = np.clip(I0 + rng.normal(0, noise, I0.shape), 0, 255)
    to_bgr = lambda a: cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return dict(left=to_bgr(I0), right=to_bgr(I1), K0=K0, K1=K1, R=R, t=t, truth_xyz=X0, truth_z=X0[..., 2].astype(np.float32), w=w, h=h, cal=cal)
