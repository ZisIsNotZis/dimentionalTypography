"""包络对照（同一 φ/scale 下）：SDF-max 原始 / 平滑场 / 占据平滑；
并验证 O×O、H×E 的通用性。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage import measure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dimensional_typography.raster import render_mask  # noqa: E402
from dimensional_typography.evaluate import dual_view_score  # noqa: E402
from dimensional_typography.fonts import default_font_path  # noqa: E402
from dual_intersect import sdf2d, sample_sdf, spine_rotation  # noqa: E402
from render_views import render_contact  # noqa: E402


def field(mask_a, mask_b, R_b, scale_b, res3, offset_b=(0.0, 0.0)):
    fa, fb = sdf2d(mask_a), sdf2d(mask_b)
    coords = np.linspace(-1, 1, res3)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    va = sample_sdf(fa, np.stack([X, Y], axis=-1))
    e1, e2 = R_b[:, 0], R_b[:, 1]
    u = (e1[0] * X + e1[1] * Y + e1[2] * Z) * scale_b[0] + offset_b[0]
    v = (e2[0] * X + e2[1] * Y + e2[2] * Z) * scale_b[1] + offset_b[1]
    vb = sample_sdf(fb, np.stack([u, v], axis=-1))
    return va, vb


def mc(F, res3, level=0.0):
    verts, faces, _, _ = measure.marching_cubes(F, level=level)
    return (verts * (2.0 / (res3 - 1)) - 1.0).astype(np.float64), faces.astype(np.int64)


def main():
    font = default_font_path()
    R = spine_rotation(np.radians(85))
    scale = (0.85, 1.1)
    ma = render_mask("A", font, res=48)
    mb = render_mask("B", font, res=48)
    va, vb = field(ma, mb, R, scale, res3=96)
    F = np.maximum(va, vb)

    variants = {
        "raw": mc(F, 96),
        "smooth07": mc(ndimage.gaussian_filter(F, 0.7), 96),
        "occ": mc(ndimage.gaussian_filter((F <= 0).astype(float), 0.8), 96, level=0.5),
    }
    for name, (v, f) in variants.items():
        sc = dual_view_score(v, f, ma, mb, n_dirs=80, grid=36)
        print(f"A×B {name}: verts={len(v)} faces={len(f)} dual={sc.get('dual_pair')} "
              f"A={sc['best_A']} B={sc['best_B']}")
        render_contact(v, f, f"evidence/env_AB_{name}.png",
                       title=f"A x B envelope {name}")

    # 通用性：O×O、H×E
    for ta, tb in [("O", "O"), ("H", "E")]:
        ma2, mb2 = render_mask(ta, font, res=48), render_mask(tb, font, res=48)
        va2, vb2 = field(ma2, mb2, R, scale, res3=96)
        F2 = np.maximum(va2, vb2)
        v, f = mc(ndimage.gaussian_filter(F2, 0.7), 96)
        sc = dual_view_score(v, f, ma2, mb2, n_dirs=80, grid=36)
        print(f"{ta}×{tb}: verts={len(v)} faces={len(f)} dual={sc.get('dual_pair')} "
              f"A={sc['best_A']} B={sc['best_B']}")
        render_contact(v, f, f"evidence/env_{ta}{tb}.png",
                       title=f"{ta} x {tb} smooth07")


if __name__ == "__main__":
    main()
