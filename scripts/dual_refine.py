"""细化 spine 家族搜索 + 渲染对比 + 4D 超平面截面对照。"""
from __future__ import annotations

import json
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
from dual_intersect import build_dual, spine_rotation, sdf2d, sample_sdf  # noqa: E402
from render_views import render_contact  # noqa: E402


def section_mesh(mask_a, mask_b, n4, c, res3=72):
    """4D 乘积 A×B 被超平面 n·p=c 截出的 3D 体：体素占据 + 平滑 + MC。"""
    n4 = np.asarray(n4, float); n4 /= np.linalg.norm(n4)
    # 构造以 n4 为法向的正交基 (e1, e2, e3, n4)，3D 点 p3 -> p4 = c*n4 + p3·基
    a = np.array([1.0, 0, 0, 0]) if abs(n4[0]) < 0.9 else np.array([0, 1.0, 0, 0])
    e1 = np.cross(np.eye(4)[0], n4) if False else None
    # Gram-Schmidt 手工：取两个与 n4 不共线的坐标轴
    axes = []
    for k in range(4):
        v = np.eye(4)[k] - n4 * (n4 @ np.eye(4)[k])
        if np.linalg.norm(v) > 1e-6 and all(abs(v @ u) < 1e-6 for u in axes):
            axes.append(v / np.linalg.norm(v))
        if len(axes) == 3:
            break
    B = np.stack(axes)  # (3, 4)
    coords = np.linspace(-1, 1, res3)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    p4 = (np.stack([X, Y, Z], axis=-1) @ B) + c * n4  # (res3,)^3 x 4
    xy = np.stack([p4[..., 0], p4[..., 1]], axis=-1)
    uv = np.stack([p4[..., 2], p4[..., 3]], axis=-1)
    inside = (sample_sdf(sdf2d(mask_a), xy) <= 0) & \
             (sample_sdf(sdf2d(mask_b), uv) <= 0)
    occ = ndimage.gaussian_filter(inside.astype(float), 0.8)
    verts, faces, _, _ = measure.marching_cubes(occ, level=0.5)
    verts = verts * (2.0 / (res3 - 1)) - 1.0
    return verts.astype(np.float64), faces.astype(np.int64)


def main():
    font = default_font_path()
    mask_a = render_mask("A", font, res=48)
    mask_b = render_mask("B", font, res=48)

    # 先渲染三个基准看视觉
    for name, R in [("identity", np.eye(3)),
                    ("spine_60", spine_rotation(np.radians(60))),
                    ("spine_120", spine_rotation(np.radians(120)))]:
        verts, faces = build_dual(mask_a, mask_b, R, (1.0, 1.0), res3=80)
        render_contact(verts, faces, f"evidence/dual_{name}.png",
                       title=f"A x B dual-intersect {name}")
        print("rendered", name, len(verts), len(faces))

    # spine 家族细扫
    results = []
    for deg in range(0, 180, 10):
        for sx in (0.9, 1.0, 1.1):
            for sy in (0.9, 1.0, 1.1):
                verts, faces = build_dual(mask_a, mask_b,
                                          spine_rotation(np.radians(deg)),
                                          (sx, sy), res3=64)
                if len(faces) == 0:
                    continue
                sc = dual_view_score(verts, faces, mask_a, mask_b,
                                     n_dirs=80, grid=36)
                results.append((sc.get("dual_pair") or 0, sc["best_A"],
                                sc["best_B"], deg, sx, sy))
    results.sort(reverse=True)
    print("\nspine top 8:")
    for r in results[:8]:
        print(f"dual={r[0]} A={r[1]} B={r[2]} phi={r[3]} scale=({r[4]},{r[5]})")

    # 4D 截面对照：法向 (1,0,1,0)/√2、(1,1,0,0)/√2 等
    for name, n4, c in [("sec_xu", [1, 0, 1, 0], 0.0),
                        ("sec_xy", [1, 1, 0, 0], 0.0),
                        ("sec_diag", [1, 1, 1, 1], 0.0)]:
        verts, faces = section_mesh(mask_a, mask_b, n4, c, res3=64)
        if len(faces) == 0:
            print(name, "empty"); continue
        sc = dual_view_score(verts, faces, mask_a, mask_b, n_dirs=80, grid=36)
        print(name, "verts", len(verts), sc)
        render_contact(verts, faces, f"evidence/section_{name}.png",
                       title=f"A x B 4D section {name}")

    Path("evidence/dual_refine.json").write_text(json.dumps(
        {"spine_top": results[:8]}, indent=1))


if __name__ == "__main__":
    main()
