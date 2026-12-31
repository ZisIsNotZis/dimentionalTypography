"""双挤出求交原型：S = {p : f_A(π_A(p)) <= 0 且 f_B(π_B(p)) <= 0}。

π_A(p) = (x, y)（A 在前视图）；π_B(p) = (e1·p, e2·p) 由旋转矩阵 R_B 决定
（e1, e2 为 R_B 前两列），外加各向异性缩放 (sx, sy)。F = max(f_A, f_B)，
Marching Cubes 取 level 0。结构保证：沿 π_A 核（z 轴）剪影 ≈ A，
沿 π_B 核剪影 ≈ B（除被对方裁剪处）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage import measure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dimensional_typography.raster import render_mask  # noqa: E402
from dimensional_typography.evaluate import dual_view_score  # noqa: E402
from dimensional_typography.fonts import default_font_path  # noqa: E402


def sdf2d(mask: np.ndarray) -> np.ndarray:
    """有符号距离场：内部为负，单位为像素。"""
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return (outside - inside).astype(np.float64)


def sample_sdf(sdf: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """xy: (..., 2) 世界坐标 [-1,1]^2 -> 采样 sdf（掩码像素中心约定）。"""
    res = sdf.shape[0]
    col = (xy[..., 0] * 0.5 + 0.5) * res - 0.5
    row = (1 - (xy[..., 1] * 0.5 + 0.5)) * res - 0.5
    return ndimage.map_coordinates(sdf, [row, col], order=1, mode="constant",
                                   cval=1e3)


def build_dual(mask_a, mask_b, R_b, scale_b=(1.0, 1.0), res3=96,
               offset_b=(0.0, 0.0)):
    """返回归一化到 [-1,1]^3 的 (verts, faces)。"""
    fa, fb = sdf2d(mask_a), sdf2d(mask_b)
    coords = np.linspace(-1, 1, res3)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    # π_A = (x, y)
    va = sample_sdf(fa, np.stack([X, Y], axis=-1))
    # π_B = (e1·p, e2·p) * scale
    e1, e2 = R_b[:, 0], R_b[:, 1]
    u = (e1[0] * X + e1[1] * Y + e1[2] * Z) * scale_b[0] + offset_b[0]
    v = (e2[0] * X + e2[1] * Y + e2[2] * Z) * scale_b[1] + offset_b[1]
    vb = sample_sdf(fb, np.stack([u, v], axis=-1))
    F = np.maximum(va, vb)
    verts, faces, _, _ = measure.marching_cubes(F, level=0.0)
    # marching_cubes 输出为索引坐标 (i, j, k)，spacing 1；换算回世界坐标
    verts = verts * (2.0 / (res3 - 1)) - 1.0
    return verts.astype(np.float64), faces.astype(np.int64)


def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=(4,))
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def spine_rotation(phi: float) -> np.ndarray:
    """B 的第一轴固定为 x 轴，第二轴在 y-z 平面转 phi（书脊式构造）。"""
    return np.array([[1.0, 0, 0],
                     [0, np.cos(phi), -np.sin(phi)],
                     [0, np.sin(phi), np.cos(phi)]])


def main():
    font = default_font_path()
    print("font:", font)
    mask_a = render_mask("A", font, res=48)
    mask_b = render_mask("B", font, res=48)
    print("ink A/B:", mask_a.sum(), mask_b.sum())

    # 基准：经典轴共享（R = I，π_B = (x, z)）
    for name, R, scale in [
        ("identity", np.eye(3), (1.0, 1.0)),
        ("spine_60", spine_rotation(np.radians(60)), (1.0, 1.0)),
        ("spine_120", spine_rotation(np.radians(120)), (1.0, 1.0)),
    ]:
        verts, faces = build_dual(mask_a, mask_b, R, scale, res3=80)
        print(f"{name}: verts={len(verts)} faces={len(faces)}")
        sc = dual_view_score(verts, faces, mask_a, mask_b, n_dirs=120, grid=40)
        print("  ", sc)

    # 随机搜索
    rng = np.random.default_rng(0)
    best = []
    for trial in range(24):
        R = random_rotation(rng)
        scale = (float(rng.uniform(0.8, 1.4)), float(rng.uniform(0.8, 1.4)))
        verts, faces = build_dual(mask_a, mask_b, R, scale, res3=64)
        if len(faces) == 0:
            continue
        sc = dual_view_score(verts, faces, mask_a, mask_b, n_dirs=80, grid=36)
        best.append((sc.get("dual_pair") or 0, sc["best_A"], sc["best_B"],
                     R.tolist(), scale))
        print(f"trial {trial}: dual={sc.get('dual_pair')} A={sc['best_A']} "
              f"B={sc['best_B']} scale={tuple(round(s, 2) for s in scale)}")
    best.sort(reverse=True)
    print("\nTOP 5:")
    for b in best[:5]:
        print(b[:3], "scale", tuple(round(s, 2) for s in b[4]))
    Path("evidence/dual_proto.json").write_text(json.dumps(
        {"top": best[:5]}, indent=1))


if __name__ == "__main__":
    main()
