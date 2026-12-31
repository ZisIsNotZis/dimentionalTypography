"""双挤出求交（dual extrusion intersection）——当前最优的 A×B 构造。

S = { p ∈ R³ : f_A(π_A(p)) ≤ 0 且 f_B(π_B(p)) ≤ 0 }

π_A(p) = (x, y)；π_B(p) = (e1·p, e2·p) 的各向异性缩放 + 平移，
(e1, e2) 由"spine"参数 φ 决定：e1 = x 轴（与 A 共享水平轴），
e2 在 y-z 平面转 φ。f_A、f_B 为字形掩码的有符号距离场。

结构保证：沿 π_A 的核（z 轴）看，剪影 = A（除被 B 裁剪处）；
沿 π_B 的核（e1×e2）看，剪影 = B（除被 A 裁剪处）。这不是线性
投影的 Minkowski 和——求交运算使两字形在不同方向各自由结构保证，
中间方向呈现真实的融合空间结构。F = max(f_A, f_B) 经高斯平滑后
Marching Cubes 取 level 0，得到带孔洞与角的真实光滑曲面。

历史：本构造由 scripts/dual_intersect.py 原型 + φ×scale×offset 搜索
确定（A×B φ=85、scale=(0.85,1.1) 时 dual_pair 0.707；O×O 0.696）。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import measure


def sdf2d(mask: np.ndarray) -> np.ndarray:
    """有符号距离场（内部为负，单位像素）。"""
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return (outside - inside).astype(np.float64)


def sample_sdf(sdf: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """世界坐标 [-1,1]² 采样（像素中心约定，同 raster.mask_points）。"""
    res = sdf.shape[0]
    col = (xy[..., 0] * 0.5 + 0.5) * res - 0.5
    row = (1 - (xy[..., 1] * 0.5 + 0.5)) * res - 0.5
    return ndimage.map_coordinates(sdf, [row, col], order=1, mode="constant",
                                   cval=1e3)


def spine_frame(phi_deg: float) -> np.ndarray:
    """返回 (e1, e2) 列向量组成的 (3, 2) 帧：e1 = x 轴，e2 在 y-z 平面转 φ。"""
    phi = np.radians(phi_deg)
    return np.array([[1.0, 0.0],
                     [0.0, np.cos(phi)],
                     [0.0, np.sin(phi)]])


def dual_intersect_mesh(mask_a: np.ndarray, mask_b: np.ndarray,
                        phi_deg: float = 85.0, scale_b=(0.85, 1.1),
                        offset_b=(0.0, 0.0), res3: int = 96,
                        smooth: float = 0.7):
    """返回 (verts, faces, views)，verts 归一化到 [-1,1]³。

    views = {"A": π_A 的核方向, "B": π_B 的核方向}（单位向量）。
    """
    frame = spine_frame(phi_deg)
    e1, e2 = frame[:, 0], frame[:, 1]
    fa, fb = sdf2d(mask_a), sdf2d(mask_b)
    coords = np.linspace(-1, 1, res3)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    va = sample_sdf(fa, np.stack([X, Y], axis=-1))
    u = (e1[0] * X + e1[1] * Y + e1[2] * Z) * scale_b[0] + offset_b[0]
    v = (e2[0] * X + e2[1] * Y + e2[2] * Z) * scale_b[1] + offset_b[1]
    vb = sample_sdf(fb, np.stack([u, v], axis=-1))
    F = np.maximum(va, vb)
    if smooth > 0:
        F = ndimage.gaussian_filter(F, smooth)
    verts, faces, _, _ = measure.marching_cubes(F, level=0.0)
    verts = (verts * (2.0 / (res3 - 1)) - 1.0).astype(np.float64)
    views = {"A": np.array([0.0, 0.0, 1.0]),
             "B": np.cross(e1, e2)}
    return verts, faces.astype(np.int64), views
