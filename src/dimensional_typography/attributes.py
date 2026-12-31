"""属性融合：把因子贡献编码为可视属性（渲染属性，非空间坐标）。

区分：空间维度（坐标）、内在维度（拓扑/弧长）、特征维度
（lift 的耦合特征）、渲染属性（颜色）。这里的颜色只做
"贡献编码"：乘积顶点 (a, b) 的颜色由两因子的径向位置决定，
使单色曲面上可读出 A/B 的相对贡献——不参与几何运算。

`radial_attributes`：每个因子的归一化半径 r ∈ [0, 1]
（以该因子点集最大半径归一化）。
`contribution_colors`：HSV 映射，色相由 (r_a, r_b) 的加权和决定。
"""
from __future__ import annotations

import colorsys

import numpy as np


def radial_attributes(points: np.ndarray, n_factors: int | None = None
                      ) -> np.ndarray:
    """(N, 2n) -> (N, n)：各因子的归一化半径。"""
    pts = np.asarray(points, float)
    n = n_factors or pts.shape[1] // 2
    out = np.empty((len(pts), n))
    for f in range(n):
        r = np.hypot(pts[:, 2 * f], pts[:, 2 * f + 1])
        out[:, f] = r / r.max() if r.max() > 0 else r
    return out


def contribution_colors(attrs: np.ndarray,
                        weight_a: float = 0.6) -> np.ndarray:
    """(N, n) 属性 -> (N, 3) RGB ∈ [0, 1]。色相 = w·r_0 + (1−w)·r_1
    （n > 2 时取前两因子；其余因子用饱和度调制）。"""
    a = np.asarray(attrs, float)
    hue = weight_a * a[:, 0] + (1 - weight_a) * (a[:, 1] if a.shape[1] > 1
                                                 else a[:, 0])
    sat = np.full(len(a), 0.85)
    if a.shape[1] > 2:
        sat = 0.6 + 0.35 * a[:, 2:].mean(axis=1)
    val = np.full(len(a), 0.95)
    out = np.empty((len(a), 3))
    for i in range(len(a)):
        out[i] = colorsys.hsv_to_rgb(float(hue[i] % 1.0),
                                     float(np.clip(sat[i], 0, 1)),
                                     float(val[i]))
    return out
