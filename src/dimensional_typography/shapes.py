"""合成几何输入：超越文字的 2D 区域（掩码，行 0 为顶，坐标 [-1, 1]）。

用于受控实验（已知拓扑）与非文字输入推广：圆盘、环、五角星、
十字、条、双圆、方形、三角形。掩码由解析谓词逐像素判定，
不依赖字体。
"""
from __future__ import annotations

import numpy as np


def _grid(res: int) -> tuple[np.ndarray, np.ndarray]:
    cols = np.arange(res)
    rows = np.arange(res)
    x = (cols + 0.5) / res * 2 - 1
    y = 1 - (rows + 0.5) / res * 2
    return np.meshgrid(x, y)


def _in_polygon(x: np.ndarray, y: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """射线法点在多边形内（poly: (V, 2)）。"""
    inside = np.zeros(x.shape, dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > y) != (yj > y)) & (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi)
        inside ^= cond
        j = i
    return inside


def shape_mask(name: str, res: int = 48, **params) -> np.ndarray:
    x, y = _grid(res)
    r = np.hypot(x, y)
    if name == "disk":
        return r <= params.get("radius", 0.8)
    if name == "annulus":
        return (r > params.get("inner", 0.45)) & (r <= params.get("outer", 0.8))
    if name == "square":
        s = params.get("half", 0.7)
        return (np.abs(x) <= s) & (np.abs(y) <= s)
    if name == "bar":
        return np.abs(y) <= params.get("half", 0.15)
    if name == "cross":
        w = params.get("width", 0.25)
        return ((np.abs(x) <= w) & (np.abs(y) <= 0.8)) | (
            (np.abs(y) <= w) & (np.abs(x) <= 0.8))
    if name == "ring_pair":
        d = params.get("offset", 0.5)
        rr = params.get("radius", 0.3)
        return (np.hypot(x - d, y) <= rr) | (np.hypot(x + d, y) <= rr)
    if name == "triangle":
        return (y >= -0.8) & (y <= 0.8) & (
            np.abs(x) <= 0.8 * (0.8 - y) / 1.6)
    if name == "star":
        # 五角星：外半径 0.85、内半径 0.38
        outer, inner = params.get("outer", 0.85), params.get("inner", 0.38)
        poly = []
        for k in range(10):
            ang = np.pi / 2 + k * np.pi / 5
            rad = outer if k % 2 == 0 else inner
            poly.append((rad * np.cos(ang), rad * np.sin(ang)))
        return _in_polygon(x, y, np.array(poly))
    raise ValueError(f"未知合成形状 {name!r}")
