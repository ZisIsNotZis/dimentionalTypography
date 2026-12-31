"""轮廓提取：marching squares（skimage.find_contours）+ 闭合曲线等弧长重采样。

返回多个有序闭合环：外轮廓、孔洞、独立连通分量各是一个环。
find_contours 在填充边界（level=0.5）上做线性插值，得到亚像素坐标。
"""
from __future__ import annotations

import numpy as np
from skimage import measure


def extract_loops(mask: np.ndarray, min_points: int = 4) -> list[np.ndarray]:
    """每个环为 (M, 2) 闭合多边形（x 右、y 上，[-1, 1]），不含重复端点。"""
    res = mask.shape[0]
    padded = np.pad(mask.astype(np.float32), 1)  # 边界补 0，保证闭环
    loops: list[np.ndarray] = []
    for contour in measure.find_contours(padded, level=0.5):
        if len(contour) < min_points:
            continue
        # 去除闭合重复端点
        if len(contour) > 1 and np.allclose(contour[0], contour[-1], atol=1e-9):
            contour = contour[:-1]
        if len(contour) < min_points:
            continue
        # find_contours 给 (row, col)；减去 padding 偏移后映射到 [-1, 1]
        rows = contour[:, 0] - 1.0
        cols = contour[:, 1] - 1.0
        x = (cols + 0.5) / res * 2 - 1
        y = 1 - (rows + 0.5) / res * 2
        loops.append(np.column_stack([x, y]))
    # 最长环在前（通常是外轮廓）
    loops.sort(key=len, reverse=True)
    return loops


def resample_loop(loop: np.ndarray, n: int) -> np.ndarray:
    """闭合曲线等弧长重采样为 n 个点（不含重复端点）。"""
    if n < 3:
        raise ValueError("n 至少为 3")
    pts = np.asarray(loop, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError("轮廓点不足")
    # 闭合段长
    seg = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    dist = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(dist)])
    total = cum[-1]
    if total <= 0:
        raise ValueError("退化轮廓（长度为 0）")
    targets = np.linspace(0, total, n, endpoint=False)
    out = np.empty((n, 2))
    idx = np.searchsorted(cum, targets, side="right") - 1
    idx = np.clip(idx, 0, len(pts) - 1)
    nxt = (idx + 1) % len(pts)
    span = cum[idx + 1] - cum[idx]
    t = np.where(span > 0, (targets - cum[idx]) / np.maximum(span, 1e-12), 0.0)
    out = pts[idx] * (1 - t)[:, None] + pts[nxt] * t[:, None]
    return out


def loop_lengths(loops: list[np.ndarray]) -> list[float]:
    out = []
    for loop in loops:
        seg = np.diff(np.vstack([loop, loop[:1]]), axis=0)
        out.append(float(np.hypot(seg[:, 0], seg[:, 1]).sum()))
    return out
