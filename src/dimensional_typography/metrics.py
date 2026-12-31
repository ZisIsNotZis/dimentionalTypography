"""定量评价：降维保留了什么、丢失了什么。

- distance_correlation：4D 采样对的距离与投影距离的相关性（Pearson）。
- knn_overlap：k 近邻集合重合率（局部结构保留）。
- degenerate_face_fraction：投影后面积退化的三角形占比。
- symmetry_check：A×B 与 B×A 的 PCA 特征值是否一致（理论上必一致，
  差异只来自符号/排序约定）；返回两个特征值列表与最大差。
"""
from __future__ import annotations

import numpy as np


def _pairwise_sample(pts: np.ndarray, n_pairs: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(pts), n_pairs)
    j = rng.integers(0, len(pts), n_pairs)
    keep = i != j
    return i[keep], j[keep]


def distance_correlation(pts4: np.ndarray, proj: np.ndarray,
                         n_pairs: int = 2000, seed: int = 42) -> float:
    if len(pts4) < 3:
        return 0.0
    i, j = _pairwise_sample(pts4, n_pairs, seed)
    d4 = np.linalg.norm(pts4[i] - pts4[j], axis=1)
    dp = np.linalg.norm(proj[i] - proj[j], axis=1)
    if d4.std() == 0 or dp.std() == 0:
        return 0.0
    return float(np.corrcoef(d4, dp)[0, 1])


def knn_overlap(pts4: np.ndarray, proj: np.ndarray, k: int = 8,
                sample: int = 300, seed: int = 42) -> float:
    if len(pts4) < k + 2:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pts4), min(sample, len(pts4)), replace=False)

    def neighbors(pts: np.ndarray) -> np.ndarray:
        # (sample, N) 距离
        d = ((pts[idx][:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
        d[np.arange(len(idx)), idx] = np.inf
        return np.argsort(d, axis=1)[:, :k]

    a, b = neighbors(pts4), neighbors(proj)
    hits = [len(set(a[t]) & set(b[t])) / k for t in range(len(idx))]
    return float(np.mean(hits))


def degenerate_face_fraction(faces: np.ndarray, verts: np.ndarray) -> float:
    if len(faces) == 0 or len(verts) == 0:
        return 0.0
    tri = verts[faces]  # (F, 3, d)
    if verts.shape[1] == 3:
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = 0.5 * np.linalg.norm(n, axis=1)
    elif verts.shape[1] == 2:
        u = tri[:, 1] - tri[:, 0]; v = tri[:, 2] - tri[:, 0]
        area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    else:
        return 0.0
    scale = float(np.abs(verts).max()) or 1.0
    return float(np.mean(area < 1e-8 * scale * scale))
