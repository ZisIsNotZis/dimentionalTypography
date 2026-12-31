"""非线性特征提升：把乘积几何提升到耦合特征空间，再做 PCA 降维。

构造 Φ(a, b) = (a, b, a ⊗ b)。重要更正（2026-12-28 审查后推导）：
对独立因子，交叉协方差有闭式
    Cov(x_p, x_j·x_k) = μ_j·Cov(x_p, x_j) + μ_k·Cov(x_p, x_k)，
即全部来自因子均值伪影；因子中心化后交叉块精确为零（数值验证
~1e-18）。因此"提升协方差非 block-diagonal ⇒ 跨因子耦合"的说法
不成立，已撤回。特征图本身（二次项）仍是非线性映射，中心化前后
的嵌入不同——张量提升的真实作用是给线性降维提供二次特征基，
其几何效果是经验问题，不是协方差结构定理。

kind：
  * 'linear' —— 身份（退化为普通 PCA 的对照）。
  * 'factor' —— (coords, 因子间两两外积)；2 因子时恰为 (a, b, a⊗b)。
  * 'full'   —— (coords, 所有坐标对 i ≤ j 的乘积)，含因子内耦合。

适用任意因子数 n（输入维度 d = 2n），用于 N 元乘积。
"""
from __future__ import annotations

import numpy as np


def _n_factors(d: int, n_factors: int | None) -> int:
    if n_factors is not None:
        if 2 * n_factors != d:
            raise ValueError(f"n_factors={n_factors} 与维度 {d} 不一致")
        return n_factors
    if d % 2 != 0:
        raise ValueError(f"输入维度 {d} 必须为偶数（2n 个坐标）")
    return d // 2


def feature_dim(d: int, kind: str = "factor", n_factors: int | None = None) -> int:
    n = _n_factors(d, n_factors)
    if kind == "linear":
        return d
    if kind == "factor":
        return d + 4 * (n * (n - 1) // 2)
    if kind == "full":
        return d + d * (d + 1) // 2
    raise ValueError(f"未知 lift kind {kind!r}")


def _pair_indices(d: int, kind: str, n: int) -> list[tuple[int, int]]:
    if kind == "linear":
        return []
    if kind == "factor":
        pairs = []
        for f in range(n):
            for g in range(f + 1, n):
                for i in range(2):
                    for j in range(2):
                        pairs.append((2 * f + i, 2 * g + j))
        return pairs
    if kind == "full":
        return [(i, j) for i in range(d) for j in range(i, d)]
    raise ValueError(f"未知 lift kind {kind!r}")


def feature_map(points: np.ndarray, kind: str = "factor",
                n_factors: int | None = None) -> np.ndarray:
    """(N, 2n) -> (N, F) 提升特征。"""
    pts = np.asarray(points, float)
    d = pts.shape[1]
    n = _n_factors(d, n_factors)
    pairs = _pair_indices(d, kind, n)
    if not pairs:
        return pts.copy()
    coup = np.empty((len(pts), len(pairs)))
    for k, (i, j) in enumerate(pairs):
        coup[:, k] = pts[:, i] * pts[:, j]
    return np.column_stack([pts, coup])


def _scale_features(feat: np.ndarray, d: int, kind: str,
                    couple_weight: float, linear_weight: float) -> np.ndarray:
    out = feat.copy()
    if linear_weight != 1.0:
        out[:, :d] *= linear_weight
    if couple_weight != 1.0 and feat.shape[1] > d:
        out[:, d:] *= couple_weight
    return out


def fit_lift_basis(points: np.ndarray, k: int, kind: str = "factor",
                   couple_weight: float = 1.0, linear_weight: float = 1.0,
                   n_factors: int | None = None
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """返回 (basis (k, F), center (F,), eigenvalues (F,), info)。"""
    pts = np.asarray(points, float)
    d = pts.shape[1]
    feat = _scale_features(feature_map(pts, kind, n_factors), d, kind,
                           couple_weight, linear_weight)
    center = feat.mean(axis=0)
    cov = np.cov((feat - center).T) if len(feat) > 1 else np.eye(feat.shape[1]) * 1e-9
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    basis = vecs[:, :k].T.copy()
    info = {"kind": kind, "couple_weight": couple_weight,
            "linear_weight": linear_weight, "feature_dim": int(feat.shape[1]),
            "n_factors": _n_factors(d, n_factors),
            "explained_variance": float(vals[:k].sum() / vals.sum())
            if vals.sum() > 0 else 0.0}
    return basis, center, vals, info


def apply_lift_basis(points: np.ndarray, basis: np.ndarray, center: np.ndarray,
                     kind: str = "factor", couple_weight: float = 1.0,
                     linear_weight: float = 1.0,
                     n_factors: int | None = None) -> np.ndarray:
    pts = np.asarray(points, float)
    feat = _scale_features(feature_map(pts, kind, n_factors), pts.shape[1],
                           kind, couple_weight, linear_weight)
    return (feat - center) @ basis.T


def lift_embed(points: np.ndarray, k: int, kind: str = "factor",
               couple_weight: float = 1.0, linear_weight: float = 1.0,
               n_factors: int | None = None) -> tuple[np.ndarray, dict]:
    """一步到位：在给定点集上拟合并嵌入。返回 (embedding, info)。"""
    basis, center, vals, info = fit_lift_basis(
        points, k, kind, couple_weight, linear_weight, n_factors)
    emb = apply_lift_basis(points, basis, center, kind, couple_weight,
                           linear_weight, n_factors)
    info["eigenvalues"] = vals.tolist()
    return emb, info


def lifted_covariance(points: np.ndarray, kind: str = "factor",
                      n_factors: int | None = None) -> np.ndarray:
    """提升特征的协方差（用于验证非 block-diagonal 结构）。"""
    feat = feature_map(points, kind, n_factors)
    return np.cov(feat.T)


def nary_product_points(point_sets: list[np.ndarray], cap: int = 12000,
                        seed: int = 42) -> np.ndarray:
    """N 元乘积点云 (≤cap, 2n)：各因子确定性等量抽稀后取全笛卡尔积。

    cap 为总点数硬上限：m = floor(cap ** (1/n)) 保证 m^n ≤ cap
    （修复：旧版用 ceil 导致 23^3=12167 > 12000 超限）。
    """
    if not point_sets:
        raise ValueError("至少需要一个因子")
    n = len(point_sets)
    m = max(2, int(np.floor(cap ** (1.0 / n))))
    while m ** n > cap and m > 2:
        m -= 1
    rng = np.random.default_rng(seed)
    subs = []
    for pts in point_sets:
        pts = np.asarray(pts, float)
        if len(pts) > m:
            subs.append(pts[rng.choice(len(pts), m, replace=False)])
        else:
            subs.append(pts)
    grids = np.meshgrid(*[np.arange(len(s)) for s in subs], indexing="ij")
    cols = []
    for axis, s in enumerate(subs):
        cols.append(s[grids[axis].ravel()])
    return np.column_stack(cols)
