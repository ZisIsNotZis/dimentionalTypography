"""2D 融合运算：把乘积降维到 2D 并密度阈值化，得到可递归的掩码。

这是递归融合的载体：融合结果是 2D 掩码，可再次作为输入。
对比三类运算：
  * 'factor' / 'full' / 'linear' —— 乘积点云经特征提升（或线性 PCA）
    嵌入 2D 后密度阈值化（自然涌现的融合）。
  * 'minkowski' —— 严格 Minkowski 和（卷积），退化对照：它只是
    平移并集的包络，没有耦合结构。
直接 N 元融合与递归融合的区别由此可测（结合性缺口）。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

from . import lift as L
from . import raster as R
from . import reduce as D


def density_mask(points2d: np.ndarray, res: int = 48, sigma: float = 1.2,
                 q: float = 0.72) -> np.ndarray:
    """2D 点云 -> 平滑密度 -> 分位数阈值掩码（行 0 为顶，[-1,1] 域）。

    注意：q 分位数阈值主动控制前景面积（fg ≈ 1-q），因此"前景
    占比稳定"是阈值化的构造性质，不是融合动力学的涌现性质。
    比较不同融合结果时必须固定 q，或报告 fg 曲线。
    """
    pts = np.asarray(points2d, float)
    if len(pts) == 0:
        raise ValueError("空点云")
    grid, _, _ = np.histogram2d(pts[:, 1], pts[:, 0], bins=res,
                                range=[[-1, 1], [-1, 1]])
    smooth = ndimage.gaussian_filter(grid.astype(np.float32), sigma)
    thr = np.quantile(smooth, q)
    mask = smooth >= thr
    if not mask.any():
        flat = smooth.ravel()
        mask = np.zeros_like(smooth, dtype=bool)
        mask.ravel()[np.argsort(flat)[-max(1, len(flat) // 10):]] = True
    return mask


def _subsample(pts: np.ndarray, m: int, seed: int) -> np.ndarray:
    if len(pts) <= m:
        return pts
    rng = np.random.default_rng(seed)
    return pts[rng.choice(len(pts), m, replace=False)]


def fuse2d(mask_a: np.ndarray, mask_b: np.ndarray, method: str = "factor",
           res: int = 48, cap: int = 4096, seed: int = 42,
           couple_weight: float = 1.0) -> np.ndarray:
    """二元 2D 融合：A × B 点云 -> 2D 嵌入 -> 密度掩码。"""
    pa = _subsample(R.mask_points(mask_a), int(np.sqrt(cap)), seed)
    pb = _subsample(R.mask_points(mask_b), int(np.sqrt(cap)), seed + 1)
    prod = np.column_stack([np.repeat(pa, len(pb), axis=0),
                            np.tile(pb, (len(pa), 1))])
    if method == "linear":
        basis, vals, center = D.pca_basis_from_points(prod, 2)
        emb = D.project(prod, basis, center)
    elif method in ("factor", "full"):
        emb, _ = L.lift_embed(prod, 2, kind=method, couple_weight=couple_weight)
    else:
        raise ValueError(f"未知 2D 融合方法 {method!r}")
    emb, _ = D.normalize_to_unit(emb)
    return density_mask(emb, res=res)


def _square_fit(mask: np.ndarray) -> np.ndarray:
    """裁剪到 bbox 并居中补成正方形（不缩放）。"""
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        raise ValueError("空掩码")
    crop = mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    h, w = crop.shape
    size = max(h, w)
    out = np.zeros((size, size), dtype=bool)
    out[(size - h) // 2:(size - h) // 2 + h, (size - w) // 2:(size - w) // 2 + w] = crop
    return out


def minkowski_sum_mask(mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """严格 Minkowski 和：指示函数卷积 > 0。返回居中正方形掩码。"""
    conv = fftconvolve(mask_a.astype(float), mask_b.astype(float), mode="full")
    return _square_fit(conv > 0.5)


def direct_nary_fuse(masks: list[np.ndarray], method: str = "factor",
                     res: int = 48, cap: int = 12000, seed: int = 42,
                     couple_weight: float = 1.0) -> np.ndarray:
    """直接 N 元融合：全乘积点云 -> 2D 嵌入 -> 密度掩码。"""
    point_sets = [R.mask_points(m) for m in masks]
    prod = L.nary_product_points(point_sets, cap=cap, seed=seed)
    if method == "linear":
        basis, vals, center = D.pca_basis_from_points(prod, 2)
        emb = D.project(prod, basis, center)
    elif method in ("factor", "full"):
        emb, _ = L.lift_embed(prod, 2, kind=method, couple_weight=couple_weight,
                              n_factors=len(masks))
    else:
        raise ValueError(f"未知 N 元融合方法 {method!r}")
    emb, _ = D.normalize_to_unit(emb)
    return density_mask(emb, res=res)


def recursive_fuse(masks: list[np.ndarray], method: str = "factor",
                   **kw) -> np.ndarray:
    """左结合递归融合：((M1 ⋆ M2) ⋆ M3) ⋆ ...。"""
    if len(masks) < 2:
        raise ValueError("递归融合至少需要两个输入")
    cur = fuse2d(masks[0], masks[1], method, **kw)
    for m in masks[2:]:
        cur = fuse2d(cur, m, method, **kw)
    return cur


def right_recursive_fuse(masks: list[np.ndarray], method: str = "factor",
                         **kw) -> np.ndarray:
    """右结合递归融合：M1 ⋆ (M2 ⋆ (M3 ⋆ ...))。"""
    if len(masks) < 2:
        raise ValueError("递归融合至少需要两个输入")
    cur = masks[-1]
    for m in reversed(masks[:-1]):
        cur = fuse2d(m, cur, method, **kw)
    return cur


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"掩码尺寸不一致：{a.shape} vs {b.shape}")
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _fg_frame(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """前景点集的质心 + 主轴帧（协方差特征向量，符号固定）。"""
    rows, cols = np.nonzero(mask)
    pts = np.column_stack([cols, rows]).astype(float)
    mu = pts.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov((pts - mu).T))
    for k in range(vecs.shape[1]):  # 符号固定：首分量为正
        if vecs[0, k] < 0 or (vecs[0, k] == 0 and vecs[1, k] < 0):
            vecs[:, k] *= -1
    return mu, vecs


def mask_iou_aligned(a: np.ndarray, b: np.ndarray,
                     max_shift: int = 4) -> float:
    """忽略刚体变换后的几何等价度：主轴帧对齐 + 平移搜索后的 IoU。

    区分严格坐标相等（mask_iou）与形状级等价（本函数）。主轴帧
    有 180° 二义性，取四符号组合中最佳。
    """
    mu_a, va = _fg_frame(a)
    mu_b, vb = _fg_frame(b)
    best = 0.0
    for sa in (1, -1):
        for sb in (1, -1):
            # 将 a 的主轴帧旋到 b 的：R = vb @ diag(sa,sb) @ va^T
            R = vb @ np.diag([sa, sb]) @ va.T
            ra, ca = np.nonzero(a)
            pts = np.column_stack([ca, ra]).astype(float) - mu_a
            rot = pts @ R.T + mu_b
            shifted = np.zeros_like(a)
            r0 = np.round(rot[:, 0]).astype(int)
            c0 = np.round(rot[:, 1]).astype(int)
            ok = (r0 >= 0) & (r0 < a.shape[0]) & (c0 >= 0) & (c0 < a.shape[1])
            shifted[r0[ok], c0[ok]] = True
            # 小位移搜索
            for dr in range(-max_shift, max_shift + 1, 2):
                for dc in range(-max_shift, max_shift + 1, 2):
                    sh = np.roll(shifted, (dr, dc), axis=(0, 1))
                    best = max(best, mask_iou(sh, b))
    return best


def associativity_gap(masks: list[np.ndarray], method: str = "factor",
                      aligned: bool = True, **kw) -> dict:
    """左结合与右结合结果：严格 IoU + （可选）刚体对齐后 IoU。

    严格 IoU 对坐标对齐敏感；aligned IoU 区分"不同形状"与
    "同一形状的不同摆放"。
    """
    left = recursive_fuse(masks, method, **kw)
    right = right_recursive_fuse(masks, method, **kw)
    out = {"iou_left_right": mask_iou(left, right),
           "fg_left": float(left.mean()), "fg_right": float(right.mean())}
    if aligned:
        size = max(left.shape[0], right.shape[0])
        out["iou_aligned"] = mask_iou_aligned(resize_mask(left, size),
                                              resize_mask(right, size))
    return out


def resize_mask(mask: np.ndarray, res: int) -> np.ndarray:
    """最近邻重采样到 res×res（掩码比较用，非几何变换）。"""
    from PIL import Image
    m = np.asarray(mask, bool)
    if m.shape == (res, res):
        return m
    img = Image.fromarray((m.astype(np.uint8) * 255), mode="L")
    img = img.resize((res, res), Image.NEAREST)
    return np.array(img) > 127
