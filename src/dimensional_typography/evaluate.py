"""双视角可辨认性评价：以实际曲面渲染剪影为准。

目标修正（见 AUDIT.md §7 / 基础修复任务 §1）：
  * 旧 fusion_score = max_view min(corr_A, corr_B) 要求同一视角同时
    像两个字，与"不同方向呈现不同字形"的目标不符，已废弃为辅助指标。
  * 本模块报告：best_A / best_B（各自最优视角）、受角度约束的配对分
    max_{angle(d1,d2)>=theta} min(sim_A(d1), sim_B(d2))、以及同视角分
    （仅作对照，标注 deprecated）。
  * 相似度用曲面三角形渲染的剪影（并集，PIL 填充）与目标掩码比较，
    保留长宽比：世界坐标 [-1,1]^2 直接映射到网格，目标掩码按统一
    缩放（保长宽比）放入正方形画布；比较时对目标做 8 元二面体对称
    （4 旋转 × 镜像）取最优。平移/统一缩放由固定世界坐标系与
    目标居中处理；不做透视、不做遮挡建模（剪影是投影并集）。
  * 点云无面时另有 density 版（降级，显式标注）。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def _fibonacci_sphere(n: int, seed: int = 0) -> np.ndarray:
    i = np.arange(n, dtype=float)
    ga = np.pi * (1 + 5 ** 0.5)
    z = 1 - (2 * i + 1) / n
    r = np.sqrt(np.maximum(0.0, 1 - z * z))
    theta = ga * i
    dirs = np.column_stack([r * np.cos(theta), r * np.sin(theta), z])
    rng = np.random.default_rng(seed)
    return dirs[rng.permutation(n)]


def _orthonormal_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(direction, float)
    u /= np.linalg.norm(u)
    a = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return e1, e2


def silhouette_grid(verts3: np.ndarray, faces: np.ndarray,
                    direction: np.ndarray, grid: int = 48) -> np.ndarray:
    """曲面沿 direction 投影的剪影（bool, grid×grid，行 0 为顶）。

    世界坐标 [-1,1]^2 直接映射（不做 bbox 归一化，保留长宽比与相对
    位置）。调用方应保证 verts3 已归一化到 [-1,1]^3（service 输出即是）。
    """
    e1, e2 = _orthonormal_basis(direction)
    xy = np.column_stack([verts3 @ e1, verts3 @ e2])
    px = ((xy[:, 0] * 0.5 + 0.5) * (grid - 1)).astype(int)
    py = ((1 - (xy[:, 1] * 0.5 + 0.5)) * (grid - 1)).astype(int)
    img = Image.new("L", (grid, grid), 0)
    dr = ImageDraw.Draw(img)
    tri = np.stack([px[faces[:, 0]], py[faces[:, 0]],
                    px[faces[:, 1]], py[faces[:, 1]],
                    px[faces[:, 2]], py[faces[:, 2]]], axis=1)
    for t in tri:
        dr.polygon([(int(t[0]), int(t[1])), (int(t[2]), int(t[3])),
                    (int(t[4]), int(t[5]))], fill=1)
    return np.array(img, dtype=bool)


def target_grid(mask: np.ndarray, grid: int = 48) -> np.ndarray:
    """掩码 -> 世界坐标 [-1,1]^2 目标图（bool，行 0 为顶）。

    与 silhouette_grid 相同的世界坐标映射：像素中心
    x=(c+0.5)/res*2-1、y=1-(r+0.5)/res*2（同 raster.mask_points）。
    因此长宽比与字形相对大小都被保留，比较时只剩旋转/镜像自由度。
    """
    res = mask.shape[0]
    rows, cols = np.nonzero(mask)
    out = np.zeros((grid, grid), dtype=bool)
    if len(rows) == 0:
        return out
    # 每个掩码像素占世界区间 [c/res*2-1, (c+1)/res*2-1] × 对应 y 区间，
    # 映射到网格后整块填充（与剪影的连续表面一致）。
    def span(lo_w, hi_w):
        a = np.clip(np.floor((lo_w * 0.5 + 0.5) * grid).astype(int), 0, grid - 1)
        b = np.clip(np.ceil((hi_w * 0.5 + 0.5) * grid).astype(int) - 1, 0, grid - 1)
        return a, b
    for r, c in zip(rows, cols):
        x0, x1 = c / res * 2 - 1, (c + 1) / res * 2 - 1
        y0, y1 = 1 - (r + 1) / res * 2, 1 - r / res * 2
        xa, xb = span(x0, x1)
        ya, yb = span(y0, y1)
        # 网格行 0 为顶（高 y）
        r0 = grid - 1 - yb; r1 = grid - 1 - ya
        out[r0:r1 + 1, xa:xb + 1] = True
    return out


def _dihedral_variants(t: np.ndarray) -> list[np.ndarray]:
    out = []
    for k in range(4):
        r = np.rot90(t, k)
        out.append(r); out.append(np.fliplr(r))
    return out


def silhouette_similarity(sil: np.ndarray, target: np.ndarray) -> float:
    """剪影与目标的 IoU（8 元二面体对称取最优）。"""
    best = 0.0
    for t in _dihedral_variants(target):
        inter = np.logical_and(sil, t).sum()
        union = np.logical_or(sil, t).sum()
        if union:
            best = max(best, inter / union)
    return float(best)


def dual_view_score(verts3: np.ndarray, faces: np.ndarray,
                    mask_a: np.ndarray, mask_b: np.ndarray,
                    n_dirs: int = 160, grid: int = 48,
                    min_angle_deg: float = 60.0) -> dict:
    """曲面双视角评价。faces 为空时返回 {'error': ...}，不冒充。"""
    if len(faces) == 0:
        return {"error": "无面：请使用点云密度度量或提供曲面"}
    ta, tb = target_grid(mask_a, grid), target_grid(mask_b, grid)
    dirs = _fibonacci_sphere(n_dirs)
    sim_a = np.empty(n_dirs); sim_b = np.empty(n_dirs)
    for i, d in enumerate(dirs):
        sil = silhouette_grid(verts3, faces, d, grid)
        sim_a[i] = silhouette_similarity(sil, ta)
        sim_b[i] = silhouette_similarity(sil, tb)
    ia, ib = int(np.argmax(sim_a)), int(np.argmax(sim_b))
    angle_ab = float(np.degrees(np.arccos(
        np.clip(np.dot(dirs[ia], dirs[ib]), -1, 1))))
    cos_min = np.cos(np.radians(min_angle_deg))
    pair = -1.0
    for i in range(n_dirs):
        ok = (dirs @ dirs[i]) <= cos_min
        if ok.any():
            pair = max(pair, float(np.min([sim_a[i], np.max(sim_b[ok])])))
    same_view = float(np.max(np.minimum(sim_a, sim_b)))
    return {"best_A": round(float(sim_a[ia]), 3),
            "best_B": round(float(sim_b[ib]), 3),
            "angle_between_best_deg": round(angle_ab, 1),
            "dual_pair": round(pair, 3) if pair >= 0 else None,
            "dual_pair_min_angle_deg": min_angle_deg,
            "same_view_fusion_deprecated": round(same_view, 3),
            "n_dirs": n_dirs, "grid": grid}


def density_view_score(verts3: np.ndarray, mask_a: np.ndarray,
                       mask_b: np.ndarray, n_dirs: int = 160,
                       grid: int = 32, min_angle_deg: float = 60.0) -> dict:
    """点云降级版：投影密度阈值化为二值图后同上比较。显式标注为密度指标。"""
    ta, tb = target_grid(mask_a, grid), target_grid(mask_b, grid)
    dirs = _fibonacci_sphere(n_dirs)
    sim_a = np.empty(n_dirs); sim_b = np.empty(n_dirs)
    for i, d in enumerate(dirs):
        e1, e2 = _orthonormal_basis(d)
        xy = np.column_stack([verts3 @ e1, verts3 @ e2])
        px = np.clip(((xy[:, 0] * 0.5 + 0.5) * (grid - 1)).astype(int), 0, grid - 1)
        py = np.clip(((1 - (xy[:, 1] * 0.5 + 0.5)) * (grid - 1)).astype(int), 0, grid - 1)
        sil = np.zeros((grid, grid), dtype=bool)
        sil[py, px] = True
        sim_a[i] = silhouette_similarity(sil, ta)
        sim_b[i] = silhouette_similarity(sil, tb)
    cos_min = np.cos(np.radians(min_angle_deg))
    pair = -1.0
    for i in range(n_dirs):
        ok = (dirs @ dirs[i]) <= cos_min
        if ok.any():
            pair = max(pair, float(np.min([sim_a[i], np.max(sim_b[ok])])))
    return {"metric": "density_thresholded", "best_A": round(float(sim_a.max()), 3),
            "best_B": round(float(sim_b.max()), 3),
            "dual_pair": round(pair, 3) if pair >= 0 else None,
            "n_dirs": n_dirs, "grid": grid}


# ---------------------------------------------------------------------------
# 指标 v2（轴角修正版，见 ERRATA_MATHEMATICAL_REVIEW.md §2）：
# 旧 dual_view_score 使用有向角 arccos(d1·d2) ∈ [0,180°]，把近反向的
# 方向误判为"分离"。无向观察轴的正确夹角为 arccos(|d1·d2|) ∈ [0,90°]。
# 旧函数保持不变（历史分数不可改写）；新函数显式标注 metric_version。
# ---------------------------------------------------------------------------

def axis_angle_deg(d1: np.ndarray, d2: np.ndarray) -> float:
    """无向轴夹角（度）∈ [0, 90]。"""
    return float(np.degrees(np.arccos(np.clip(abs(float(np.dot(d1, d2))), 0, 1))))


def dual_view_score_axis(verts3: np.ndarray, faces: np.ndarray,
                         mask_a: np.ndarray, mask_b: np.ndarray,
                         n_dirs: int = 160, grid: int = 48,
                         min_angle_deg: float = 60.0) -> dict:
    """轴角版双视角评价：配对约束 |d1·d2| ≤ cos(min_angle)。"""
    if len(faces) == 0:
        return {"error": "无面：请使用点云密度度量或提供曲面"}
    ta, tb = target_grid(mask_a, grid), target_grid(mask_b, grid)
    dirs = _fibonacci_sphere(n_dirs)
    sim_a = np.empty(n_dirs); sim_b = np.empty(n_dirs)
    for i, d in enumerate(dirs):
        sil = silhouette_grid(verts3, faces, d, grid)
        sim_a[i] = silhouette_similarity(sil, ta)
        sim_b[i] = silhouette_similarity(sil, tb)
    ia, ib = int(np.argmax(sim_a)), int(np.argmax(sim_b))
    cos_min = np.cos(np.radians(min_angle_deg))
    pair = -1.0
    for i in range(n_dirs):
        ok = np.abs(dirs @ dirs[i]) <= cos_min
        if ok.any():
            pair = max(pair, float(np.min([sim_a[i], np.max(sim_b[ok])])))
    return {"metric_version": "axis-v2",
            "best_A": round(float(sim_a[ia]), 3),
            "best_B": round(float(sim_b[ib]), 3),
            "angle_between_best_deg": round(float(np.degrees(np.arccos(
                np.clip(np.dot(dirs[ia], dirs[ib]), -1, 1)))), 1),
            "axis_angle_between_best_deg": round(axis_angle_deg(dirs[ia], dirs[ib]), 1),
            "dual_pair_axis": round(pair, 3) if pair >= 0 else None,
            "dual_pair_min_angle_deg": min_angle_deg,
            "n_dirs": n_dirs, "grid": grid}


def emergence_stats(verts3: np.ndarray, faces: np.ndarray,
                    mask_a: np.ndarray, mask_b: np.ndarray,
                    n_dirs: int = 80, grid: int = 36,
                    sim_thresh: float = 0.3) -> dict:
    """描述性涌现统计（非单一分数）：

    * best_A / best_B：各自最优剪影 IoU。
    * dual_pair_axis：轴角约束配对分。
    * novelty：最不像任一输入的视角的 (1 - max(IoU_A, IoU_B))。
    * novelty_rich：带退化惩罚的新颖度——只奖励"面积非退化且
      有内部结构（连通分量/孔洞）"的新视角，避免奖励瘦长/
      空洞的退化剪影。
    * retention_A / retention_B：IoU > 阈值的视角占比。
    * integrity：剪影实心度（面积/凸包面积）的视角均值，衡量
      几何完整性而非可辨认性。
    """
    if len(faces) == 0:
        return {"error": "无面"}
    ta, tb = target_grid(mask_a, grid), target_grid(mask_b, grid)
    dirs = _fibonacci_sphere(n_dirs)
    sim_a = np.empty(n_dirs); sim_b = np.empty(n_dirs)
    sills = []
    for i, d in enumerate(dirs):
        sil = silhouette_grid(verts3, faces, d, grid)
        sills.append(sil)
        sim_a[i] = silhouette_similarity(sil, ta)
        sim_b[i] = silhouette_similarity(sil, tb)
    cos_min = np.cos(np.radians(60.0))
    pair = -1.0
    for i in range(n_dirs):
        ok = np.abs(dirs @ dirs[i]) <= cos_min
        if ok.any():
            pair = max(pair, float(np.min([sim_a[i], np.max(sim_b[ok])])))
    ia, ib = int(np.argmax(sim_a)), int(np.argmax(sim_b))
    novel = 1.0 - np.maximum(sim_a, sim_b)
    # 退化惩罚： richness = 面积 × (1 + 0.5·分量超额 + 0.5·孔洞)
    rich = np.empty(n_dirs); solid = np.empty(n_dirs)
    for i, sil in enumerate(sills):
        area = float(sil.mean())
        comps, holes = _sil_structure(sil)
        rich[i] = area * (1.0 + 0.5 * max(0, comps - 1) + 0.5 * holes)
        solid[i] = _sil_solidity(sil)
    # novelty_rich：只在 novelty > 0.3 的视角上取加权均值
    w = np.clip(novel - 0.3, 0, None)
    if w.sum() <= 0:
        nov_rich = 0.0
    else:
        # 面积归一到目标剪影面积量级，避免尺度差异主导
        ref = max(float(ta.mean()), float(tb.mean()), 1e-6)
        nov_rich = float(np.sum(w * rich) / np.sum(w) / ref)
    return {"metric_version": "axis-v3",
            "best_A": round(float(sim_a[ia]), 3),
            "best_B": round(float(sim_b[ib]), 3),
            "axis_angle_between_best_deg": round(axis_angle_deg(dirs[ia], dirs[ib]), 1),
            "dual_pair_axis": round(pair, 3) if pair >= 0 else None,
            "novelty": round(float(np.max(novel)), 3),
            "novelty_rich": round(nov_rich, 3),
            "retention_A": round(float(np.mean(sim_a > sim_thresh)), 3),
            "retention_B": round(float(np.mean(sim_b > sim_thresh)), 3),
            "integrity": round(float(np.mean(solid)), 3),
            "n_dirs": n_dirs, "grid": grid}


def _sil_structure(sil: np.ndarray) -> tuple[int, int]:
    """剪影的连通分量数与孔洞数（Euler 特征）。"""
    from scipy import ndimage
    lab, n = ndimage.label(sil)
    # 孔洞：背景分量中被前景包围的（非边界连通）
    bg = ~sil
    lab_bg, n_bg = ndimage.label(bg)
    border = set(lab_bg[0, :]) | set(lab_bg[-1, :]) | \
        set(lab_bg[:, 0]) | set(lab_bg[:, -1])
    holes = sum(1 for k in range(1, n_bg + 1) if k not in border)
    return int(n), int(holes)


def _sil_solidity(sil: np.ndarray) -> float:
    """剪影实心度：面积 / 凸包面积（坐标卷积近似凸包）。"""
    from scipy import ndimage
    pts = np.argwhere(sil)
    if len(pts) < 3:
        return 0.0
    try:
        from scipy.spatial import ConvexHull
        h = ConvexHull(pts)
        return float(sil.sum() / max(h.volume, 1e-9))
    except Exception:
        return float(sil.mean())
