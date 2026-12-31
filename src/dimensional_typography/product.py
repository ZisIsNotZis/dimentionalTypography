"""四维笛卡尔积的几何构造。

三种有明确数学含义的构造：

1. contour × contour —— 两条闭合 1D 曲线之积是嵌入 R^4 的 2D 曲面
   （两闭环之积 = 环面拓扑）。网格连通性在升维前就已确定，
   降维只是把顶点从 R^4 投到 R^k，面不变。孔洞/分量以多对环
   （每个环对一张独立曲面）保留，不会被合并丢失。

2. region × region —— 两个 2D 区域之积是 R^4 中的 4D 实体。
   降维后对投影点云体素化并取等值面（marching cubes），
   近似投影实体的外壳。也可以直接返回点云。

3. hybrid —— A 的轮廓环 × B 的像素邻接图：顶点 = 环点 × 像素，
   面 =（环段 × 像素邻接边）。这是环 × 图的乘积复形，
   在 3D 中呈现为沿 B 形状铺展的网状曲面。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Mesh4D:
    vertices: np.ndarray          # (V, 4)
    faces: np.ndarray             # (F, 3) 三角形索引
    groups: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    kind: str = "contour"         # contour | hybrid | region-points

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        if self.groups.size == 0 and len(self.vertices):
            self.groups = np.zeros(len(self.vertices), dtype=int)


def product_points(a: np.ndarray, b: np.ndarray,
                   max_points: int | None = None, seed: int = 42) -> np.ndarray:
    """A × B 点云 (N, 4)：(xa, ya, xb, yb)。超量时确定性抽稀。"""
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    if max_points and len(a) * len(b) > max_points:
        rng = np.random.default_rng(seed)
        ia = rng.integers(0, len(a), max_points)
        ib = rng.integers(0, len(b), max_points)
        return np.column_stack([a[ia], b[ib]])
    ia, ib = np.meshgrid(np.arange(len(a)), np.arange(len(b)), indexing="ij")
    return np.column_stack([a[ia.ravel()], b[ib.ravel()]])


def contour_mesh(loops_a: list[np.ndarray], loops_b: list[np.ndarray],
                 loop_res: int = 48, primary_only: bool = False) -> Mesh4D:
    """所有（或仅主）环对的乘积曲面。每个环对独立成组。"""
    if not loops_a or not loops_b:
        raise ValueError("至少一侧没有可用的轮廓环")
    pairs = [(0, 0)] if primary_only else [
        (i, j) for i in range(len(loops_a)) for j in range(len(loops_b))]
    verts: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    offset = 0
    for g, (i, j) in enumerate(pairs):
        la = loops_a[i]; lb = loops_b[j]
        na = loop_res if len(la) >= 3 else len(la)
        nb = loop_res if len(lb) >= 3 else len(lb)
        # 原始点数太少时不重采样（避免人为拉伸）
        pa = la if len(la) <= na else _resample(la, na)
        pb = lb if len(lb) <= nb else _resample(lb, nb)
        na, nb = len(pa), len(pb)
        grid = np.empty((na * nb, 4))
        for ii in range(na):
            grid[ii * nb:(ii + 1) * nb, :2] = pa[ii]
            grid[ii * nb:(ii + 1) * nb, 2:] = pb
        verts.append(grid)
        quads = []
        for ii in range(na):
            i2 = (ii + 1) % na
            for jj in range(nb):
                j2 = (jj + 1) % nb
                v00 = ii * nb + jj; v10 = i2 * nb + jj
                v11 = i2 * nb + j2; v01 = ii * nb + j2
                quads.append((v00 + offset, v10 + offset, v11 + offset))
                quads.append((v00 + offset, v11 + offset, v01 + offset))
        faces.append(np.array(quads))
        groups.append(np.full(na * nb, g, dtype=int))
        offset += na * nb
    return Mesh4D(np.vstack(verts), np.vstack(faces),
                  np.concatenate(groups), kind="contour")


def _resample(loop: np.ndarray, n: int) -> np.ndarray:
    from .contours import resample_loop
    return resample_loop(loop, n)


def hybrid_mesh(loop_a: np.ndarray, mask_b: np.ndarray,
                loop_res: int = 48) -> Mesh4D:
    """A 轮廓 × B 像素邻接图的乘积复形。"""
    from .contours import resample_loop
    pa = resample_loop(loop_a, loop_res) if len(loop_a) > loop_res else loop_a
    n = len(pa)
    rows, cols = np.nonzero(mask_b)
    pix_index = -np.ones(mask_b.shape, dtype=int)
    pix_index[rows, cols] = np.arange(len(rows))
    # 像素邻接边（右、下）
    edges: list[tuple[int, int]] = []
    for r, c in zip(rows, cols):
        if c + 1 < mask_b.shape[1] and mask_b[r, c + 1]:
            edges.append((pix_index[r, c], pix_index[r, c + 1]))
        if r + 1 < mask_b.shape[0] and mask_b[r + 1, c]:
            edges.append((pix_index[r, c], pix_index[r + 1, c]))
    if not edges:
        raise ValueError("B 的区域退化（无像素邻接边）")
    res = mask_b.shape[0]
    pb = np.column_stack([(cols + 0.5) / res * 2 - 1,
                          1 - (rows + 0.5) / res * 2])
    verts = np.empty((n * len(pb), 4))
    for ii in range(n):
        verts[ii * len(pb):(ii + 1) * len(pb), :2] = pa[ii]
        verts[ii * len(pb):(ii + 1) * len(pb), 2:] = pb
    tris = []
    for ii in range(n):
        i2 = (ii + 1) % n
        for p, q in edges:
            tris.append((ii * len(pb) + p, ii * len(pb) + q, i2 * len(pb) + q))
            tris.append((ii * len(pb) + p, i2 * len(pb) + q, i2 * len(pb) + p))
    return Mesh4D(verts, np.array(tris), np.zeros(len(verts), dtype=int),
                  kind="hybrid")


def pixel_edges(mask: np.ndarray, connectivity: int = 4) -> np.ndarray:
    """前景像素邻接边，返回 (E, 2) 的像素索引（row*res+col 顺序的
    前景序号，与 mask_points 的顺序一致）。"""
    res = mask.shape[0]
    idx = -np.ones(mask.shape, dtype=int)
    idx[mask] = np.arange(mask.sum())
    neigh = [(1, 0), (0, 1)] + ([(1, 1), (1, -1)] if connectivity == 8 else [])
    edges = []
    for r, c in zip(*np.nonzero(mask)):
        for dr, dc in neigh:
            r2, c2 = r + dr, c + dc
            if 0 <= r2 < res and 0 <= c2 < res and mask[r2, c2]:
                edges.append((idx[r, c], idx[r2, c2]))
    return np.array(edges, dtype=int) if edges else np.zeros((0, 2), int)


def edge_mesh(pts_a: np.ndarray, edges_a: np.ndarray,
              pts_b: np.ndarray, edges_b: np.ndarray) -> Mesh4D:
    """Edge × Edge 乘积：顶点 = 像素对笛卡尔积，面 = 每对邻接边
    的四边形 -> 2 三角形。顶点编号 id(i, j) = i * N_b + j。
    内部边默认保留；8 邻接时对角边四边形与正交边四边形部分重叠
    （非流形），这是构造本身的性质，不做修复。"""
    na, nb = len(pts_a), len(pts_b)
    verts = np.empty((na * nb, 4))
    verts[:, :2] = np.repeat(pts_a, nb, axis=0)
    verts[:, 2:] = np.tile(pts_b, (na, 1))
    faces = []
    for ia, ja in edges_a:
        for ib, jb in edges_b:
            a, b = ia * nb + ib, ja * nb + ib
            c, d = ja * nb + jb, ia * nb + jb
            faces.append((a, b, c)); faces.append((a, c, d))
    return Mesh4D(verts, np.array(faces, dtype=int),
                  np.zeros(len(verts), dtype=int), kind="edge")


def voxel_solid_mesh(mask_a: np.ndarray, mask_b: np.ndarray | None,
                     kind: str = "intersection") -> Mesh4D:
    """共享 x 轴的拉伸构造的体素外壳（3D，直接生成 mesh）。

    kind='intersection'：(x,y,z) 属 A(x,y) 且属 B(x,z) —— 一物两字
    的正交拉伸交集（正对照）。kind='extrude'：A 沿 z 拉伸（负对照
    的单字形实体）。体素 -> marching cubes(level=0.5) -> 归一化
    到 [-1,1]^3。"""
    from skimage import measure as skm
    if kind == "extrude":
        solid = np.broadcast_to(mask_a[:, :, None], mask_a.shape + (mask_a.shape[0],)).copy()
    else:
        if mask_b is None:
            raise ValueError("intersection 需要 mask_b")
        solid = mask_a[:, :, None] & mask_b[:, None, :]
    if not solid.any():
        raise ValueError("拉伸体素为空")
    verts, faces, _, _ = skm.marching_cubes(solid.astype(float), level=0.5)
    verts = verts / np.array(solid.shape) * 2 - 1
    return Mesh4D(verts, np.asarray(faces, dtype=np.int64),
                  np.zeros(len(verts), dtype=int), kind=kind)


def voxel_shell(points3: np.ndarray, res: int = 48, sigma: float = 0.9,
                level_frac: float = 0.18) -> tuple[np.ndarray, np.ndarray]:
    """投影点云 -> 体素占据 -> 高斯平滑 -> marching cubes 等值面。

    返回 (vertices (V,3) 与输入点云同一坐标系, faces (F,3))。

    各轴采样尺度：体素物理尺寸等向（按最大轴 extent 定 res，其他
    轴按 extent 比例减少体素数），避免高斯平滑在各向异性网格上
    失真；返回顶点经逆映射回原坐标系，保持长宽高比例（修复：
    旧版直接把体素坐标映到 [-1,1]^3，长宽高比例失真）。
    """
    from scipy.ndimage import gaussian_filter
    from skimage import measure as skm
    pts = np.asarray(points3, dtype=np.float64)
    lo = pts.min(axis=0) - 0.05
    hi = pts.max(axis=0) + 0.05
    extent = hi - lo
    dims = np.maximum(4, np.round(extent / extent.max() * res).astype(int))
    idx = np.floor((pts - lo) / extent * dims).astype(int)
    idx = np.clip(idx, 0, dims - 1)
    grid = np.zeros(tuple(dims), dtype=np.float32)
    np.add.at(grid, (idx[:, 0], idx[:, 1], idx[:, 2]), 1.0)
    if grid.max() <= 0:
        raise ValueError("体素网格为空")
    smooth = gaussian_filter(grid, sigma)
    level = level_frac * float(smooth.max())
    try:
        verts, faces, _, _ = skm.marching_cubes(smooth, level=level)
    except Exception as exc:
        raise ValueError(f"marching cubes 失败: {exc}") from exc
    # 体素坐标 -> 原投影坐标系（逆映射，保持比例）
    verts = lo + verts / np.maximum(dims - 1, 1) * extent
    return verts, np.asarray(faces, dtype=np.int64)
