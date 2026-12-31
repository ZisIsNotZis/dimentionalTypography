"""降维：R^4 -> R^k 的投影基。

关键事实（笛卡尔积）：若 P = A × B，则坐标 (xa,ya) 与 (xb,yb) 在
乘积均匀分布下独立，故 Cov(P) = block-diag(Cov(A), Cov(B))。
因此 PCA 的特征向量只来自两个边际集合，4×4 协方差的 eigendecomposition
与在庞大乘积上做 PCA 完全等价；古典 MDS（欧氏距离）与 PCA 亦等价
（B = -1/2 J D^2 J 的特征向量即中心化数据的 PCA 方向）。
本模块用边际协方差计算 PCA/MDS 基，并保留通用路径供验证。
"""
from __future__ import annotations

import numpy as np


def _eigh_sorted(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eigh(cov)  # 升序
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def pca_basis_from_marginals(a: np.ndarray, b: np.ndarray, k: int
                             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (basis (k,4) 行正交, eigenvalues (4,), center (4,))。"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    ca = np.cov(a.T) if len(a) > 1 else np.eye(2) * 1e-9
    cb = np.cov(b.T) if len(b) > 1 else np.eye(2) * 1e-9
    # np.cov 用 N-1 归一化：乘积协方差 = block-diag(fa*Cov(A), fb*Cov(B))
    # fa = |B|*(|A|-1)/(|A||B|-1)，fb 对称。特征向量仍只在各自平面内。
    na, nb = len(a), len(b)
    denom = max(na * nb - 1, 1)
    fa = nb * (na - 1) / denom if na > 1 else 1.0
    fb = na * (nb - 1) / denom if nb > 1 else 1.0
    cov = np.zeros((4, 4)); cov[:2, :2] = fa * ca; cov[2:, 2:] = fb * cb
    vals, vecs = _eigh_sorted(cov)
    return vecs[:, :k].T.copy(), vals, np.concatenate([ma, mb])


def pca_basis_from_points(points: np.ndarray, k: int
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts = np.asarray(points, float)
    center = pts.mean(axis=0)
    cov = np.cov((pts - center).T) if len(pts) > 1 else np.eye(pts.shape[1]) * 1e-9
    vals, vecs = _eigh_sorted(cov)
    return vecs[:, :k].T.copy(), vals, center


def classical_mds(points: np.ndarray, k: int) -> np.ndarray:
    """通用古典 MDS（双中心距离矩阵），仅适合小样本（验证/对照用）。"""
    pts = np.asarray(points, float)
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
    n = len(pts)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ d2 @ J
    vals, vecs = _eigh_sorted(B)
    return vecs[:, :k] * np.sqrt(np.maximum(vals[:k], 0))[None, :]


def random_basis(k: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    return q[:k].copy()  # 行正交


def axes_basis(k: int, spec: str = "ax,ay,bx") -> np.ndarray:
    names = {"ax": 0, "ay": 1, "bx": 2, "by": 3}
    rows = []
    for token in spec.split(","):
        token = token.strip().lower()
        if token not in names:
            raise ValueError(f"未知轴 {token!r}，可用 ax, ay, bx, by")
        row = np.zeros(4); row[names[token]] = 1.0
        rows.append(row)
    if len(rows) != k:
        raise ValueError(f"axes 规格给出 {len(rows)} 个轴，目标维度为 {k}")
    return np.array(rows)


def sumdiff_basis(k: int) -> np.ndarray:
    """和/差基：(xa+xb, ya+yb) 和平面 + (xa-xb) 差分。"""
    full = np.array([
        [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, -1, 0], [0, 1, 0, -1],
    ], float) / np.sqrt(2)
    return full[:k].copy()


def _plane_rotation(i: int, j: int, angle: float) -> np.ndarray:
    r = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def rotation_basis(k: int, angles: dict | None = None, seed: int = 42,
                   random: bool = False) -> np.ndarray:
    """4D 坐标平面旋转后的前 k 个坐标轴。angles 键如 'xy','xz','xw','yz','yw','zw'。"""
    if random:
        return random_basis(k, seed)
    R = np.eye(4)
    pairs = {"xy": (0, 1), "xz": (0, 2), "xw": (0, 3), "yz": (1, 2),
             "yw": (1, 3), "zw": (2, 3)}
    for key, (i, j) in pairs.items():
        if angles and key in angles and angles[key]:
            R = _plane_rotation(i, j, float(angles[key])) @ R
    return R[:k].copy()


def make_basis(method: str, *, a: np.ndarray | None = None, b: np.ndarray | None = None,
               points: np.ndarray | None = None, k: int = 3, seed: int = 42,
               axes_spec: str = "ax,ay,bx", angles: dict | None = None,
               ) -> tuple[np.ndarray, dict]:
    """统一入口。返回 (basis, info)。info 含 center/eigenvalues/explained。"""
    if method in ("pca", "mds"):
        if a is not None and b is not None:
            basis, vals, center = pca_basis_from_marginals(a, b, k)
        elif points is not None:
            basis, vals, center = pca_basis_from_points(points, k)
        else:
            raise ValueError("pca/mds 需要边际集合或点集")
        explained = float(vals[:k].sum() / vals.sum()) if vals.sum() > 0 else 0.0
        info = {"center": center.tolist(), "eigenvalues": vals.tolist(),
                "explained_variance": explained,
                "note": "古典 MDS（欧氏距离）与 PCA 等价；基由边际协方差的 "
                        "block-diagonal 结构精确计算，无需构造乘积距离矩阵。"}
        return basis, info
    if method == "random":
        return random_basis(k, seed), {"center": [0, 0, 0, 0], "seed": seed}
    if method == "axes":
        return axes_basis(k, axes_spec), {"center": [0, 0, 0, 0], "axes": axes_spec}
    if method == "sumdiff":
        return sumdiff_basis(k), {"center": [0, 0, 0, 0]}
    if method == "rotate":
        return rotation_basis(k, angles, seed), {"center": [0, 0, 0, 0],
                                                 "angles": angles or {}}
    raise ValueError(f"未知降维方法 {method!r}")


def project(points: np.ndarray, basis: np.ndarray, center=None) -> np.ndarray:
    pts = np.asarray(points, float)
    if center is not None:
        pts = pts - np.asarray(center, float)
    return pts @ np.asarray(basis, float).T


def normalize_to_unit(points: np.ndarray) -> tuple[np.ndarray, float]:
    """整体等比缩放，使最大绝对坐标为 1（保留各轴相对比例）。"""
    pts = np.asarray(points, float)
    m = np.abs(pts).max() if pts.size else 0.0
    if m <= 0:
        return pts, 1.0
    return pts / m, float(m)


def tsne_embed(points: np.ndarray, k: int, perplexity: float = 30.0,
               seed: int = 42) -> np.ndarray:
    """t-SNE（需 scikit-learn）。返回与输入等长的 (N, k) 嵌入（不抽稀，
    以便面索引保持有效；规模上限由调用方把关）。"""
    try:
        from sklearn.manifold import TSNE
    except ImportError as exc:
        raise ValueError("t-SNE 需要安装 scikit-learn（uv add scikit-learn）") from exc
    pts = np.asarray(points, float)
    perp = min(float(perplexity), max(2.0, (len(pts) - 1) / 3))
    # 小规模用 exact：barnes_hut 在此规模下反而异常慢；>2500 才用近似。
    method = "exact" if len(pts) <= 2500 else "barnes_hut"
    emb = TSNE(n_components=k, perplexity=perp, random_state=seed,
               init="pca", method=method, max_iter=300).fit_transform(pts)
    return np.asarray(emb, float)


def distance_matrix(points: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    pts = np.asarray(points, float)
    if metric == "euclidean":
        return np.linalg.norm(pts[:, None] - pts[None], axis=2)
    if metric == "manhattan":
        return np.abs(pts[:, None] - pts[None]).sum(axis=2)
    if metric == "chebyshev":
        return np.abs(pts[:, None] - pts[None]).max(axis=2)
    raise ValueError(f"未知距离度量 {metric!r}")


def smacof_embed(points: np.ndarray, k: int = 3, seed: int = 0,
                 init: str = "random", max_iter: int = 300,
                 metric: str = "euclidean") -> np.ndarray:
    """迭代式 Metric MDS（SMACOF），预计算距离矩阵。

    sklearn >=1.8 API：metric='precomputed' + metric_mds=True；
    init 仅 'random' / 'classical_mds'。返回与输入等长的 (N, k)。
    """
    try:
        from sklearn.manifold import MDS
    except ImportError as exc:
        raise ValueError("SMACOF 需要安装 scikit-learn") from exc
    D = distance_matrix(points, metric)
    mds = MDS(n_components=k, metric_mds=True, metric="precomputed",
              random_state=seed, max_iter=max_iter, eps=1e-4, n_init=1,
              init=init)
    return np.asarray(mds.fit_transform(D), float)


def nonmetric_embed(points: np.ndarray, k: int = 3, seed: int = 0,
                    max_iter: int = 300) -> np.ndarray:
    """Non-metric MDS（仅保留距离秩次），预计算欧氏距离。"""
    try:
        from sklearn.manifold import MDS
    except ImportError as exc:
        raise ValueError("non-metric MDS 需要安装 scikit-learn") from exc
    D = distance_matrix(points, "euclidean")
    mds = MDS(n_components=k, metric_mds=False, metric="precomputed",
              random_state=seed, max_iter=max_iter, eps=1e-4, n_init=1,
              init="random")
    return np.asarray(mds.fit_transform(D), float)


def graph_geodesic_embed(points: np.ndarray, faces: np.ndarray,
                         k: int = 3) -> np.ndarray:
    """图测地 Classical MDS：面邻接图的 BFS 步数距离 -> 双中心 eigh。

    保留拓扑邻接而非欧氏距离；需要面（无面抛错，不冒充）。
    """
    from collections import deque
    if len(faces) == 0:
        raise ValueError("图测地 MDS 需要面连接关系")
    adj: list[list[int]] = [[] for _ in range(len(points))]
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            adj[u].append(v); adj[v].append(u)
    n = len(points)
    D = np.full((n, n), np.inf)
    for s in range(n):
        dist = np.full(n, -1); dist[s] = 0
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1; dq.append(v)
        D[s] = dist
    if not np.isfinite(D).all():
        raise ValueError("面邻接图不连通，存在无穷测地距离")
    J = np.eye(n) - np.ones((n, n)) / n
    vals, vecs = _eigh_sorted(-0.5 * J @ (D ** 2) @ J)
    return vecs[:, :k] * np.sqrt(np.maximum(vals[:k], 0))[None, :]


def perspective_embed(points: np.ndarray, c: float = 2.0,
                      w_axis: int = 3, keep: tuple = (0, 1, 2)) -> np.ndarray:
    """四维透视：保留坐标除以 (c - w)。非线性耦合，顶点级变换。"""
    pts = np.asarray(points, float)
    denom = c - pts[:, w_axis]
    if np.any(denom <= 0):
        raise ValueError(f"透视参数 c={c} 使分母 <= 0")
    return pts[:, list(keep)] / denom[:, None]


def whiten_pca_embed(points: np.ndarray, k: int = 3) -> np.ndarray:
    """逐坐标标准化（白化边际）后再做 PCA 嵌入。"""
    pts = np.asarray(points, float)
    mu, sd = pts.mean(axis=0), pts.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    z = (pts - mu) / sd
    basis, vals, center = pca_basis_from_points(z, k)
    return project(z, basis, center)


def isomap_embed(points: np.ndarray, k: int, n_neighbors: int = 10,
                 seed: int = 42) -> np.ndarray:
    """Isomap：测地距离 + MDS。仅适合小规模点云；返回与输入等长。"""
    try:
        from sklearn.manifold import Isomap
    except ImportError as exc:
        raise ValueError("Isomap 需要安装 scikit-learn") from exc
    pts = np.asarray(points, float)
    emb = Isomap(n_neighbors=min(n_neighbors, len(pts) - 1),
                 n_components=k).fit_transform(pts)
    return np.asarray(emb, float)
