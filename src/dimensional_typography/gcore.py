"""通用几何内核：胞形复形上的笛卡尔积、投影与实现。

核心对象 Complex = (vertices (N,D), cells: dim -> list of (M,w) 顶点
索引数组, meta: dim -> 与 cells[dim] 平行的轴结构列表, attrs)。

meta 轴结构（每胞元一条，与 cells[dim] 组内行一一对应）：

    ("seg", closed)        1 维线段轴（closed -> 端点粘合）
    ("grid", w1, w2, c1, c2)  2 维参数网格轴（参数化曲面片）
    ("tri",)               填充三角形（2-单纯形，3 顶点 1 面）
    ("simplex", k)         k-单纯形轴（k+1 顶点，边界 = k+1 个 facet）

胞元 = 各轴顶点的笛卡尔组合，lex 序（最左轴最外）；乘积顶点索引
= i1·n2 + i2_local。闭合轮廓用单条宽 ("seg", True) 胞元表示（环
闭合性显式），不再用"额外一条闭合边对"的隐式表示。

三阶段分离：

    Product    —— 胞元级笛卡尔积。cap = 乘积**顶点数**硬上限：
                  N 元乘积在物化前统一分配各因子预算（分量感知的
                  全局结构采样），缩减后取完整乘积（物化计数恒等
                  于缩减因子闭式计数）。无法在 cap 内保留最低必要
                  拓扑（每因子 ≥1 顶点；含 1-胞元的因子 ≥3 顶点以
                  保留闭合轮廓）时显式拒绝（ValueError），绝不
                  静默超限。
    Embedding  —— 每因子独立映射，因子维数不必相等。
    Realization —— 按轴结构计算真实边界（codim-1 面枚举 + 去重），
                  三种模式：skeleton（≤2-胞元面）/ boundary（全部
                  胞元边界，默认）/ shell（≥3-胞元边界，实体外壳）。
                  高维胞元的 codim-1 面维数 >2 时在 3D 中不虚构
                  面片（如 4-胞元的立方体 facets）。
                  输出区分：点云（0-胞元）/ 线框（1-胞元）/
                  三角面片（2-胞元与高维胞元边界）。T 非空才称曲面。

结合性：完整乘积严格结合（顶点索引恒等式，逐元素验证）；采样
乘积依赖因子分组，不声称结合。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Complex:
    vertices: np.ndarray
    cells: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    attrs: dict = field(default_factory=dict)

    @property
    def dim_ambient(self) -> int:
        return int(self.vertices.shape[1])

    def cell_counts(self) -> dict[int, int]:
        return {d: int(sum(len(c) for c in groups))
                for d, groups in sorted(self.cells.items())}

    def edge_count(self) -> int:
        """1-胞元展开后的边数（宽胞元按邻接对计；meta 按行）。"""
        total = 0
        ms = self.meta.get(1, [])
        offs = 0
        for g in self.cells.get(1, []):
            for r in range(len(g)):
                row = g[r]
                w = len(row)
                m = ms[offs + r] if offs + r < len(ms) else None
                closed = bool(m and m[0] and m[0][0][1])
                total += (w - 1) + (1 if closed and w >= 3 else 0)
            offs += len(g)
        return total


# ------------------------------------------------------------------
# 构造器
# ------------------------------------------------------------------

def from_points(points: np.ndarray, edges: np.ndarray | None = None,
                faces: np.ndarray | None = None,
                attrs: dict | None = None) -> Complex:
    """0-胞元 = 全部点；edges (M,2) -> 非闭合 seg 边对；
    faces (F,3) -> 填充三角 2-胞元（("tri",) meta）。"""
    pts = np.asarray(points, float)
    cells: dict[int, list] = {
        0: [np.arange(len(pts), dtype=np.int64).reshape(-1, 1)]}
    meta: dict[int, list] = {}
    if edges is not None and len(edges):
        e = np.asarray(edges, dtype=np.int64)
        cells[1] = [e]
        meta[1] = [(("seg", False),)] * len(e)
    if faces is not None and len(faces):
        f = np.asarray(faces, dtype=np.int64)
        cells[2] = [f]
        meta[2] = [(("tri",),)] * len(f)
    return Complex(pts, cells, meta, attrs or {})


def loop_complex(points: np.ndarray, closed: bool = True) -> Complex:
    """闭合/开放轮廓 -> 单条宽 1-胞元（meta 显式记录闭合性）。"""
    pts = np.asarray(points, float)
    n = len(pts)
    if n < 2:
        return from_points(pts)
    row = np.arange(n, dtype=np.int64).reshape(1, n)
    return Complex(pts, {0: [np.arange(n).reshape(-1, 1)], 1: [row]},
                   {1: [(("seg", bool(closed)),)]}, {})


def glyph_complex(mask: np.ndarray) -> Complex:
    """字形掩码 -> 轮廓环复形（每环一条宽闭合 1-胞元）。"""
    from . import contours as C
    from . import raster as R
    loops = C.extract_loops(mask)
    pts_list, rows, metas = [], [], []
    off = 0
    for loop in loops:
        lp = np.asarray(loop, float)
        n = len(lp)
        if n < 2:
            continue
        pts_list.append(lp)
        rows.append(np.arange(off, off + n, dtype=np.int64).reshape(1, n))
        metas.append((("seg", n > 2),))
        off += n
    if not pts_list:
        return from_points(R.mask_points(mask)[:8])
    pts = np.vstack(pts_list)
    return Complex(pts,
                   {0: [np.arange(len(pts)).reshape(-1, 1)], 1: rows},
                   {1: metas}, {})


def from_mesh(points: np.ndarray, triangles: np.ndarray,
              attrs: dict | None = None) -> Complex:
    """三角网格 -> 填充三角 2-胞元复形（真实曲面语义，E4 输入）。"""
    pts = np.asarray(points, float)
    f = np.asarray(triangles, dtype=np.int64)
    return Complex(pts,
                   {0: [np.arange(len(pts)).reshape(-1, 1)], 2: [f]},
                   {2: [(("tri",),)] * len(f)}, attrs or {})


# ------------------------------------------------------------------
# 轴结构工具
# ------------------------------------------------------------------

def _axes_of(entry) -> tuple | None:
    """meta 条目 -> 轴元组；兼容旧式 (widths, closed) 元组。"""
    if entry is None:
        return None
    if isinstance(entry, tuple) and len(entry) == 2 and \
            isinstance(entry[1], tuple):
        widths, closed = entry          # 旧式：widths 轴 + closed 轴
        if widths and all(isinstance(w, int) for w in widths):
            return tuple(("seg", bool(c)) for c in closed)
    return tuple(entry)


def _axis_dim(ax) -> int:
    """轴的维数：seg=1, grid=2, tri=2, simplex k = k。"""
    k = ax[0]
    if k == "seg":
        return 1
    if k == "grid":
        return 2
    if k == "tri":
        return 2
    if k == "simplex":
        return int(ax[1])
    raise ValueError(f"未知轴类型 {k!r}")


def _axis_slots(axes: tuple, w_total: int) -> list[list[int]]:
    """每轴的槽位数（顶点槽）。seg 轴槽位 = 行宽 / 其余轴槽位积
    （单条边 -> 2；宽闭合环 -> 环上顶点数）。"""
    known = 1
    per = []
    for i, ax in enumerate(axes):
        k = ax[0]
        if k == "seg":
            per.append(None)
        elif k == "grid":
            per.append([int(ax[1]), int(ax[2])])
            known *= int(ax[1]) * int(ax[2])
        elif k == "tri":
            per.append([3])
            known *= 3
        elif k == "simplex":
            per.append([int(ax[1]) + 1])
            known *= int(ax[1]) + 1
        else:
            raise ValueError(f"未知轴类型 {k!r}")
    seg_axes = [i for i, ax in enumerate(axes) if ax[0] == "seg"]
    # 显式宽度（meta 携带 w）优先
    explicit = 1
    for i in seg_axes:
        if len(axes[i]) >= 3:
            per[i] = [int(axes[i][2])]
            explicit *= int(axes[i][2])
    implicit = [i for i in seg_axes if per[i] is None]
    if implicit:
        rest = known * explicit
        if w_total % rest:
            raise ValueError(f"行宽 {w_total} 与轴结构不匹配")
        seg_total = w_total // rest
        m = len(implicit)
        if m == 1:
            per[implicit[0]] = [seg_total]
        else:
            each = int(round(seg_total ** (1.0 / m)))
            if each ** m != seg_total:
                raise ValueError(
                    f"行宽 {w_total} 无法均分给 {m} 条 seg 轴")
            for i in implicit:
                per[i] = [each]
    return per


def _adjacent_pairs(w: int, closed: bool) -> list[tuple[int, int]]:
    pairs = [(i, i + 1) for i in range(w - 1)]
    if closed and w >= 3:
        pairs.append((w - 1, 0))
    return pairs


# ------------------------------------------------------------------
# 分量感知的全局结构采样（因子缩减）
# ------------------------------------------------------------------

def _cell_pairs(row: np.ndarray, closed: bool):
    w = len(row)
    pairs = list(zip(row[:-1], row[1:]))
    if closed and w >= 3:
        pairs.append((int(row[-1]), int(row[0])))
    return pairs


def _components(c: Complex) -> list[np.ndarray]:
    """胞元复形连通分量（并查集）：共享胞元 = 连通
    （1-胞元按边对；高维胞元按行内全连接）。"""
    n = len(c.vertices)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union_row(row):
        a0 = int(row[0])
        for v in row[1:]:
            ra, rb = find(a0), find(int(v))
            if ra != rb:
                parent[ra] = rb

    for g in c.cells.get(1, []):
        for row in g:
            for a, b in _cell_pairs(row, False):
                ra, rb = find(int(a)), find(int(b))
                if ra != rb:
                    parent[ra] = rb
    for d, groups in c.cells.items():
        if d >= 2:
            for g in groups:
                for row in g:
                    union_row(row)
    comps: dict[int, list] = {}
    for v in range(n):
        comps.setdefault(find(v), []).append(v)
    return [np.array(sorted(vs)) for vs in comps.values()]


def _cycle_order(comp: np.ndarray, adj: dict) -> np.ndarray | None:
    """分量为单一闭合环（全部度 2）时返回环序顶点；否则 None。"""
    if len(comp) < 3:
        return None
    if any(len(adj.get(int(v), ())) != 2 for v in comp):
        return None
    start = int(comp[0])
    order = [start]
    prev, cur = -1, start
    while True:
        nxt = [w for w in adj.get(cur, ()) if w != prev]
        if not nxt:
            return None
        cur = nxt[0]
        if cur == start:
            break
        order.append(cur)
        prev = order[-2]
    return np.array(order, dtype=np.int64)


def _resample_cycle(order: np.ndarray, pts: np.ndarray, m: int
                    ) -> np.ndarray:
    """闭合环按弧长等距重采样（保留全局环结构，非局部连通性）。"""
    n = len(order)
    cum = np.zeros(n + 1)
    for i in range(n):
        cum[i + 1] = cum[i] + np.linalg.norm(
            pts[order[i]] - pts[order[(i + 1) % n]])
    targets = (np.arange(m) + 0.5) * cum[n] / m
    pos = np.unique(np.searchsorted(cum[1:], targets).clip(0, n - 1))
    # 唯一化后不足 m：在最大间隙中点插入（弧长偏差最小）
    while len(pos) < m:
        edges = np.concatenate([[0], pos, [n]])
        gaps = np.diff(edges)
        k = int(np.argmax(gaps))        # 第 k 个间隙：edges[k]..edges[k+1]
        lo, hi = int(edges[k]), int(edges[k + 1])
        mid = (lo + hi) // 2
        pos = np.concatenate([pos[:k], [mid], pos[k:]])
        pos = np.unique(pos)
        if len(pos) == m and mid not in pos.tolist()[:0]:
            pass
        if len(pos) >= n:
            break
    return order[pos[:m]]


def _bfs_ball(comp: np.ndarray, adj: dict, b: int,
              pts: np.ndarray) -> np.ndarray:
    """非环分量：分量内最远点播种 + BFS 局部球（确定性）。"""
    seed0 = int(comp[np.argmax(np.linalg.norm(
        pts[comp] - pts[comp].mean(0), axis=1))])
    seeds = [seed0]
    chosen = {seed0}
    while len(seeds) < 8:
        d = np.min(np.stack([np.linalg.norm(
            pts[comp] - pts[s], axis=1) for s in seeds]), axis=0)
        nxt = int(comp[np.argmax(d)])
        if nxt in chosen:
            break
        seeds.append(nxt)
        chosen.add(nxt)
    keep: list[int] = []
    seen = set()
    for s in seeds:
        if s in seen:
            continue
        seen.add(s)
        queue = [s]
        while queue and len(keep) < b:
            u = queue.pop(0)
            keep.append(u)
            for w in sorted(adj.get(int(u), ())):
                if w not in seen:
                    seen.add(w)
                    queue.append(w)
        if len(keep) >= b:
            break
    return np.array(sorted(keep), dtype=np.int64)


def reduce_factor(c: Complex, m: int,
                  rng: np.random.Generator | None = None) -> Complex:
    """全局结构采样缩减到 ≤ m 顶点：
    - 分量预算按大小比例分配（m < 分量数时显式拒绝）；
    - 闭合环分量：整环或按弧长等距重采样（保留宽闭合胞元）；
    - 其他分量：最远点播种 BFS 球（保留连通性与独立性）。
    """
    n = len(c.vertices)
    if m >= n:
        return c
    adj: dict[int, list] = {}
    ms1 = c.meta.get(1, [])
    offs = 0
    for g in c.cells.get(1, []):
        for r in range(len(g)):
            row = g[r]
            ment = ms1[offs + r] if offs + r < len(ms1) else None
            closed = bool(ment and ment[0] and ment[0][0][1])
            for a, b in _cell_pairs(row, closed):
                adj.setdefault(int(a), []).append(int(b))
                adj.setdefault(int(b), []).append(int(a))
        offs += len(g)
    if not adj:      # 无 1-胞元（如纯三角网格）：行内相邻连接
        for d, groups in c.cells.items():
            if d < 2:
                continue
            for g in groups:
                w = g.shape[1]
                for row in g:
                    for i in range(w - 1):
                        a, b = int(row[i]), int(row[i + 1])
                        adj.setdefault(a, []).append(b)
                        adj.setdefault(b, []).append(a)
    comps = _components(c)
    if m < len(comps):
        raise ValueError(
            f"采样预算 {m} 小于连通分量数 {len(comps)}："
            f"无法保留全部独立分量")
    sizes = np.array([len(cp) for cp in comps])
    budget = (m * sizes // n).astype(int)
    for i in np.argsort(-(m * sizes % n)):
        if budget.sum() >= m:
            break
        budget[i] += 1
    keep_parts: list[np.ndarray] = []
    loop_rows: list[np.ndarray] = []
    comp_set = {int(v) for cp in comps for v in cp}
    for cp, b in zip(comps, budget):
        order = _cycle_order(cp, adj)
        if order is not None:
            ids = order if b >= len(cp) else \
                _resample_cycle(order, c.vertices, int(b))
            loop_rows.append(ids)
            keep_parts.append(ids)
        else:
            keep_parts.append(_bfs_ball(cp, adj, int(b), c.vertices))
    keep = np.sort(np.concatenate([k for k in keep_parts if len(k)]))
    keep = keep[keep < n] if len(keep) else keep
    if len(keep) > m:   # 收缩（预算取整误差）
        keep = keep[:: int(np.ceil(len(keep) / m))]
    lut = -np.ones(n, dtype=np.int64)
    lut[keep] = np.arange(len(keep))
    # keep 升序 -> lut[keep] = arange：0-胞元直接用新索引
    cells: dict[int, list] = {0: [np.arange(len(keep)).reshape(-1, 1)]}
    meta: dict[int, list] = {}
    one_meta = c.meta.get(1, [])
    pair_rows, pair_meta = [], []
    loop_verts = set()
    for ids in loop_rows:
        cells.setdefault(1, []).append(lut[ids].reshape(1, -1))
        meta.setdefault(1, []).append((("seg", True),))
        loop_verts.update(int(v) for v in ids)
    for gi, g in enumerate(c.cells.get(1, [])):
        ms = one_meta[gi] if gi < len(one_meta) else None
        closed = bool(ms and ms[0] and ms[0][0][1])
        for row in g:
            ids = [int(v) for v in row]
            if closed and len(ids) >= 3 and (set(ids) & loop_verts):
                continue    # 闭合宽胞元：已由重采样环表示
            for a, b in _cell_pairs(row, closed):
                if lut[a] >= 0 and lut[b] >= 0:
                    pair_rows.append([lut[a], lut[b]])
                    pair_meta.append((("seg", False),))
    if pair_rows:
        cells.setdefault(1, []).append(np.array(pair_rows))
        meta.setdefault(1, []).extend(pair_meta)
    for d, groups in c.cells.items():
        if d == 0:
            continue
        if d == 1:
            continue
        new_groups, new_meta = [], []
        for gi, g in enumerate(groups):
            ms = c.meta.get(d, [None] * len(g)) if d in c.meta else \
                [None] * len(g)
            ok = np.all(lut[g] >= 0, axis=1)
            if not np.any(ok):
                continue
            new_groups.append(lut[g[ok]])
            for j in np.where(ok)[0]:
                mentry = ms[j] if j < len(ms) else None
                new_meta.append(_axes_of(mentry) if mentry else None)
        if new_groups:
            cells[d] = new_groups
            meta[d] = new_meta
    cells = {d: gs for d, gs in cells.items() if gs}
    return Complex(c.vertices[keep], cells, meta,
                   {k: v[keep] for k, v in c.attrs.items()})


def _min_vertices(c: Complex) -> int:
    """最低必要顶点数：含 1-胞元的复形至少 3（闭合轮廓），否则 1。"""
    if c.cells.get(1):
        return min(3, len(c.vertices))
    return min(1, len(c.vertices))


def _allocate_budget(sizes: list[int], minima: list[int], cap: int
                     ) -> list[int]:
    """N 元统一预算分配：物化前按因子分配，绝不逐级裁剪。"""
    k = len(sizes)
    base = max(1, int(round(cap ** (1.0 / k))))
    m = [min(max(minima[i], min(base, sizes[i])), sizes[i]) for i in range(k)]
    while int(np.prod(m)) > cap:
        cand = [i for i in range(k) if m[i] > minima[i]]
        if not cand:
            raise ValueError(
                f"cap={cap} 不足以保留最低必要拓扑"
                f"（各因子最小 {minima}，乘积 > cap）")
        i = max(cand, key=lambda j: m[j])
        m[i] -= 1
    return m


# ------------------------------------------------------------------
# 乘积
# ------------------------------------------------------------------

def product_cell_counts(c1: Complex, c2: Complex) -> dict[int, int]:
    """乘积复形各维胞元数闭式：Σ_{i+j=k} C1_i · C2_j。不物化。"""
    out: dict[int, int] = {}
    for d1, n1 in c1.cell_counts().items():
        for d2, n2 in c2.cell_counts().items():
            out[d1 + d2] = out.get(d1 + d2, 0) + n1 * n2
    return out


def _fmeta(c: "Complex", d: int, gi: int, w: int) -> tuple | None:
    ms = c.meta.get(d)
    if ms and gi < len(ms) and ms[gi] is not None:
        return _axes_of(ms[gi])
    if d == 0:
        return ()
    if d == 1:
        return (("seg", False),)
    if d == 2:
        return None          # 语义未知 -> realize 不虚构面片
    return tuple(("seg", False) for _ in range(d))


def _attr2d(val: np.ndarray) -> np.ndarray:
    """标量属性 (n,) -> (n,1)；任意尾部维度原样。"""
    v = np.asarray(val, float)
    return v[:, None] if v.ndim == 1 else v


def product(c1: Complex, c2: Complex, cap: int = 40000, seed: int = 0
            ) -> tuple[Complex, dict]:
    """胞元级笛卡尔积。cap = 乘积顶点数硬上限（超出即 ValueError）。

    超限时先按 _allocate_budget 分配各因子预算并做全局结构采样，
    再在缩减因子上取完整乘积：counts_match 恒为 True，边界闭包由
    构造保证。顶点索引 = i1·n2 + i2_local（lex）。
    属性：两因子各存一份（_f0/_f1），标量属性升为 (n,1) 列，
    行数恒等于乘积顶点数（行序 = lex 序）。
    """
    V1, V2 = len(c1.vertices), len(c2.vertices)
    rng = np.random.default_rng(seed)
    info: dict = {}
    if cap < 1:
        raise ValueError("cap 必须 ≥ 1")
    if V1 * V2 <= cap:
        keep1 = np.arange(V1)
        keep2 = np.arange(V2)
    else:
        minima = [_min_vertices(c1), _min_vertices(c2)]
        (m1, m2) = _allocate_budget([V1, V2], minima, cap)
        c1 = reduce_factor(c1, m1, rng)
        c2 = reduce_factor(c2, m2, rng)
    c1r, c2r = c1, c2
    n1, n2 = len(c1r.vertices), len(c2r.vertices)
    if n1 * n2 > cap:
        raise ValueError(f"物化顶点数 {n1 * n2} 超出 cap={cap}")
    info["vertex_sample"] = f"{n1 * n2}/{V1 * V2}"

    a = c1r.vertices
    b = c2r.vertices
    verts = np.concatenate(
        [np.repeat(a, n2, axis=0), np.tile(b, (n1, 1))], axis=1)

    cells: dict[int, list] = {}
    meta: dict[int, list] = {}
    def _with_w(axes_a, w):
        """单 seg 轴 meta 附加显式槽宽（消除多 seg 轴歧义）。"""
        if len(axes_a) == 1 and axes_a[0][0] == "seg" \
                and len(axes_a[0]) == 2:
            return (("seg", axes_a[0][1], w),)
        return axes_a

    def _meta_at(c: "Complex", d: int, groups: list, gi: int, w: int):
        """组 gi 的 meta：meta[d] 与 cells[d] 全部组的所有行平行，
        组内各行同 meta -> 取该组首行的条目（行偏移 = 前序组行数）。"""
        ms = c.meta.get(d)
        offs = sum(len(g) for g in groups[:gi])
        entry = ms[offs] if ms and offs < len(ms) else None
        axes = _axes_of(entry) if entry is not None else \
            _fmeta(c, d, 0, w)
        return axes or ()

    for d1, groups1 in c1r.cells.items():
        for gi1, g1 in enumerate(groups1):
            m1a = _with_w(_meta_at(c1r, d1, groups1, gi1, g1.shape[1]),
                          g1.shape[1])
            for d2, groups2 in c2r.cells.items():
                for gi2, g2 in enumerate(groups2):
                    m2a = _with_w(_meta_at(c2r, d2, groups2, gi2,
                                           g2.shape[1]),
                                  g2.shape[1])
                    k = d1 + d2
                    i1 = g1[:, None, :, None]
                    i2 = g2[None, :, None, :]
                    rows = (i1 * n2 + i2).reshape(-1, g1.shape[1] *
                                                  g2.shape[1])
                    cells.setdefault(k, []).append(rows)
                    meta.setdefault(k, []).extend(
                        [m1a + m2a] * len(rows))
    expect = product_cell_counts(c1r, c2r)
    got = {d: sum(len(g) for g in gs) for d, gs in cells.items()}
    info["counts_match"] = (expect == got)
    info["cells"] = got
    attrs: dict = {}
    for key, val in c1r.attrs.items():
        attrs[f"{key}_f0"] = np.repeat(_attr2d(val), n2, axis=0)
    for key, val in c2r.attrs.items():
        attrs[f"{key}_f1"] = np.tile(_attr2d(val), (n1, 1))
    N = n1 * n2
    for key, arr in attrs.items():
        if len(arr) != N:
            raise ValueError(f"属性 {key} 行数 {len(arr)} != 顶点数 {N}")
    return Complex(verts, cells, meta, attrs), info


_CELL_GUARD = 4_000_000


def nary_product(complexes: list[Complex], cap: int = 40000, seed: int = 0
                 ) -> tuple[Complex, dict]:
    """N 元乘积：物化前统一分配各因子预算（不逐级裁剪高维复形），
    随后完整乘积。cap 为顶点数硬上限；无法保留最低必要拓扑时
    显式拒绝。"""
    if len(complexes) < 2:
        raise ValueError("至少两个因子")
    rng = np.random.default_rng(seed)
    infos = []
    sizes = [len(c.vertices) for c in complexes]
    minima = [_min_vertices(c) for c in complexes]
    if int(np.prod(sizes)) <= cap:
        red = list(complexes)
    else:
        budget = _allocate_budget(sizes, minima, cap)
        red = [reduce_factor(c, b, rng) for c, b in zip(complexes, budget)]
    cur = red[0]
    for c in red[1:]:
        cur, info = _product_nocap(cur, c)
        if sum(info["cells"].values()) > _CELL_GUARD:
            raise ValueError(
                f"胞元数 {sum(info['cells'].values())} 超过物化护栏 "
                f"{_CELL_GUARD}；请降低 cap")
        infos.append(info)
    return cur, {"steps": infos}


def _product_nocap(c1: Complex, c2: Complex) -> tuple[Complex, dict]:
    return product(c1, c2, cap=len(c1.vertices) * len(c2.vertices))


def embed(c: Complex, basis: np.ndarray, center: np.ndarray | None = None,
          ) -> np.ndarray:
    """线性嵌入：顶点坐标 -> 目标维。"""
    pts = c.vertices
    if center is not None:
        pts = pts - center
    return pts @ np.asarray(basis, float).T


# ------------------------------------------------------------------
# Realization：codim-1 面枚举 + 去重
# ------------------------------------------------------------------

def _strides(dims: list[int]) -> np.ndarray:
    """strides[i] = Π_{j>i} dims[j]（lex：最左槽维最外）。"""
    n = len(dims)
    return np.array([int(np.prod(dims[i + 1:])) for i in range(n)],
                    dtype=np.int64)


def _grid_face(w0: int, w1: int, s0: int, s1: int,
               c0: bool, c1: bool, off: int = 0) -> list[tuple]:
    """两自由槽维的闭合感知网格 -> 三角局部索引（off = 固定偏移）。"""
    out = []
    for a, a2 in _adjacent_pairs(w0, c0):
        for b, b2 in _adjacent_pairs(w1, c1):
            quad = sorted((off + a * s0 + b * s1,
                           off + a2 * s0 + b * s1,
                           off + a2 * s0 + b2 * s1,
                           off + a * s0 + b2 * s1))
            # 规范化三角剖分：固定取 (c0,c2)/(c0,c3)，与遍历方向无关
            out += [(quad[0], quad[1], quad[2]),
                    (quad[0], quad[2], quad[3])]
    return out


def _layout(axes: tuple, w: int):
    """槽位布局：flat 槽维、每轴槽维起点、每槽维闭合标志与维数、
    每轴维数。"""
    per = _axis_slots(axes, w)
    flat, closed_flat, dim_flat, starts, dims = [], [], [], [], []
    for ax, sl in zip(axes, per):
        starts.append(len(flat))
        flat += list(sl)
        k = ax[0]
        if k == "seg":
            closed_flat.append(bool(ax[1]))
            dim_flat.append(1)
        elif k == "grid":
            closed_flat += [bool(ax[3]), bool(ax[4])]
            dim_flat += [1, 1]
        elif k == "tri":
            closed_flat.append(False)
            dim_flat.append(2)
        elif k == "simplex":
            closed_flat.append(False)
            dim_flat.append(int(ax[1]))
        dims.append(_axis_dim(ax))
    strides = _strides(flat)
    return flat, starts, closed_flat, dim_flat, dims, strides


def _cell_segments(rows: np.ndarray, axes: tuple) -> np.ndarray:
    """1-胞元 -> 线段局部索引：seg 轴区间 × 其余槽维自由组合。"""
    axes = tuple(axes or ())
    w = int(rows.shape[1]) if rows.ndim == 2 else len(rows)
    flat, starts, closed, dim_flat, dims, strides = _layout(axes, w)
    seg_i = next((i for i, ax in enumerate(axes) if ax[0] == "seg"), None)
    if seg_i is None:
        return np.empty((0, 2), dtype=np.int64)
    sd = starts[seg_i]
    free = [d for d in range(len(flat)) if d != sd]
    combos = ([()] if not free else
              [tuple(cc) for cc in np.ndindex(*[flat[d] for d in free])])
    pairs = _adjacent_pairs(flat[sd], closed[sd])
    out = []
    for combo in combos:
        off = sum(v * strides[d] for d, v in zip(free, combo))
        for (j, j2) in pairs:
            out.append((off + j * strides[sd], off + j2 * strides[sd]))
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def _cell_tris(rows: np.ndarray, axes: tuple) -> np.ndarray:
    """胞元 -> 三角局部索引（codim-1 面枚举，维数不匹配不产出）。

    - 2-胞元：seg+seg / grid -> 闭合感知网格；tri -> 单填充三角。
    - ≥3-胞元：pt 项（开轴端点）× 二维 rest；tri 边（line 项）×
      一维 seg rest；孤立 3-单纯形轴的 facet 三角。
    - codim-1 面维数 != 2 的组合（如 4-胞元的立方 facet）不产出：
      3D 中不虚构面片。
    """
    axes = tuple(axes or ())
    w = int(rows.shape[1]) if rows.ndim == 2 else len(rows)
    flat, starts, closed, dim_flat, dims, strides = _layout(axes, w)
    nd = len(flat)
    total_dim = sum(dims)
    if nd == 0:
        return np.empty((0, 3), dtype=np.int64)
    if total_dim == 2:
        if nd == 1 and flat[0] == 3 and (
                axes[0][0] == "tri" or
                (axes[0][0] == "simplex" and axes[0][1] == 2)):
            return np.array([(0, 1, 2)], dtype=np.int64)
        if nd == 2:
            return np.array(_grid_face(flat[0], flat[1], strides[0],
                                       strides[1], closed[0],
                                       closed[1]),
                            dtype=np.int64).reshape(-1, 3)
        return np.empty((0, 3), dtype=np.int64)
    if nd == 1 and axes[0][0] == "simplex" and axes[0][1] == 3:
        return np.array([[t for t in range(4) if t != drop]
                         for drop in range(4)], dtype=np.int64)
    tris: list[tuple] = []

    def rest_tris(off: int, free: list[int]) -> list[tuple]:
        # rest 维数必须为 2（槽维数 != 维数：seg 槽维 2 槽 = 1 维）
        if sum(dim_flat[d] for d in free) != 2:
            return []
        if len(free) == 1:
            st = strides[free[0]]
            return [(off, off + st, off + 2 * st)]   # tri/simplex2 填充
        if len(free) == 2:
            return _grid_face(flat[free[0]], flat[free[1]],
                              strides[free[0]], strides[free[1]],
                              closed[free[0]], closed[free[1]], off)
        return []

    for ai, ax in enumerate(axes):
        st = starts[ai]
        k = ax[0]
        if k == "seg" and not ax[1]:
            for e in (0, 1):
                tris += rest_tris(e * strides[st],
                                  [d for d in range(nd) if d != st])
        elif k == "grid":
            if not ax[3]:
                tris += rest_tris(0, [st + 1])
            if not ax[4]:
                tris += rest_tris((flat[st] - 1) * strides[st], [st])
        elif k == "simplex" and ax[1] == 1:
            for e in (0, 1):
                tris += rest_tris(e * strides[st],
                                  [d for d in range(nd) if d != st])
    # tri / 2-单纯形轴的 line 项（三边）× 一维 seg rest
    for ai, ax in enumerate(axes):
        st = starts[ai]
        if ax[0] in ("tri",) or (ax[0] == "simplex" and ax[1] == 2):
            rest = [d for d in range(nd) if d != st]
            if sum(dim_flat[d] for d in rest) == 1:
                sd = rest[0]
                for (pv, qv) in ((0, 1), (1, 2), (2, 0)):
                    for (j, j2) in _adjacent_pairs(flat[sd], closed[sd]):
                        va = pv * strides[st] + j * strides[sd]
                        vb = qv * strides[st] + j * strides[sd]
                        va2 = pv * strides[st] + j2 * strides[sd]
                        vb2 = qv * strides[st] + j2 * strides[sd]
                        tris += [(va, vb, vb2), (va, vb2, va2)]
    return np.array(tris, dtype=np.int64).reshape(-1, 3)


def realize_indices(c: Complex, mode: str = "boundary"
                    ) -> tuple[np.ndarray, np.ndarray]:
    """胞元 -> 去重后的 (线段索引 (E,2), 三角索引 (F,3))（环境坐标
    索引，非投影坐标）。

    mode: skeleton = ≤2-胞元面（二维骨架）；boundary = 全部胞元
    边界（默认，跨胞元去重——内部面只保留一次）；shell = ≥3-胞元
    边界（实体外壳）。"""
    if mode not in ("skeleton", "boundary", "shell"):
        raise ValueError(f"未知 mode {mode!r}")
    segs: set = set()
    tris: set = set()
    for d, groups in sorted(c.cells.items()):
        if d > 1 and mode == "skeleton" and d > 2:
            continue
        if d > 1 and mode == "shell" and d < 3:
            continue    # 线框（1-胞元）与模式无关，恒为完整 1-骨架
        ms = c.meta.get(d, [])
        offs = 0
        for g in groups:
            for r in range(len(g)):
                gi = offs + r          # meta 与全部组的所有行平行
                mentry = ms[gi] if gi < len(ms) else None
                axes = _axes_of(mentry) if mentry is not None else \
                    (("seg", False),) if d == 1 else None
                offs_row = g[r]
                if axes is None:
                    continue     # 语义未知：不虚构
                if d == 1:
                    for a, b in _cell_segments(g[r:r + 1], axes):
                        u, v = int(offs_row[a]), int(offs_row[b])
                        segs.add((min(u, v), max(u, v)))
                else:
                    for t in _cell_tris(g[r:r + 1], axes):
                        ids = tuple(sorted(int(offs_row[i]) for i in t))
                        if len(set(ids)) == 3:
                            tris.add(ids)
            offs += len(g)
    E = np.array(sorted(segs), dtype=np.int64).reshape(-1, 2)
    T = np.array(sorted(tris), dtype=np.int64).reshape(-1, 3)
    return E, T


def realize(c: Complex, verts_target: np.ndarray, mode: str = "boundary"
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """投影实现 -> (E (E,2,D) 线段, T (F,3,D) 三角面片, W=E 线框)。

    0-胞元 = 点云（调用方自取 vertices）；E = 线框（1-胞元）；
    T = 面片（2-胞元与高维胞元的 codim-1 边界，去重）。
    T 非空才称曲面；高维胞元的维数 >3 的 facet 不虚构 3D 面片。
    """
    v = np.asarray(verts_target, float)
    E_idx, T_idx = realize_indices(c, mode)
    D = v.shape[1] if v.ndim == 2 else 3
    E = v[E_idx] if len(E_idx) else np.empty((0, 2, D))
    T = v[T_idx] if len(T_idx) else np.empty((0, 3, D))
    return E, T, E


def attribute_color(c: Complex, key_f0: str, key_f1: str,
                    weights: tuple[float, float] = (0.5, 0.5)
                    ) -> np.ndarray:
    """合成乘积点的颜色：两因子属性的凸组合（保留原始颜色数据）。"""
    a = c.attrs[key_f0]; b = c.attrs[key_f1]
    w0, w1 = weights
    return np.clip(w0 * a + w1 * b, 0, 1)
